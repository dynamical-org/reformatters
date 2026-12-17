from pathlib import Path
from unittest.mock import MagicMock, Mock

import icechunk
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from numpy.testing import assert_allclose, assert_array_equal

from reformatters.common import validation
from reformatters.nasa.imerg.analysis_early import NasaImergAnalysisEarlyDataset
from reformatters.nasa.imerg.dynamical_dataset import (
    NasaImergAnalysisMaterializedDataset,
)
from reformatters.nasa.imerg.region_job import _HDF5_MAGIC
from reformatters.nasa.imerg.template_config import (
    GRID_LAT_SIZE,
    GRID_LON_SIZE,
    MM_PER_HR_TO_KG_M2_S,
)
from tests.chunk_utils import shrink_chunks_and_shards
from tests.common.dynamical_dataset_test import (
    NOOP_STORAGE_CONFIG,
    assert_configured_validators,
)

# Raw mm/hr precipitation returned by the mocked reader, keyed by granule start.
_PRECIP_MM_HR = {"S000000": 10.0, "S003000": 20.0, "S010000": 30.0}


def _mock_reader(subdataset_path: str) -> MagicMock:
    # Source band is (lon, lat); latitude index increases south -> north.
    lat_index = np.broadcast_to(
        np.arange(GRID_LAT_SIZE, dtype=np.float32), (GRID_LON_SIZE, GRID_LAT_SIZE)
    )
    if "precipitationQualityIndex" in subdataset_path:
        # Encode the source latitude index so the transpose/flip can be checked.
        data = lat_index.copy()
    else:
        start = next(s for s in _PRECIP_MM_HR if s in subdataset_path)
        data = np.full((GRID_LON_SIZE, GRID_LAT_SIZE), _PRECIP_MM_HR[start], np.float32)

    reader = MagicMock()
    reader.read.return_value = data
    reader.__enter__ = lambda self: self
    reader.__exit__ = lambda self, *args: None
    return reader


def _patch_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_response = Mock()
    mock_response.status_code = 200
    mock_response.raise_for_status = lambda: None
    # download_file checks the leading bytes are HDF5 before accepting the body.
    mock_response.iter_content = lambda chunk_size: [_HDF5_MAGIC + b"fake_hdf5"]
    mock_session = Mock()
    mock_session.get.return_value = mock_response

    for name in ("get_earthdata_session", "get_pps_session"):
        monkeypatch.setattr(
            f"reformatters.nasa.imerg.region_job.{name}", lambda: mock_session
        )
    monkeypatch.setattr("rasterio.open", _mock_reader)


def _shrink_template(
    monkeypatch: pytest.MonkeyPatch, dataset: NasaImergAnalysisMaterializedDataset
) -> None:
    orig = dataset._get_template
    monkeypatch.setitem(
        dataset.__dict__,
        "_get_template",
        lambda end: shrink_chunks_and_shards(orig(end)),
    )


@pytest.mark.slow
def test_backfill_local_and_operational_update(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_pipeline(monkeypatch)
    dataset = NasaImergAnalysisEarlyDataset(primary_storage_config=NOOP_STORAGE_CONFIG)
    _shrink_template(monkeypatch, dataset)

    # Two 30-minute granules: 1998-01-01 00:00 and 00:30.
    dataset.backfill_local(append_dim_end=pd.Timestamp("1998-01-01T01:00"))
    ds = xr.open_zarr(dataset.store_factory.primary_store(), chunks=None)
    assert_array_equal(
        ds["time"],
        pd.date_range("1998-01-01T00:00", "1998-01-01T00:30", freq="30min"),
    )

    # Unit conversion: 10 and 20 mm/hr -> kg m-2 s-1 (divide by 3600).
    point = ds.sel(latitude=0.05, longitude=0.05, method="nearest")
    # rtol accommodates keep_mantissa_bits=7 float rounding.
    assert_allclose(
        point["precipitation_surface"].values,
        np.array([10.0, 20.0], dtype=np.float32) * MM_PER_HR_TO_KG_M2_S,
        rtol=1e-2,
    )

    # Orientation: QI encodes the source latitude index (0 = south). After the
    # transpose + flip, latitude 89.95 (north) must carry the largest index.
    north = ds.sel(latitude=89.95, longitude=0.05, method="nearest")
    south = ds.sel(latitude=-89.95, longitude=0.05, method="nearest")
    assert north["precipitation_quality_index_surface"].values[0] > GRID_LAT_SIZE - 100
    assert south["precipitation_quality_index_surface"].values[0] < 100

    # Operational update adds the 01:00 granule through the jsimpson (PPS) path.
    update_end = pd.Timestamp("1998-01-01T01:30")
    monkeypatch.setattr(pd.Timestamp, "now", classmethod(lambda *a, **k: update_end))
    dataset.update("test-update")
    updated = xr.open_zarr(dataset.store_factory.primary_store(), chunks=None)
    assert_array_equal(
        updated["time"],
        pd.date_range("1998-01-01T00:00", "1998-01-01T01:00", freq="30min"),
    )
    updated_point = updated.sel(latitude=0.05, longitude=0.05, method="nearest")
    assert_allclose(
        updated_point["precipitation_surface"].values,
        np.array([10.0, 20.0, 30.0], dtype=np.float32) * MM_PER_HR_TO_KG_M2_S,
        rtol=1e-2,
    )

    assert_configured_validators(dataset)


def test_operational_kubernetes_resources() -> None:
    dataset = NasaImergAnalysisEarlyDataset(primary_storage_config=NOOP_STORAGE_CONFIG)
    cron_jobs = list(dataset.operational_kubernetes_resources("test-image-tag"))
    assert len(cron_jobs) == 1
    (update_cron_job,) = cron_jobs
    assert update_cron_job.name == "nasa-imerg-analysis-early-update"
    assert "nasa-pps" in update_cron_job.secret_names
    assert "nasa-earthdata" in update_cron_job.secret_names


@pytest.fixture
def precipitation_window() -> xr.DataArray:
    return xr.DataArray(
        np.ones((14, 16, 16), dtype=np.float32),
        name="precipitation_surface",
        dims=("time", "latitude", "longitude"),
        coords={
            "time": pd.date_range("2020-01-01", periods=14, freq="30min"),
            "latitude": np.linspace(89.95, -89.95, 16),
            "longitude": np.linspace(-179.95, 179.95, 16),
        },
    )


def _validate_imerg_window(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, precipitation: xr.DataArray
) -> None:
    dataset = NasaImergAnalysisEarlyDataset(primary_storage_config=NOOP_STORAGE_CONFIG)
    now = (
        pd.Timestamp(precipitation.time.values[-1])
        + dataset.max_expected_delay
        + pd.Timedelta(minutes=15)
    )
    monkeypatch.setattr(pd.Timestamp, "now", classmethod(lambda *_args, **_kwargs: now))
    repo = icechunk.Repository.create(
        icechunk.local_filesystem_storage(str(tmp_path / "imerg.icechunk"))
    )
    session = repo.writable_session("main")
    precipitation.to_dataset().to_zarr(
        session.store,
        consolidated=False,
        encoding={"precipitation_surface": {"chunks": (5, 4, 4), "shards": (5, 8, 8)}},
    )
    session.commit("Write IMERG test data")
    validation.validate_dataset(
        dataset.validators(),
        store=repo.readonly_session("main").store,
        append_dim="time",
        dataset_id=dataset.dataset_id,
        append_dim_frequency=dataset.template_config.append_dim_frequency,
        data_vars=dataset.template_config.data_vars,
    )


@pytest.mark.parametrize(
    "gap",
    [
        pytest.param(10, id="current-shard"),
        pytest.param(6, id="previous-shard"),
    ],
)
def test_validators_report_missing_older_granule(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    precipitation_window: xr.DataArray,
    gap: int,
) -> None:
    precipitation_window.values[gap] = np.nan
    missing_time = pd.Timestamp(precipitation_window.time.values[gap]).isoformat()
    with pytest.raises(validation.OperationalValidationError, match=missing_time):
        _validate_imerg_window(monkeypatch, tmp_path, precipitation_window)


def test_validators_accept_sparse_polar_gaps_in_partial_shard(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, precipitation_window: xr.DataArray
) -> None:
    precipitation_window.values[:, 0, 0] = np.nan
    precipitation_window.values[-1, -1, 1] = np.nan
    default_rng = np.random.default_rng
    monkeypatch.setattr(np.random, "default_rng", lambda: default_rng(0))

    _validate_imerg_window(monkeypatch, tmp_path, precipitation_window)
