import os
from typing import Any

import icechunk
import numpy as np
import obstore
import pandas as pd
import pytest
import xarray as xr
from typer.testing import CliRunner
from zarr.storage import ObjectStore

from reformatters.__main__ import DYNAMICAL_DATASETS, app
from reformatters.common import validation
from reformatters.common.dynamical_dataset import DynamicalDataset
from reformatters.google.pardig.lr_analysis_virtual import region_job

_DATASET_ID = "google-pardig-lr-analysis-virtual"
_SOURCE_ROOT = "LR/zarr/1999_to_2023/predictions.zarr"
_CHUNK_PREFIX = f"gs://pardig_1/{_SOURCE_ROOT}/precipitation/c/"
_VARIABLE = "precipitation_rate_surface"


@pytest.fixture
def local_dataset() -> DynamicalDataset[Any, Any]:
    return next(d for d in DYNAMICAL_DATASETS if d.dataset_id == _DATASET_ID)


@pytest.fixture
def source_objects(monkeypatch: pytest.MonkeyPatch) -> obstore.store.MemoryStore:
    store = obstore.store.MemoryStore()

    def open_source(_url: str) -> obstore.store.MemoryStore:
        return store

    monkeypatch.setattr(region_job, "gcs_store", open_source)
    return store


@pytest.mark.slow
@pytest.mark.skipif(
    os.environ.get("PARDIG_SOURCE_TESTS") != "1",
    reason="Set PARDIG_SOURCE_TESTS=1 to read four public LR map objects",
)
def test_backfill_preserves_the_lr_grid_and_every_step_of_boundary_chunks(
    local_dataset: DynamicalDataset[Any, Any],
) -> None:
    result = CliRunner().invoke(
        app,
        [
            _DATASET_ID,
            "backfill-local",
            "2024-01-02T00:00:00",
            "--filter-contains",
            "1999-01-01T00:45:00",
            "--filter-contains",
            "1999-01-01T01:00:00",
            "--filter-contains",
            "2023-12-31T22:30:00",
            "--filter-contains",
            "2023-12-31T23:45:00",
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output

    source = ObjectStore(
        obstore.store.GCSStore(
            bucket="pardig_1", prefix=_SOURCE_ROOT, skip_signature=True
        )
    )
    with (
        xr.open_zarr(source, chunks=None) as original,
        xr.open_zarr(
            local_dataset.store_factory.primary_store(), chunks=None
        ) as published,
    ):
        np.testing.assert_array_equal(
            published.time.values,
            pd.date_range("1999-01-01", periods=876_576, freq="15min").to_numpy(
                dtype="datetime64[ns]"
            ),
        )
        np.testing.assert_array_equal(
            published.latitude.values, original.latitude.values
        )
        np.testing.assert_array_equal(
            published.longitude.values, original.longitude.values
        )
        rate = published[_VARIABLE]
        assert rate.attrs["units"] == "kg m-2 s-1"
        assert rate.attrs["standard_name"] == "precipitation_flux"
        for start in (0, 4, 876_568, 876_572):
            window = slice(start, start + 4)
            expected = original.precipitation.isel(time=window).values / np.float32(3.6)
            actual = rate.isel(time=window).values
            assert np.any(expected > 0)
            assert np.any(expected == 0)
            np.testing.assert_array_equal(actual, expected)
        assert np.isnan(rate.isel(time=8, latitude=0, longitude=0).item())


def test_backfill_resumes_missing_chunks_without_losing_existing_refs(
    local_dataset: DynamicalDataset[Any, Any], source_objects: obstore.store.MemoryStore
) -> None:
    first = "9/0/0"
    second = "10/0/0"
    obstore.put(source_objects, first, b"sample")
    obstore.put(source_objects, "9/0", b"marker")
    obstore.put(source_objects, second, b"")
    args = [
        _DATASET_ID,
        "backfill-local",
        "1999-01-01T11:00:00",
        "--filter-contains",
        "1999-01-01T09:45:00",
        "--filter-contains",
        "1999-01-01T10:30:00",
    ]
    result = CliRunner().invoke(app, args, catch_exceptions=False)
    assert result.exit_code == 0, result.output

    repo, _ = local_dataset.store_factory.icechunk_primary_and_replica_repos()
    reopened = icechunk.Repository.open(repo.storage)
    initial = reopened.readonly_session("main")
    assert list(initial.all_virtual_chunk_locations()) == [f"{_CHUNK_PREFIX}{first}"]
    containers = reopened.config.virtual_chunk_containers
    assert containers is not None
    assert set(containers) == {_CHUNK_PREFIX}
    assert isinstance(containers[_CHUNK_PREFIX].store, icechunk.ObjectStoreConfig.Gcs)
    with xr.open_zarr(initial.store, chunks=None) as incomplete:
        assert np.isnan(
            incomplete[_VARIABLE].isel(time=43, latitude=0, longitude=0).item()
        )

    obstore.delete(source_objects, first)
    obstore.put(source_objects, second, b"sample")
    result = CliRunner().invoke(app, args, catch_exceptions=False)
    assert result.exit_code == 0, result.output

    repo, _ = local_dataset.store_factory.icechunk_primary_and_replica_repos()
    locations = list(repo.readonly_session("main").all_virtual_chunk_locations())
    assert sorted(locations) == [f"{_CHUNK_PREFIX}{key}" for key in (second, first)]


def test_backfill_publishes_source_attribution_and_geographic_mapping(
    local_dataset: DynamicalDataset[Any, Any], source_objects: obstore.store.MemoryStore
) -> None:
    obstore.put(source_objects, "0/0/0", b"sample")
    result = CliRunner().invoke(
        app,
        [_DATASET_ID, "backfill-local", "1999-01-01T01:00:00"],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output

    with xr.open_zarr(
        local_dataset.store_factory.primary_store(), chunks=None
    ) as published:
        rate = published[_VARIABLE]
        assert (
            rate.coords["spatial_ref"].attrs["grid_mapping_name"]
            == "latitude_longitude"
        )
        assert "75 mm/h" in rate.attrs["comment"]
        assert "0.0208 kg m-2 s-1" in rate.attrs["comment"]
        attribution = published.attrs["attribution"]
        assert "under CC BY 4.0 licence terms" in attribution
        assert "experimental modelling only" in attribution
        assert "pardig-attributions-acknowledgements.pdf" in attribution


@pytest.mark.parametrize(
    ("end", "missing_final_ref", "valid"),
    [
        pytest.param("2024-01-01T00:00:00", False, True, id="complete"),
        pytest.param("2024-01-01T00:00:00", True, False, id="missing-final-ref"),
        pytest.param("2023-12-31T23:45:00", False, False, id="truncated-final-step"),
    ],
)
def test_validate_rejects_an_incomplete_static_archive(
    end: str,
    missing_final_ref: bool,
    valid: bool,
    source_objects: obstore.store.MemoryStore,
) -> None:
    obstore.put(source_objects, "219142/0/0", b"sample")
    if not missing_final_ref:
        obstore.put(source_objects, "219143/0/0", b"sample")

    runner = CliRunner()
    backfill = runner.invoke(
        app,
        [_DATASET_ID, "backfill-local", end, "--filter-start", "2023-12-31T22:00:00"],
        catch_exceptions=False,
    )
    assert backfill.exit_code == 0, backfill.output

    validate = [_DATASET_ID, "validate", "local"]
    if valid:
        result = runner.invoke(app, validate, catch_exceptions=False)
        assert result.exit_code == 0, result.output
    else:
        with pytest.raises(validation.OperationalValidationError):
            runner.invoke(app, validate, catch_exceptions=False)
