from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import obstore
import pandas as pd
import pytest
import xarray as xr
import zarr
from pydantic import computed_field
from typer.testing import CliRunner
from zarr.codecs import ZstdCodec
from zarr.storage import ObjectStore

from reformatters.__main__ import DYNAMICAL_DATASETS, app
from reformatters.common import download, dynamical_dataset, validation
from reformatters.common.config_models import BaseInternalAttrs, DataVar
from reformatters.common.pydantic import replace
from reformatters.common.storage import DatasetFormat, StorageConfig
from reformatters.google.pardig import historical_source, template_config
from reformatters.google.pardig.lr_analysis import GooglePardigLrAnalysisDataset
from reformatters.google.pardig.lr_analysis.template_config import (
    GooglePardigLrAnalysisTemplateConfig,
)

_LONGITUDES = np.array([0.0, 359.9])
_LATITUDES = np.array([-90.0, 90.0])
_SOURCE_URL = "gs://pardig_1/LR/zarr/1999_to_2023/predictions.zarr"
_STEPS = 876_576


@pytest.fixture
def local_archive(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[tuple[GooglePardigLrAnalysisDataset, zarr.Array]]:
    class ShortShardTemplate(GooglePardigLrAnalysisTemplateConfig):
        def template_path(self) -> Path:
            return tmp_path / "template.zarr"

        @computed_field
        @property
        def data_vars(self) -> Sequence[DataVar[BaseInternalAttrs]]:
            (rate,) = super().data_vars
            return [
                replace(
                    rate,
                    encoding=replace(rate.encoding, chunks=(3, 1, 1), shards=(3, 2, 2)),
                )
            ]

    source = obstore.store.MemoryStore()

    def open_source(url: str) -> obstore.store.MemoryStore:
        assert url == _SOURCE_URL
        return source

    store = ObjectStore(source)
    zarr.create_array(store, name="latitude", data=_LATITUDES)
    zarr.create_array(store, name="longitude", data=_LONGITUDES)
    rates = zarr.create_array(
        store,
        name="precipitation",
        shape=(_STEPS, 2, 2),
        dtype="<f4",
        chunks=(4, 2, 2),
        compressors=[ZstdCodec(level=0, checksum=False)],
        fill_value=np.nan,
        attributes={"units": "m h**-1"},
    )
    monkeypatch.setattr(historical_source, "gcs_store", open_source)
    monkeypatch.setattr(historical_source, "GRID_SHAPE", (2, 2))
    monkeypatch.setattr(template_config, "GRID_SHAPE", (2, 2))
    monkeypatch.setattr(download, "DOWNLOAD_DIR", tmp_path / "downloads")
    monkeypatch.setattr(
        dynamical_dataset, "get_local_tmp_store", lambda: tmp_path / "work-tmp.zarr"
    )
    monkeypatch.setattr("os.cpu_count", lambda: 2)
    config = ShortShardTemplate()
    config.update_template()
    yield (
        GooglePardigLrAnalysisDataset(
            template_config=config,
            primary_storage_config=StorageConfig(
                base_path=str(tmp_path), format=DatasetFormat.ICECHUNK
            ),
        ),
        rates,
    )
    historical_source._historical_grid.cache_clear()


@pytest.mark.parametrize("at_archive_end", [False, True], ids=["first", "last"])
def test_backfill_writes_boundary_quarters_without_shifting_clipped_maps(
    local_archive: tuple[GooglePardigLrAnalysisDataset, zarr.Array],
    at_archive_end: bool,
) -> None:
    dataset, rates = local_archive
    start = _STEPS - 6 if at_archive_end else 0
    rounded_wet = np.arange(1, 7, dtype=np.float32) / 1024
    rounded_rates = np.stack(
        (
            rounded_wet,
            np.zeros_like(rounded_wet),
            np.full_like(rounded_wet, np.nan),
            2 * rounded_wet,
        ),
        axis=1,
    ).reshape(-1, 2, 2)
    source_rates = rounded_rates.copy()
    source_rates[:, 0, 0] += np.float32(2**-21)
    source_rates[:, 1, 1] += np.float32(2**-21)
    rates[start : start + 6] = source_rates * np.float32(3.6)
    args = (
        ["2024-01-02T00:00:00", "--filter-start", "2023-12-31T22:30:00"]
        if at_archive_end
        else ["1999-01-01T01:30:00"]
    )
    cli = dataset.get_cli()
    result = CliRunner().invoke(cli, ["backfill-local", *args], catch_exceptions=False)
    assert result.exit_code == 0, result.output

    with xr.open_zarr(dataset.store_factory.primary_store(), chunks=None) as published:
        expected_time = pd.date_range(
            "1999-01-01", periods=_STEPS if at_archive_end else 6, freq="15min"
        )
        assert published.get_index("time").equals(expected_time)
        np.testing.assert_array_equal(published.latitude, _LATITUDES)
        np.testing.assert_array_equal(published.longitude, _LONGITUDES)
        np.testing.assert_array_equal(
            published.precipitation_rate_surface.isel(time=slice(start, start + 6)),
            rounded_rates,
        )

    with pytest.raises(validation.OperationalValidationError):
        CliRunner().invoke(cli, ["validate", "local"], catch_exceptions=False)


def test_static_archive_disallows_manual_operational_updates() -> None:
    dataset_id = "google-pardig-lr-analysis"
    dataset = next(d for d in DYNAMICAL_DATASETS if d.dataset_id == dataset_id)
    (cron,) = dataset.operational_kubernetes_resources("test-image")
    assert cron.as_kubernetes_object()["spec"]["suspend"]

    result = CliRunner().invoke(
        app, [dataset_id, "update", "local"], catch_exceptions=False
    )
    assert result.exit_code == 2
