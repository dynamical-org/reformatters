from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from datetime import UTC
from pathlib import Path

import numpy as np
import obstore
import pandas as pd
import pytest
import xarray as xr
import zarr
from pydantic import computed_field
from zarr.codecs import ZstdCodec
from zarr.storage import ObjectStore

from reformatters.common import download, dynamical_dataset, parallel_coordination
from reformatters.common.config_models import BaseInternalAttrs, DataVar
from reformatters.common.pydantic import replace
from reformatters.common.region_job import SourceFileStatus
from reformatters.common.storage import DatasetFormat, StorageConfig
from reformatters.common.types import ArrayFloat32
from reformatters.google.pardig import historical_source, template_config
from reformatters.google.pardig.nrt_analysis import region_job
from reformatters.google.pardig.nrt_analysis.dynamical_dataset import (
    GooglePardigNrtAnalysisDataset,
)
from reformatters.google.pardig.nrt_analysis.template_config import (
    GooglePardigNrtAnalysisTemplateConfig,
)
from reformatters.google.pardig.nrt_source import CURRENT_START, HISTORICAL_START

_LABELS = pd.date_range("2025-12-31T21:45", periods=12, freq="15min")
_GRID_SHAPE = (2, 2)
_HISTORICAL_ZARR = "gs://pardig_1/NRT/zarr/2016_to_2025/predictions.zarr"
_LIVE_ZARR = "gs://pardig_1/NRT/zarr/2026_to_present"


@pytest.fixture
def live_source() -> obstore.store.MemoryStore:
    return obstore.store.MemoryStore()


@pytest.fixture
def sources(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    live_source: obstore.store.MemoryStore,
) -> Iterator[
    tuple[GooglePardigNrtAnalysisDataset, Callable[[int], None], Counter[str]]
]:
    class BoundedTemplateConfig(GooglePardigNrtAnalysisTemplateConfig):
        def template_path(self) -> Path:
            return tmp_path / "template.zarr"

        @computed_field
        @property
        def data_vars(self) -> Sequence[DataVar[BaseInternalAttrs]]:
            (rate,) = super().data_vars
            return [
                replace(
                    rate,
                    encoding=replace(rate.encoding, chunks=(5, 1, 1), shards=(5, 2, 2)),
                )
            ]

    class BoundedDataset(GooglePardigNrtAnalysisDataset):
        def validators(self) -> Sequence[dynamical_dataset.validation.Validator]:
            return ()

    def write_grid(store: ObjectStore, prefix: str = "") -> None:
        for name, values in (
            ("latitude", np.array([-90.0, 90.0])),
            ("longitude", np.array([0.0, 359.9])),
        ):
            zarr.create_array(store, name=f"{prefix}{name}", data=values)

    def frame(index: int) -> ArrayFloat32:
        return np.array([[index * 3.6, 0.0], [np.nan, 0.0]], dtype="<f4")

    stores = {_HISTORICAL_ZARR: obstore.store.MemoryStore(), _LIVE_ZARR: live_source}
    historical = ObjectStore(stores[_HISTORICAL_ZARR])
    write_grid(historical)
    maps = zarr.create_array(
        historical,
        name="precipitation",
        shape=(350657, *_GRID_SHAPE),
        dtype="<f4",
        chunks=(4, *_GRID_SHAPE),
        compressors=[ZstdCodec(level=0, checksum=False)],
        fill_value=np.nan,
        attributes={"units": "m h**-1", "_FillValue": "AAAAAAAA+H8="},
    )

    def publish(first_index: int) -> None:
        if first_index < 9:
            stop = min(first_index + 4, 9)
            start_offset = 87662 * 4 + first_index
            maps[start_offset : start_offset + stop - first_index] = np.stack(
                [frame(index) for index in range(first_index, stop)]
            )
        else:
            live = ObjectStore(stores[_LIVE_ZARR])
            prefix = f"{_LABELS[first_index]:%Y%m%dT%H%M%S}/predictions.zarr/"
            write_grid(live, prefix)
            zarr.create_array(
                live,
                name=f"{prefix}precipitation",
                data=frame(first_index),
                chunks=_GRID_SHAPE,
                compressors=[ZstdCodec(level=0, checksum=False)],
                fill_value=np.nan,
                attributes={"units": "m h**-1"},
            )

    fetched: Counter[str] = Counter()
    get_object = obstore.get

    def count_map_gets(
        store: obstore.store.ObjectStore, path: str
    ) -> obstore.GetResult:
        if "precipitation/c/" in path:
            fetched[path] += 1
        return get_object(store, path)

    monkeypatch.setattr(download.obstore, "get", count_map_gets)
    monkeypatch.setattr(download, "DOWNLOAD_DIR", tmp_path / "download")
    monkeypatch.setattr(region_job, "gcs_store", stores.__getitem__)
    monkeypatch.setattr(region_job, "GRID_SHAPE", _GRID_SHAPE)
    monkeypatch.setattr(historical_source, "gcs_store", stores.__getitem__)
    monkeypatch.setattr(historical_source, "GRID_SHAPE", _GRID_SHAPE)
    monkeypatch.setattr(template_config, "GRID_SHAPE", _GRID_SHAPE)
    monkeypatch.setattr(
        dynamical_dataset, "get_local_tmp_store", lambda: tmp_path / "work-tmp.zarr"
    )
    monkeypatch.setattr("os.cpu_count", lambda: 2)

    config = BoundedTemplateConfig(append_dim_start=_LABELS[0])
    config.update_template()
    yield (
        BoundedDataset(
            template_config=config,
            primary_storage_config=StorageConfig(
                base_path=str(tmp_path / "output"), format=DatasetFormat.ICECHUNK
            ),
        ),
        publish,
        fetched,
    )
    historical_source._historical_grid.cache_clear()


def _assert_published_rates(
    dataset: GooglePardigNrtAnalysisDataset, count: int
) -> None:
    with xr.open_zarr(dataset.store_factory.primary_store(), chunks=None) as ds:
        np.testing.assert_array_equal(ds.time, _LABELS[:count])
        rate = ds.precipitation_rate_surface
        np.testing.assert_array_equal(
            rate.isel(latitude=0, longitude=0), np.arange(count)
        )
        np.testing.assert_array_equal(
            rate.isel(latitude=0, longitude=1), np.zeros(count)
        )
        assert np.isnan(rate.isel(latitude=1, longitude=0)).all()


def test_backfill_clips_maps_at_shard_boundary_and_live_seam(
    sources: tuple[GooglePardigNrtAnalysisDataset, Callable[[int], None], Counter[str]],
) -> None:
    dataset, publish, fetched = sources
    for first_index in (0, 4, 8, 9):
        publish(first_index)

    dataset.backfill_local(_LABELS[10])

    _assert_published_rates(dataset, 10)
    (clipped_map,) = historical_source.historical_map_coords(
        _LABELS[5:8],
        source_url=_HISTORICAL_ZARR,
        archive_start=HISTORICAL_START,
        archive_end=CURRENT_START,
    )
    assert clipped_map.append_dim_coord == _LABELS[7]
    assert fetched == {
        "precipitation/c/87662/0/0": 1,
        "precipitation/c/87663/0/0": 2,
        "precipitation/c/87664/0/0": 1,
        "20260101T000000/predictions.zarr/precipitation/c/0/0": 1,
    }


def test_backfill_does_not_publish_a_live_frame_with_incompatible_precipitation_units(
    sources: tuple[GooglePardigNrtAnalysisDataset, Callable[[int], None], Counter[str]],
    live_source: obstore.store.MemoryStore,
) -> None:
    dataset, publish, _ = sources
    for first_index in (0, 4, 8, 9, 10):
        publish(first_index)
    zarr.open_array(
        ObjectStore(live_source),
        path="20260101T000000/predictions.zarr/precipitation",
        mode="r+",
    ).attrs["units"] = "mm h**-1"

    dataset.backfill_local(_LABELS[11])

    with xr.open_zarr(dataset.store_factory.primary_store(), chunks=None) as ds:
        np.testing.assert_array_equal(
            ds.precipitation_rate_surface.sel(time=_LABELS[8:11]).isel(
                latitude=0, longitude=0
            ),
            [8.0, np.nan, 10.0],
        )


def test_workers_trim_to_last_successful_map_plane_and_retry_partial_shard(
    sources: tuple[GooglePardigNrtAnalysisDataset, Callable[[int], None], Counter[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset, publish, _ = sources
    publish(0)
    dataset.backfill_local(_LABELS[2])
    _assert_published_rates(dataset, 2)

    clock = _LABELS[10].tz_localize(UTC)
    monkeypatch.setattr(
        pd.Timestamp, "now", classmethod(lambda _cls, tz=None: clock.tz_convert(tz))
    )
    publish(4)
    for index in range(2):
        dataset.update("historical-map-missing", worker_index=index, workers_total=2)
    _assert_published_rates(dataset, 8)

    publish(8)
    for index in range(2):
        dataset.update("historical-map-arrived", worker_index=index, workers_total=2)
    _assert_published_rates(dataset, 9)

    publish(9)
    clock = _LABELS[11].tz_localize(UTC)
    dataset.update("live-frame-arrived", worker_index=0, workers_total=2)
    collected = parallel_coordination.collect_results(
        dataset.store_factory, "live-frame-arrived", workers_total=1
    )
    coverage = {
        result.out_loc["time"]
        for result in collected["precipitation_rate_surface"]
        if result.status == SourceFileStatus.Succeeded
    }
    assert coverage == {
        slice(_LABELS[5], _LABELS[7]),
        slice(_LABELS[8], _LABELS[8]),
        _LABELS[9],
    }

    dataset.update("live-frame-arrived", worker_index=1, workers_total=2)
    _assert_published_rates(dataset, 10)
