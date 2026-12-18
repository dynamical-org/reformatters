import re
from io import BytesIO
from pathlib import Path
from typing import Literal
from unittest.mock import MagicMock, Mock

import numpy as np
import pandas as pd
import pytest
import rasterio
import requests
import xarray as xr
from icechunk import IcechunkStore
from requests.adapters import HTTPAdapter

from reformatters.common.pydantic import replace
from reformatters.common.region_job import SourceFileResult, SourceFileStatus
from reformatters.common.storage import DatasetFormat
from reformatters.common.types import DatetimeLike
from reformatters.nasa.imerg import region_job
from reformatters.nasa.imerg.analysis_late import NasaImergAnalysisLateDataset
from reformatters.nasa.imerg.template_config import APPEND_DIM_START
from tests.common.dynamical_dataset_test import NOOP_STORAGE_CONFIG

_TIMES = pd.date_range(APPEND_DIM_START, periods=9, freq="30min")
_UPDATE_END = _TIMES[-1] + pd.Timedelta(minutes=30)
_STARTS = tuple(_TIMES.strftime("%H%M%S"))
_PRECIP = "precipitation_surface"
_READ_ERROR = b"read-error"
_RAW = np.arange(64, 84, dtype=np.float32).reshape(4, 5)
type Failure = Literal["502", "read", "404"]


class _SmallStore:
    def __init__(self, tmp_path: Path) -> None:
        self.tmp_store = tmp_path / "imerg-tmp.zarr"
        self.dataset = NasaImergAnalysisLateDataset(
            primary_storage_config=replace(
                NOOP_STORAGE_CONFIG, format=DatasetFormat.ICECHUNK
            ),
        )
        self.failure: Failure | None = None
        self.failed_times: tuple[int, ...] = ()
        self.multiplier = 1

    def template(self, end: DatetimeLike) -> xr.DataTree:
        template = self.dataset.template_config.get_template(end)
        template = template.isel(latitude=slice(0, 5), longitude=slice(0, 4))
        for var in template.data_vars.values():
            var.encoding.update(chunks=(5, 2, 2), shards=(5, 4, 4))
        for dim in ("latitude", "longitude"):
            template[dim].encoding["chunks"] = (template.sizes[dim],)
        return template

    def backfill(self, steps: int = len(_TIMES)) -> None:
        self.dataset.backfill_local(_TIMES[0] + pd.Timedelta(minutes=30 * steps))

    def run_update_worker(
        self, monkeypatch: pytest.MonkeyPatch, *forbidden_store_methods: str
    ) -> dict[str, list[SourceFileResult]]:
        jobs, _ = self.dataset.region_job_class.operational_update_jobs(
            self.dataset.store_factory.primary_store(),
            self.tmp_store,
            self.template,
            "time",
            self.dataset.template_config.data_vars,
            "test-imerg",
            job_reference_time=_UPDATE_END,
        )
        with monkeypatch.context() as worker:
            for method in forbidden_store_methods:
                worker.setattr(
                    IcechunkStore, method, Mock(side_effect=AssertionError(method))
                )
            return self.dataset.region_job_class.process_worker_jobs(
                jobs, self.dataset.store_factory, "main", 0, overwrite_chunks=True
            )

    def rerun_newest_shard(self) -> None:
        self.dataset.backfill(
            _UPDATE_END,
            "test-backfill",
            worker_index=0,
            workers_total=1,
            filter_start=_TIMES[5],
            overwrite_chunks=True,
        )

    def update(self, monkeypatch: pytest.MonkeyPatch, workers: int = 1) -> None:
        monkeypatch.setattr(
            pd.Timestamp, "now", classmethod(lambda *_args, **_kwargs: _UPDATE_END)
        )
        for worker in range(workers):
            self.dataset.update(
                "test-update", worker_index=worker, workers_total=workers
            )

    def read(self) -> xr.Dataset:
        return xr.open_zarr(
            self.dataset.store_factory.primary_store(), chunks=None
        ).load()


@pytest.fixture
def small_store(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _SmallStore:
    store = _SmallStore(tmp_path)
    monkeypatch.setitem(store.dataset.__dict__, "_get_template", store.template)
    monkeypatch.setitem(store.dataset.__dict__, "_tmp_store", lambda: store.tmp_store)

    def open_raster(subdataset_path: str) -> object:
        _, path, variable = subdataset_path.split(":", 2)
        body = Path(path).read_bytes()
        raw = body.removeprefix(region_job._HDF5_MAGIC)
        reader = MagicMock()
        band = np.frombuffer(raw.removesuffix(_READ_ERROR), dtype=np.float32).copy()
        reader.__enter__.return_value.read.return_value = band.reshape(_RAW.shape)
        if raw.endswith(_READ_ERROR) and variable.endswith("/precipitation"):
            reader.__enter__.return_value.read.side_effect = (
                rasterio.errors.RasterioIOError("cannot read precipitation pixels")
            )
        return reader

    def get_granule(url: str, **_kwargs: object) -> requests.Response:
        start = re.search(r"-S(\d{6})-", url)
        assert start is not None
        time_index = _STARTS.index(start[1])
        failure = store.failure if time_index in store.failed_times else None
        if failure == "502":
            raise requests.exceptions.RetryError("too many 502 error responses")

        response = requests.Response()
        response.url = url
        response.status_code = 404 if failure == "404" else 200
        body = (
            region_job._HDF5_MAGIC + (store.multiplier * (_RAW + time_index)).tobytes()
        )
        if failure == "read":
            body += _READ_ERROR
        response.raw = BytesIO(body)
        return response

    monkeypatch.setattr(region_job, "GRID_LAT_SIZE", _RAW.shape[1])
    monkeypatch.setattr(region_job, "GRID_LON_SIZE", _RAW.shape[0])
    monkeypatch.setattr("reformatters.common.download.DOWNLOAD_DIR", tmp_path)
    monkeypatch.setattr(
        "reformatters.common.retry.exponential_backoff_time", lambda *_: 0
    )
    monkeypatch.setattr(rasterio, "open", open_raster)
    session = Mock(get=get_granule)
    session.get_adapter.return_value = HTTPAdapter()
    monkeypatch.setattr(region_job, "get_earthdata_session", lambda: session)
    monkeypatch.setattr(region_job, "get_pps_session", lambda: session)
    return store


@pytest.mark.parametrize("failure", ["502", "read"])
def test_update_keeps_stored_values_when_old_granules_fail(
    small_store: _SmallStore,
    monkeypatch: pytest.MonkeyPatch,
    failure: Failure,
) -> None:
    small_store.backfill()
    old = small_store.read()
    small_store.multiplier = 2
    small_store.failure = failure
    small_store.failed_times = (5, 7)

    results = small_store.run_update_worker(
        monkeypatch, "list", "list_dir", "list_prefix"
    )

    restored = small_store.read()
    for name in old.data_vars:
        expected = old[name].values.copy()
        expected[5:] *= 2
        if failure != "read" or name == _PRECIP:
            failed_indices = list(small_store.failed_times)
            expected[failed_indices] = old[name].values[failed_indices]
        failed_reads = [
            result.out_loc["time"]
            for result in results[str(name)]
            if result.status == SourceFileStatus.ReadFailed
        ]
        assert failed_reads == (
            [_TIMES[i] for i in small_store.failed_times]
            if failure == "read" and name == _PRECIP
            else []
        )
        np.testing.assert_array_equal(
            restored[name].values.view(np.uint32), expected.view(np.uint32)
        )


@pytest.mark.parametrize(
    "failed_times",
    [
        pytest.param(tuple(range(4, len(_TIMES))), id="published-tail"),
        pytest.param(tuple(range(len(_TIMES))), id="no-downloads-succeed"),
    ],
)
def test_update_publishes_without_retracting_when_published_end_fails(
    small_store: _SmallStore,
    monkeypatch: pytest.MonkeyPatch,
    failed_times: tuple[int, ...],
) -> None:
    small_store.backfill(steps=5)
    old = small_store.read()
    repo, _ = small_store.dataset.store_factory.icechunk_primary_and_replica_repos()
    old_snapshot = repo.lookup_branch("main")
    small_store.failure = "404"
    small_store.failed_times = failed_times

    small_store.update(monkeypatch, workers=2)

    assert repo.lookup_branch("main") != old_snapshot
    restored = small_store.read()
    np.testing.assert_array_equal(restored["time"].values, old["time"].values)
    for name in old.data_vars:
        np.testing.assert_array_equal(
            restored[name].values.view(np.uint32), old[name].values.view(np.uint32)
        )


@pytest.mark.parametrize(
    "failed_times",
    [
        pytest.param((3, 4), id="previous-shard-tail"),
        pytest.param(tuple(range(5)), id="entire-previous-shard"),
    ],
)
def test_update_keeps_failed_granules_when_new_shard_succeeds(
    small_store: _SmallStore,
    monkeypatch: pytest.MonkeyPatch,
    failed_times: tuple[int, ...],
) -> None:
    small_store.backfill(steps=5)
    old = small_store.read()
    small_store.multiplier = 2
    small_store.failure = "404"
    small_store.failed_times = failed_times
    small_store.update(monkeypatch, workers=2)

    restored = small_store.read()
    failed_indices = list(failed_times)
    for name in old.data_vars:
        expected = 2 * old[name].values
        expected[failed_indices] = old[name].values[failed_indices]
        previously_published = restored[name].values[:5]
        np.testing.assert_array_equal(
            previously_published.view(np.uint32), expected.view(np.uint32)
        )
        assert np.isfinite(restored[name].values[5:]).all()
    np.testing.assert_array_equal(restored["time"].values, _TIMES.values)


def test_first_run_leaves_unavailable_old_granule_nan(small_store: _SmallStore) -> None:
    small_store.failure = "404"
    small_store.failed_times = (5,)
    small_store.backfill()

    stored = small_store.read()
    for var in stored.data_vars.values():
        assert np.isnan(var.values[5]).all()
        assert np.isfinite(var.values[:5]).all()
        assert np.isfinite(var.values[6:]).all()


def test_update_does_not_read_store_for_unpublished_granules(
    small_store: _SmallStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    small_store.backfill(steps=7)
    small_store.failure = "404"
    small_store.failed_times = (7,)
    small_store.multiplier = 2

    small_store.run_update_worker(
        monkeypatch, "get", "get_partial_values", "get_ranges"
    )


@pytest.mark.parametrize(
    "failed_times",
    [
        pytest.param((5, 6, 7, 8), id="entire-newest-shard"),
        pytest.param((7, 8), id="newest-shard-tail"),
    ],
)
def test_backfill_publishes_stored_values_when_newest_granules_fail(
    small_store: _SmallStore, failed_times: tuple[int, ...]
) -> None:
    small_store.backfill()
    old = small_store.read()
    small_store.multiplier = 2
    small_store.failure = "404"
    small_store.failed_times = failed_times
    small_store.rerun_newest_shard()

    restored = small_store.read()
    for name in old.data_vars:
        expected = old[name].values.copy()
        expected[5 : failed_times[0]] *= 2
        np.testing.assert_array_equal(
            restored[name].values.view(np.uint32), expected.view(np.uint32)
        )


def test_update_keeps_published_precipitation_when_only_quality_index_advances(
    small_store: _SmallStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    small_store.backfill(steps=7)
    published_end = _TIMES[6]
    old_precipitation = small_store.read()[_PRECIP].sel(time=published_end)
    small_store.failure = "read"
    small_store.failed_times = (6, 7, 8)
    monkeypatch.setattr(NasaImergAnalysisLateDataset, "validators", lambda self: [])
    small_store.update(monkeypatch)

    restored = small_store.read()
    new_times = _TIMES[7:]
    assert restored.indexes["time"][-1] == new_times[-1]
    assert np.isfinite(
        restored["precipitation_quality_index_surface"].sel(time=new_times).values
    ).all()
    assert np.isnan(restored[_PRECIP].sel(time=new_times).values).all()
    np.testing.assert_array_equal(
        restored[_PRECIP].sel(time=published_end).values, old_precipitation.values
    )
