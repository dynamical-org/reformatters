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

from reformatters.common import template_utils
from reformatters.common.pydantic import replace
from reformatters.common.region_job import SourceFileResult, SourceFileStatus
from reformatters.common.storage import DatasetFormat
from reformatters.nasa.imerg import region_job
from reformatters.nasa.imerg.analysis_late import NasaImergAnalysisLateDataset
from reformatters.nasa.imerg.template_config import APPEND_DIM_START
from tests.common.dynamical_dataset_test import NOOP_STORAGE_CONFIG

_TIMES = pd.date_range(APPEND_DIM_START, periods=9, freq="30min")
_STARTS = tuple(_TIMES.strftime("%H%M%S"))
_PRECIP = "precipitation_surface"
_READ_ERROR = b"read-error"
_RAW = np.arange(64, 84, dtype=np.float32).reshape(4, 5)
type Failure = Literal["502", "read", "404"]


class _SmallStore:
    def __init__(self, tmp_path: Path) -> None:
        self.dataset = NasaImergAnalysisLateDataset(
            primary_storage_config=replace(
                NOOP_STORAGE_CONFIG, format=DatasetFormat.ICECHUNK
            ),
        )
        config = self.dataset.template_config
        template = config.get_template(_TIMES[-1] + config.append_dim_frequency)
        template = template.isel(latitude=slice(0, 5), longitude=slice(0, 4))
        for var in template.data_vars.values():
            var.encoding.update(chunks=(5, 2, 2), shards=(5, 4, 4))
        for dim in ("latitude", "longitude"):
            template[dim].encoding["chunks"] = (template.sizes[dim],)
        self.jobs = self.dataset.region_job_class.get_jobs(
            tmp_path / "imerg-tmp.zarr",
            template,
            "time",
            config.data_vars,
            "test-imerg",
        )
        self.failure: Failure | None = None
        self.failed_times: tuple[int, ...] = ()
        self.multiplier = 1
        template_utils.write_metadata(template, self.dataset.store_factory)

    def run(self) -> dict[str, list[SourceFileResult]]:
        return self.dataset.region_job_class.process_worker_jobs(
            self.jobs, self.dataset.store_factory, "main", 0, overwrite_chunks=True
        )

    def read(self) -> xr.Dataset:
        return xr.open_zarr(
            self.dataset.store_factory.primary_store(), chunks=None
        ).load()


@pytest.fixture
def small_store(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _SmallStore:
    store = _SmallStore(tmp_path)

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
    monkeypatch.setattr(region_job, "get_earthdata_session", lambda: session)
    return store


@pytest.mark.parametrize("failure", ["502", "read"])
def test_rerun_keeps_stored_values_when_old_granules_fail(
    small_store: _SmallStore,
    monkeypatch: pytest.MonkeyPatch,
    failure: Failure,
) -> None:
    small_store.run()
    old = small_store.read()
    small_store.multiplier = 2
    small_store.failure = failure
    small_store.failed_times = (5, 7)

    with monkeypatch.context() as worker:
        for method in ("list", "list_dir", "list_prefix"):
            worker.setattr(
                IcechunkStore, method, Mock(side_effect=AssertionError(method))
            )
        results = small_store.run()

    restored = small_store.read()
    for name in old.data_vars:
        expected = 2 * old[name].values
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
        pytest.param((3, 4), id="previous-shard-tail"),
        pytest.param(tuple(range(5)), id="entire-previous-shard"),
    ],
)
def test_rerun_keeps_failed_granules_when_new_shard_succeeds(
    small_store: _SmallStore, failed_times: tuple[int, ...]
) -> None:
    small_store.run()
    old = small_store.read()
    small_store.multiplier = 2
    small_store.failure = "404"
    small_store.failed_times = failed_times
    small_store.run()

    restored = small_store.read()
    failed_indices = list(failed_times)
    for name in old.data_vars:
        expected = 2 * old[name].values
        expected[failed_indices] = old[name].values[failed_indices]
        np.testing.assert_array_equal(
            restored[name].values.view(np.uint32), expected.view(np.uint32)
        )


def test_first_run_leaves_unavailable_old_granule_nan(small_store: _SmallStore) -> None:
    small_store.failure = "404"
    small_store.failed_times = (5,)
    small_store.run()

    stored = small_store.read()
    for var in stored.data_vars.values():
        assert np.isnan(var.values[5]).all()
        assert np.isfinite(var.values[:5]).all()
        assert np.isfinite(var.values[6:]).all()


def test_rerun_does_not_read_store_for_unpublished_granules(
    small_store: _SmallStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    small_store.failure = "404"
    small_store.failed_times = (7, 8)
    small_store.run()
    small_store.multiplier = 2

    with monkeypatch.context() as worker:
        for method in ("get", "get_partial_values", "get_ranges"):
            worker.setattr(
                IcechunkStore, method, Mock(side_effect=AssertionError(method))
            )
        small_store.run()
