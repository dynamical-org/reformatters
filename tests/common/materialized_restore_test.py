from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numba
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr
from zarr.core.buffer import NDArrayLikeOrScalar
from zarr.core.indexing import Selection

from reformatters.__main__ import DYNAMICAL_DATASETS
from reformatters.common import materialized_region_job, storage
from reformatters.common.config_models import DataVar
from reformatters.common.dynamical_dataset import DynamicalDataset
from reformatters.common.iterating import item, walk_data_arrays
from reformatters.common.materialized_region_job import (
    MaterializedRegionJob,
    _restore_spatial_dims,
)
from reformatters.common.storage import DatasetFormat, StorageConfig
from reformatters.common.types import ArrayFloat32, DatetimeLike
from reformatters.ecmwf.aifs_ens.forecast.dynamical_dataset import (
    EcmwfAifsEnsForecastDataset,
)
from reformatters.ecmwf.aifs_ens.forecast.region_job import (
    EcmwfAifsEnsForecastRegionJob,
    EcmwfAifsEnsForecastSourceFileCoord,
)
from reformatters.ecmwf.ecmwf_config_models import EcmwfDataVar
from reformatters.noaa.gefs.analysis.dynamical_dataset import GefsAnalysisDataset
from reformatters.noaa.gefs.analysis.region_job import (
    GefsAnalysisRegionJob,
    GefsAnalysisSourceFileCoord,
)
from reformatters.noaa.gefs.gefs_config_models import NoaaGefsDataVar

_MATERIALIZED_DATASETS = [
    dataset
    for dataset in DYNAMICAL_DATASETS
    if issubclass(dataset.region_job_class, MaterializedRegionJob)
]


@pytest.mark.parametrize(
    ("dataset", "gefs_gap"),
    [
        pytest.param(dataset, False, id=dataset.dataset_id)
        for dataset in _MATERIALIZED_DATASETS
    ]
    + [
        pytest.param(
            item(
                [
                    d
                    for d in _MATERIALIZED_DATASETS
                    if d.dataset_id == "noaa-gefs-analysis"
                ]
            ),
            True,
            id="noaa-gefs-analysis-pre-v12-gap",
        )
    ],
)
def test_failed_step_in_registered_transforms_only_taints_expected_fields(
    dataset: DynamicalDataset[Any, Any],
    gefs_gap: bool,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    config = dataset.template_config
    job_class = dataset.region_job_class
    assert issubclass(job_class, MaterializedRegionJob)

    with xr.open_datatree(
        config.template_path(), decode_timedelta=True, chunks=None
    ) as template:
        data_vars = {var.path: var for var in config.data_vars}
        assert (
            data_vars.keys()
            == dict(walk_data_arrays(template, include_static=False)).keys()
        )
        job = job_class(
            tmp_store=tmp_path,
            template_ds=template,
            data_vars=list(data_vars.values()),
            append_dim=config.append_dim,
            region=slice(0, 1),
            reformat_job_name="probe",
        )
        original_threads = numba.get_num_threads()
        numba.set_num_threads(1)
        try:
            for path, array in walk_data_arrays(template, include_static=False):
                _check_transform(
                    job,
                    array,
                    data_vars[path],
                    gefs_gap=gefs_gap,
                    step=config.append_dim_frequency,
                )
        finally:
            numba.set_num_threads(original_threads)

    assert not [record for record in caplog.records if record.levelname == "ERROR"]


def _check_transform(
    job: MaterializedRegionJob[Any, Any],
    array: xr.DataArray,
    var: DataVar[Any],
    *,
    gefs_gap: bool,
    step: pd.Timedelta,
) -> None:
    spatial = _restore_spatial_dims(array)
    dim = "lead_time" if "lead_time" in array.dims else "time"
    if dim == "time":
        start = "2020-02-01" if gefs_gap else "2026-11-10"
        array = array.isel(time=[0] * 8).assign_coords(
            time=pd.date_range(start, periods=8, freq=step)
        )
    else:
        array = array.isel(lead_time=slice(0, 8))

    labels = array.dims[: -len(spatial)]
    array = array.isel({label: slice(2) for label in labels if label != dim})
    attrs = var.internal_attrs
    failed_step = 4 if gefs_gap else 1
    spreads_to_next_step = attrs.deaccumulate_to_rate
    if (
        attrs.deaccumulate_to_rate
        and not gefs_gap
        and getattr(attrs, "deaccumulation_type", None) != "signed"
    ):
        reset = attrs.window_reset_frequency
        assert reset is not None
        times = array.indexes[dim]
        non_reset = next(
            (i for i in range(1, len(times) - 1) if times[i].value % reset.value), None
        )
        spreads_to_next_step = non_reset is not None
        if non_reset is not None:
            failed_step = non_reset

    failed = xr.DataArray(
        np.zeros(tuple(array.sizes[label] for label in labels), dtype=bool),
        dims=labels,
        coords={label: array.indexes[label] for label in labels},
    )
    failed_at = dict.fromkeys(labels, 0)
    failed_at[dim] = failed_step
    failed[failed_at] = True
    expected = xr.zeros_like(failed)
    if gefs_gap:
        if var.attrs.flag_values is None:
            expected[{**failed_at, dim: [failed_step - 1, failed_step + 1]}] = True
    elif spreads_to_next_step:
        expected[{**failed_at, dim: failed_step + 1}] = True

    for size in (1, 2):
        probe_template = array.isel({label: slice(size) for label in spatial})
        actual = job._probe_tainted_fields(probe_template, var, failed) & ~failed
        np.testing.assert_array_equal(
            actual, expected.broadcast_like(actual), err_msg=var.path
        )


@pytest.fixture
def local_icechunk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> StorageConfig:
    monkeypatch.setattr(
        storage, "_LOCAL_ZARR_STORE_BASE_PATH", str(tmp_path / "stores")
    )
    monkeypatch.setattr(materialized_region_job.os, "cpu_count", lambda: 1)
    return StorageConfig(base_path=str(tmp_path), format=DatasetFormat.ICECHUNK)


def _template(
    dataset: DynamicalDataset[Any, Any],
    var: DataVar[Any],
    coords: Mapping[str, Sequence[object] | pd.Index],
    shards: tuple[int, ...],
) -> xr.DataTree:
    ds = xr.Dataset(
        {
            var.name: (
                tuple(coords),
                np.full(tuple(map(len, coords.values())), np.nan, dtype=np.float32),
            )
        },
        coords=coords,
        attrs={"dataset_id": dataset.dataset_id},
    ).chunk()
    for coord in ds.coords.values():
        coord.encoding["fill_value"] = -1
    ds[var.name].attrs["units"] = var.attrs.units
    ds[var.name].encoding.update(
        dtype="float32",
        chunks=shards,
        shards=shards,
        fill_value=np.nan,
    )
    return xr.DataTree(ds)


def _first_pass(
    dataset: DynamicalDataset[Any, Any],
    var: DataVar[Any],
    template: xr.DataTree,
    tmp_path: Path,
) -> None:
    tmp_store = tmp_path / "first-tmp.zarr"
    name = "first-pass"
    jobs = dataset.region_job_class.get_jobs(
        tmp_store,
        template,
        dataset.template_config.append_dim,
        [var],
        name,
    )
    dataset._process_region_jobs(
        jobs, 0, 1, name, template, tmp_store, update_template_with_results=False
    )


def _use_template(
    dataset: DynamicalDataset[Any, Any],
    var: DataVar[Any],
    expanded: xr.DataTree,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def get_template(
        self: DynamicalDataset[Any, Any], end: DatetimeLike
    ) -> xr.DataTree:
        dim = self.template_config.append_dim
        stop = int(expanded.indexes[dim].searchsorted(pd.Timestamp(end)))
        return expanded.isel({dim: slice(stop)})

    monkeypatch.setattr(type(dataset), "_get_template", get_template)
    monkeypatch.setattr(
        type(dataset.template_config), "data_vars", property(lambda _: [var])
    )


@contextmanager
def _watch_restore_reads(
    var: DataVar[Any], monkeypatch: pytest.MonkeyPatch
) -> Generator[list[slice]]:
    reads = []
    getitem = zarr.Array.__getitem__

    def record_read(array: zarr.Array, selection: Selection) -> NDArrayLikeOrScalar:
        if array.path == var.path:
            assert isinstance(selection, tuple)
            assert all(isinstance(indexer, slice) for indexer in selection)
            append_selection = selection[0]
            assert isinstance(append_selection, slice)
            reads.append(append_selection)
        return getitem(array, selection)

    with monkeypatch.context() as watch_reads:
        watch_reads.setattr(zarr.Array, "__getitem__", record_read)
        yield reads


def _second_pass(
    dataset: DynamicalDataset[Any, Any],
    var: DataVar[Any],
    expanded: xr.DataTree,
    reference_time: pd.Timestamp,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    workers_total: int = 1,
) -> list[slice]:
    _use_template(dataset, var, expanded, monkeypatch)
    name = "second-pass"
    with _watch_restore_reads(var, monkeypatch) as reads:
        for worker_index in range(workers_total):
            tmp_store = tmp_path / f"second-{worker_index}-tmp.zarr"
            jobs, template = dataset._operational_update_jobs(
                name, tmp_store, job_reference_time=reference_time
            )
            dataset._process_region_jobs(
                jobs,
                worker_index,
                workers_total,
                name,
                template,
                tmp_store,
                update_template_with_results=True,
            )
    return reads


@pytest.fixture
def aifs_forecast(
    local_icechunk: StorageConfig,
) -> tuple[EcmwfAifsEnsForecastDataset, EcmwfDataVar, xr.DataTree]:
    dataset = EcmwfAifsEnsForecastDataset(primary_storage_config=local_icechunk)
    var = item(
        [
            var
            for var in dataset.template_config.data_vars
            if var.name == "precipitation_surface"
        ]
    )
    times = pd.date_range("2026-11-10", periods=3, freq="6h", unit="us")
    leads = pd.timedelta_range("0h", periods=4, freq="6h")
    expanded = _template(
        dataset,
        var,
        {
            "init_time": times,
            "lead_time": leads,
            "ensemble_member": [0],
            "latitude": [0, 1],
            "longitude": range(5),
        },
        (1, 4, 1, 2, 3),
    )
    return dataset, var, expanded


def test_aifs_update_retains_failed_rate_and_its_dependent_only_in_published_inits(
    aifs_forecast: tuple[EcmwfAifsEnsForecastDataset, EcmwfDataVar, xr.DataTree],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset, var, expanded = aifs_forecast
    times = expanded.indexes["init_time"]
    leads = expanded.indexes["lead_time"]
    repass = False

    def read(
        self: EcmwfAifsEnsForecastRegionJob,
        coord: EcmwfAifsEnsForecastSourceFileCoord,
        data_var: EcmwfDataVar,
    ) -> ArrayFloat32:
        lead = leads.get_loc(coord.lead_time)
        assert isinstance(lead, int)
        if repass and lead == 1:
            raise OSError("Invalid GRIB message")
        accumulations = [0, 7200, 14400, 36000] if repass else [0, 3600, 7200, 10800]
        return np.full((2, 5), accumulations[lead], dtype=np.float32)

    monkeypatch.setattr(
        EcmwfAifsEnsForecastRegionJob, "download_file", lambda *_: tmp_path / "fixture"
    )
    monkeypatch.setattr(EcmwfAifsEnsForecastRegionJob, "read_data", read)
    _first_pass(dataset, var, expanded.isel(init_time=slice(2)), tmp_path)
    with xr.open_zarr(
        dataset.store_factory.primary_store(), decode_timedelta=True, chunks=None
    ) as stored:
        previous = stored[var.name].isel(init_time=1, lead_time=slice(1, 3)).values
        assert np.isfinite(previous).all()

    repass = True
    reads = _second_pass(
        dataset,
        var,
        expanded,
        times[-1] + pd.Timedelta("6h"),
        tmp_path,
        monkeypatch,
        workers_total=2,
    )

    assert reads
    assert all(read == slice(1, 2) for read in reads)
    with xr.open_zarr(
        dataset.store_factory.primary_store(), decode_timedelta=True, chunks=None
    ) as stored:
        np.testing.assert_array_equal(
            stored[var.name].isel(init_time=1, lead_time=slice(1, 3)), previous
        )
        np.testing.assert_array_equal(
            stored[var.name].isel(init_time=1, lead_time=3), 1.0
        )
        np.testing.assert_array_equal(
            stored[var.name].isel(init_time=2, lead_time=slice(1, 3)), np.nan
        )


def test_new_backfill_with_failed_download_publishes_fill(
    aifs_forecast: tuple[EcmwfAifsEnsForecastDataset, EcmwfDataVar, xr.DataTree],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset, var, expanded = aifs_forecast
    times = expanded.indexes["init_time"]
    _use_template(dataset, var, expanded, monkeypatch)
    monkeypatch.setattr(
        type(dataset), "_tmp_store", lambda _: tmp_path / "new-tmp.zarr"
    )

    def download(
        self: EcmwfAifsEnsForecastRegionJob, coord: EcmwfAifsEnsForecastSourceFileCoord
    ) -> Path:
        if coord.init_time == times[0] and coord.lead_time == pd.Timedelta("6h"):
            raise TimeoutError(coord.get_url())
        return tmp_path / "fixture"

    monkeypatch.setattr(EcmwfAifsEnsForecastRegionJob, "download_file", download)
    monkeypatch.setattr(EcmwfAifsEnsForecastRegionJob, "read_data", _read_accumulation)

    with _watch_restore_reads(var, monkeypatch) as reads:
        dataset.backfill(
            append_dim_end=times[1].to_pydatetime(),
            reformat_job_name="new",
            worker_index=0,
            workers_total=1,
        )

    assert not reads
    with xr.open_zarr(
        dataset.store_factory.primary_store(), decode_timedelta=True, chunks=None
    ) as stored:
        np.testing.assert_array_equal(
            stored[var.name].isel(init_time=0, lead_time=1), np.nan
        )
        np.testing.assert_array_equal(
            stored[var.name].isel(init_time=0, lead_time=3), 1.0
        )


def _read_accumulation(
    self: EcmwfAifsEnsForecastRegionJob,
    coord: EcmwfAifsEnsForecastSourceFileCoord,
    data_var: EcmwfDataVar,
) -> ArrayFloat32:
    return np.full((2, 5), coord.lead_time.total_seconds(), dtype=np.float32)


@pytest.mark.parametrize("from_branch", [None, "source"], ids=["main", "named-branch"])
def test_overwrite_backfill_uses_source_extent_when_extending_store(
    aifs_forecast: tuple[EcmwfAifsEnsForecastDataset, EcmwfDataVar, xr.DataTree],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    from_branch: str | None,
) -> None:
    dataset, var, expanded = aifs_forecast
    times = expanded.indexes["init_time"]
    source_end = 1 if from_branch else 2
    monkeypatch.setattr(
        EcmwfAifsEnsForecastRegionJob, "download_file", lambda *_: tmp_path / "fixture"
    )
    monkeypatch.setattr(EcmwfAifsEnsForecastRegionJob, "read_data", _read_accumulation)
    _first_pass(dataset, var, expanded.isel(init_time=slice(source_end)), tmp_path)
    _use_template(dataset, var, expanded, monkeypatch)

    if from_branch:
        monkeypatch.setattr(
            type(dataset), "_tmp_store", lambda _: tmp_path / "source-tmp.zarr"
        )
        dataset.backfill(
            append_dim_end=times[2].to_pydatetime(),
            reformat_job_name="seed-source",
            worker_index=0,
            workers_total=1,
            filter_start=times[1].to_pydatetime(),
            overwrite_chunks=True,
            overwrite_metadata=True,
            keep_branch=from_branch,
        )

    def download(
        self: EcmwfAifsEnsForecastRegionJob, coord: EcmwfAifsEnsForecastSourceFileCoord
    ) -> Path:
        if coord.lead_time == pd.Timedelta("6h"):
            raise TimeoutError(coord.get_url())
        return tmp_path / "fixture"

    monkeypatch.setattr(EcmwfAifsEnsForecastRegionJob, "download_file", download)
    monkeypatch.setattr(
        type(dataset), "_tmp_store", lambda _: tmp_path / "extend-tmp.zarr"
    )
    keep_branch = "repaired" if from_branch else None

    with _watch_restore_reads(var, monkeypatch) as reads:
        dataset.backfill(
            append_dim_end=(times[-1] + pd.Timedelta("6h")).to_pydatetime(),
            reformat_job_name="extend",
            worker_index=0,
            workers_total=1,
            filter_start=times[1].to_pydatetime(),
            overwrite_chunks=True,
            overwrite_metadata=True,
            keep_branch=keep_branch,
            from_branch=from_branch,
        )

    assert reads
    assert all(read == slice(1, 2) for read in reads)
    with xr.open_zarr(
        dataset.store_factory.primary_store(branch=keep_branch or "main"),
        decode_timedelta=True,
        chunks=None,
    ) as stored:
        np.testing.assert_array_equal(
            stored[var.name].isel(init_time=1, lead_time=slice(1, 3)), 1.0
        )
        np.testing.assert_array_equal(
            stored[var.name].isel(init_time=2, lead_time=slice(1, 3)), np.nan
        )


def test_gefs_analysis_update_preserves_published_rate_after_failed_buffer_step(
    local_icechunk: StorageConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class PreservingGefsJob(GefsAnalysisRegionJob):
        preserve_store_values_for_failed_reads = True

    dataset = GefsAnalysisDataset(
        primary_storage_config=local_icechunk, region_job_class=PreservingGefsJob
    )
    var = item(
        [
            var
            for var in dataset.template_config.data_vars
            if var.name == "precipitation_surface"
        ]
    )
    times = pd.date_range("2026-11-10", periods=9, freq="3h")
    expanded = _template(
        dataset,
        var,
        {"time": times, "latitude": [0, 1], "longitude": range(5)},
        (4, 2, 3),
    )
    repass = False

    def read(
        self: GefsAnalysisRegionJob,
        coord: GefsAnalysisSourceFileCoord,
        data_var: NoaaGefsDataVar,
    ) -> ArrayFloat32:
        if repass and coord.init_time + coord.lead_time in (times[3], times[6]):
            raise OSError("Invalid GRIB message")
        return np.full(
            (2, 5),
            coord.lead_time.total_seconds() * (2 if repass else 1),
            dtype=np.float32,
        )

    monkeypatch.setattr(
        GefsAnalysisRegionJob, "download_file", lambda *_: tmp_path / "fixture"
    )
    monkeypatch.setattr(GefsAnalysisRegionJob, "read_data", read)
    _first_pass(dataset, var, expanded.isel(time=slice(6)), tmp_path)
    with xr.open_zarr(dataset.store_factory.primary_store(), chunks=None) as stored:
        np.testing.assert_array_equal(stored[var.name].isel(time=4), 1.0)

    repass = True
    reads = _second_pass(dataset, var, expanded, times[6], tmp_path, monkeypatch)

    assert reads
    assert all(read == slice(4, 6) for read in reads)
    with xr.open_zarr(dataset.store_factory.primary_store(), chunks=None) as stored:
        np.testing.assert_array_equal(stored[var.name].isel(time=4), 1.0)
        np.testing.assert_array_equal(stored[var.name].isel(time=5), 2.0)
        np.testing.assert_array_equal(stored[var.name].isel(time=6), np.nan)
