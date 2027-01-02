import json
import logging
from collections.abc import Mapping, Sequence
from datetime import timedelta
from itertools import batched, pairwise
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import dask
import dask.array
import httpx
import numpy as np
import pandas as pd
import pytest
import requests
import xarray as xr
from obstore.exceptions import GenericError, PermissionDeniedError

from reformatters.common import template_utils, validation
from reformatters.common.config_models import (
    BaseInternalAttrs,
    DataVar,
    DataVarAttrs,
    Encoding,
)
from reformatters.common.download import SourceAccessError
from reformatters.common.iterating import get_worker_jobs
from reformatters.common.materialized_region_job import MaterializedRegionJob
from reformatters.common.region_job import (
    SourceFileCoord,
    SourceFileResult,
    SourceFileStatus,
)
from reformatters.common.storage import (
    DatasetFormat,
    StorageConfig,
    StoreFactory,
    get_local_tmp_store,
)
from reformatters.common.types import ArrayFloat32, Dim, Timestamp

_LAT_SIZE = 3
_LON_SIZE = 4


class ExampleDataVar(DataVar[BaseInternalAttrs]):
    encoding: Encoding = Encoding(
        dtype="float32",
        fill_value=np.nan,
        chunks=(1, _LAT_SIZE, _LON_SIZE),
        shards=None,
    )
    attrs: DataVarAttrs = DataVarAttrs(
        units="C",
        long_name="Test variable",
        short_name="test",
        step_type="instant",
    )
    internal_attrs: BaseInternalAttrs = BaseInternalAttrs(keep_mantissa_bits=10)


class ExampleSourceFileCoords(SourceFileCoord):
    time: Timestamp

    def get_url(self) -> str:
        return f"https://test.org/testfile{self.time.strftime('%Y%m%d%H%M')}"


class ExampleRegionJob(MaterializedRegionJob[ExampleDataVar, ExampleSourceFileCoords]):
    max_vars_per_job = 2

    @classmethod
    def source_file_var_groups(
        cls,
        data_vars: Sequence[ExampleDataVar],
    ) -> Sequence[Sequence[ExampleDataVar]]:
        return list(batched(data_vars, 3, strict=False))

    def generate_source_file_coords(
        self,
        processing_region_ds: xr.Dataset,
        data_var_group: Sequence[ExampleDataVar],  # noqa: ARG002
    ) -> Sequence[ExampleSourceFileCoords]:
        return [
            ExampleSourceFileCoords(time=t)
            for t in processing_region_ds[self.append_dim].values
        ]

    def download_file(self, coord: ExampleSourceFileCoords) -> Path:
        if coord.time == pd.Timestamp("2025-01-01T00"):
            raise FileNotFoundError()  # simulate a missing file
        return Path("testfile")

    def read_data(
        self,
        coord: ExampleSourceFileCoords,
        data_var: ExampleDataVar,  # noqa: ARG002
    ) -> ArrayFloat32:
        if coord.time == pd.Timestamp("2025-01-01T06"):
            raise ValueError("Test error")  # simulate a read error
        return np.ones((_LAT_SIZE, _LON_SIZE), dtype=np.float32)


@pytest.fixture
def store_factory() -> StoreFactory:
    return StoreFactory(
        primary_storage_config=StorageConfig(
            base_path="fake-prod-path",
            format=DatasetFormat.ZARR3,
        ),
        dataset_id="test-dataset-A",
        template_config_version="test-version",
    )


def _create_template_ds(
    var_fill_value: float = np.nan,
    num_vars: int = 4,
    num_time: int = 48,
) -> xr.DataTree:
    ds = xr.Dataset(
        {
            f"var{i}": xr.Variable(
                data=dask.array.full(
                    (num_time, _LAT_SIZE, _LON_SIZE),
                    var_fill_value,
                    dtype=np.float32,
                    chunks=(num_time // 4, _LAT_SIZE, _LON_SIZE),
                ),
                dims=["time", "latitude", "longitude"],
                encoding={
                    "dtype": "float32",
                    "chunks": (num_time // 4, _LAT_SIZE, _LON_SIZE),
                    "shards": (num_time // 2, _LAT_SIZE, _LON_SIZE),
                    "fill_value": var_fill_value,
                },
            )
            for i in range(num_vars)
        },
        coords={
            "time": pd.date_range("2025-01-01", freq="h", periods=num_time),
            "latitude": np.linspace(0, 90, _LAT_SIZE),
            "longitude": np.linspace(0, 140, _LON_SIZE),
        },
        attrs={"dataset_id": "test-dataset-A"},
    )
    ds["time"].encoding["fill_value"] = -1
    ds["latitude"].encoding["fill_value"] = np.nan
    ds["longitude"].encoding["fill_value"] = np.nan
    return xr.DataTree.from_dict({"/": ds})


@pytest.fixture
def template_ds() -> xr.DataTree:
    return _create_template_ds(var_fill_value=np.nan, num_vars=4, num_time=48)


def test_region_job(store_factory: StoreFactory) -> None:
    template_ds = _create_template_ds(num_vars=2)
    tmp_store = get_local_tmp_store()

    # Write zarr metadata for this RegionJob to write into
    template_utils.write_metadata(template_ds, store_factory)

    job = ExampleRegionJob(
        tmp_store=tmp_store,
        template_ds=template_ds,
        data_vars=[ExampleDataVar(name=str(name)) for name in template_ds.data_vars],
        append_dim="time",
        region=slice(0, 18),
        reformat_job_name="test-job",
    )

    primary_store = store_factory.primary_store(writable=True)
    replica_stores = store_factory.replica_stores(writable=True)

    template_utils.write_metadata(job.template_ds, tmp_store)
    job.process(primary_store, replica_stores)

    ds = xr.open_zarr(store_factory.primary_store())
    region_template_ds = template_ds.isel({job.append_dim: job.region})
    region_ds = ds.isel({job.append_dim: job.region})
    assert np.array_equal(region_ds.time.values, region_template_ds.time.values)

    expected_values = np.ones((18, _LAT_SIZE, _LON_SIZE))
    expected_values[0, :, :] = np.nan
    expected_values[6, :, :] = np.nan
    for data_var in region_ds.data_vars.values():
        np.testing.assert_array_equal(data_var.values, expected_values)


@pytest.mark.parametrize("var_fill_value", [np.nan, 0.0])
def test_region_job_empty_chunk_writing(
    store_factory: StoreFactory,
    monkeypatch: pytest.MonkeyPatch,
    var_fill_value: float,
) -> None:
    # Use only 2 variables to reduce processing time while still testing empty chunk behavior
    template_ds = _create_template_ds(var_fill_value, num_vars=2)

    tmp_store = get_local_tmp_store()

    # Write zarr metadata for this RegionJob to write into
    template_utils.write_metadata(template_ds, store_factory)

    jobs = ExampleRegionJob.get_jobs(
        tmp_store,
        template_ds,
        "time",
        [ExampleDataVar(name=str(name)) for name in template_ds.data_vars],
        reformat_job_name="test-job",
    )

    def read_data(
        self: ExampleRegionJob,
        coord: ExampleSourceFileCoords,
        data_var: ExampleDataVar,
    ) -> ArrayFloat32:
        # Write only data filled with var_fill_value to the second shard.
        # If write_empty_chunks was False, this would lead us to not write
        # a shard to disk. Our current behavior is to write empty chunks,
        # so we should expect the 1.0.0 shards to be present and they should
        # be read as filled with var_fill_value.
        if coord.time >= pd.Timestamp("2025-01-02T00"):
            return np.full((_LAT_SIZE, _LON_SIZE), var_fill_value, dtype=np.float32)
        else:
            return np.full((_LAT_SIZE, _LON_SIZE), 1.0, dtype=np.float32)

    monkeypatch.setattr(ExampleRegionJob, "read_data", read_data)

    primary_store = store_factory.primary_store(writable=True)
    replica_stores = store_factory.replica_stores(writable=True)

    for job in jobs:
        template_utils.write_metadata(job.template_ds, tmp_store)
        job.process(primary_store, replica_stores)

    ds = xr.open_zarr(store_factory.primary_store())

    result = validation.CheckExpectedShards().check(
        validation.ValidationContext(store=primary_store, ds=ds, append_dim="time")
    )
    assert result.passed, result.message

    # ExampleRegionJob.download_file raises FileNotFoundError for 2025-01-01T00:00
    # so we don't write to this region in the shared array. Therefore we expect the
    # values in this region to be NaN (the initialized value for float shared arrays)
    first_hour = (
        ds.sel(time=slice("2025-01-01T00:00", "2025-01-01T00:00"))
        .to_dataarray()
        .to_numpy()
    )
    assert np.isnan(first_hour).all()

    middle_hours = (
        ds.sel(time=slice("2025-01-01T01:00", "2025-01-01T23:00"))
        .to_dataarray()
        .to_numpy()
    )
    np.testing.assert_array_equal(middle_hours, np.full_like(middle_hours, 1.0))

    # read_data returns var_fill_value for times >= 2025-01-02
    second_day = ds.sel(time=slice("2025-01-02", None)).to_dataarray().to_numpy()
    np.testing.assert_array_equal(second_day, np.full_like(second_day, var_fill_value))


def test_update_template_with_results(template_ds: xr.DataTree) -> None:
    tmp_store = get_local_tmp_store()

    job = ExampleRegionJob(
        tmp_store=tmp_store,
        template_ds=template_ds,
        data_vars=[ExampleDataVar(name=str(name)) for name in template_ds.data_vars],
        append_dim="time",
        region=slice(0, 18),
        reformat_job_name="test-job",
    )

    def _result(time: str, status: SourceFileStatus) -> SourceFileResult:
        return SourceFileResult(
            status=status,
            out_loc={"time": pd.Timestamp(time)},
            url=f"https://test/{time}",
        )

    # Mock process results
    process_results = {
        "var0": [
            _result("2025-01-01T12", SourceFileStatus.Succeeded),
            _result("2025-01-02T12", SourceFileStatus.DownloadFailed),
        ],
        "var1": [_result("2025-01-02T00", SourceFileStatus.Succeeded)],
    }

    updated_template = job.update_template_with_results(process_results)

    assert updated_template.time.max() == pd.Timestamp("2025-01-02T00")


@pytest.mark.parametrize("latest_success", ["map", "live", None])
def test_trim_uses_last_included_label_and_ignores_unsuccessful_results(
    template_ds: xr.DataTree, latest_success: str | None
) -> None:
    job = ExampleRegionJob(
        tmp_store=get_local_tmp_store(),
        template_ds=template_ds,
        data_vars=[ExampleDataVar(name=str(name)) for name in template_ds.data_vars],
        append_dim="time",
        region=slice(12, 36),
        reformat_job_name="test-job",
    )
    times = template_ds.to_dataset().get_index("time")
    results = [
        SourceFileResult(
            status=SourceFileStatus.DownloadFailed,
            out_loc={"time": slice(times[28], times[31])},
            url="unavailable-map",
        ),
    ]
    expected_stop = 12
    if latest_success is not None:
        results += [
            SourceFileResult(
                status=SourceFileStatus.Succeeded,
                out_loc={"time": slice(times[12], times[15])},
                url="map",
            ),
            SourceFileResult(
                status=SourceFileStatus.Succeeded,
                out_loc={"time": slice(times[16], times[16])},
                url="clipped-map",
            ),
            SourceFileResult(
                status=SourceFileStatus.Succeeded,
                out_loc={"time": times[17] if latest_success == "live" else times[13]},
                url="frame",
            ),
        ]
        expected_stop = 18 if latest_success == "live" else 17

    updated = job.update_template_with_results({"rate": results})

    pd.testing.assert_index_equal(
        updated.to_dataset().get_index("time"), times[:expected_stop]
    )


def test_trim_rejects_success_without_append_location(template_ds: xr.DataTree) -> None:
    job = ExampleRegionJob(
        tmp_store=get_local_tmp_store(),
        template_ds=template_ds,
        data_vars=[ExampleDataVar(name="var0")],
        append_dim="time",
        region=slice(12, 36),
        reformat_job_name="test-job",
    )
    result = SourceFileResult(
        status=SourceFileStatus.Succeeded, out_loc={}, url="no-output-location"
    )

    with pytest.raises(KeyError):
        job.update_template_with_results({"var0": [result]})


def test_source_file_coord_out_loc_default_impl() -> None:
    coord = ExampleSourceFileCoords(time=pd.Timestamp("2025-01-01T00"))
    assert coord.out_loc() == {"time": pd.Timestamp("2025-01-01T00")}


def test_source_file_coord_append_dim_coord() -> None:
    coord = ExampleSourceFileCoords(time=pd.Timestamp("2025-01-01T00"))
    assert coord.append_dim_coord == pd.Timestamp("2025-01-01T00")


def _multi_group_template_and_vars() -> tuple[xr.DataTree, list[ExampleDataVar]]:
    """Root temperature_2m + pressure_level/temperature + model_level/temperature,
    one chunk per init_time, so get_jobs produces one region per var group."""
    num_time = 2
    init_times = pd.date_range("2025-01-01", freq="6h", periods=num_time)

    def _root_var() -> xr.Variable:
        return xr.Variable(
            data=dask.array.full(
                (num_time, _LAT_SIZE, _LON_SIZE), np.nan, dtype=np.float32, chunks=-1
            ),
            dims=["init_time", "latitude", "longitude"],
            encoding={
                "dtype": "float32",
                "chunks": (1, _LAT_SIZE, _LON_SIZE),
                "shards": None,
                "fill_value": np.nan,
            },
        )

    def _vertical_var(level_dim: str, n_levels: int) -> xr.Variable:
        return xr.Variable(
            data=dask.array.full(
                (num_time, _LAT_SIZE, _LON_SIZE, n_levels),
                np.nan,
                dtype=np.float32,
                chunks=-1,
            ),
            dims=["init_time", "latitude", "longitude", level_dim],
            encoding={
                "dtype": "float32",
                "chunks": (1, _LAT_SIZE, _LON_SIZE, 1),
                "shards": None,
                "fill_value": np.nan,
            },
        )

    shared_coords = {
        "init_time": init_times,
        "latitude": np.linspace(0, 90, _LAT_SIZE),
        "longitude": np.linspace(0, 140, _LON_SIZE),
    }
    root = xr.Dataset(
        {"temperature_2m": _root_var()},
        coords=shared_coords,
        attrs={"dataset_id": "test-multi-group"},
    )
    pressure = xr.Dataset(
        {"temperature": _vertical_var("pressure_level", 2)},
        coords={**shared_coords, "pressure_level": [1000.0, 850.0]},
    )
    model = xr.Dataset(
        {"temperature": _vertical_var("model_level", 3)},
        coords={**shared_coords, "model_level": [1, 2, 3]},
    )
    for ds in (root, pressure, model):
        ds["init_time"].encoding["fill_value"] = -1
        ds["latitude"].encoding["fill_value"] = np.nan
        ds["longitude"].encoding["fill_value"] = np.nan
    pressure["pressure_level"].encoding["fill_value"] = np.nan
    model["model_level"].encoding["fill_value"] = -1
    tree = xr.DataTree.from_dict(
        {"/": root, "/pressure_level": pressure, "/model_level": model}
    )
    data_vars = [
        ExampleDataVar(name="temperature_2m"),
        ExampleDataVar(name="temperature", group="pressure_level"),
        ExampleDataVar(name="temperature", group="model_level"),
    ]
    return tree, data_vars


def _job_var_paths(jobs: Sequence[ExampleRegionJob]) -> set[str]:
    return {var.path for job in jobs for var in job.data_vars}


def test_get_jobs_bare_name_filter_selects_var_in_every_group() -> None:
    template_ds, data_vars = _multi_group_template_and_vars()
    jobs = ExampleRegionJob.get_jobs(
        tmp_store=get_local_tmp_store(),
        template_ds=template_ds,
        append_dim="init_time",
        all_data_vars=data_vars,
        reformat_job_name="test-job",
        filter_variable_names=["temperature"],
    )
    # "temperature" is the leaf name in both vertical groups (and not the root var),
    # so the bare name keeps both grouped vars and excludes temperature_2m.
    assert _job_var_paths(jobs) == {
        "pressure_level/temperature",
        "model_level/temperature",
    }


def test_get_jobs_path_filter_selects_single_group() -> None:
    template_ds, data_vars = _multi_group_template_and_vars()
    jobs = ExampleRegionJob.get_jobs(
        tmp_store=get_local_tmp_store(),
        template_ds=template_ds,
        append_dim="init_time",
        all_data_vars=data_vars,
        reformat_job_name="test-job",
        filter_variable_names=["pressure_level/temperature"],
    )
    assert _job_var_paths(jobs) == {"pressure_level/temperature"}


def test_get_jobs_grouping_no_filters(template_ds: xr.DataTree) -> None:
    data_vars = [ExampleDataVar(name=str(name)) for name in template_ds.data_vars]
    tmp_store = get_local_tmp_store()
    jobs = ExampleRegionJob.get_jobs(
        tmp_store=tmp_store,
        template_ds=template_ds,
        append_dim="time",
        all_data_vars=data_vars,
        reformat_job_name="test-job",
    )
    # RegionJobA groups vars into batches of 3 -> [3,1] and then then max_backfill_jobs of 2 -> [2,1,1]
    # and shards of size 24 -> 2 shards

    # jobs are sorted by region start
    assert all(a.region.start <= b.region.start for a, b in pairwise(jobs))

    assert len(jobs) == 6
    assert [j.data_vars for j in jobs] == [
        (data_vars[0], data_vars[1]),
        (data_vars[2],),
        (data_vars[3],),
        (data_vars[0], data_vars[1]),
        (data_vars[2],),
        (data_vars[3],),
    ]
    assert [j.region for j in jobs] == [
        slice(0, 24),
        slice(0, 24),
        slice(0, 24),
        slice(24, 48),
        slice(24, 48),
        slice(24, 48),
    ]
    assert all(j.subregion == {} for j in jobs)
    assert (
        repr(jobs[0]) == "ExampleRegionJob(region=(0, 24), data_vars=['var0', 'var1'])"
    )


def test_get_jobs_grouping_filters(template_ds: xr.DataTree) -> None:
    data_vars = [ExampleDataVar(name=str(name)) for name in template_ds.data_vars]
    tmp_store = get_local_tmp_store()
    jobs = ExampleRegionJob.get_jobs(
        tmp_store=tmp_store,
        template_ds=template_ds,
        append_dim="time",
        all_data_vars=data_vars,
        reformat_job_name="test-job",
        filter_variable_names=["var0", "var1", "var2"],
        filter_start=pd.Timestamp("2025-01-02T03"),
        filter_end=pd.Timestamp("2025-01-02T06"),
    )
    # RegionJobA groups vars into batches of 3 -> [3] and then then max_backfill_jobs of 2 -> [2, 1]
    # and shards of size 24 -> 2 shards
    # but filters limit to only second shard

    # jobs are sorted by region start
    assert all(a.region.start <= b.region.start for a, b in pairwise(jobs))

    assert len(jobs) == 2
    assert [j.data_vars for j in jobs] == [
        (data_vars[0], data_vars[1]),
        (data_vars[2],),
    ]
    assert [j.region for j in jobs] == [
        slice(24, 48),
        slice(24, 48),
    ]
    processing_region_ds, output_region_ds = jobs[0]._get_region_datasets()
    np.testing.assert_array_equal(
        processing_region_ds.time.values,
        pd.date_range("2025-01-02T00", freq="h", periods=24),
    )
    np.testing.assert_array_equal(
        output_region_ds.time.values,
        pd.date_range("2025-01-02T00", freq="h", periods=24),
    )


def test_get_jobs_grouping_filters_and_worker_index(template_ds: xr.DataTree) -> None:
    data_vars = [ExampleDataVar(name=str(name)) for name in template_ds.data_vars]
    tmp_store = get_local_tmp_store()
    all_jobs = ExampleRegionJob.get_jobs(
        tmp_store=tmp_store,
        template_ds=template_ds,
        append_dim="time",
        all_data_vars=data_vars,
        reformat_job_name="test-job",
        filter_variable_names=["var0", "var1", "var2"],
        filter_start=pd.Timestamp("2025-01-02T03"),
        filter_end=pd.Timestamp("2025-01-02T06"),
    )
    # RegionJobA groups vars into batches of 3 -> [3] and then max_vars_per_job of 2 -> [2, 1]
    # and shards of size 24 -> 2 shards
    # but filters limit to only second shard
    assert len(all_jobs) == 2

    # Partitioning is done by the caller
    jobs = get_worker_jobs(
        all_jobs, worker_index=0, workers_total=2, worker_assignment="spread"
    )

    # jobs are sorted by region start
    assert all(a.region.start <= b.region.start for a, b in pairwise(jobs))

    assert len(jobs) == 1
    assert [j.data_vars for j in jobs] == [
        (data_vars[0], data_vars[1]),
    ]
    assert [j.region for j in jobs] == [
        slice(24, 48),
    ]


def test_get_jobs_grouping_filter_contains(template_ds: xr.DataTree) -> None:
    data_vars = [ExampleDataVar(name=str(name)) for name in template_ds.data_vars]
    tmp_store = get_local_tmp_store()
    jobs = ExampleRegionJob.get_jobs(
        tmp_store=tmp_store,
        template_ds=template_ds,
        append_dim="time",
        all_data_vars=data_vars,
        reformat_job_name="test-job",
        filter_contains=[pd.Timestamp("2025-01-01T05")],
    )
    # Only the first shard [0,24)
    assert all(a.region.start <= b.region.start for a, b in pairwise(jobs))
    assert len(jobs) == 3
    assert [j.data_vars for j in jobs] == [
        (data_vars[0], data_vars[1]),
        (data_vars[2],),
        (data_vars[3],),
    ]
    assert [j.region for j in jobs] == [
        slice(0, 24),
        slice(0, 24),
        slice(0, 24),
    ]


def test_get_jobs_grouping_filter_contains_second_shard(
    template_ds: xr.DataTree,
) -> None:
    data_vars = [ExampleDataVar(name=str(name)) for name in template_ds.data_vars]
    tmp_store = get_local_tmp_store()
    jobs = ExampleRegionJob.get_jobs(
        tmp_store=tmp_store,
        template_ds=template_ds,
        append_dim="time",
        all_data_vars=data_vars,
        reformat_job_name="test-job",
        filter_contains=[pd.Timestamp("2025-01-02T00")],
    )
    # Only the second shard [24,48)
    assert all(a.region.start <= b.region.start for a, b in pairwise(jobs))
    assert len(jobs) == 3
    assert [j.data_vars for j in jobs] == [
        (data_vars[0], data_vars[1]),
        (data_vars[2],),
        (data_vars[3],),
    ]
    assert [j.region for j in jobs] == [
        slice(24, 48),
        slice(24, 48),
        slice(24, 48),
    ]


def test_get_jobs_grouping_filter_contains_all_shards(template_ds: xr.DataTree) -> None:
    data_vars = [ExampleDataVar(name=str(name)) for name in template_ds.data_vars]
    tmp_store = get_local_tmp_store()
    jobs = ExampleRegionJob.get_jobs(
        tmp_store=tmp_store,
        template_ds=template_ds,
        append_dim="time",
        all_data_vars=data_vars,
        reformat_job_name="test-job",
        filter_contains=[pd.Timestamp("2025-01-01T12"), pd.Timestamp("2025-01-02T06")],
    )
    # Only the second shard [24,48)
    assert all(a.region.start <= b.region.start for a, b in pairwise(jobs))
    assert len(jobs) == 6
    assert [j.data_vars for j in jobs] == [
        (data_vars[0], data_vars[1]),
        (data_vars[2],),
        (data_vars[3],),
        (data_vars[0], data_vars[1]),
        (data_vars[2],),
        (data_vars[3],),
    ]
    assert [j.region for j in jobs] == [
        slice(0, 24),
        slice(0, 24),
        slice(0, 24),
        slice(24, 48),
        slice(24, 48),
        slice(24, 48),
    ]


def test_get_jobs_many_shards_combined_filters() -> None:
    """Test get_jobs performance with 10,000 shards and combined filters."""
    num_shards = 10_000

    # Create template with chunk and shard size of 1 along init_time
    large_template_ds = xr.Dataset(
        {
            f"var{i}": xr.Variable(
                data=dask.array.full(
                    (num_shards, _LAT_SIZE, _LON_SIZE),
                    np.nan,
                    dtype=np.float32,
                    chunks=(1, _LAT_SIZE, _LON_SIZE),
                ),
                dims=["init_time", "latitude", "longitude"],
                encoding={
                    "dtype": "float32",
                    "chunks": (1, _LAT_SIZE, _LON_SIZE),
                    "shards": (1, _LAT_SIZE, _LON_SIZE),
                    "fill_value": np.nan,
                },
            )
            for i in range(3)
        },
        coords={
            "init_time": pd.date_range("2020-01-01", freq="6h", periods=num_shards),
            "latitude": np.linspace(0, 90, _LAT_SIZE),
            "longitude": np.linspace(0, 140, _LON_SIZE),
        },
        attrs={"dataset_id": "test-dataset-large"},
    )
    large_template_ds["init_time"].encoding["fill_value"] = -1
    large_template_ds["latitude"].encoding["fill_value"] = np.nan
    large_template_ds["longitude"].encoding["fill_value"] = np.nan

    large_template_tree = xr.DataTree.from_dict({"/": large_template_ds})
    data_vars = [ExampleDataVar(name=str(name)) for name in large_template_ds.data_vars]
    tmp_store = get_local_tmp_store()
    init_time_coords = large_template_ds.coords["init_time"].values

    # filter_start drops first 100 shards (indices 0-99)
    filter_start = pd.Timestamp(init_time_coords[100])
    # filter_end drops last 100 shards (indices 9900-9999)
    filter_end = pd.Timestamp(init_time_coords[9900])
    # filter_contains: 100 every-other timestamps from indices 50, 52, 54, ... 248
    # 25 of these (50-98) are in first 100 (dropped by filter_start), leaving 75
    filter_contains = [pd.Timestamp(init_time_coords[i]) for i in range(50, 250, 2)]

    jobs = ExampleRegionJob.get_jobs(
        tmp_store=tmp_store,
        template_ds=large_template_tree,
        append_dim="init_time",
        all_data_vars=data_vars,
        reformat_job_name="test-job",
        filter_start=filter_start,
        filter_end=filter_end,
        filter_contains=filter_contains,
        filter_variable_names=["var0", "var1"],  # 2 of 3 vars
    )

    # Expected: 75 unique shards (indices 100-248 stepping by 2) x 1 var group = 75 jobs
    # With max_vars_per_job=2, [var0, var1] stays as one group
    expected_shard_indices = list(range(100, 250, 2))  # 75 shards
    assert len(jobs) == 75
    assert all(len(j.data_vars) == 2 for j in jobs)
    assert all(j.data_vars[0].name == "var0" for j in jobs)
    assert all(j.data_vars[1].name == "var1" for j in jobs)
    assert [j.region.start for j in jobs] == expected_shard_indices


# --- Edge case tests for get_jobs filtering ---
# Uses a simple 4-shard dataset: each shard has 2 hours
# Shard 0: hours 0,1 (2025-01-01 00:00, 01:00)
# Shard 1: hours 2,3 (2025-01-01 02:00, 03:00)
# Shard 2: hours 4,5 (2025-01-01 04:00, 05:00)
# Shard 3: hours 6,7 (2025-01-01 06:00, 07:00)


@pytest.fixture
def small_template_ds() -> xr.DataTree:
    """4 shards, 2 hours each, 1 variable for fast tests."""
    num_time = 8
    ds = xr.Dataset(
        {
            "var0": xr.Variable(
                data=dask.array.zeros(
                    (num_time, _LAT_SIZE, _LON_SIZE),
                    dtype=np.float32,
                    chunks=(2, _LAT_SIZE, _LON_SIZE),
                ),
                dims=["time", "latitude", "longitude"],
                encoding={
                    "dtype": "float32",
                    "chunks": (2, _LAT_SIZE, _LON_SIZE),
                    "shards": (2, _LAT_SIZE, _LON_SIZE),
                    "fill_value": np.nan,
                },
            )
        },
        coords={
            "time": pd.date_range("2025-01-01", freq="h", periods=num_time),
            "latitude": np.linspace(0, 90, _LAT_SIZE),
            "longitude": np.linspace(0, 140, _LON_SIZE),
        },
        attrs={"dataset_id": "test-edge-cases"},
    )
    ds["time"].encoding["fill_value"] = -1
    ds["latitude"].encoding["fill_value"] = np.nan
    ds["longitude"].encoding["fill_value"] = np.nan
    return xr.DataTree.from_dict({"/": ds})


def _get_regions(
    ds: xr.DataTree,
    filter_start: pd.Timestamp | None = None,
    filter_end: pd.Timestamp | None = None,
    filter_contains: list[pd.Timestamp] | None = None,
) -> list[slice]:
    """Helper to get just the regions from get_jobs."""
    data_vars = [ExampleDataVar(name=str(name)) for name in ds.data_vars]
    jobs = ExampleRegionJob.get_jobs(
        tmp_store=get_local_tmp_store(),
        template_ds=ds,
        append_dim="time",
        all_data_vars=data_vars,
        reformat_job_name="test-job",
        filter_start=filter_start,
        filter_end=filter_end,
        filter_contains=filter_contains,
    )
    return [j.region for j in jobs]


def test_get_jobs_returns_regions_in_append_dim_order(
    small_template_ds: xr.DataTree,
) -> None:
    assert ExampleRegionJob.worker_assignment == "spread"
    data_vars = [ExampleDataVar(name=str(name)) for name in small_template_ds.data_vars]
    jobs = ExampleRegionJob.get_jobs(
        tmp_store=get_local_tmp_store(),
        template_ds=small_template_ds,
        append_dim="time",
        all_data_vars=data_vars,
        reformat_job_name="test-job",
    )
    in_order = [slice(0, 2), slice(2, 4), slice(4, 6), slice(6, 8)]
    assert [j.region for j in jobs] == in_order

    # Spreading happens in worker assignment: concurrent workers' first jobs
    # sample across the append dim instead of hitting adjacent regions.
    first_regions = [
        get_worker_jobs(jobs, worker_index, 2, worker_assignment="spread")[0].region
        for worker_index in range(2)
    ]
    assert first_regions == [slice(0, 2), slice(4, 6)]


def _tiled_template_ds() -> xr.DataTree:
    encoding = {
        "dtype": "float32",
        "chunks": (2, 1, 2),
        "shards": (4, 2, 2),
        "fill_value": np.nan,
    }
    return xr.DataTree.from_dict(
        {
            "/": xr.Dataset(
                {
                    f"var{i}": xr.Variable(
                        ("time", "latitude", "longitude"),
                        np.zeros((6, 5, 7), dtype=np.float32),
                        encoding=encoding,
                    )
                    for i in range(2)
                },
                coords={
                    "time": pd.date_range("2025-01-01", freq="h", periods=6),
                    "latitude": np.arange(5.0),
                    "longitude": np.arange(7.0),
                },
                attrs={"dataset_id": "test-dataset-A"},
            )
        }
    )


def _tiled_jobs(
    monkeypatch: pytest.MonkeyPatch, subregion_sizes: Mapping[Dim, int]
) -> Sequence[ExampleRegionJob]:
    monkeypatch.setattr(ExampleRegionJob, "subregion_sizes", subregion_sizes)
    monkeypatch.setattr(ExampleRegionJob, "max_vars_per_job", 1)
    return ExampleRegionJob.get_jobs(
        tmp_store=get_local_tmp_store(),
        template_ds=_tiled_template_ds(),
        append_dim="time",
        all_data_vars=[ExampleDataVar(name="var0"), ExampleDataVar(name="var1")],
        reformat_job_name="test-job",
    )


def test_get_jobs_subregions_cover_every_cell_exactly_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    template = _tiled_template_ds().to_dataset()
    jobs = _tiled_jobs(monkeypatch, {"latitude": 4, "longitude": 2})

    assert len(jobs) == 2 * (2 * 4) * 2  # regions x subregions x variable groups
    assert len({repr(job) for job in jobs}) == len(jobs)
    writes = {name: np.zeros(da.shape, dtype=int) for name, da in template.items()}
    for job in jobs:
        assert job.subregion["latitude"].start % 2 == 0
        assert job.subregion["longitude"].start % 2 == 0
        (var,) = job.data_vars
        writes[var.name][
            job.region, job.subregion["latitude"], job.subregion["longitude"]
        ] += 1
    for counts in writes.values():
        np.testing.assert_array_equal(counts, 1)


def test_subregion_jobs_of_same_named_vars_in_different_groups_have_distinct_reprs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ExampleRegionJob, "subregion_sizes", {"latitude": _LAT_SIZE})
    monkeypatch.setattr(ExampleRegionJob, "max_vars_per_job", 1)
    template_ds, data_vars = _multi_group_template_and_vars()
    jobs = ExampleRegionJob.get_jobs(
        tmp_store=get_local_tmp_store(),
        template_ds=template_ds,
        append_dim="init_time",
        all_data_vars=data_vars,
        reformat_job_name="test-job",
    )

    assert len(jobs) == 2 * 3  # regions x variables
    assert len({repr(job) for job in jobs}) == len(jobs)


@pytest.mark.parametrize(
    ("dim", "size"),
    [
        ("latitude", 3),
        ("latitude", 0),
        ("latitude", -2),
        ("ensemble_member", 1),
        ("time", 4),
    ],
)
def test_get_jobs_rejects_invalid_subregion_sizes(
    dim: Dim, size: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(AssertionError, match=dim):
        _tiled_jobs(monkeypatch, {dim: size})


def test_get_jobs_rejects_a_subregion_dim_whose_length_differs_between_vars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ExampleRegionJob, "subregion_sizes", {"latitude": 2})
    full = _tiled_template_ds().to_dataset()
    template_ds = xr.DataTree.from_dict(
        {
            "/": full[["time"]].assign_attrs(full.attrs),
            "/pressure_level": full[["var0"]],
            "/model_level": full[["var1"]].isel(latitude=slice(0, 3)),
        }
    )
    with pytest.raises(AssertionError, match="Inconsistent latitude lengths"):
        ExampleRegionJob.get_jobs(
            tmp_store=get_local_tmp_store(),
            template_ds=template_ds,
            append_dim="time",
            all_data_vars=[
                ExampleDataVar(name="var0", group="pressure_level"),
                ExampleDataVar(name="var1", group="model_level"),
            ],
            reformat_job_name="test-job",
        )


@pytest.mark.parametrize(
    "filters",
    [
        {"filter_start": pd.Timestamp("2025-01-01")},
        {"filter_end": pd.Timestamp("2025-01-01")},
        {"filter_contains": [pd.Timestamp("2025-01-01")]},
    ],
)
def test_get_jobs_time_filters_reject_labels_that_are_not_datetimes(
    filters: dict[str, Any], small_template_ds: xr.DataTree
) -> None:
    ds = small_template_ds.to_dataset()
    template = xr.DataTree(ds.assign_coords(time=np.arange(1, ds.sizes["time"] + 1)))

    with pytest.raises(AssertionError, match="require datetime labels, but time"):
        ExampleRegionJob.get_jobs(
            tmp_store=get_local_tmp_store(),
            template_ds=template,
            append_dim="time",
            all_data_vars=[ExampleDataVar(name=str(name)) for name in ds.data_vars],
            reformat_job_name="test-job",
            **filters,
        )


class TestFilterStartEdgeCases:
    def test_filter_start_equals_first_coord(
        self, small_template_ds: xr.DataTree
    ) -> None:
        """filter_start at first coord keeps all shards."""
        regions = _get_regions(
            small_template_ds, filter_start=pd.Timestamp("2025-01-01 00:00")
        )
        assert regions == [slice(0, 2), slice(2, 4), slice(4, 6), slice(6, 8)]

    def test_filter_start_equals_last_coord(
        self, small_template_ds: xr.DataTree
    ) -> None:
        """filter_start at last coord keeps only last shard."""
        regions = _get_regions(
            small_template_ds, filter_start=pd.Timestamp("2025-01-01 07:00")
        )
        assert regions == [slice(6, 8)]

    def test_filter_start_before_all_coords(
        self, small_template_ds: xr.DataTree
    ) -> None:
        """filter_start before data keeps all shards."""
        regions = _get_regions(
            small_template_ds, filter_start=pd.Timestamp("2024-01-01")
        )
        assert regions == [slice(0, 2), slice(2, 4), slice(4, 6), slice(6, 8)]

    def test_filter_start_after_all_coords(
        self, small_template_ds: xr.DataTree
    ) -> None:
        """filter_start after data keeps no shards."""
        regions = _get_regions(
            small_template_ds, filter_start=pd.Timestamp("2026-01-01")
        )
        assert regions == []

    def test_filter_start_on_shard_boundary(
        self, small_template_ds: xr.DataTree
    ) -> None:
        """filter_start exactly at shard 2 boundary (hour 4)."""
        regions = _get_regions(
            small_template_ds, filter_start=pd.Timestamp("2025-01-01 04:00")
        )
        assert regions == [slice(4, 6), slice(6, 8)]

    def test_filter_start_mid_shard(self, small_template_ds: xr.DataTree) -> None:
        """filter_start in middle of shard 1 (hour 3) keeps shard 1 onward."""
        regions = _get_regions(
            small_template_ds, filter_start=pd.Timestamp("2025-01-01 03:00")
        )
        assert regions == [slice(2, 4), slice(4, 6), slice(6, 8)]


class TestFilterEndEdgeCases:
    def test_filter_end_equals_first_coord(
        self, small_template_ds: xr.DataTree
    ) -> None:
        """filter_end at first coord keeps no shards (min must be < end)."""
        regions = _get_regions(
            small_template_ds, filter_end=pd.Timestamp("2025-01-01 00:00")
        )
        assert regions == []

    def test_filter_end_equals_second_coord(
        self, small_template_ds: xr.DataTree
    ) -> None:
        """filter_end at second coord keeps only first shard."""
        regions = _get_regions(
            small_template_ds, filter_end=pd.Timestamp("2025-01-01 01:00")
        )
        assert regions == [slice(0, 2)]

    def test_filter_end_after_all_coords(self, small_template_ds: xr.DataTree) -> None:
        """filter_end after data keeps all shards."""
        regions = _get_regions(small_template_ds, filter_end=pd.Timestamp("2026-01-01"))
        assert regions == [slice(0, 2), slice(2, 4), slice(4, 6), slice(6, 8)]

    def test_filter_end_before_all_coords(self, small_template_ds: xr.DataTree) -> None:
        """filter_end before data keeps no shards."""
        regions = _get_regions(small_template_ds, filter_end=pd.Timestamp("2024-01-01"))
        assert regions == []

    def test_filter_end_on_shard_boundary(self, small_template_ds: xr.DataTree) -> None:
        """filter_end exactly at shard 2 boundary (hour 4) keeps shards 0,1."""
        regions = _get_regions(
            small_template_ds, filter_end=pd.Timestamp("2025-01-01 04:00")
        )
        assert regions == [slice(0, 2), slice(2, 4)]

    def test_filter_end_mid_shard(self, small_template_ds: xr.DataTree) -> None:
        """filter_end in middle of shard 1 (hour 3) keeps shards 0,1."""
        regions = _get_regions(
            small_template_ds, filter_end=pd.Timestamp("2025-01-01 03:00")
        )
        assert regions == [slice(0, 2), slice(2, 4)]


class TestFilterContainsEdgeCases:
    def test_filter_contains_not_in_coords(
        self, small_template_ds: xr.DataTree
    ) -> None:
        """filter_contains with non-existent timestamp returns no shards."""
        regions = _get_regions(
            small_template_ds, filter_contains=[pd.Timestamp("2025-01-01 00:30")]
        )
        assert regions == []

    def test_filter_contains_empty_list(self, small_template_ds: xr.DataTree) -> None:
        """filter_contains with empty list returns no shards."""
        regions = _get_regions(small_template_ds, filter_contains=[])
        assert regions == []

    def test_filter_contains_first_coord(self, small_template_ds: xr.DataTree) -> None:
        """filter_contains with first coord returns first shard."""
        regions = _get_regions(
            small_template_ds, filter_contains=[pd.Timestamp("2025-01-01 00:00")]
        )
        assert regions == [slice(0, 2)]

    def test_filter_contains_last_coord(self, small_template_ds: xr.DataTree) -> None:
        """filter_contains with last coord returns last shard."""
        regions = _get_regions(
            small_template_ds, filter_contains=[pd.Timestamp("2025-01-01 07:00")]
        )
        assert regions == [slice(6, 8)]

    def test_filter_contains_duplicates(self, small_template_ds: xr.DataTree) -> None:
        """filter_contains with duplicate timestamps deduplicates."""
        regions = _get_regions(
            small_template_ds,
            filter_contains=[
                pd.Timestamp("2025-01-01 02:00"),
                pd.Timestamp("2025-01-01 02:00"),
                pd.Timestamp("2025-01-01 03:00"),  # same shard
            ],
        )
        assert regions == [slice(2, 4)]

    def test_filter_contains_multiple_shards(
        self, small_template_ds: xr.DataTree
    ) -> None:
        """filter_contains spanning shards 0 and 2 (skipping 1)."""
        regions = _get_regions(
            small_template_ds,
            filter_contains=[
                pd.Timestamp("2025-01-01 00:00"),
                pd.Timestamp("2025-01-01 05:00"),
            ],
        )
        assert regions == [slice(0, 2), slice(4, 6)]


class TestCombinedFilterEdgeCases:
    def test_filter_start_greater_than_end(
        self, small_template_ds: xr.DataTree
    ) -> None:
        """filter_start > filter_end returns no shards."""
        regions = _get_regions(
            small_template_ds,
            filter_start=pd.Timestamp("2025-01-01 06:00"),
            filter_end=pd.Timestamp("2025-01-01 02:00"),
        )
        assert regions == []

    def test_filter_start_equals_end(self, small_template_ds: xr.DataTree) -> None:
        """filter_start == filter_end returns no shards (end is exclusive)."""
        regions = _get_regions(
            small_template_ds,
            filter_start=pd.Timestamp("2025-01-01 04:00"),
            filter_end=pd.Timestamp("2025-01-01 04:00"),
        )
        assert regions == []

    def test_filter_contains_outside_start_end_range(
        self, small_template_ds: xr.DataTree
    ) -> None:
        """filter_contains timestamps outside start/end range returns no shards."""
        regions = _get_regions(
            small_template_ds,
            filter_start=pd.Timestamp("2025-01-01 04:00"),
            filter_end=pd.Timestamp("2025-01-01 06:00"),
            filter_contains=[pd.Timestamp("2025-01-01 00:00")],  # in shard 0, excluded
        )
        assert regions == []

    def test_all_filters_narrow_to_single_shard(
        self, small_template_ds: xr.DataTree
    ) -> None:
        """All filters combine to select single shard."""
        regions = _get_regions(
            small_template_ds,
            filter_start=pd.Timestamp("2025-01-01 02:00"),
            filter_end=pd.Timestamp("2025-01-01 06:00"),
            filter_contains=[pd.Timestamp("2025-01-01 03:00")],
        )
        assert regions == [slice(2, 4)]

    # --- filter_contains + filter_end interactions ---

    def test_filter_contains_equals_filter_end(
        self, small_template_ds: xr.DataTree
    ) -> None:
        """filter_contains at exactly filter_end is excluded (end is exclusive)."""
        # filter_end=04:00 excludes shard 2 (hours 4,5), filter_contains=[04:00] is in shard 2
        regions = _get_regions(
            small_template_ds,
            filter_end=pd.Timestamp("2025-01-01 04:00"),
            filter_contains=[pd.Timestamp("2025-01-01 04:00")],
        )
        assert regions == []

    def test_filter_contains_in_last_included_shard_before_end(
        self, small_template_ds: xr.DataTree
    ) -> None:
        """filter_contains in last shard before filter_end is included."""
        # filter_end=04:00 keeps shards 0,1. filter_contains=[03:00] is in shard 1
        regions = _get_regions(
            small_template_ds,
            filter_end=pd.Timestamp("2025-01-01 04:00"),
            filter_contains=[pd.Timestamp("2025-01-01 03:00")],
        )
        assert regions == [slice(2, 4)]

    def test_filter_contains_in_first_excluded_shard_after_end(
        self, small_template_ds: xr.DataTree
    ) -> None:
        """filter_contains in first excluded shard (after filter_end) returns empty."""
        # filter_end=04:00 keeps shards 0,1 (hours 0-3). filter_contains=[05:00] is in shard 2
        regions = _get_regions(
            small_template_ds,
            filter_end=pd.Timestamp("2025-01-01 04:00"),
            filter_contains=[pd.Timestamp("2025-01-01 05:00")],
        )
        assert regions == []

    # --- filter_contains + filter_start interactions ---

    def test_filter_contains_equals_filter_start(
        self, small_template_ds: xr.DataTree
    ) -> None:
        """filter_contains at exactly filter_start is included."""
        # filter_start=04:00 keeps shards 2,3. filter_contains=[04:00] is in shard 2
        regions = _get_regions(
            small_template_ds,
            filter_start=pd.Timestamp("2025-01-01 04:00"),
            filter_contains=[pd.Timestamp("2025-01-01 04:00")],
        )
        assert regions == [slice(4, 6)]

    def test_filter_contains_in_last_excluded_shard_before_start(
        self, small_template_ds: xr.DataTree
    ) -> None:
        """filter_contains in last excluded shard (before filter_start) returns empty."""
        # filter_start=04:00 keeps shards 2,3. filter_contains=[03:00] is in shard 1 (excluded)
        regions = _get_regions(
            small_template_ds,
            filter_start=pd.Timestamp("2025-01-01 04:00"),
            filter_contains=[pd.Timestamp("2025-01-01 03:00")],
        )
        assert regions == []

    def test_filter_contains_in_first_included_shard_at_start(
        self, small_template_ds: xr.DataTree
    ) -> None:
        """filter_contains in first included shard (at filter_start) is included."""
        # filter_start=04:00 keeps shards 2,3. filter_contains=[05:00] is in shard 2
        regions = _get_regions(
            small_template_ds,
            filter_start=pd.Timestamp("2025-01-01 04:00"),
            filter_contains=[pd.Timestamp("2025-01-01 05:00")],
        )
        assert regions == [slice(4, 6)]

    # --- filter_contains with mixed included/excluded timestamps ---

    def test_filter_contains_some_in_range_some_out(
        self, small_template_ds: xr.DataTree
    ) -> None:
        """filter_contains with some timestamps in range and some out keeps only valid."""
        # filter_start=02:00, filter_end=06:00 keeps shards 1,2 (hours 2-5)
        # filter_contains has: 01:00 (shard 0, excluded), 03:00 (shard 1), 06:00 (shard 3, excluded)
        regions = _get_regions(
            small_template_ds,
            filter_start=pd.Timestamp("2025-01-01 02:00"),
            filter_end=pd.Timestamp("2025-01-01 06:00"),
            filter_contains=[
                pd.Timestamp("2025-01-01 01:00"),  # shard 0, before start
                pd.Timestamp("2025-01-01 03:00"),  # shard 1, in range
                pd.Timestamp("2025-01-01 06:00"),  # shard 3, at/after end
            ],
        )
        assert regions == [slice(2, 4)]


class TestSingleShardEdgeCases:
    @pytest.fixture
    def single_shard_ds(self) -> xr.DataTree:
        """Dataset with only 1 shard (2 hours)."""
        ds = xr.Dataset(
            {
                "var0": xr.Variable(
                    data=dask.array.zeros(
                        (2, _LAT_SIZE, _LON_SIZE),
                        dtype=np.float32,
                        chunks=(2, _LAT_SIZE, _LON_SIZE),
                    ),
                    dims=["time", "latitude", "longitude"],
                    encoding={
                        "dtype": "float32",
                        "chunks": (2, _LAT_SIZE, _LON_SIZE),
                        "shards": (2, _LAT_SIZE, _LON_SIZE),
                        "fill_value": np.nan,
                    },
                )
            },
            coords={
                "time": pd.date_range("2025-01-01", freq="h", periods=2),
                "latitude": np.linspace(0, 90, _LAT_SIZE),
                "longitude": np.linspace(0, 140, _LON_SIZE),
            },
            attrs={"dataset_id": "test-single-shard"},
        )
        ds["time"].encoding["fill_value"] = -1
        ds["latitude"].encoding["fill_value"] = np.nan
        ds["longitude"].encoding["fill_value"] = np.nan
        return xr.DataTree.from_dict({"/": ds})

    def test_single_shard_filter_start_keeps(
        self, single_shard_ds: xr.DataTree
    ) -> None:
        """Single shard kept when filter_start matches."""
        regions = _get_regions(
            single_shard_ds, filter_start=pd.Timestamp("2025-01-01 00:00")
        )
        assert regions == [slice(0, 2)]

    def test_single_shard_filter_start_excludes(
        self, single_shard_ds: xr.DataTree
    ) -> None:
        """Single shard excluded when filter_start is after."""
        regions = _get_regions(single_shard_ds, filter_start=pd.Timestamp("2025-01-02"))
        assert regions == []

    def test_single_shard_filter_end_keeps(self, single_shard_ds: xr.DataTree) -> None:
        """Single shard kept when filter_end is after."""
        regions = _get_regions(
            single_shard_ds, filter_end=pd.Timestamp("2025-01-01 01:00")
        )
        assert regions == [slice(0, 2)]

    def test_single_shard_filter_end_excludes(
        self, single_shard_ds: xr.DataTree
    ) -> None:
        """Single shard excluded when filter_end is at or before first coord."""
        regions = _get_regions(
            single_shard_ds, filter_end=pd.Timestamp("2025-01-01 00:00")
        )
        assert regions == []

    def test_single_shard_filter_contains_keeps(
        self, single_shard_ds: xr.DataTree
    ) -> None:
        """Single shard kept when filter_contains matches."""
        regions = _get_regions(
            single_shard_ds, filter_contains=[pd.Timestamp("2025-01-01 01:00")]
        )
        assert regions == [slice(0, 2)]

    def test_single_shard_filter_contains_excludes(
        self, single_shard_ds: xr.DataTree
    ) -> None:
        """Single shard excluded when filter_contains doesn't match."""
        regions = _get_regions(
            single_shard_ds, filter_contains=[pd.Timestamp("2025-01-01 00:30")]
        )
        assert regions == []


def _make_http_status_error(status_code: int) -> httpx.HTTPStatusError:
    return httpx.HTTPStatusError(
        message=f"Client error '{status_code}'",
        request=httpx.Request("GET", "https://example.com/file"),
        response=httpx.Response(status_code),
    )


def _make_requests_http_error(status_code: int) -> requests.exceptions.HTTPError:
    response = requests.Response()
    response.status_code = status_code
    return requests.exceptions.HTTPError(
        f"{status_code} Client Error", response=response
    )


def _make_empty_object_range_error() -> GenericError:
    return GenericError(
        "Generic HTTP error: Server returned non-2xx status code:"
        " 416 Range Not Satisfiable: <Error><Code>InvalidRange</Code>"
        "<ActualObjectSize>0</ActualObjectSize></Error>"
    )


class TestDownloadErrorLogging:
    """Test quiet logging for recent missing files."""

    def _make_job(self, time: pd.Timestamp) -> ExampleRegionJob:
        ds = (
            _create_template_ds(num_vars=1, num_time=48)
            .to_dataset()
            .assign_coords(time=pd.date_range(time, freq="h", periods=48))
        )
        return ExampleRegionJob(
            tmp_store=get_local_tmp_store(),
            template_ds=xr.DataTree.from_dict({"/": ds}),
            data_vars=[ExampleDataVar(name="var0")],
            append_dim="time",
            region=slice(0, 12),
            reformat_job_name="test-job",
        )

    def _download_and_get_log_levels(
        self,
        job: ExampleRegionJob,
        error: Exception,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> list[int]:
        monkeypatch.setattr(
            ExampleRegionJob,
            "download_file",
            lambda self, coord: (_ for _ in ()).throw(error),
        )
        coord = ExampleSourceFileCoords(
            time=pd.Timestamp(job.template_ds.time.values[0])
        )
        with caplog.at_level(
            logging.INFO, logger="reformatters.common.materialized_region_job"
        ):
            job._download_processing_group([coord], ["var0"])
        return [
            r.levelno
            for r in caplog.records
            if r.name == "reformatters.common.materialized_region_job"
            and r.message != "Downloading ['var0'] in 1 files..."
        ]

    def test_recent_misses_reach_sentry_once_per_download_group(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        now = pd.Timestamp.now()
        job = self._make_job(now)
        coords = [
            ExampleSourceFileCoords(time=now - timedelta(hours=i)) for i in range(4)
        ]

        def missing(self: ExampleRegionJob, coord: ExampleSourceFileCoords) -> Path:
            if coord.time == now:
                raise RuntimeError("server error")
            raise FileNotFoundError(f"index-{coord.time.hour}")

        monkeypatch.setattr(ExampleRegionJob, "download_file", missing)
        with caplog.at_level(logging.INFO):
            results = job._download_processing_group(coords, ["var0"])

        assert all(c.status == SourceFileStatus.DownloadFailed for c in results)
        summaries = [r for r in caplog.records if "index-" in r.message]
        assert len(summaries) == 1
        assert summaries[0].levelno == logging.INFO
        assert "roughly 3 " in summaries[0].message
        assert "DownloadFailed=4" in summaries[0].message

    def test_httpx_404_recent_logs_info(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        job = self._make_job(pd.Timestamp.now() - pd.Timedelta(hours=1))
        levels = self._download_and_get_log_levels(
            job, _make_http_status_error(404), monkeypatch, caplog
        )
        assert levels == [logging.INFO]

    def test_httpx_403_recent_logs_info(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        job = self._make_job(pd.Timestamp.now() - pd.Timedelta(hours=1))
        levels = self._download_and_get_log_levels(
            job, _make_http_status_error(403), monkeypatch, caplog
        )
        assert levels == [logging.INFO]

    def test_httpx_500_recent_logs_exception(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        job = self._make_job(pd.Timestamp.now() - pd.Timedelta(hours=1))
        levels = self._download_and_get_log_levels(
            job, _make_http_status_error(500), monkeypatch, caplog
        )
        assert levels == [logging.ERROR]

    def test_httpx_404_old_logs_exception(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        job = self._make_job(pd.Timestamp.now() - pd.Timedelta(days=5))
        levels = self._download_and_get_log_levels(
            job, _make_http_status_error(404), monkeypatch, caplog
        )
        assert levels == [logging.ERROR]

    def test_httpx_404_within_overridden_window_logs_info(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        monkeypatch.setattr(
            ExampleRegionJob, "expected_unavailable_window", timedelta(days=7)
        )
        job = self._make_job(pd.Timestamp.now() - pd.Timedelta(days=5))
        levels = self._download_and_get_log_levels(
            job, _make_http_status_error(404), monkeypatch, caplog
        )
        assert levels == [logging.INFO]

    def test_file_not_found_recent_logs_info(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        job = self._make_job(pd.Timestamp.now() - pd.Timedelta(hours=1))
        levels = self._download_and_get_log_levels(
            job, FileNotFoundError("missing"), monkeypatch, caplog
        )
        assert levels == [logging.INFO]

    def test_recent_missing_file_logs_exception_note_with_error(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        job = self._make_job(pd.Timestamp.now() - pd.Timedelta(hours=1))
        error = FileNotFoundError("missing file")
        note = "Earlier source denied access"
        error.add_note(note)

        levels = self._download_and_get_log_levels(job, error, monkeypatch, caplog)

        assert levels == [logging.INFO]
        assert any(
            "missing file" in message and note in message for message in caplog.messages
        )

    def test_file_not_found_old_logs_exception(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        job = self._make_job(pd.Timestamp.now() - pd.Timedelta(days=5))
        levels = self._download_and_get_log_levels(
            job, FileNotFoundError("missing"), monkeypatch, caplog
        )
        assert levels == [logging.ERROR]

    def test_requests_404_recent_logs_info(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        job = self._make_job(pd.Timestamp.now() - pd.Timedelta(hours=1))
        levels = self._download_and_get_log_levels(
            job, _make_requests_http_error(404), monkeypatch, caplog
        )
        assert levels == [logging.INFO]

    def test_requests_403_recent_logs_info(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        job = self._make_job(pd.Timestamp.now() - pd.Timedelta(hours=1))
        levels = self._download_and_get_log_levels(
            job, _make_requests_http_error(403), monkeypatch, caplog
        )
        assert levels == [logging.INFO]

    def test_requests_500_recent_logs_exception(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        job = self._make_job(pd.Timestamp.now() - pd.Timedelta(hours=1))
        levels = self._download_and_get_log_levels(
            job, _make_requests_http_error(500), monkeypatch, caplog
        )
        assert levels == [logging.ERROR]

    def test_requests_404_old_logs_exception(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        job = self._make_job(pd.Timestamp.now() - pd.Timedelta(days=5))
        levels = self._download_and_get_log_levels(
            job, _make_requests_http_error(404), monkeypatch, caplog
        )
        assert levels == [logging.ERROR]

    def test_obstore_empty_object_range_recent_logs_info(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        job = self._make_job(pd.Timestamp.now() - pd.Timedelta(hours=1))
        levels = self._download_and_get_log_levels(
            job, _make_empty_object_range_error(), monkeypatch, caplog
        )
        assert levels == [logging.INFO]

    def test_obstore_permission_denied_recent_logs_info(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        job = self._make_job(pd.Timestamp.now() - pd.Timedelta(hours=1))
        levels = self._download_and_get_log_levels(
            job, PermissionDeniedError("denied"), monkeypatch, caplog
        )
        assert levels == [logging.INFO]

    def test_obstore_empty_object_range_old_logs_exception(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        job = self._make_job(pd.Timestamp.now() - pd.Timedelta(days=5))
        levels = self._download_and_get_log_levels(
            job, _make_empty_object_range_error(), monkeypatch, caplog
        )
        assert levels == [logging.ERROR]

    def test_obstore_other_generic_error_recent_logs_exception(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        job = self._make_job(pd.Timestamp.now() - pd.Timedelta(hours=1))
        levels = self._download_and_get_log_levels(
            job,
            GenericError("Server returned non-2xx status code: 503 Slow Down"),
            monkeypatch,
            caplog,
        )
        assert levels == [logging.ERROR]


class TestSourceFileResultSerialization:
    """Lock in the JSON wire format for SourceFileResult."""

    def test_timestamp_and_timedelta_roundtrip_via_tagged_dicts(self) -> None:
        original = SourceFileResult(
            status=SourceFileStatus.Succeeded,
            out_loc={
                "init_time": pd.Timestamp("2026-04-15T12:00:00"),
                "lead_time": pd.Timedelta("6h"),
            },
            url="https://example/file",
        )

        payload = json.loads(original.model_dump_json())

        assert payload["out_loc"]["init_time"] == {
            "__t": "ts",
            "v": "2026-04-15T12:00:00",
        }
        assert payload["out_loc"]["lead_time"] == {
            "__t": "td",
            "v": "P0DT6H0M0S",
        }

        restored = SourceFileResult.model_validate_json(original.model_dump_json())
        assert restored == original
        assert isinstance(restored.out_loc["init_time"], pd.Timestamp)
        assert isinstance(restored.out_loc["lead_time"], pd.Timedelta)

    def test_plain_values_pass_through_unchanged(self) -> None:
        original = SourceFileResult(
            status=SourceFileStatus.Succeeded,
            out_loc={
                "ensemble_member": 3,
                "threshold": 0.25,
                "variant": "control",
                "optional": None,
            },
            url="https://example/file",
        )

        payload = json.loads(original.model_dump_json())

        assert payload["out_loc"] == {
            "ensemble_member": 3,
            "threshold": 0.25,
            "variant": "control",
            "optional": None,
        }

        restored = SourceFileResult.model_validate_json(original.model_dump_json())
        assert restored == original


@pytest.mark.parametrize("stage", ["download", "read"])
def test_private_source_authentication_is_fatal(
    stage: str, template_ds: xr.DataTree, monkeypatch: pytest.MonkeyPatch
) -> None:
    var = ExampleDataVar(name="var0")
    job = ExampleRegionJob(
        tmp_store=get_local_tmp_store(),
        template_ds=template_ds,
        data_vars=[var],
        append_dim="time",
        region=slice(0, 12),
        reformat_job_name="test-job",
    )
    coord = ExampleSourceFileCoords(time=pd.Timestamp(template_ds.time.values[0]))
    monkeypatch.setattr(
        ExampleRegionJob,
        "download_file" if stage == "download" else "read_data",
        Mock(side_effect=SourceAccessError("denied")),
    )
    if stage == "download":
        with pytest.raises(SourceAccessError):
            job._download_processing_group([coord], [var.name])
    else:
        with pytest.raises(SourceAccessError):
            job._read_into_data_array(
                template_ds.to_dataset()[var.name].copy(deep=True), var, [coord]
            )
