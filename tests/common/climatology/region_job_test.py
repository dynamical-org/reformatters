"""A small synthetic climatology run through the real materialized backfill."""

import multiprocessing
from collections import defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from multiprocessing.synchronize import Barrier, Lock
from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import Mock

import icechunk
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from icechunk.xarray import to_icechunk
from pydantic import computed_field

from reformatters.common import (
    materialized_region_job as materialized_region_job_module,
)
from reformatters.common import operational, storage, validation
from reformatters.common.climatology import region_job as region_job_module
from reformatters.common.climatology.region_job import (
    ClimatologyRegionJob,
    ClimatologySourceFileCoord,
)
from reformatters.common.climatology.template_config import (
    Baseline,
    ClimatologyDataVar,
    ClimatologyTemplateConfig,
)
from reformatters.common.config_models import (
    ROOT,
    BaseInternalAttrs,
    Coordinate,
    CoordinateAttrs,
    DatasetAttributes,
    DataVar,
    DataVarAttrs,
    Encoding,
)
from reformatters.common.dynamical_dataset import DynamicalDataset
from reformatters.common.kubernetes import BackfillCronJob, CronJob
from reformatters.common.storage import DatasetFormat, StorageConfig
from reformatters.common.template_config import TemplateConfig
from reformatters.common.types import (
    AppendDim,
    ArrayFloat32,
    ArrayND,
    Dim,
    Dims,
    Timedelta,
    Timestamp,
)

LATITUDES = np.array([10.0, 9.0, 8.0])
LONGITUDES = np.array([20.0, 21.0, 22.0, 23.0, 24.0])
HOURS = [0, 6, 12, 18]
DIMS: tuple[Dim, ...] = ("statistic", "day_of_year", "hour", "latitude", "longitude")
NO_CEILING_ABOVE = 1000.0
WINDOW_HALF_WIDTH_DAYS = {
    "temperature": 7,
    "precipitation": 14,
    "ceiling": 7,
    "percent_frozen": 7,
}
UNUSED_END = pd.Timestamp("2000-01-01")


class SourceTemplateConfig(TemplateConfig[DataVar[BaseInternalAttrs]]):
    dims: Dims = {ROOT: ("time", "latitude", "longitude")}
    append_dim: AppendDim = "time"
    append_dim_start: Timestamp = pd.Timestamp("2000-01-01")
    append_dim_frequency: Timedelta = pd.Timedelta("6h")

    @computed_field
    @property
    def dataset_attributes(self) -> DatasetAttributes:
        return DatasetAttributes(
            dataset_id="synthetic-analysis",
            dataset_version="0.1.0",
            name="Synthetic analysis",
            description="Synthetic analysis.",
            attribution="Test.",
            license="CC-BY-4.0",
            spatial_domain="Test",
            spatial_resolution="0.25 degrees (~20km)",
            time_domain="2000 to Present",
            time_resolution="6 hours",
        )

    def dimension_coordinates(self) -> dict[str, Any]:
        return {
            "time": self.append_dim_coordinates(pd.Timestamp("2004-01-01")),
            "latitude": LATITUDES,
            "longitude": LONGITUDES,
        }

    @computed_field
    @property
    def coords(self) -> Sequence[Coordinate]:
        return [
            Coordinate(
                name=name,
                encoding=Encoding(
                    dtype="float64", fill_value=np.nan, chunks=chunks, shards=None
                ),
                attrs=CoordinateAttrs(units=None, statistics_approximate=None),
            )
            for name, chunks in [
                *((dim, 10) for dim in self.dims[ROOT]),
                ("spatial_ref", ()),
            ]
        ]

    @computed_field
    @property
    def data_vars(self) -> Sequence[DataVar[BaseInternalAttrs]]:
        return [
            DataVar(
                name=name,
                encoding=Encoding(
                    dtype="float32", fill_value=np.nan, chunks=(100, 3, 5), shards=None
                ),
                attrs=DataVarAttrs(
                    units="1", long_name=name, short_name=name, step_type="instant"
                ),
                internal_attrs=BaseInternalAttrs(
                    keep_mantissa_bits="no-rounding",
                    source_fill_value=-50 if name == "percent_frozen" else None,
                ),
            )
            for name in WINDOW_HALF_WIDTH_DAYS
        ]


class SyntheticTemplateConfig(ClimatologyTemplateConfig):
    path: Path

    source_template_config: ClassVar[TemplateConfig[Any]] = SourceTemplateConfig()
    encoding: ClassVar[Encoding] = Encoding(
        dtype="float32",
        fill_value=np.nan,
        chunks=(1, 61, 4, 2, 3),
        shards=(3, 366, 4, 2, 3),
    )
    long_tailed_vars: ClassVar[frozenset[str]] = frozenset({"precipitation"})
    not_applicable_above: ClassVar[Mapping[str, float]] = {"ceiling": NO_CEILING_ABOVE}
    conditional_comments: ClassVar[Mapping[str, str]] = {
        "ceiling": "Covers only times with a ceiling.",
        "percent_frozen": "Covers only times with precipitation.",
    }

    @computed_field
    @property
    def dataset_attributes(self) -> DatasetAttributes:
        source = self.source_template_config.dataset_attributes
        return source.model_copy(update={"dataset_id": "synthetic-climatology"})

    def template_path(self) -> Path:
        return self.path


class SyntheticRegionJob(ClimatologyRegionJob):
    split_dims: ClassVar[Mapping[Dim, int]] = {"latitude": 2, "longitude": 3}
    source_path: ClassVar[Path]

    def source_storage(self) -> icechunk.Storage:
        return icechunk.local_filesystem_storage(str(self.source_path))


class SyntheticDataset(
    DynamicalDataset[ClimatologyDataVar, ClimatologySourceFileCoord]
):
    template_config: SyntheticTemplateConfig
    region_job_class: type[SyntheticRegionJob] = SyntheticRegionJob

    def operational_kubernetes_resources(self, image_tag: str) -> Sequence[CronJob]:
        return [
            BackfillCronJob(
                name=f"{self.dataset_id}-backfill",
                image=image_tag,
                dataset_id=self.dataset_id,
                pod_active_deadline=timedelta(hours=1),
                cpu="1",
                memory="1G",
                shared_memory="1G",
                ephemeral_storage="1G",
                secret_names=[],
            )
        ]

    def validators(self) -> Sequence[validation.Validator]:
        return (
            validation.CheckRecentNans(
                append_dim_window=4,
                include_vars=[
                    var.path
                    for var in self.template_config.data_vars
                    if var.name in ("temperature", "precipitation")
                ],
            ),
        )


def _source_ds() -> xr.Dataset:
    source_config = SourceTemplateConfig()
    coords = source_config.dimension_coordinates()
    times = coords["time"]
    shape = (len(times), len(LATITUDES), len(LONGITUDES))
    rng = np.random.default_rng(0)

    def values() -> ArrayFloat32:
        seasonal = 10 * np.sin(2 * np.pi * times.day_of_year.to_numpy() / 365)
        cells = 100 * np.arange(15).reshape(shape[1:])
        noise = rng.gamma(2, 3, size=shape)
        return (seasonal[:, np.newaxis, np.newaxis] + cells + noise).astype(np.float32)

    data = {name: values() for name in WINDOW_HALF_WIDTH_DAYS}
    # Some cells always, never or sometimes have a ceiling
    data["ceiling"] = np.where(
        rng.random(shape) < np.linspace(0, 1, 15).reshape(shape[1:]),
        np.float32(NO_CEILING_ABOVE + 1),
        data["ceiling"] % 900,
    ).astype(np.float32)
    for name in ("temperature", "precipitation", "ceiling"):
        missing = rng.choice(len(times), size=40, replace=False)
        data[name][missing] = np.nan
    data["percent_frozen"][rng.random(shape) < 0.7] = np.nan
    data["percent_frozen"][:, 2, 4] = np.nan

    return xr.Dataset(
        {name: (source_config.dims[ROOT], array) for name, array in data.items()},
        coords=coords,
        attrs={"dataset_id": source_config.dataset_id},
    )


def _write_source(
    ds: xr.Dataset, path: Path, encoding: Mapping[str, Any] | None = None
) -> str:
    """Publish `ds` and point region jobs at it. Returns its snapshot id."""
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(path)))
    session = repo.writable_session("main")
    to_icechunk(ds, session, encoding=encoding)
    SyntheticRegionJob.source_path = path
    return session.commit("Source")


def _baseline(
    start_year: int,
    end_year: int,
    snapshot_id: str,
    var_names: Sequence[str] = tuple(WINDOW_HALF_WIDTH_DAYS),
) -> Baseline:
    return Baseline(
        start_year=start_year,
        end_year=end_year,
        source_snapshot_id=snapshot_id,
        var_names=tuple(var_names),
    )


def _dataset(tmp_path: Path, *baselines: Baseline) -> SyntheticDataset:
    dataset = SyntheticDataset(
        template_config=SyntheticTemplateConfig(
            dims={ROOT: DIMS, **{baseline.group: DIMS for baseline in baselines}},
            baselines=baselines,
            path=tmp_path / "templates/latest.zarr",
        ),
        primary_storage_config=StorageConfig(
            base_path="unused", format=DatasetFormat.ICECHUNK
        ),
    )
    dataset.update_template()
    return dataset


@pytest.fixture(autouse=True)
def _thread_pool_shard_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Avoid the cost of spawning processes to write shards."""
    monkeypatch.setattr(
        materialized_region_job_module, "ProcessPoolExecutor", ThreadPoolExecutor
    )


def _expected_bucket(
    source: xr.DataArray, day_of_year: int, hour: int
) -> tuple[ArrayND[np.float64], int]:
    """Every statistic (statistic, latitude, longitude) and the count of one bucket,
    one cell at a time."""
    name = str(source.name)
    # Day 366 copies day 365
    target_day = min(day_of_year, 365)
    times = source.indexes["time"]
    days_apart = np.abs(times.day_of_year.to_numpy() - target_day)
    days_apart = np.minimum(days_apart, 365 - days_apart)
    pooled = source.values[
        (times.hour == hour) & (days_apart <= WINDOW_HALF_WIDTH_DAYS[name])
    ].astype(np.float64)
    if name != "percent_frozen":
        pooled = pooled[~np.isnan(pooled).all(axis=(1, 2))]

    expected = np.full((9, len(LATITUDES), len(LONGITUDES)), np.nan)
    for i, j in np.ndindex(expected.shape[1:]):
        samples = pooled[:, i, j]
        samples = samples[~np.isnan(samples)]
        if name == "ceiling":
            samples = samples[samples <= NO_CEILING_ABOVE]
        if len(samples) > 0:
            expected[:, i, j] = [
                samples.mean(),
                samples.std(),
                *np.percentile(samples, [50, 1, 10, 25, 75, 90, 99]),
            ]
    return expected, len(pooled)


def _assert_climatology(
    dataset: SyntheticDataset, baseline: Baseline, source: xr.Dataset
) -> None:
    ds = xr.open_zarr(
        dataset.store_factory.primary_store(), group=baseline.group, chunks=None
    ).load()
    assert ds.attrs["source_snapshot_id"] == baseline.source_snapshot_id
    source = source.sel(time=slice(str(baseline.start_year), str(baseline.end_year)))
    for name in WINDOW_HALF_WIDTH_DAYS:
        for day_of_year in (1, 8, 59, 60, 200, 359, 365, 366):
            for hour in HOURS:
                bucket = ds[name].sel(day_of_year=day_of_year, hour=hour)
                expected, expected_count = _expected_bucket(
                    source[name], day_of_year, hour
                )
                # Equal to float32 precision
                np.testing.assert_allclose(bucket.values, expected, rtol=2e-7)
                assert bucket[f"{name}_count"].item() == expected_count
        assert ds[f"{name}_count"].notnull().all()


def _run_worker(
    dataset: SyntheticDataset,
    worker_index: int,
    workers_total: int,
    source_path: Path,
    base_path: Path,
    all_written: Barrier,
    commit_lock: Lock,
) -> None:
    commit = storage.commit_if_icechunk
    process_worker_jobs = SyntheticRegionJob.process_worker_jobs

    # Every worker holds uncommitted writes before any commits, so later commits must
    # rebase. The lock is needed because Icechunk's local filesystem storage, unlike
    # an object store, does not support simultaneous commits.
    def commit_after_all_written(*args: Any, **kwargs: Any) -> None:  # noqa: ANN401
        all_written.wait(timeout=120)
        with commit_lock:
            commit(*args, **kwargs)

    def process_with_overlapping_commits(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setattr(storage, "commit_if_icechunk", commit_after_all_written)
            return process_worker_jobs(*args, **kwargs)

    SyntheticRegionJob.source_path = source_path
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(storage, "_LOCAL_ZARR_STORE_BASE_PATH", base_path)
        monkeypatch.setattr(
            SyntheticRegionJob, "process_worker_jobs", process_with_overlapping_commits
        )
        monkeypatch.setattr(
            materialized_region_job_module, "ProcessPoolExecutor", ThreadPoolExecutor
        )
        dataset.backfill(
            UNUSED_END,
            "concurrent",
            worker_index=worker_index,
            workers_total=workers_total,
        )


def _backfill_with_concurrent_workers(
    dataset: SyntheticDataset, workers_total: int
) -> None:
    all_written = multiprocessing.Barrier(workers_total)
    commit_lock = multiprocessing.Lock()
    workers = [
        multiprocessing.Process(
            target=_run_worker,
            args=(
                dataset,
                i,
                workers_total,
                SyntheticRegionJob.source_path,
                storage._LOCAL_ZARR_STORE_BASE_PATH,
                all_written,
                commit_lock,
            ),
        )
        for i in range(workers_total)
    ]
    try:
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=300)
        assert [worker.exitcode for worker in workers] == [0] * workers_total
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join()


def _main_snapshot_id(dataset: SyntheticDataset) -> str:
    [(_, repo)] = dataset.store_factory.icechunk_repos(sort="primary-first")
    return repo.lookup_branch("main")


@pytest.mark.slow
def test_backfill_then_add_second_baseline(tmp_path: Path) -> None:
    source = _source_ds()
    snapshot_id = _write_source(source, tmp_path / "source.icechunk")
    first = _baseline(2000, 2001, snapshot_id)
    second = _baseline(2002, 2003, snapshot_id)

    dataset = _dataset(tmp_path, first)
    _backfill_with_concurrent_workers(dataset, workers_total=3)
    _assert_climatology(dataset, first, source)

    before = _main_snapshot_id(dataset)
    dataset = _dataset(tmp_path, first, second)
    dataset.backfill(
        UNUSED_END,
        "second",
        worker_index=0,
        workers_total=1,
        overwrite_chunks=True,
        overwrite_metadata=True,
        filter_variable_names=[f"{second.group}/{name}" for name in second.var_names],
    )
    _assert_climatology(dataset, second, source)
    _assert_climatology(dataset, first, source)

    [(_, repo)] = dataset.store_factory.icechunk_repos(sort="primary-first")
    diff = repo.diff(from_snapshot_id=before, to_branch="main")
    for name in first.var_names:
        for array in (name, f"{name}_count"):
            assert f"/{second.group}/{array}" in diff.updated_chunks
            assert f"/{first.group}/{array}" not in diff.updated_chunks

    dataset.validate_dataset("validate")


def _backfill_locally(dataset: SyntheticDataset) -> None:
    dataset.backfill(UNUSED_END, "local", worker_index=0, workers_total=1)


def test_download_reads_each_source_shard_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _source_ds()
    snapshot_id = _write_source(
        source,
        tmp_path / "source.icechunk",
        encoding={"temperature": {"chunks": (50, 3, 5), "shards": (100, 3, 5)}},
    )
    # The first label of 2001 is 64 steps into a source shard
    dataset = _dataset(tmp_path, _baseline(2001, 2003, snapshot_id, ["temperature"]))
    [job, *_] = SyntheticRegionJob.get_jobs(
        tmp_store=tmp_path / "tmp.zarr",
        template_ds=dataset.template_config.get_template(UNUSED_END),
        append_dim=dataset.template_config.append_dim,
        all_data_vars=dataset.template_config.data_vars,
        reformat_job_name="test",
    )
    [coord] = job.generate_source_file_coords(xr.Dataset(), job.data_vars)
    monkeypatch.setattr(region_job_module, "DOWNLOAD_DIR", tmp_path)
    reads: dict[str, list[Any]] = defaultdict(list)
    get = icechunk.IcechunkStore.get

    async def recording_get(
        self: icechunk.IcechunkStore,
        key: str,
        prototype: Any,  # noqa: ANN401
        byte_range: Any = None,  # noqa: ANN401
    ) -> Any:  # noqa: ANN401
        if key.startswith("temperature/c/"):
            reads[key].append(byte_range)
        return await get(self, key, prototype, byte_range)

    monkeypatch.setattr(icechunk.IcechunkStore, "get", recording_get)

    path = job.download_file(coord)

    shards = [f"temperature/c/{i}/0/0" for i in range(14, 59)]
    assert set(reads) == set(shards)
    # The baseline covers only part of the first and last shards
    whole_shard_read = [None]
    assert all(reads[shard] == whole_shard_read for shard in shards[1:-1])
    expected = source["temperature"].sel(time=slice("2001", "2003"))[:, :2, :3]
    with np.load(path) as downloaded:
        np.testing.assert_array_equal(downloaded["values"], expected)


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("missing_source", "repository doesn't exist"),
        ("missing_year", "Source time labels do not match"),
        ("partly_nan_time", "partly NaN"),
    ],
)
def test_source_error_fails_the_job_and_publishes_nothing(
    failure: str, message: str, tmp_path: Path
) -> None:
    source = _source_ds()
    if failure == "partly_nan_time":
        source["temperature"][100, 0, 0] = np.nan
    snapshot_id = _write_source(source, tmp_path / "source.icechunk")
    if failure == "missing_source":
        SyntheticRegionJob.source_path = tmp_path / "absent.icechunk"
    end_year = 2004 if failure == "missing_year" else 2003  # The source ends in 2003
    dataset = _dataset(tmp_path, _baseline(2000, end_year, snapshot_id))

    with pytest.raises(
        (icechunk.IcechunkError, ValueError, AssertionError), match=message
    ):
        _backfill_locally(dataset)

    assert dataset._open_existing_store() is None


@pytest.mark.parametrize("overwrite_chunks", [True, False])
def test_overwrite_rejects_a_changed_source_snapshot(
    overwrite_chunks: bool, tmp_path: Path
) -> None:
    source = _source_ds()
    first_snapshot_id = _write_source(source, tmp_path / "source.icechunk")
    repo = icechunk.Repository.open(
        icechunk.local_filesystem_storage(str(tmp_path / "source.icechunk"))
    )
    session = repo.writable_session("main")
    to_icechunk(source + 1, session, mode="w")
    second_snapshot_id = session.commit("Corrected source")
    names = ["temperature", "precipitation"]
    _backfill_locally(
        _dataset(tmp_path, _baseline(2000, 2001, first_snapshot_id, names))
    )
    dataset = _dataset(tmp_path, _baseline(2000, 2001, second_snapshot_id, names))
    before = _main_snapshot_id(dataset)

    with pytest.raises(ValueError, match="source_snapshot_id"):
        dataset.backfill(
            UNUSED_END,
            "changed",
            worker_index=0,
            workers_total=1,
            overwrite_chunks=overwrite_chunks,
            overwrite_metadata=True,
            filter_variable_names=["2000-2001/temperature"],
        )

    assert _main_snapshot_id(dataset) == before


def test_validate_fails_when_the_job_writing_counts_never_ran(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot_id = _write_source(_source_ds(), tmp_path / "source.icechunk")
    dataset = _dataset(
        tmp_path, _baseline(2000, 2001, snapshot_id, var_names=["temperature"])
    )
    get_jobs = SyntheticRegionJob.get_jobs
    monkeypatch.setattr(
        SyntheticRegionJob, "get_jobs", lambda **kwargs: get_jobs(**kwargs)[1:]
    )
    _backfill_locally(dataset)
    ds = xr.open_zarr(
        dataset.store_factory.primary_store(), group="2000-2001", chunks=None
    )
    assert ds["temperature_count"].isnull().all()
    monitor = Mock()
    operational.register_run_monitor(monitor)

    with pytest.raises(
        validation.OperationalValidationError, match="2000-2001/temperature"
    ):
        dataset.validate_dataset("validate")

    monitor.assert_not_called()
