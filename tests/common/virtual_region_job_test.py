"""Tests for VirtualRegionJob and the virtual fork in _process_region_jobs.

The synthetic dataset below stores its "GRIB messages" as raw little-endian
float64 blocks in a local file and points virtual refs at byte ranges within it,
using a local-filesystem virtual chunk container. The data var uses zarr's
default BytesCodec (no GribberishCodec), so a real value read-back round-trip
catches bad chunk keys *and* bad byte ranges without needing real GRIB. A
separate test pins that a GribberishCodec serializer threads through dimension
expansion without the decode-only codec ever being invoked.
"""

import asyncio
import json
import time
from collections.abc import Iterator, Mapping, Sequence
from datetime import timedelta
from itertools import batched, count
from pathlib import Path
from typing import Any, ClassVar, Literal, cast
from unittest.mock import DEFAULT, Mock

import dask.array
import icechunk
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr
from gribberish.zarr import GribberishCodec
from obstore.exceptions import PermissionDeniedError
from pydantic import ValidationError, computed_field
from zarr.core.buffer import default_buffer_prototype
from zarr.core.metadata import ArrayV3Metadata

from reformatters.common import template_utils, validation
from reformatters.common.config_models import (
    ROOT,
    BaseInternalAttrs,
    DataVar,
    DataVarAttrs,
    Encoding,
)
from reformatters.common.download import SourceAccessError, source_access
from reformatters.common.dynamical_dataset import DynamicalDataset
from reformatters.common.iterating import get_worker_jobs, item
from reformatters.common.kubernetes import CronJob, ReformatCronJob
from reformatters.common.region_job import (
    CoordinateValue,
    SourceFileCoord,
)
from reformatters.common.storage import (
    DatasetFormat,
    IcechunkVirtualConfig,
    StorageConfig,
    StoreFactory,
    _repository_config_and_credentials,
    manifest_append_dim_split,
)
from reformatters.common.template_config import TemplateConfig
from reformatters.common.types import AppendDim, Dim, Dims, Timedelta, Timestamp
from reformatters.common.virtual_region_job import (
    VirtualRef,
    VirtualRegionJob,
    _exists_many,
)

pytestmark = pytest.mark.slow

N_LAT = 2
N_LON = 3
LEAD_TIMES = pd.timedelta_range("0h", periods=2, freq="6h")
N_LEADS = len(LEAD_TIMES)
BLOCK_NBYTES = N_LAT * N_LON * 8  # one float64 message
APPEND_DIM_START = pd.Timestamp("2024-01-01")
APPEND_DIM_FREQ = pd.Timedelta("6h")
DATASET_ID = "test-virtual-dataset"


def _block_values(init_idx: int, lead_idx: int) -> np.ndarray:
    """Deterministic per-message values; distinct per (init, lead)."""
    base = 1000.0 * init_idx + 10.0 * lead_idx
    return (base + np.arange(N_LAT * N_LON)).reshape(N_LAT, N_LON).astype("<f8")


def _message_offset_length(init_idx: int, lead_idx: int) -> tuple[int, int]:
    order = init_idx * N_LEADS + lead_idx
    return order * BLOCK_NBYTES, BLOCK_NBYTES


def _write_messages_file(path: Path, n_inits: int) -> None:
    blocks = [
        _block_values(init_idx, lead_idx).tobytes()
        for init_idx in range(n_inits)
        for lead_idx in range(N_LEADS)
    ]
    path.write_bytes(b"".join(blocks))


def _create_template_ds(
    n_inits: int,
    *,
    serializer: dict[str, Any] | None = None,
    chunks: tuple[int, ...] = (1, 1, N_LAT, N_LON),
    fill_value: float = np.nan,
) -> xr.DataTree:
    """Forecast-shaped virtual template (no shards; one chunk per message)."""
    init_times = pd.date_range(APPEND_DIM_START, periods=n_inits, freq=APPEND_DIM_FREQ)
    encoding: dict[str, Any] = {
        "dtype": "float64",
        "chunks": chunks,
        "fill_value": fill_value,
        "compressors": None,
        "filters": None,
    }
    # Like assign_var_metadata: the CF fill value a reader masks on, alongside zarr's.
    encoding["_FillValue"] = fill_value
    if serializer is not None:
        encoding["serializer"] = serializer
    ds = xr.Dataset(
        {
            "temperature_2m": xr.Variable(
                ("init_time", "lead_time", "latitude", "longitude"),
                dask.array.full(
                    (n_inits, N_LEADS, N_LAT, N_LON),
                    np.nan,
                    dtype="float64",
                    chunks=-1,
                ),
                encoding=encoding,
            )
        },
        coords={
            "init_time": ("init_time", init_times),
            "lead_time": ("lead_time", LEAD_TIMES),
            "latitude": ("latitude", np.arange(N_LAT, dtype="float64")),
            "longitude": ("longitude", np.arange(N_LON, dtype="float64")),
            "valid_time": (
                ("init_time", "lead_time"),
                init_times.values[:, None] + LEAD_TIMES.values[None, :],
            ),
            # Like prod spatial_ref: value equals fill_value, so any writer using
            # write_empty_chunks=False deletes the chunk instead of writing it.
            "spatial_ref": ((), np.int64(0)),
        },
        attrs={"dataset_id": DATASET_ID, "dataset_version": "v1.0"},
    )
    # Explicit time encodings so dimension-appends re-encode consistently.
    time_encoding = {
        "dtype": "int64",
        "fill_value": -1,
        "units": "seconds since 1970-01-01 00:00:00",
        "calendar": "proleptic_gregorian",
    }
    # Fixed append-dim coord chunk sizes (like prod) so growth never changes the
    # chunk grid and a metadata refresh render is byte-identical to the store.
    ds["init_time"].encoding.update({**time_encoding, "chunks": (8,)})
    ds["valid_time"].encoding.update({**time_encoding, "chunks": (8, N_LEADS)})
    ds["lead_time"].encoding.update(
        {"dtype": "int64", "fill_value": -1, "units": "seconds"}
    )
    ds["latitude"].encoding["fill_value"] = np.nan
    ds["longitude"].encoding["fill_value"] = np.nan
    ds["spatial_ref"].encoding.update({"dtype": "int64", "fill_value": 0})
    return xr.DataTree.from_dict({"/": ds})


# --- synthetic virtual forecast dataset ---


class VirtualTestDataVar(DataVar[BaseInternalAttrs]):
    encoding: Encoding = Encoding(
        dtype="float64",
        fill_value=np.nan,
        chunks=(1, 1, N_LAT, N_LON),  # one chunk per (init, lead) message
        shards=None,
        compressors=(),
        filters=None,
    )
    attrs: DataVarAttrs = DataVarAttrs(
        units="K",
        long_name="Temperature 2m",
        short_name="2t",
        step_type="instant",
    )
    internal_attrs: BaseInternalAttrs = BaseInternalAttrs(
        keep_mantissa_bits="no-rounding"
    )


class VirtualTestSourceFileCoord(SourceFileCoord):
    init_time: Timestamp
    lead_time: Timedelta

    def get_url(self) -> str:
        return VirtualTestRegionJob.messages_url


class VirtualTestRegionJob(
    VirtualRegionJob[VirtualTestDataVar, VirtualTestSourceFileCoord]
):
    # Set per test by _make_dataset; the generator points every ref at this file.
    messages_url: ClassVar[str] = ""
    # Whole files per yielded batch during backfill (operational yields 1 at a time).
    backfill_batch_files: ClassVar[int] = 2
    operational_update_window: ClassVar[Timedelta] = pd.Timedelta("24h")

    def generate_source_file_coords(
        self,
        processing_region_ds: xr.Dataset,
        data_var_group: Sequence[VirtualTestDataVar],  # noqa: ARG002
    ) -> Sequence[VirtualTestSourceFileCoord]:
        return [
            VirtualTestSourceFileCoord(
                init_time=pd.Timestamp(init_time), lead_time=lead
            )
            for init_time in processing_region_ds["init_time"].values
            for lead in LEAD_TIMES
        ]

    def process_virtual_refs(
        self,
        remaining: Sequence[VirtualTestSourceFileCoord],
    ) -> Iterator[Sequence[tuple[VirtualTestSourceFileCoord, Sequence[VirtualRef]]]]:
        data_var = self.data_vars[0]
        template_root = self.template_ds.to_dataset()
        init_index = template_root.get_index("init_time")
        lead_index = template_root.get_index("lead_time")
        for group in batched(remaining, self.backfill_batch_files, strict=False):
            batch: list[tuple[VirtualTestSourceFileCoord, Sequence[VirtualRef]]] = []
            for coord in group:
                init_idx = int(init_index.get_indexer(pd.Index([coord.init_time]))[0])
                lead_idx = int(lead_index.get_indexer(pd.Index([coord.lead_time]))[0])
                offset, length = _message_offset_length(init_idx, lead_idx)
                ref = VirtualRef(
                    data_var=data_var,
                    out_loc=coord.out_loc(),
                    location=self.messages_url,
                    offset=offset,
                    length=length,
                )
                batch.append((coord, [ref]))
            yield batch


class VirtualTestTemplateConfig(TemplateConfig[VirtualTestDataVar]):
    dims: Dims = {ROOT: ("init_time", "lead_time", "latitude", "longitude")}
    append_dim: AppendDim = "init_time"
    append_dim_start: Timestamp = APPEND_DIM_START
    append_dim_frequency: Timedelta = APPEND_DIM_FREQ

    @computed_field
    @property
    def dataset_id(self) -> str:
        return DATASET_ID

    @computed_field
    @property
    def version(self) -> str:
        return "v1.0"

    @computed_field
    @property
    def data_vars(self) -> Sequence[VirtualTestDataVar]:
        return [VirtualTestDataVar(name="temperature_2m")]


class VirtualTestDataset(
    DynamicalDataset[VirtualTestDataVar, VirtualTestSourceFileCoord]
):
    template_config: VirtualTestTemplateConfig = VirtualTestTemplateConfig()
    region_job_class: type[VirtualTestRegionJob] = VirtualTestRegionJob

    def operational_kubernetes_resources(self, image_tag: str) -> Sequence[CronJob]:
        return [
            ReformatCronJob(
                name=f"{self.dataset_id}-update",
                schedule="0 0 * * *",
                pod_active_deadline=timedelta(minutes=5),
                image=image_tag,
                dataset_id=self.dataset_id,
                cpu="1",
                memory="1G",
                shared_memory="1G",
                ephemeral_storage="1G",
                secret_names=self.store_factory.k8s_secret_names(),
            ),
        ]

    def validators(self) -> Sequence[validation.Validator]:
        return ()


def _make_dataset(tmp_path: Path, *, n_inits: int = 4) -> VirtualTestDataset:
    """Build the dataset, write the messages file, and point the region job at it.

    The virtual chunk container is a local-filesystem store rooted at tmp_path;
    refs point at tmp_path/messages.bin.
    """
    messages_path = tmp_path / "messages.bin"
    _write_messages_file(messages_path, n_inits=max(n_inits, 4))
    VirtualTestRegionJob.messages_url = f"file://{messages_path}"
    VirtualTestRegionJob.backfill_batch_files = 2

    container = icechunk.VirtualChunkContainer(
        f"file://{tmp_path}/", icechunk.local_filesystem_store(str(tmp_path))
    )
    return VirtualTestDataset(
        primary_storage_config=StorageConfig(
            base_path=str(tmp_path), format=DatasetFormat.ICECHUNK
        ),
        icechunk_virtual_config=IcechunkVirtualConfig(
            containers=(container,),
            manifest_split=manifest_append_dim_split(split_size=2, dim="init_time"),
        ),
    )


def _make_region_job(
    template_ds: xr.DataTree,
    *,
    region: slice,
    processing_mode: Literal["backfill", "update"] = "backfill",
) -> VirtualTestRegionJob:
    return VirtualTestRegionJob(
        tmp_store=Path("unused-tmp.zarr"),
        template_ds=template_ds,
        data_vars=[VirtualTestDataVar(name="temperature_2m")],
        append_dim="init_time",
        region=region,
        reformat_job_name="test",
        processing_mode=processing_mode,
    )


def _primary_repo(factory: StoreFactory) -> icechunk.Repository:
    return factory.icechunk_repos(sort="primary-first")[0][1]


def _snapshot_count(repo: icechunk.Repository, branch: str = "main") -> int:
    return sum(1 for _ in repo.ancestry(branch=branch))


def _main_store_bytes(factory: StoreFactory, key: str) -> bytes | None:
    store = _primary_repo(factory).readonly_session("main").store
    buffer = asyncio.run(store.get(key, prototype=default_buffer_prototype()))
    return None if buffer is None else bytes(buffer.to_bytes())


def _process_virtual(
    job: VirtualTestRegionJob,
    primary_repo: icechunk.Repository,
    replica_repos: Sequence[icechunk.Repository] = (),
    branch: str = "main",
) -> None:
    """Gather remaining coords (as process_worker_jobs does), then drive the write loop."""
    readonly = primary_repo.readonly_session(branch).store
    remaining = job.filter_already_present(job.source_file_coords(), readonly)
    job.process_virtual(primary_repo, list(replica_repos), branch, remaining)


def _assert_store_values(store: object, n_inits: int) -> None:
    result = xr.open_zarr(store, decode_timedelta=True)
    assert result.sizes["init_time"] == n_inits
    for init_idx in range(n_inits):
        for lead_idx in range(N_LEADS):
            np.testing.assert_array_equal(
                result["temperature_2m"]
                .isel(init_time=init_idx, lead_time=lead_idx)
                .values,
                _block_values(init_idx, lead_idx),
            )


def _assert_all_values(dataset: VirtualTestDataset, n_inits: int) -> None:
    _assert_store_values(dataset.store_factory.primary_store(), n_inits)


def _make_replica_repo(
    tmp_path: Path, dataset: VirtualTestDataset
) -> icechunk.Repository:
    """An independent icechunk repo (the test harness collapses a dataset's own
    primary+replica to one path) registered with the same virtual container."""
    repo_config, credentials = _repository_config_and_credentials(
        dataset.icechunk_virtual_config
    )
    return icechunk.Repository.create(
        icechunk.local_filesystem_storage(str(tmp_path / "replica.icechunk")),
        config=repo_config,
        authorize_virtual_chunk_access=credentials,
    )


@pytest.fixture
def virtual_memory_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> icechunk.Repository:
    dataset = _make_dataset(tmp_path)
    repo_config, credentials = _repository_config_and_credentials(
        dataset.icechunk_virtual_config
    )
    repo = icechunk.Repository.create(
        icechunk.in_memory_storage(),
        config=repo_config,
        authorize_virtual_chunk_access=credentials,
    )
    template_utils.write_metadata(
        _create_template_ds(0),
        repo.writable_session("main").store,
        mode="w-",
        consolidated=False,
    )
    monkeypatch.setattr(
        "reformatters.common.retry.exponential_backoff_time", lambda attempt: 0.0
    )
    return repo


def test_transient_session_open_failure_commits_batch_once_without_logging_an_exception(
    virtual_memory_repo: icechunk.Repository,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    repo = virtual_memory_repo
    job = _make_region_job(
        _create_template_ds(1), region=slice(0, 1), processing_mode="update"
    )
    before = _snapshot_count(repo)
    open_session = Mock(
        wraps=repo.writable_session,
        side_effect=[icechunk.StorageError("repo read failed"), DEFAULT],
    )
    monkeypatch.setattr(repo, "writable_session", open_session)

    _process_virtual(job, repo)

    assert _snapshot_count(repo) == before + 1
    _assert_store_values(repo.readonly_session("main").store, n_inits=1)
    assert not any(record.exc_info for record in caplog.records)


def test_persistent_session_open_failure_reaches_caller_after_retries(
    virtual_memory_repo: icechunk.Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = virtual_memory_repo
    job = _make_region_job(
        _create_template_ds(1), region=slice(0, 1), processing_mode="update"
    )
    open_session = Mock(side_effect=icechunk.StorageError("repo read failed"))
    monkeypatch.setattr(repo, "writable_session", open_session)

    with pytest.raises(icechunk.StorageError):
        _process_virtual(job, repo)
    assert open_session.call_count == 2


def _queue_stale_sessions(
    monkeypatch: pytest.MonkeyPatch,
    repo: icechunk.Repository,
    stale_sessions: Sequence[icechunk.Session],
) -> list[icechunk.Session]:
    writable_session = repo.writable_session
    queued = iter(stale_sessions)
    opened: list[icechunk.Session] = []

    def open_session(branch: str) -> icechunk.Session:
        session = next(queued, None)
        if session is None:
            session = writable_session(branch)
        opened.append(session)
        return session

    monkeypatch.setattr(repo, "writable_session", open_session)
    return opened


@pytest.mark.parametrize("stale_count", [0, 1, 3])
def test_overlapping_same_file_skips_complete_file_after_conflicts(
    virtual_memory_repo: icechunk.Repository,
    monkeypatch: pytest.MonkeyPatch,
    stale_count: int,
) -> None:
    repo = virtual_memory_repo
    job = _make_region_job(_create_template_ds(1), region=slice(0, 1))
    coords = job.source_file_coords()
    refs = [
        ref
        for _, file_refs in next(job.process_virtual_refs(coords))
        for ref in file_refs
    ]
    batch = [(coords[0], refs)]
    monkeypatch.setattr(
        VirtualTestRegionJob,
        "process_virtual_refs",
        lambda self, remaining: iter([batch]),
    )
    stale_sessions = [repo.writable_session("main") for _ in range(stale_count)]
    job.process_virtual(repo, [], "main", coords)
    after_winner = _snapshot_count(repo)
    opened = _queue_stale_sessions(monkeypatch, repo, stale_sessions)

    job.process_virtual(repo, [], "main", coords)

    assert len(opened) == stale_count + 1
    assert _snapshot_count(repo) == after_winner
    _assert_store_values(repo.readonly_session("main").store, n_inits=1)


def test_conflict_retry_filters_complete_files_from_mixed_batch(
    virtual_memory_repo: icechunk.Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = virtual_memory_repo
    job = _make_region_job(_create_template_ds(2), region=slice(0, 2))
    coords = job.source_file_coords()
    files = [
        (batch[0][0], [ref for _, refs in batch for ref in refs])
        for batch in job.process_virtual_refs(coords)
    ]
    stale = repo.writable_session("main")
    winner = repo.writable_session("main")
    job.sync_dims_to([winner.store], 1)
    job._emit_refs(
        [winner.store],
        [ref._replace(offset=BLOCK_NBYTES) for ref in files[0][1]],
    )
    winner.commit("concurrent whole file with corrected refs")
    before = _snapshot_count(repo)
    opened = _queue_stale_sessions(monkeypatch, repo, [stale])
    monkeypatch.setattr(
        VirtualTestRegionJob,
        "process_virtual_refs",
        lambda self, remaining: iter([files]),
    )

    job.process_virtual(repo, [], "main", [coord for coord, _ in files])

    assert len(opened) == 2
    assert _snapshot_count(repo) == before + 1
    result = xr.open_zarr(repo.readonly_session("main").store, decode_timedelta=True)
    assert result.sizes["init_time"] == 2
    for lead_idx in range(N_LEADS):
        np.testing.assert_array_equal(
            result.temperature_2m.isel(init_time=0, lead_time=lead_idx),
            _block_values(0, 1),
        )
        np.testing.assert_array_equal(
            result.temperature_2m.isel(init_time=1, lead_time=lead_idx),
            _block_values(1, lead_idx),
        )


@pytest.mark.parametrize(("winner_init", "retrying_init"), [(1, 0), (0, 1)])
def test_conflicting_growth_recomputes_extent_from_fresh_session(
    virtual_memory_repo: icechunk.Repository,
    monkeypatch: pytest.MonkeyPatch,
    winner_init: int,
    retrying_init: int,
) -> None:
    repo = virtual_memory_repo
    template = _create_template_ds(2)
    before = _snapshot_count(repo)
    stale = repo.writable_session("main")
    winner = _make_region_job(template, region=slice(winner_init, winner_init + 1))
    _process_virtual(winner, repo)
    opened = _queue_stale_sessions(monkeypatch, repo, [stale])
    retrying = _make_region_job(
        _create_template_ds(retrying_init + 1),
        region=slice(retrying_init, retrying_init + 1),
    )

    _process_virtual(retrying, repo)

    assert len(opened) == 2
    assert _snapshot_count(repo) == before + 2
    store = repo.readonly_session("main").store
    _assert_store_values(store, n_inits=2)
    result = xr.open_zarr(store, decode_timedelta=True)
    np.testing.assert_array_equal(result.init_time, template.coords["init_time"])
    np.testing.assert_array_equal(result.valid_time, template.coords["valid_time"])


def test_virtual_batch_conflicts_exhaust_five_fresh_attempts(
    virtual_memory_repo: icechunk.Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = virtual_memory_repo
    stale_sessions = [repo.writable_session("main") for _ in range(5)]
    job = _make_region_job(_create_template_ds(1), region=slice(0, 1))
    coords = job.source_file_coords()
    _process_virtual(job, repo)
    before = _snapshot_count(repo)
    opened = _queue_stale_sessions(monkeypatch, repo, stale_sessions)

    with pytest.raises(icechunk.ConflictError):
        job.process_virtual(repo, [], "main", coords)

    assert len(opened) == 5
    assert _snapshot_count(repo) == before
    _assert_store_values(repo.readonly_session("main").store, n_inits=1)


@pytest.mark.parametrize("path", ["added", "pressure_level/added"])
def test_old_template_cannot_commit_growth_after_a_variable_is_added(
    virtual_memory_repo: icechunk.Repository, path: str
) -> None:
    repo = virtual_memory_repo
    old_template = _create_template_ds(2)
    _process_virtual(_make_region_job(old_template, region=slice(0, 1)), repo)
    session = repo.writable_session("main")
    zarr.open_group(session.store, mode="r+").create_array(
        path,
        shape=(1,),
        chunks=(1,),
        dtype="float64",
        fill_value=np.nan,
        dimension_names=("init_time",),
    )
    before = session.commit("add variable")
    old_writer = _make_region_job(old_template, region=slice(1, 2))

    with pytest.raises(AssertionError, match=rf"Cannot grow init_time to 2.*{path}"):
        _process_virtual(old_writer, repo)

    assert repo.lookup_branch("main") == before
    store = repo.readonly_session("main").store
    with validation.open_flattened_dataset(store, consolidated=False) as ds:
        assert ds[path].sizes["init_time"] == ds.sizes["init_time"] == 1
    _assert_store_values(store, n_inits=1)


@pytest.mark.parametrize("group", [None, "pressure_level"])
@pytest.mark.parametrize("refresh_first", [False, True])
def test_refresh_and_growth_recheck_extent_after_either_commit_order(
    virtual_memory_repo: icechunk.Repository,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    group: str | None,
    refresh_first: bool,
) -> None:
    repo = virtual_memory_repo
    old_template = _create_template_ds(2)
    if group is not None:
        old_template[group] = xr.DataTree(old_template.to_dataset())
        setup = repo.writable_session("main")
        old_template[group].to_dataset().isel(init_time=slice(0, 0)).to_zarr(
            setup.store, group=group, mode="a", compute=False, consolidated=False
        )
        setup.commit("create vertical group")
    _process_virtual(_make_region_job(old_template, region=slice(0, 1)), repo)
    before = repo.lookup_branch("main")
    stale = repo.writable_session("main")
    added_path = f"{group}/added" if group else "added"
    source_path = f"{group}/temperature_2m" if group else "temperature_2m"
    new_template = old_template.copy(deep=True)
    new_template[added_path] = new_template[source_path].copy(deep=True)
    factory = Mock()
    factory.primary_store.side_effect = lambda **kwargs: (
        repo.writable_session("main").store
    )
    factory.replica_stores.return_value = []

    def refresh() -> None:
        template_utils.refresh_store_metadata(
            factory,
            new_template,
            "init_time",
            tmp_path / "refresh.zarr",
            consolidated=False,
        )

    old_writer = _make_region_job(old_template, region=slice(1, 2))
    if refresh_first:
        refresh()
        opened = _queue_stale_sessions(monkeypatch, repo, [stale])
        with pytest.raises(AssertionError, match=added_path):
            _process_virtual(old_writer, repo)
        assert len(opened) == 2
        assert _snapshot_count(repo) == 1 + sum(
            1 for _ in repo.ancestry(snapshot_id=before)
        )
        _process_virtual(_make_region_job(new_template, region=slice(1, 2)), repo)
    else:
        _process_virtual(old_writer, repo)
        opened = _queue_stale_sessions(monkeypatch, repo, [stale])
        refresh()
        assert len(opened) == 2

    for snapshot in repo.ancestry(branch="main"):
        store = repo.readonly_session(snapshot_id=snapshot.id).store
        with validation.open_flattened_dataset(store, consolidated=False) as ds:
            size = ds.sizes["init_time"]
            assert all(
                var.sizes["init_time"] == size
                for var in ds.variables.values()
                if "init_time" in var.dims
            )
        if snapshot.id == before:
            break
    store = repo.readonly_session("main").store
    with validation.open_flattened_dataset(store, consolidated=False) as ds:
        assert ds[added_path].sizes["init_time"] == 2
    _assert_store_values(store, n_inits=2)


def test_explicit_overwrite_survives_conflict_retry(
    virtual_memory_repo: icechunk.Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = virtual_memory_repo
    template = _create_template_ds(2)
    job = _make_region_job(template, region=slice(0, 1))
    _process_virtual(job, repo)
    stale = repo.writable_session("main")
    successor = _make_region_job(template, region=slice(1, 2))
    _process_virtual(successor, repo)
    before = _snapshot_count(repo)
    opened = _queue_stale_sessions(monkeypatch, repo, [stale])
    original_batches = VirtualTestRegionJob.process_virtual_refs

    def corrected_batches(
        self: VirtualTestRegionJob,
        remaining: Sequence[VirtualTestSourceFileCoord],
    ) -> Iterator[Sequence[tuple[VirtualTestSourceFileCoord, Sequence[VirtualRef]]]]:
        for batch in original_batches(self, remaining):
            yield [
                (coord, [ref._replace(offset=BLOCK_NBYTES) for ref in refs])
                for coord, refs in batch
            ]

    monkeypatch.setattr(VirtualTestRegionJob, "process_virtual_refs", corrected_batches)
    factory = Mock(spec=StoreFactory)
    factory.icechunk_primary_and_replica_repos.return_value = (repo, [])

    VirtualTestRegionJob.process_worker_jobs(
        [job], factory, "main", 0, overwrite_chunks=True
    )

    assert len(opened) == 2
    assert _snapshot_count(repo) == before + 1
    result = xr.open_zarr(repo.readonly_session("main").store, decode_timedelta=True)
    for lead_idx in range(N_LEADS):
        np.testing.assert_array_equal(
            result.temperature_2m.isel(init_time=0, lead_time=lead_idx),
            _block_values(0, 1),
        )
        np.testing.assert_array_equal(
            result.temperature_2m.isel(init_time=1, lead_time=lead_idx),
            _block_values(1, lead_idx),
        )


def test_overlapping_backfill_overwrite_retries_identical_refs(
    virtual_memory_repo: icechunk.Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = virtual_memory_repo
    job = _make_region_job(_create_template_ds(1), region=slice(0, 1))
    session = repo.writable_session("main")
    job.sync_dims_to([session.store], 1)
    snapshot = session.commit("pre-size backfill")
    repo.create_branch("backfill", snapshot)
    stale = repo.writable_session("backfill")
    _process_virtual(job, repo, branch="backfill")
    opened = _queue_stale_sessions(monkeypatch, repo, [stale])
    before = _snapshot_count(repo, "backfill")

    job.process_virtual(
        repo, [], "backfill", job.source_file_coords(), overwrite_chunks=True
    )

    assert len(opened) == 2
    assert _snapshot_count(repo, "backfill") == before + 1
    store = repo.readonly_session("backfill").store
    _assert_store_values(store, n_inits=1)

    async def read_refs() -> dict[tuple[int, ...], tuple[str, int, int]]:
        refs = {}
        async for batch in store.array_chunk_iterator("temperature_2m"):
            indices, _, locations, offsets, lengths, _ = batch
            refs.update(
                {
                    tuple(int(i) for i in index): (location, int(offset), int(length))
                    for index, location, offset, length in zip(
                        indices, locations, offsets, lengths, strict=True
                    )
                }
            )
        return refs

    refs = asyncio.run(read_refs())
    assert refs == {
        (0, lead_idx, 0, 0): (
            job.messages_url,
            *_message_offset_length(0, lead_idx),
        )
        for lead_idx in range(N_LEADS)
    }
    assert all(
        store.session.chunk_type("/temperature_2m", index) == icechunk.ChunkType.virtual
        for index in refs
    )
    assert repo.lookup_branch("main") == snapshot
    assert (
        job.filter_already_present(
            job.source_file_coords(), repo.readonly_session("main").store
        )
        == job.source_file_coords()
    )


def test_primary_conflict_does_not_replay_committed_replica(
    virtual_memory_repo: icechunk.Repository,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    primary = virtual_memory_repo
    dataset = _make_dataset(tmp_path)
    repo_config, credentials = _repository_config_and_credentials(
        dataset.icechunk_virtual_config
    )
    replica = icechunk.Repository.create(
        icechunk.in_memory_storage(),
        config=repo_config,
        authorize_virtual_chunk_access=credentials,
    )
    template_utils.write_metadata(
        _create_template_ds(0),
        replica.writable_session("main").store,
        mode="w-",
        consolidated=False,
    )
    template = _create_template_ds(2)
    predecessor = _make_region_job(template, region=slice(0, 1))
    _process_virtual(predecessor, replica)
    stale = primary.writable_session("main")
    _process_virtual(predecessor, primary)
    primary_opened = _queue_stale_sessions(monkeypatch, primary, [stale])
    replica_opened = _queue_stale_sessions(monkeypatch, replica, [])
    replica_before = _snapshot_count(replica)
    primary_before = _snapshot_count(primary)
    successor = _make_region_job(template, region=slice(1, 2))
    primary_writable = primary.writable_session

    def open_primary(branch: str) -> icechunk.Session:
        assert _snapshot_count(replica) == replica_before + 1
        return primary_writable(branch)

    monkeypatch.setattr(primary, "writable_session", open_primary)

    _process_virtual(successor, primary, [replica])

    assert len(primary_opened) == 2
    assert len(replica_opened) == 1
    assert _snapshot_count(primary) == primary_before + 1
    assert _snapshot_count(replica) == replica_before + 1
    for repo in (primary, replica):
        _assert_store_values(repo.readonly_session("main").store, n_inits=2)

    successor.process_virtual(
        primary, [replica], "main", successor.source_file_coords()
    )
    assert _snapshot_count(primary) == primary_before + 1
    assert _snapshot_count(replica) == replica_before + 1


@pytest.mark.parametrize("overwrite_chunks", [False, True])
def test_disjoint_backfill_rebases_without_rebuilding_batch(
    virtual_memory_repo: icechunk.Repository,
    monkeypatch: pytest.MonkeyPatch,
    overwrite_chunks: bool,
) -> None:
    repo = virtual_memory_repo
    template = _create_template_ds(2)
    job = _make_region_job(template, region=slice(0, 1))
    session = repo.writable_session("main")
    job.sync_dims_to([session.store], 2)
    snapshot = session.commit("pre-size backfill")
    repo.create_branch("backfill", snapshot)
    stale = repo.writable_session("backfill")
    _process_virtual(job, repo, branch="backfill")
    opened = _queue_stale_sessions(monkeypatch, repo, [stale])
    successor = _make_region_job(template, region=slice(1, 2))

    successor.process_virtual(
        repo,
        [],
        "backfill",
        successor.source_file_coords(),
        overwrite_chunks=overwrite_chunks,
    )

    assert len(opened) == 1
    _assert_store_values(repo.readonly_session("backfill").store, n_inits=2)
    assert (
        job.filter_already_present(
            job.source_file_coords(), repo.readonly_session("main").store
        )
        == job.source_file_coords()
    )


@pytest.mark.parametrize("error", [AssertionError("structural"), ValueError("source")])
def test_virtual_batch_does_not_retry_non_conflict_errors(
    virtual_memory_repo: icechunk.Repository,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
) -> None:
    repo = virtual_memory_repo
    job = _make_region_job(_create_template_ds(1), region=slice(0, 1))
    opened = _queue_stale_sessions(monkeypatch, repo, [])
    before = _snapshot_count(repo)
    emit_refs = Mock(side_effect=error)
    monkeypatch.setattr(VirtualTestRegionJob, "_emit_refs", emit_refs)

    with pytest.raises(type(error), match=str(error)):
        _process_virtual(job, repo)

    assert len(opened) == 1
    emit_refs.assert_called_once()
    assert _snapshot_count(repo) == before


# --- unit tests (chunk_key, sizing, commit guard) ---


def test_chunk_key_maps_labels_to_index() -> None:
    job = _make_region_job(_create_template_ds(4), region=slice(0, 4))
    var = job.data_vars[0]
    out_loc: Mapping[Dim, CoordinateValue] = {
        "init_time": APPEND_DIM_START + 2 * APPEND_DIM_FREQ,
        "lead_time": LEAD_TIMES[1],
    }
    # init index 2, lead index 1; lat/lon are single full-width chunks at 0.
    assert job.chunk_key(out_loc, var) == (2, 1, 0, 0)


def test_chunk_key_returns_none_for_unknown_label() -> None:
    job = _make_region_job(_create_template_ds(4), region=slice(0, 4))
    out_loc: Mapping[Dim, CoordinateValue] = {
        "init_time": pd.Timestamp("2030-01-01"),  # not in the template's coords
        "lead_time": LEAD_TIMES[0],
    }
    assert job.chunk_key(out_loc, job.data_vars[0]) is None


def test_chunk_key_asserts_on_unaligned_position() -> None:
    # Template whose lead_time chunk size is 2; lead index 1 falls mid-chunk.
    job = _make_region_job(
        _create_template_ds(4, chunks=(1, 2, N_LAT, N_LON)), region=slice(0, 4)
    )
    out_loc: Mapping[Dim, CoordinateValue] = {
        "init_time": APPEND_DIM_START,
        "lead_time": LEAD_TIMES[1],
    }
    with pytest.raises(AssertionError, match="chunk boundary"):
        job.chunk_key(out_loc, job.data_vars[0])


def test_chunk_key_uses_template_geometry_not_datavar_encoding() -> None:
    # The checked-in template is authoritative: a DataVar.encoding that disagrees
    # with it must be ignored so filtering and emission can't drift from readers.
    job = _make_region_job(
        _create_template_ds(4, chunks=(1, 1, N_LAT, N_LON)), region=slice(0, 4)
    )
    misconfigured_var = VirtualTestDataVar(
        name="temperature_2m",
        encoding=Encoding(
            dtype="float64",
            fill_value=np.nan,
            chunks=(1, 2, N_LAT, N_LON),  # disagrees with the template's (1, 1, ...)
            shards=None,
            compressors=None,
            filters=None,
        ),
    )
    out_loc: Mapping[Dim, CoordinateValue] = {
        "init_time": APPEND_DIM_START,
        "lead_time": LEAD_TIMES[1],
    }
    # Uses the template's chunk size of 1 (lead index 1 -> chunk 1), not the
    # DataVar's 2 (which would assert on the mid-chunk position).
    assert job.chunk_key(out_loc, misconfigured_var) == (0, 1, 0, 0)


def _create_ensemble_template_ds(
    n_inits: int, *, ensemble_members: tuple[int, ...] = (0, 1, 2)
) -> xr.DataTree:
    """Like _create_template_ds, but with a plain-int labeled dim (ensemble_member)
    in place of lead_time, to exercise non-Timestamp/Timedelta label lookups."""
    init_times = pd.date_range(APPEND_DIM_START, periods=n_inits, freq=APPEND_DIM_FREQ)
    encoding: dict[str, Any] = {
        "dtype": "float64",
        "chunks": (1, 1, N_LAT, N_LON),
        "fill_value": np.nan,
        "compressors": None,
        "filters": None,
    }
    ds = xr.Dataset(
        {
            "temperature_2m": xr.Variable(
                ("init_time", "ensemble_member", "latitude", "longitude"),
                dask.array.full(
                    (n_inits, len(ensemble_members), N_LAT, N_LON),
                    np.nan,
                    dtype="float64",
                    chunks=-1,
                ),
                encoding=encoding,
            )
        },
        coords={
            "init_time": ("init_time", init_times),
            "ensemble_member": ("ensemble_member", np.array(ensemble_members)),
            "latitude": ("latitude", np.arange(N_LAT, dtype="float64")),
            "longitude": ("longitude", np.arange(N_LON, dtype="float64")),
        },
        attrs={"dataset_id": DATASET_ID, "dataset_version": "v1.0"},
    )
    ds["init_time"].encoding.update(
        {
            "dtype": "int64",
            "fill_value": -1,
            "units": "seconds since 1970-01-01 00:00:00",
            "calendar": "proleptic_gregorian",
        }
    )
    ds["ensemble_member"].encoding["fill_value"] = -1
    ds["latitude"].encoding["fill_value"] = np.nan
    ds["longitude"].encoding["fill_value"] = np.nan
    return xr.DataTree.from_dict({"/": ds})


def test_chunk_key_int_labeled_dim_resolves_and_handles_absent_label() -> None:
    # Non-Timestamp/Timedelta labeled dim: dict-based lookups must hash/compare
    # int coordinate labels consistently, not just datetime-like ones.
    template_ds = _create_ensemble_template_ds(4, ensemble_members=(0, 1, 2))
    job = _make_region_job(template_ds, region=slice(0, 4))
    var = job.data_vars[0]

    present: Mapping[Dim, CoordinateValue] = {
        "init_time": APPEND_DIM_START + APPEND_DIM_FREQ,
        "ensemble_member": 2,
    }
    assert job.chunk_key(present, var) == (1, 2, 0, 0)

    absent: Mapping[Dim, CoordinateValue] = {
        "init_time": APPEND_DIM_START,
        "ensemble_member": 99,  # not in the template's ensemble_member coord
    }
    assert job.chunk_key(absent, var) is None

    # Repeat the present lookup to prove any cache built on first use is stable.
    assert job.chunk_key(present, var) == (1, 2, 0, 0)


def test_chunk_key_repeated_calls_same_var_different_out_loc() -> None:
    # A cache keyed on var.path alone (ignoring out_loc) would return stale
    # results; each distinct out_loc must resolve independently and correctly.
    job = _make_region_job(_create_template_ds(4), region=slice(0, 4))
    var = job.data_vars[0]

    for init_idx in range(4):
        for lead_idx, lead in enumerate(LEAD_TIMES):
            out_loc: Mapping[Dim, CoordinateValue] = {
                "init_time": APPEND_DIM_START + init_idx * APPEND_DIM_FREQ,
                "lead_time": lead,
            }
            assert job.chunk_key(out_loc, var) == (init_idx, lead_idx, 0, 0)

    # And querying an already-seen out_loc again still gives the same answer.
    out_loc = {
        "init_time": APPEND_DIM_START + 2 * APPEND_DIM_FREQ,
        "lead_time": LEAD_TIMES[1],
    }
    assert job.chunk_key(out_loc, var) == (2, 1, 0, 0)
    assert job.chunk_key(out_loc, var) == (2, 1, 0, 0)


def test_chunk_key_two_datavars_same_path_different_encoding_in_sequence() -> None:
    # Any per-var.path geometry cache must key strictly off the template, not
    # off whichever DataVar object happened to populate it first.
    job = _make_region_job(
        _create_template_ds(4, chunks=(1, 1, N_LAT, N_LON)), region=slice(0, 4)
    )
    correct_var = job.data_vars[0]
    misconfigured_var = VirtualTestDataVar(
        name="temperature_2m",
        encoding=Encoding(
            dtype="float64",
            fill_value=np.nan,
            chunks=(1, 2, N_LAT, N_LON),  # disagrees with the template's (1, 1, ...)
            shards=None,
            compressors=None,
            filters=None,
        ),
    )
    out_loc: Mapping[Dim, CoordinateValue] = {
        "init_time": APPEND_DIM_START,
        "lead_time": LEAD_TIMES[1],
    }
    # correct_var first (populates any cache), then misconfigured_var: both must
    # resolve against the template's chunk size of 1, not either var's own encoding.
    assert job.chunk_key(out_loc, correct_var) == (0, 1, 0, 0)
    assert job.chunk_key(out_loc, misconfigured_var) == (0, 1, 0, 0)
    # And again in the opposite order, to rule out order-dependent cache seeding.
    job2 = _make_region_job(
        _create_template_ds(4, chunks=(1, 1, N_LAT, N_LON)), region=slice(0, 4)
    )
    assert job2.chunk_key(out_loc, misconfigured_var) == (0, 1, 0, 0)
    assert job2.chunk_key(out_loc, correct_var) == (0, 1, 0, 0)


def test_chunk_key_separate_job_instances_do_not_share_cache() -> None:
    # Two jobs over different templates (different init_time chunk sizes) must
    # not cross-contaminate any var.path-keyed cache.
    job_chunk1 = _make_region_job(
        _create_template_ds(4, chunks=(1, 1, N_LAT, N_LON)), region=slice(0, 4)
    )
    job_chunk2 = _make_region_job(
        _create_template_ds(4, chunks=(2, 1, N_LAT, N_LON)), region=slice(0, 4)
    )
    var = job_chunk1.data_vars[0]
    out_loc: Mapping[Dim, CoordinateValue] = {
        "init_time": APPEND_DIM_START,
        "lead_time": LEAD_TIMES[0],
    }
    # Warm job_chunk1's cache first.
    assert job_chunk1.chunk_key(out_loc, var) == (0, 0, 0, 0)
    # job_chunk2's init_time chunk size is 2: init index 2 lands at the start of
    # chunk index 1, distinct from job_chunk1's chunk index 2 for the same position.
    out_loc_init2: Mapping[Dim, CoordinateValue] = {
        "init_time": APPEND_DIM_START + 2 * APPEND_DIM_FREQ,
        "lead_time": LEAD_TIMES[0],
    }
    assert job_chunk2.chunk_key(out_loc_init2, job_chunk2.data_vars[0]) == (1, 0, 0, 0)
    # Re-querying job_chunk1 for the same position must still use its own
    # (1, 1, ...) chunking, unaffected by job_chunk2's lookups in between.
    assert job_chunk1.chunk_key(out_loc_init2, var) == (2, 0, 0, 0)


def test_resolve_chunk_keys_matches_chunk_key_and_batches_lookups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # _resolve_chunk_keys (used by _emit_refs and filter_already_present) must
    # return exactly what calling chunk_key once per item would, while touching the
    # template only once per var per call regardless of how many items (or labeled
    # dims) share that var -- not once per item.
    job = _make_region_job(_create_template_ds(4), region=slice(0, 4))
    var = job.data_vars[0]
    out_locs: list[Mapping[Dim, CoordinateValue]] = [
        {
            "init_time": APPEND_DIM_START + init_idx * APPEND_DIM_FREQ,
            "lead_time": LEAD_TIMES[0],
        }
        for init_idx in range(4)
    ]
    expected = [job.chunk_key(out_loc, var) for out_loc in out_locs]

    call_count = 0
    original_getitem = xr.DataTree.__getitem__

    def counting_getitem(self: xr.DataTree, key: str) -> xr.DataTree | xr.DataArray:
        nonlocal call_count
        call_count += 1
        return original_getitem(self, key)

    monkeypatch.setattr(xr.DataTree, "__getitem__", counting_getitem)
    results = job._resolve_chunk_keys([(out_loc, var) for out_loc in out_locs])

    assert results == expected
    # One template lookup for the whole group (dims/chunks/sizes and both labeled
    # dims' positions all reuse it), not one per item (4).
    assert call_count == 1


def test_resolve_chunk_keys_rejects_inconsistent_labeled_dims() -> None:
    # Every ref for a given var must label the same set of dims -- if it didn't,
    # peeking at the first item's labels to decide which dims to vectorize over
    # would silently miscompute the rest. Fail loudly instead.
    job = _make_region_job(_create_template_ds(4), region=slice(0, 4))
    var = job.data_vars[0]
    items: list[tuple[Mapping[Dim, CoordinateValue], VirtualTestDataVar]] = [
        ({"init_time": APPEND_DIM_START, "lead_time": LEAD_TIMES[0]}, var),
        ({"init_time": APPEND_DIM_START + APPEND_DIM_FREQ}, var),
    ]
    with pytest.raises(AssertionError, match="must label the same set of dims"):
        job._resolve_chunk_keys(items)


def test_resolve_chunk_keys_multi_var_interleaved_preserves_order() -> None:
    # _resolve_chunk_keys groups items by var.path internally, then must scatter
    # results back into the caller's original order. With items for only one var, a
    # stable sort leaves order unchanged, so a bug that swapped which item's result
    # went where (e.g. writing to the group-local index instead of the original
    # item index) wouldn't be caught. Two vars with DIFFERENT init_time chunk sizes,
    # interleaved and queried at the SAME position, produce genuinely different
    # correct answers -- exactly what's needed to catch a reassembly bug.
    template_ds = _create_template_ds(4, chunks=(1, 1, N_LAT, N_LON))
    ds = template_ds.to_dataset()
    ds["dewpoint_2m"] = ds["temperature_2m"].copy(deep=False)
    ds["dewpoint_2m"].encoding = {
        **ds["temperature_2m"].encoding,
        "chunks": (2, 1, N_LAT, N_LON),
    }
    template_ds = xr.DataTree.from_dict({"/": ds})

    var_a = VirtualTestDataVar(name="temperature_2m")  # init_time chunk size 1
    var_b = VirtualTestDataVar(name="dewpoint_2m")  # init_time chunk size 2
    job = VirtualTestRegionJob(
        tmp_store=Path("unused-tmp.zarr"),
        template_ds=template_ds,
        data_vars=[var_a, var_b],
        append_dim="init_time",
        region=slice(0, 4),
        reformat_job_name="test",
    )

    def out_loc(init_idx: int) -> Mapping[Dim, CoordinateValue]:
        return {
            "init_time": APPEND_DIM_START + init_idx * APPEND_DIM_FREQ,
            "lead_time": LEAD_TIMES[0],
        }

    # Interleaved, not grouped by var -- init index 2 lands on a chunk boundary for
    # both vars (chunk sizes 1 and 2), so it's safe to query for both while still
    # giving different chunk indices (2 vs. 1).
    items = [
        (out_loc(2), var_b),  # -> (1, 0, 0, 0)
        (out_loc(0), var_a),  # -> (0, 0, 0, 0)
        (out_loc(2), var_a),  # -> (2, 0, 0, 0)
        (out_loc(0), var_b),  # -> (0, 0, 0, 0)
    ]
    results = job._resolve_chunk_keys(items)

    assert results == [(1, 0, 0, 0), (0, 0, 0, 0), (2, 0, 0, 0), (0, 0, 0, 0)]
    assert results == [job.chunk_key(out_loc, var) for out_loc, var in items]


def test_resolve_chunk_keys_mixed_present_and_absent_in_one_group() -> None:
    # Within a single var's vectorized group, an absent label must not corrupt a
    # neighboring present item's resolved index (np.where clamps the absent
    # position to 0 before divmod so it never raises, and the boundary assert only
    # checks the present subset), and must land as None at exactly its own slot.
    job = _make_region_job(_create_template_ds(4), region=slice(0, 4))
    var = job.data_vars[0]
    items: list[tuple[Mapping[Dim, CoordinateValue], VirtualTestDataVar]] = [
        ({"init_time": APPEND_DIM_START, "lead_time": LEAD_TIMES[0]}, var),
        (
            {"init_time": pd.Timestamp("2030-01-01"), "lead_time": LEAD_TIMES[0]},
            var,
        ),  # not in the template's coords
        (
            {
                "init_time": APPEND_DIM_START + 2 * APPEND_DIM_FREQ,
                "lead_time": LEAD_TIMES[1],
            },
            var,
        ),
    ]
    results = job._resolve_chunk_keys(items)

    assert results == [(0, 0, 0, 0), None, (2, 1, 0, 0)]
    assert results == [job.chunk_key(out_loc, v) for out_loc, v in items]


def test_resolve_chunk_keys_asserts_absent_multi_chunk_dim() -> None:
    # lead_time spans multiple chunks (size 2, chunk size 1); an out_loc without it
    # would silently collapse every ref to lead chunk 0.
    job = _make_region_job(_create_template_ds(4), region=slice(0, 4))
    out_loc: Mapping[Dim, CoordinateValue] = {"init_time": APPEND_DIM_START}
    with pytest.raises(AssertionError, match="absent from out_loc"):
        job.chunk_key(out_loc, job.data_vars[0])


def test_needed_append_dim_size() -> None:
    job = _make_region_job(_create_template_ds(4), region=slice(0, 4))
    refs = [
        VirtualRef(
            VirtualTestDataVar(name="temperature_2m"),
            {
                "init_time": APPEND_DIM_START + 2 * APPEND_DIM_FREQ,
                "lead_time": LEAD_TIMES[0],
            },
            "file://x",
            0,
            BLOCK_NBYTES,
        )
    ]
    assert job._needed_append_dim_size(refs) == 3  # init index 2 -> size 3


def test_needed_append_dim_size_asserts_label_beyond_template() -> None:
    # Growing to fit such a ref would size the append dim past the labels the
    # template can supply coordinate values for.
    job = _make_region_job(_create_template_ds(4), region=slice(0, 4))
    refs = [
        VirtualRef(
            VirtualTestDataVar(name="temperature_2m"),
            {"init_time": pd.Timestamp("2030-01-01"), "lead_time": LEAD_TIMES[0]},
            "file://x",
            0,
            BLOCK_NBYTES,
        )
    ]
    with pytest.raises(AssertionError, match="not present in the template"):
        job._needed_append_dim_size(refs)


def test_virtual_get_jobs_regions_in_append_dim_order() -> None:
    # Virtual jobs are not spread: contiguous worker blocks keep each flush's
    # manifest-window rewrites bounded, see docs/parallel_processing.md.
    assert VirtualTestRegionJob.worker_assignment == "contiguous"
    jobs = VirtualTestRegionJob.get_jobs(
        tmp_store=Path("unused-tmp.zarr"),
        template_ds=_create_template_ds(8),
        append_dim="init_time",
        all_data_vars=[VirtualTestDataVar(name="temperature_2m")],
        reformat_job_name="test",
    )
    assert [j.region for j in jobs] == [slice(i, i + 1) for i in range(8)]


def test_virtual_worker_jobs_are_contiguous_along_append_dim() -> None:
    jobs = VirtualTestRegionJob.get_jobs(
        tmp_store=Path("unused-tmp.zarr"),
        template_ds=_create_template_ds(8),
        append_dim="init_time",
        all_data_vars=[VirtualTestDataVar(name="temperature_2m")],
        reformat_job_name="test",
    )
    worker_jobs = get_worker_jobs(
        jobs, worker_index=1, workers_total=3, worker_assignment="contiguous"
    )
    assert [j.region for j in worker_jobs] == [slice(3, 4), slice(4, 5), slice(5, 6)]


def test_processing_region_rejects_buffered_region() -> None:
    # Buffering is meaningless for virtual datasets and would make adjacent
    # backfill workers emit refs into each other's regions.
    class BufferedJob(VirtualTestRegionJob):
        def get_processing_region(self) -> slice:
            return slice(self.region.start - 1, self.region.stop + 1)

    job = BufferedJob(
        tmp_store=Path("unused-tmp.zarr"),
        template_ds=_create_template_ds(4),
        data_vars=[VirtualTestDataVar(name="temperature_2m")],
        append_dim="init_time",
        region=slice(1, 3),
        reformat_job_name="test",
    )
    with pytest.raises(AssertionError, match="get_processing_region must equal"):
        job._processing_region_ds()


def test_process_virtual_rejects_empty_batch(tmp_path: Path) -> None:
    # The generator contract is one commit's worth of whole files per yield, so an
    # empty batch is a bug (and an empty icechunk commit would raise). The loop
    # asserts it loudly rather than silently no-opping.
    dataset = _make_dataset(tmp_path)
    template_ds = _create_template_ds(4)
    template_utils.write_metadata(template_ds, dataset.store_factory)
    repo = _primary_repo(dataset.store_factory)

    class EmptyBatchJob(VirtualTestRegionJob):
        def process_virtual_refs(
            self,
            remaining: Sequence[VirtualTestSourceFileCoord],  # noqa: ARG002
        ) -> Iterator[
            Sequence[tuple[VirtualTestSourceFileCoord, Sequence[VirtualRef]]]
        ]:
            yield []

    job = EmptyBatchJob(
        tmp_store=Path("unused-tmp.zarr"),
        template_ds=template_ds,
        data_vars=[VirtualTestDataVar(name="temperature_2m")],
        append_dim="init_time",
        region=slice(0, 4),
        reformat_job_name="test",
    )
    with pytest.raises(AssertionError, match="empty batch"):
        _process_virtual(job, repo)


def test_process_virtual_rejects_refs_missing_probe_chunk(tmp_path: Path) -> None:
    # A file's refs must cover the chunk filter_already_present probes, or the
    # filter never sees the file land and re-ingests it forever.
    dataset = _make_dataset(tmp_path)
    template_ds = _create_template_ds(4)
    template_utils.write_metadata(template_ds, dataset.store_factory)
    repo = _primary_repo(dataset.store_factory)

    class WrongChunkJob(VirtualTestRegionJob):
        def process_virtual_refs(
            self,
            remaining: Sequence[VirtualTestSourceFileCoord],
        ) -> Iterator[
            Sequence[tuple[VirtualTestSourceFileCoord, Sequence[VirtualRef]]]
        ]:
            coord = remaining[0]
            ref = VirtualRef(
                data_var=self.data_vars[0],
                # A different lead than the coord's file covers.
                out_loc={"init_time": coord.init_time, "lead_time": LEAD_TIMES[1]},
                location=self.messages_url,
                offset=0,
                length=8,
            )
            yield [(coord, [ref])]

    job = WrongChunkJob(
        tmp_store=Path("unused-tmp.zarr"),
        template_ds=template_ds,
        data_vars=[VirtualTestDataVar(name="temperature_2m")],
        append_dim="init_time",
        region=slice(0, 4),
        reformat_job_name="test",
    )
    with pytest.raises(AssertionError, match="do not cover representative chunk"):
        _process_virtual(job, repo)


@pytest.mark.parametrize("processing_mode", ["backfill", "update"])
@pytest.mark.parametrize("failure", ["empty", "error"])
@pytest.mark.parametrize("retain_failed_files", [False, True])
def test_failed_file_retention_is_opt_in(
    monkeypatch: pytest.MonkeyPatch,
    processing_mode: Literal["backfill", "update"],
    failure: str,
    retain_failed_files: bool,
) -> None:
    monkeypatch.setattr(
        VirtualTestRegionJob, "retain_failed_files", retain_failed_files
    )
    job = _make_region_job(
        _create_template_ds(1), region=slice(0, 1), processing_mode=processing_mode
    )
    bad, healthy = job.source_file_coords()
    discovered: list[list[VirtualTestSourceFileCoord]] = []
    attempts: dict[int, int] = {}

    def discover(
        self: VirtualTestRegionJob, pending: list[VirtualTestSourceFileCoord]
    ) -> list[tuple[VirtualTestSourceFileCoord, int]]:
        discovered.append(list(pending))
        return [(coord, BLOCK_NBYTES) for coord in pending]

    def file_refs(
        self: VirtualTestRegionJob,
        coord: VirtualTestSourceFileCoord,
        file_size: int,
    ) -> list[VirtualRef]:
        attempts[id(coord)] = attempts.get(id(coord), 0) + 1
        if coord is bad and attempts[id(coord)] == 1:
            if failure == "error":
                raise ValueError("incomplete source file")
            return []
        return [
            VirtualRef(
                self.data_vars[0], coord.out_loc(), "file://source", 0, file_size
            )
        ]

    monkeypatch.setattr(VirtualTestRegionJob, "discover_available", discover)
    monkeypatch.setattr(VirtualTestRegionJob, "file_refs", file_refs)
    monkeypatch.setattr(time, "sleep", lambda _: None)
    batches = list(VirtualRegionJob.process_virtual_refs(job, [bad, healthy]))

    assert [coord for coord, _ in batches[0]] == [healthy]
    assert attempts[id(healthy)] == 1
    if processing_mode == "update" and retain_failed_files:
        assert discovered == [[bad, healthy], [bad]]
        assert [coord for coord, _ in batches[1]] == [bad]
        assert attempts[id(bad)] == 2
    else:
        assert discovered == [[bad, healthy]]
        assert len(batches) == 1
        assert attempts[id(bad)] == 1


@pytest.mark.parametrize("processing_mode", ["backfill", "update"])
def test_partial_and_probe_missing_files_do_not_block_siblings(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    processing_mode: Literal["backfill", "update"],
) -> None:
    dataset = _make_dataset(tmp_path)
    template_ds = _create_template_ds(2)
    template_ds["other"] = template_ds["temperature_2m"].copy(deep=True)
    template_utils.write_metadata(template_ds, dataset.store_factory)
    repo = _primary_repo(dataset.store_factory)

    class PartialFilesJob(VirtualTestRegionJob):
        process_virtual_refs = VirtualRegionJob.process_virtual_refs

        def discover_available(
            self, pending: list[VirtualTestSourceFileCoord]
        ) -> list[tuple[VirtualTestSourceFileCoord, int]]:
            return [(coord, BLOCK_NBYTES) for coord in pending]

        def file_refs(
            self,
            coord: VirtualTestSourceFileCoord,
            file_size: int,  # noqa: ARG002
        ) -> list[VirtualRef]:
            batch = next(VirtualTestRegionJob.process_virtual_refs(self, [coord]))
            ref = batch[0][1][0]
            variables = self.data_vars
            if coord.init_time == APPEND_DIM_START:
                variables = (
                    variables[:1] if coord.lead_time == LEAD_TIMES[0] else variables[1:]
                )
            return [ref._replace(data_var=var) for var in variables]

    job = PartialFilesJob(
        tmp_store=Path("unused-tmp.zarr"),
        template_ds=template_ds,
        data_vars=[
            VirtualTestDataVar(name="temperature_2m"),
            VirtualTestDataVar(name="other"),
        ],
        append_dim="init_time",
        region=slice(0, 2),
        reformat_job_name="test",
        processing_mode=processing_mode,
    )
    _process_virtual(job, repo)

    store = repo.readonly_session("main").store
    result = xr.open_zarr(store, decode_timedelta=True)
    np.testing.assert_array_equal(
        result.temperature_2m.isel(init_time=0, lead_time=0), _block_values(0, 0)
    )
    assert np.isnan(result.other.isel(init_time=0)).all()
    assert np.isnan(result.temperature_2m.isel(init_time=0, lead_time=1)).all()
    for name in ("temperature_2m", "other"):
        for lead_idx in range(N_LEADS):
            np.testing.assert_array_equal(
                result[name].isel(init_time=1, lead_time=lead_idx),
                _block_values(1, lead_idx),
            )
    assert job.filter_already_present(job.source_file_coords(), store) == [
        job.source_file_coords()[1]
    ]
    assert "refs do not cover representative chunk" in caplog.text


@pytest.mark.parametrize("repeated", ["temperature_2m", "other", None])
def test_repeated_messages_keep_the_first_and_the_file_counts_as_processed(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, repeated: str | None
) -> None:
    dataset = _make_dataset(tmp_path)
    template_ds = _create_template_ds(2)
    template_ds["other"] = template_ds["temperature_2m"].copy(deep=True)
    template_utils.write_metadata(template_ds, dataset.store_factory)
    repo = _primary_repo(dataset.store_factory)
    repeated_file = (APPEND_DIM_START, LEAD_TIMES[0])
    later_offset, _ = _message_offset_length(1, 1)

    class RepeatedMessagesJob(VirtualTestRegionJob):
        process_virtual_refs = VirtualRegionJob.process_virtual_refs

        def discover_available(
            self, pending: list[VirtualTestSourceFileCoord]
        ) -> list[tuple[VirtualTestSourceFileCoord, int]]:
            return [(coord, BLOCK_NBYTES) for coord in pending]

        def file_refs(
            self,
            coord: VirtualTestSourceFileCoord,
            file_size: int,  # noqa: ARG002
        ) -> list[VirtualRef]:
            batch = next(VirtualTestRegionJob.process_virtual_refs(self, [coord]))
            ref = batch[0][1][0]
            refs = [ref._replace(data_var=var) for var in self.data_vars]
            if repeated and (coord.init_time, coord.lead_time) == repeated_file:
                first = next(r for r in refs if r.data_var.name == repeated)
                refs.append(first._replace(offset=later_offset))
            return refs

    job = RepeatedMessagesJob(
        tmp_store=Path("unused-tmp.zarr"),
        template_ds=template_ds,
        data_vars=[
            VirtualTestDataVar(name="temperature_2m"),
            VirtualTestDataVar(name="other"),
        ],
        append_dim="init_time",
        region=slice(0, 2),
        reformat_job_name="test",
        processing_mode="update",
    )
    readonly = repo.readonly_session("main").store
    remaining = job.filter_already_present(job.source_file_coords(), readonly)

    assert job.process_virtual(repo, [], "main", remaining)

    store = repo.readonly_session("main").store
    result = xr.open_zarr(store, decode_timedelta=True)
    for name in ("temperature_2m", "other"):
        for init_idx in range(2):
            for lead_idx in range(N_LEADS):
                np.testing.assert_array_equal(
                    result[name].isel(init_time=init_idx, lead_time=lead_idx),
                    _block_values(init_idx, lead_idx),
                )
    assert job.filter_already_present(job.source_file_coords(), store) == []
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    if repeated:
        (error,) = errors
        assert repeated in error
    else:
        assert errors == []


def test_emit_refs_rejects_unregistered_container_location(tmp_path: Path) -> None:
    # icechunk silently reports (rather than raises on) refs outside every registered
    # VirtualChunkContainer prefix; _emit_refs must fail loudly on them, or the
    # chunks would be unreadable.
    dataset = _make_dataset(tmp_path)
    template_ds = _create_template_ds(1)
    template_utils.write_metadata(template_ds, dataset.store_factory)
    repo = _primary_repo(dataset.store_factory)
    job = _make_region_job(template_ds, region=slice(0, 1))

    session = repo.writable_session("main")
    ref = VirtualRef(
        job.data_vars[0],
        {"init_time": APPEND_DIM_START, "lead_time": LEAD_TIMES[0]},
        "file:///not-a-registered-container/messages.bin",
        0,
        BLOCK_NBYTES,
    )
    with pytest.raises(AssertionError, match="registered container"):
        job._emit_refs([session.store], [ref])


def test_emit_refs_propagates_etag_checksum() -> None:
    template_ds = _create_template_ds(1)
    job = _make_region_job(template_ds, region=slice(0, 1))
    store = Mock()
    store.set_virtual_refs.return_value = None
    ref = VirtualRef(
        job.data_vars[0],
        {"init_time": APPEND_DIM_START, "lead_time": LEAD_TIMES[0]},
        "file://x",
        0,
        BLOCK_NBYTES,
        '"object-etag"',
    )

    job._emit_refs([store], [ref])

    [spec] = store.set_virtual_refs.call_args.args[1]
    assert spec.etag_checksum == '"object-etag"'


def test_virtual_operational_rejects_backfill_mode_job(tmp_path: Path) -> None:
    # Without "update" the job sweeps once instead of polling; the driver
    # asserts operational jobs are constructed to poll.
    dataset = _make_dataset(tmp_path)
    template_utils.write_metadata(_create_template_ds(0), dataset.store_factory)
    job = _make_region_job(_create_template_ds(4), region=slice(0, 4))

    with pytest.raises(AssertionError, match="processing_mode='update'"):
        dataset._run_virtual_operational_update(
            [job], worker_index=0, workers_total=1, poll_deadline=pd.Timestamp.max
        )


def _construct_dataset(
    tmp_path: Path, dataset_cls: type[VirtualTestDataset]
) -> VirtualTestDataset:
    container = icechunk.VirtualChunkContainer(
        f"file://{tmp_path}/", icechunk.local_filesystem_store(str(tmp_path))
    )
    return dataset_cls(
        primary_storage_config=StorageConfig(
            base_path=str(tmp_path), format=DatasetFormat.ICECHUNK
        ),
        icechunk_virtual_config=IcechunkVirtualConfig(
            containers=(container,),
            manifest_split=manifest_append_dim_split(split_size=2, dim="init_time"),
        ),
    )


def _encoding(**overrides: Any) -> Encoding:  # noqa: ANN401 - encoding field passthrough
    defaults: dict[str, Any] = {
        "dtype": "float64",
        "fill_value": np.nan,
        "chunks": (1, 1, N_LAT, N_LON),
        "shards": None,
        "compressors": (),
        "filters": None,
    }
    return Encoding(**{**defaults, **overrides})


def test_virtual_dataset_rejects_shards_and_implicit_compressor(
    tmp_path: Path,
) -> None:
    class ShardedTemplateConfig(VirtualTestTemplateConfig):
        @computed_field  # type: ignore[prop-decorator]
        @property
        def data_vars(self) -> Sequence[VirtualTestDataVar]:
            return [
                VirtualTestDataVar(
                    name="temperature_2m",
                    encoding=_encoding(shards=(2, 2, N_LAT, N_LON)),
                )
            ]

    class ShardedDataset(VirtualTestDataset):
        template_config: ShardedTemplateConfig = ShardedTemplateConfig()

    with pytest.raises(ValidationError, match="must not declare shards"):
        _construct_dataset(tmp_path, ShardedDataset)

    class CompressedTemplateConfig(VirtualTestTemplateConfig):
        @computed_field  # type: ignore[prop-decorator]
        @property
        def data_vars(self) -> Sequence[VirtualTestDataVar]:
            return [
                VirtualTestDataVar(
                    name="temperature_2m", encoding=_encoding(compressors=None)
                )
            ]

    class CompressedDataset(VirtualTestDataset):
        template_config: CompressedTemplateConfig = CompressedTemplateConfig()

    with pytest.raises(ValidationError, match="must explicitly declare compressors"):
        _construct_dataset(tmp_path, CompressedDataset)

    class SourceCompressedTemplateConfig(VirtualTestTemplateConfig):
        @computed_field  # type: ignore[prop-decorator]
        @property
        def data_vars(self) -> Sequence[VirtualTestDataVar]:
            return [
                VirtualTestDataVar(
                    name="temperature_2m",
                    encoding=_encoding(
                        compressors=[
                            {
                                "name": "blosc",
                                "configuration": {
                                    "typesize": 8,
                                    "cname": "lz4",
                                    "clevel": 5,
                                    "shuffle": "shuffle",
                                    "blocksize": 0,
                                },
                            }
                        ]
                    ),
                )
            ]

    class SourceCompressedDataset(VirtualTestDataset):
        template_config: SourceCompressedTemplateConfig = (
            SourceCompressedTemplateConfig()
        )

    _construct_dataset(tmp_path, SourceCompressedDataset)


# --- process_virtual integration (real value read-back) ---


def test_backfill_emits_refs_and_reads_back_values(tmp_path: Path) -> None:
    dataset = _make_dataset(tmp_path)
    template_ds = _create_template_ds(4)
    # Pre-size main with full metadata (as a backfill's parallel_setup would).
    template_utils.write_metadata(template_ds, dataset.store_factory)

    repo = _primary_repo(dataset.store_factory)
    job = _make_region_job(template_ds, region=slice(0, 4))
    _process_virtual(job, repo)

    _assert_all_values(dataset, n_inits=4)


def test_filter_skips_already_present_refs(tmp_path: Path) -> None:
    dataset = _make_dataset(tmp_path)
    template_ds = _create_template_ds(4)
    template_utils.write_metadata(template_ds, dataset.store_factory)
    repo = _primary_repo(dataset.store_factory)
    job = _make_region_job(template_ds, region=slice(0, 4))

    _process_virtual(job, repo)
    snapshots_after_first = _snapshot_count(repo)

    # Second run: every candidate is already present, so the filter drops them
    # all, the generator yields nothing, and no new commit is made.
    _process_virtual(job, repo)
    assert _snapshot_count(repo) == snapshots_after_first

    candidates = job.generate_source_file_coords(
        job._processing_region_ds(), job.data_vars
    )
    readonly = repo.readonly_session("main").store
    assert job.filter_already_present(candidates, readonly) == []


def test_filter_already_present_no_candidates(tmp_path: Path) -> None:
    dataset = _make_dataset(tmp_path)
    template_ds = _create_template_ds(4)
    template_utils.write_metadata(template_ds, dataset.store_factory)
    job = _make_region_job(template_ds, region=slice(0, 4))
    readonly = _primary_repo(dataset.store_factory).readonly_session("main").store

    assert job.filter_already_present([], readonly) == []


def test_filter_already_present_none_present_preserves_order(tmp_path: Path) -> None:
    dataset = _make_dataset(tmp_path)
    template_ds = _create_template_ds(4)
    template_utils.write_metadata(template_ds, dataset.store_factory)
    job = _make_region_job(template_ds, region=slice(0, 4))
    source_coords = job.source_file_coords()
    candidates = [source_coords[3], source_coords[0], source_coords[-1]]
    readonly = _primary_repo(dataset.store_factory).readonly_session("main").store

    assert job.filter_already_present(candidates, readonly) == candidates


def test_overwrite_chunks_rewrites_already_present_refs(tmp_path: Path) -> None:
    """Without this, a variable whose refs all point at the wrong source file could
    never be corrected: its own stale refs mark every file as already done."""
    dataset = _make_dataset(tmp_path)
    template_ds = _create_template_ds(4)
    template_utils.write_metadata(template_ds, dataset.store_factory)
    repo = _primary_repo(dataset.store_factory)
    job = _make_region_job(template_ds, region=slice(0, 4))

    _process_virtual(job, repo)
    snapshots_after_first = _snapshot_count(repo)

    # Resuming skips everything, which is what a plain re-run should do.
    VirtualTestRegionJob.process_worker_jobs(
        [job], dataset.store_factory, "main", 0, overwrite_chunks=False
    )
    assert _snapshot_count(repo) == snapshots_after_first

    # Asking for a rewrite writes the refs again rather than skipping them.
    VirtualTestRegionJob.process_worker_jobs(
        [job], dataset.store_factory, "main", 0, overwrite_chunks=True
    )
    assert _snapshot_count(repo) > snapshots_after_first
    _assert_store_values(repo.readonly_session("main").store, n_inits=4)


def test_filter_already_present_mixed_candidates(tmp_path: Path) -> None:
    # One filter call over a mix: already-emitted (dropped), not-yet-emitted (kept),
    # and an out-of-template label whose chunk_key is None (kept as remaining).
    dataset = _make_dataset(tmp_path)
    template_ds = _create_template_ds(4)
    template_utils.write_metadata(template_ds, dataset.store_factory)
    repo = _primary_repo(dataset.store_factory)
    # Emit only init 0's files.
    _process_virtual(_make_region_job(template_ds, region=slice(0, 1)), repo)

    present = VirtualTestSourceFileCoord(
        init_time=APPEND_DIM_START, lead_time=LEAD_TIMES[0]
    )
    absent = VirtualTestSourceFileCoord(
        init_time=APPEND_DIM_START + APPEND_DIM_FREQ, lead_time=LEAD_TIMES[0]
    )
    out_of_coords = VirtualTestSourceFileCoord(
        init_time=pd.Timestamp("2031-01-01"), lead_time=LEAD_TIMES[0]
    )

    job = _make_region_job(template_ds, region=slice(0, 4))
    readonly = repo.readonly_session("main").store
    remaining = job.filter_already_present([present, absent, out_of_coords], readonly)
    assert remaining == [absent, out_of_coords]


def test_sync_dims_to_grows_then_is_noop(tmp_path: Path) -> None:
    dataset = _make_dataset(tmp_path)
    # Initialize main empty (0 inits), as a virtual operational store starts.
    template_utils.write_metadata(_create_template_ds(0), dataset.store_factory)
    repo = _primary_repo(dataset.store_factory)
    full_template = _create_template_ds(4)
    job = _make_region_job(full_template, region=slice(0, 4))

    session = repo.writable_session("main")
    assert job._append_dim_size(session.store) == 0
    job.sync_dims_to([session.store], 3)
    session.commit("grow to 3")

    grown = xr.open_zarr(dataset.store_factory.primary_store(), decode_timedelta=True)
    assert grown.sizes["init_time"] == 3
    # Derived coord (dims init_time x lead_time) expanded alongside the append dim.
    assert grown["valid_time"].sizes["init_time"] == 3
    np.testing.assert_array_equal(
        grown["valid_time"].values, full_template.to_dataset()["valid_time"].values[:3]
    )
    np.testing.assert_array_equal(
        grown["init_time"].values, full_template.to_dataset()["init_time"].values[:3]
    )

    # Already covered -> no-op (no write, session stays clean).
    session = repo.writable_session("main")
    job.sync_dims_to([session.store], 3)
    assert not session.has_uncommitted_changes


def test_sync_dims_to_resizes_each_store_from_its_own_size(tmp_path: Path) -> None:
    """Replicas commit before the primary, so a partial commit can leave a replica
    ahead. sync_dims_to must append each store's own missing slice; appending the
    primary's slice to an already-grown store would duplicate positions.

    The test harness maps every store of one dataset to a single path, so we stand
    in for the ahead replica with a second, independent repo.
    """
    dataset = _make_dataset(tmp_path)
    template_utils.write_metadata(_create_template_ds(0), dataset.store_factory)
    primary_repo = _primary_repo(dataset.store_factory)

    ahead_repo = icechunk.Repository.create(
        icechunk.local_filesystem_storage(str(tmp_path / "ahead.icechunk"))
    )
    template_utils.write_metadata(
        _create_template_ds(0), ahead_repo.writable_session("main").store, mode="w-"
    )

    full_template = _create_template_ds(4)
    job = _make_region_job(full_template, region=slice(0, 4))

    # The ahead store committed a grow to 3 while the primary stayed at 0.
    ahead_session = ahead_repo.writable_session("main")
    job.sync_dims_to([ahead_session.store], 3)
    ahead_session.commit("ahead store grew before a partial commit")

    primary_session = primary_repo.writable_session("main")
    ahead_session = ahead_repo.writable_session("main")
    job.sync_dims_to([primary_session.store, ahead_session.store], 3)
    # The ahead store already covers 3 -> untouched; only the primary grows.
    assert not ahead_session.has_uncommitted_changes
    primary_session.commit("primary catches up")

    for repo in (primary_repo, ahead_repo):
        ds = xr.open_zarr(repo.readonly_session("main").store, decode_timedelta=True)
        assert ds.sizes["init_time"] == 3
        np.testing.assert_array_equal(
            ds["init_time"].values, full_template.to_dataset()["init_time"].values[:3]
        )


def test_yield_is_the_commit_unit(tmp_path: Path) -> None:
    dataset = _make_dataset(tmp_path)
    template_ds = _create_template_ds(4)
    template_utils.write_metadata(template_ds, dataset.store_factory)
    repo = _primary_repo(dataset.store_factory)

    # 4 inits x 2 leads = 8 candidate files, batched 2 at a time -> 4 yields.
    VirtualTestRegionJob.backfill_batch_files = 2
    job = _make_region_job(template_ds, region=slice(0, 4))
    before = _snapshot_count(repo)
    _process_virtual(job, repo)
    assert _snapshot_count(repo) - before == 4


def test_backfill_worker_commits_once_across_multiple_jobs(tmp_path: Path) -> None:
    # The core of the batching change: a worker handed several region jobs (one per
    # init, as get_jobs partitions a backfill) makes exactly ONE icechunk commit for
    # the whole worker, not one per job, and every init reads back.
    dataset = _make_dataset(tmp_path)
    template_ds = _create_template_ds(4)
    template_utils.write_metadata(template_ds, dataset.store_factory)
    repo = _primary_repo(dataset.store_factory)

    # A single sweep over the union of all jobs' coords (as the base generator does
    # for a backfill), so the whole worker is one commit.
    VirtualTestRegionJob.backfill_batch_files = 4 * N_LEADS
    worker_jobs = [
        _make_region_job(template_ds, region=slice(i, i + 1)) for i in range(4)
    ]

    before = _snapshot_count(repo)
    results = VirtualTestRegionJob.process_worker_jobs(
        worker_jobs,
        dataset.store_factory,
        "main",
        worker_index=0,
        overwrite_chunks=False,
    )
    assert results == {}
    assert _snapshot_count(repo) - before == 1
    _assert_all_values(dataset, n_inits=4)


def test_all_present_worker_makes_no_commit(tmp_path: Path) -> None:
    # A worker whose jobs are all already present yields no remaining coords; it must
    # skip the write loop (an empty icechunk commit would raise).
    dataset = _make_dataset(tmp_path)
    template_ds = _create_template_ds(4)
    template_utils.write_metadata(template_ds, dataset.store_factory)
    repo = _primary_repo(dataset.store_factory)

    VirtualTestRegionJob.backfill_batch_files = 4 * N_LEADS
    worker_jobs = [
        _make_region_job(template_ds, region=slice(i, i + 1)) for i in range(4)
    ]
    VirtualTestRegionJob.process_worker_jobs(
        worker_jobs,
        dataset.store_factory,
        "main",
        worker_index=0,
        overwrite_chunks=False,
    )
    after_first = _snapshot_count(repo)

    VirtualTestRegionJob.process_worker_jobs(
        worker_jobs,
        dataset.store_factory,
        "main",
        worker_index=0,
        overwrite_chunks=False,
    )
    assert _snapshot_count(repo) == after_first


def test_batched_driver_region_is_poisoned(tmp_path: Path) -> None:
    # The batched write loop spans every job's region, so a method that reads
    # self.region would silently narrow the batch to jobs[0]. The driver's region is
    # poisoned, so such a leak raises loudly instead of corrupting the write set.
    class RegionReadingJob(VirtualTestRegionJob):
        def process_virtual_refs(
            self,
            remaining: Sequence[VirtualTestSourceFileCoord],
        ) -> Iterator[
            Sequence[tuple[VirtualTestSourceFileCoord, Sequence[VirtualRef]]]
        ]:
            _ = self.region.start  # the leak the poison guards against
            yield from super().process_virtual_refs(remaining)

    dataset = _make_dataset(tmp_path)
    template_ds = _create_template_ds(4)
    template_utils.write_metadata(template_ds, dataset.store_factory)

    RegionReadingJob.backfill_batch_files = 4 * N_LEADS
    worker_jobs = [
        RegionReadingJob(
            tmp_store=Path("unused-tmp.zarr"),
            template_ds=template_ds,
            data_vars=[VirtualTestDataVar(name="temperature_2m")],
            append_dim="init_time",
            region=slice(i, i + 1),
            reformat_job_name="test",
            processing_mode="backfill",
        )
        for i in range(4)
    ]
    with pytest.raises(AssertionError, match=r"self\.region"):
        RegionReadingJob.process_worker_jobs(
            worker_jobs,
            dataset.store_factory,
            "main",
            worker_index=0,
            overwrite_chunks=False,
        )


def test_driver_receives_the_stores_ingested_through(tmp_path: Path) -> None:
    # A dataset's discover_available uses ingested_through to tell a coord that fills in
    # an existing position from one that extends the array, so the loop must hand it the
    # store's newest label rather than the template's.
    seen: list[Timestamp | None] = []

    class RecordingJob(VirtualTestRegionJob):
        def process_virtual_refs(
            self,
            remaining: Sequence[VirtualTestSourceFileCoord],
        ) -> Iterator[
            Sequence[tuple[VirtualTestSourceFileCoord, Sequence[VirtualRef]]]
        ]:
            seen.append(self.ingested_through)
            yield from super().process_virtual_refs(remaining)

    dataset = _make_dataset(tmp_path)
    template_utils.write_metadata(_create_template_ds(0), dataset.store_factory)
    full_template = _create_template_ds(4)
    RecordingJob.backfill_batch_files = 2 * N_LEADS

    for region in (slice(0, 2), slice(2, 4)):
        RecordingJob.process_worker_jobs(
            [
                RecordingJob(
                    tmp_store=Path("unused-tmp.zarr"),
                    template_ds=full_template,
                    data_vars=[VirtualTestDataVar(name="temperature_2m")],
                    append_dim="init_time",
                    region=region,
                    reformat_job_name="test",
                    processing_mode="backfill",
                )
            ],
            dataset.store_factory,
            "main",
            worker_index=0,
            overwrite_chunks=False,
        )

    init_times = full_template.to_dataset().get_index("init_time")
    assert seen == [None, init_times[1]]


class _PollsExhaustedError(Exception):
    """The scripted source has no more sweeps to answer."""


def _late_file_job(
    monkeypatch: pytest.MonkeyPatch,
    polls: list[list[tuple[int, int]]],
    *,
    unbuildable: Sequence[tuple[int, int]] = (),
) -> tuple[VirtualTestRegionJob, list[Timestamp | None]]:
    """An update over four inits whose source offers the (init, lead) files of one
    `polls` entry per sweep, and the `ingested_through` each sweep sees."""
    template_ds = _create_template_ds(4)
    init_times = template_ds.to_dataset().get_index("init_time")
    seen: list[Timestamp | None] = []
    remaining_polls = list(polls)

    class LateFileJob(VirtualTestRegionJob):
        process_virtual_refs = VirtualRegionJob.process_virtual_refs

        def discover_available(
            self, pending: list[VirtualTestSourceFileCoord]
        ) -> list[tuple[VirtualTestSourceFileCoord, int]]:
            seen.append(self.ingested_through)
            if not remaining_polls:
                raise _PollsExhaustedError
            labels = [
                (init_times[i], LEAD_TIMES[lead]) for i, lead in remaining_polls.pop(0)
            ]
            return [
                (coord, BLOCK_NBYTES)
                for coord in pending
                if (coord.init_time, coord.lead_time) in labels
            ]

        def file_refs(
            self,
            coord: VirtualTestSourceFileCoord,
            file_size: int,  # noqa: ARG002
        ) -> list[VirtualRef]:
            if (coord.init_time, coord.lead_time) in [
                (init_times[i], LEAD_TIMES[lead]) for i, lead in unbuildable
            ]:
                return []
            ((_, refs),) = next(
                VirtualTestRegionJob.process_virtual_refs(self, [coord])
            )
            return list(refs)

    monkeypatch.setattr(time, "sleep", lambda _: None)
    job = LateFileJob(
        tmp_store=Path("unused-tmp.zarr"),
        template_ds=template_ds,
        data_vars=[VirtualTestDataVar(name="temperature_2m")],
        append_dim="init_time",
        region=slice(0, 4),
        reformat_job_name="test",
        processing_mode="update",
    )
    return job, seen


def test_ingested_through_follows_the_jobs_own_commits(
    virtual_memory_repo: icechunk.Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A gate that admits files up to ingested_through strands a late file for a position
    # this job added unless it advances, and admits a file that extends the array if it
    # advances past what was committed.
    job, seen = _late_file_job(
        monkeypatch,
        polls=[[(1, 0), (2, 0)], [(0, 0)], [(1, 1)]],
        unbuildable=[(2, 0)],
    )

    with pytest.raises(_PollsExhaustedError):
        _process_virtual(job, virtual_memory_repo)

    newest_committed = APPEND_DIM_START + APPEND_DIM_FREQ
    assert seen == [None, newest_committed, newest_committed, newest_committed]
    store = virtual_memory_repo.readonly_session("main").store
    assert job.read_ingested_through(store) == newest_committed


def test_ingested_through_stays_put_when_the_commit_fails(
    virtual_memory_repo: icechunk.Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    job, _ = _late_file_job(monkeypatch, polls=[[(0, 0)]])
    monkeypatch.setattr(
        VirtualTestRegionJob, "_emit_refs", Mock(side_effect=ValueError("commit"))
    )

    with pytest.raises(ValueError, match="commit"):
        _process_virtual(job, virtual_memory_repo)

    assert job.ingested_through is None


# --- driver fork integration (operational + backfill routing) ---


def test_virtual_region_job_requires_virtual_config(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="icechunk_virtual_config"):
        VirtualTestDataset(
            primary_storage_config=StorageConfig(
                base_path=str(tmp_path), format=DatasetFormat.ICECHUNK
            ),
        )


def test_two_worker_backfill_disjoint(tmp_path: Path) -> None:
    dataset = _make_dataset(tmp_path)
    template_ds = _create_template_ds(4)
    template_utils.write_metadata(template_ds, dataset.store_factory)

    all_jobs = VirtualTestRegionJob.get_jobs(
        tmp_store=dataset._tmp_store(),
        template_ds=template_ds,
        append_dim="init_time",
        all_data_vars=dataset.template_config.data_vars,
        reformat_job_name="test",
    )
    # shards=None -> partition by chunks -> one region (one init) per job.
    assert len(all_jobs) == 4

    for worker_index in range(2):
        dataset._process_region_jobs(
            all_jobs=all_jobs,
            worker_index=worker_index,
            workers_total=2,
            reformat_job_name="test",
            template_ds=template_ds,
            # Distinct per worker, simulating separate pods
            tmp_store=tmp_path / f"worker-{worker_index}-tmp.zarr",
            update_template_with_results=False,
        )

    _assert_all_values(dataset, n_inits=4)
    # Temp branch cleaned up after finalize.
    assert list(_primary_repo(dataset.store_factory).list_branches()) == ["main"]


def test_virtual_operational_single_writer_expands_main(tmp_path: Path) -> None:
    dataset = _make_dataset(tmp_path)
    # Start with an empty main (no future NaNs), then operationally expand it.
    template_utils.write_metadata(_create_template_ds(0), dataset.store_factory)
    full_template = _create_template_ds(4)
    job = _make_region_job(full_template, region=slice(0, 4), processing_mode="update")

    dataset._run_virtual_operational_update(
        [job], worker_index=0, workers_total=1, poll_deadline=pd.Timestamp.max
    )

    # Single writer committed straight to main (no temp branch ever created).
    assert list(_primary_repo(dataset.store_factory).list_branches()) == ["main"]
    _assert_all_values(dataset, n_inits=4)


def test_update_still_commits_per_tick(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Batching commits per worker for backfill must not collapse the update cadence:
    # the operational update still commits once per yielded tick, so readers see each
    # tick's files within seconds rather than waiting for the whole window.
    dataset = _make_dataset(tmp_path)
    template_utils.write_metadata(_create_template_ds(0), dataset.store_factory)
    repo = _primary_repo(dataset.store_factory)
    full_template = _create_template_ds(4)

    # 4 inits x 2 leads = 8 files, yielded 2 at a time -> 4 ticks -> 4 commits.
    VirtualTestRegionJob.backfill_batch_files = 2
    job = _make_region_job(full_template, region=slice(0, 4), processing_mode="update")

    before = _snapshot_count(repo)
    with caplog.at_level("INFO"):
        dataset._run_virtual_operational_update(
            [job], worker_index=0, workers_total=1, poll_deadline=pd.Timestamp.max
        )
    assert _snapshot_count(repo) - before == 4
    _assert_all_values(dataset, n_inits=4)
    commits = [
        r.getMessage()
        for r in caplog.records
        if r.getMessage().startswith("Committed ")
    ]
    assert len(commits) == 4
    assert all("arrays=1 prepare=" in message for message in commits)
    assert all(message.endswith("resized=True") for message in commits)


def test_update_routes_virtual_to_single_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Exercise the production entry point: update() must detect virtual via
    # issubclass and route to the single-writer path (not _process_region_jobs).
    dataset = _make_dataset(tmp_path)
    template_utils.write_metadata(_create_template_ds(0), dataset.store_factory)
    full_template = _create_template_ds(4)
    job = _make_region_job(full_template, region=slice(0, 4), processing_mode="update")

    monkeypatch.setattr(
        VirtualTestRegionJob,
        "operational_update_jobs",
        classmethod(lambda cls, **kwargs: ([job], full_template)),
    )
    dataset.update("test")

    assert list(_primary_repo(dataset.store_factory).list_branches()) == ["main"]
    _assert_all_values(dataset, n_inits=4)


def test_virtual_operational_rejects_multiple_jobs(tmp_path: Path) -> None:
    # One active-window job whose generator polls all still-missing files; a
    # second job would run sequentially and could be starved by the first's poll.
    dataset = _make_dataset(tmp_path)
    template_utils.write_metadata(_create_template_ds(0), dataset.store_factory)
    full_template = _create_template_ds(4)
    jobs = [
        _make_region_job(full_template, region=slice(0, 2)),
        _make_region_job(full_template, region=slice(2, 4)),
    ]
    with pytest.raises(AssertionError, match="single active-window job"):
        dataset._run_virtual_operational_update(
            jobs, worker_index=0, workers_total=1, poll_deadline=pd.Timestamp.max
        )


def test_validate_dataset_on_virtual_skips_shard_check(tmp_path: Path) -> None:
    # Virtual stores have shards=None and intentionally-missing chunks for
    # partially-published inits, so CheckExpectedShards must be skipped.
    dataset = _make_dataset(tmp_path)
    template_utils.write_metadata(_create_template_ds(4), dataset.store_factory)
    repo = _primary_repo(dataset.store_factory)
    # Emit only inits 0-1; inits 2-3 stay missing (a partially-published state).
    _process_virtual(_make_region_job(_create_template_ds(4), region=slice(0, 2)), repo)
    dataset.validate_dataset("test")  # must not raise


# --- virtual operational validators (completeness + decode health) ---


def _backfilled_store(
    dataset: VirtualTestDataset, template_ds: xr.DataTree, *, emit: slice
) -> icechunk.IcechunkStore:
    """Pre-size main to the template, emit refs for `emit`, return the readonly store."""
    template_utils.write_metadata(template_ds, dataset.store_factory)
    repo = _primary_repo(dataset.store_factory)
    _process_virtual(_make_region_job(template_ds, region=emit), repo)
    return repo.readonly_session("main").store


def _updated_store(
    dataset: VirtualTestDataset, template_ds: xr.DataTree, *, emit: Sequence[slice]
) -> icechunk.IcechunkStore:
    """The store an operational update leaves: the append dim grows only as far as the
    refs written, so its extent is where ingestion has reached."""
    template_utils.write_metadata(_create_template_ds(0), dataset.store_factory)
    repo = _primary_repo(dataset.store_factory)
    for region in emit:
        _process_virtual(_make_region_job(template_ds, region=region), repo)
    return repo.readonly_session("main").store


def test_representative_probe_loc_supplements_only_unpinned_multi_chunk_dims() -> None:
    """The probe cell adds a label only where out_loc leaves a multi-chunk dim free."""
    template_ds = _create_template_ds(4)
    job = _make_region_job(template_ds, region=slice(0, 4))
    coord = job.source_file_coords()[0]
    var = job.representative_var(coord)

    # out_loc pins both multi-chunk dims here and the spatial dims are single-chunk.
    assert dict(job.representative_probe_loc(coord, var)) == dict(coord.out_loc())


def _virtual_context(
    job: VirtualTestRegionJob, store: icechunk.IcechunkStore, ds: xr.Dataset
) -> validation.ValidationContext:
    return validation.ValidationContext(
        store=store, ds=ds, append_dim=job.append_dim, region_job=job
    )


def test_check_virtual_manifest_completeness_passes(tmp_path: Path) -> None:
    # Default (1.0,): every position in the window must be fully present.
    dataset = _make_dataset(tmp_path)
    template_ds = _create_template_ds(4)
    store = _backfilled_store(dataset, template_ds, emit=slice(0, 4))
    job = _make_region_job(template_ds, region=slice(0, 4))

    result = validation.CheckVirtualManifestCompleteness().check(
        _virtual_context(job, store, xr.open_zarr(store, decode_timedelta=True))
    )
    assert result.passed, result.message


def test_check_virtual_manifest_completeness_detects_hole_below_extent(
    tmp_path: Path,
) -> None:
    # A gap under the store's extent is a real hole: ingest inits 0-1 and 3, leaving
    # init 2 empty. Init 3 keeps init 2 in the expected set, so the default (1.0,) fails.
    dataset = _make_dataset(tmp_path)
    template_ds = _create_template_ds(4)
    store = _updated_store(dataset, template_ds, emit=[slice(0, 2), slice(3, 4)])
    job = _make_region_job(template_ds, region=slice(0, 4))

    result = validation.CheckVirtualManifestCompleteness().check(
        _virtual_context(job, store, xr.open_zarr(store, decode_timedelta=True))
    )
    assert not result.passed
    assert "Incomplete" in result.message


@pytest.fixture
def manifest_with_source_gaps(tmp_path: Path) -> validation.ValidationContext:
    dataset = _make_dataset(tmp_path)
    template_ds = _create_template_ds(4)
    template_utils.write_metadata(_create_template_ds(0), dataset.store_factory)
    repo = _primary_repo(dataset.store_factory)
    _process_virtual(_make_region_job(template_ds, region=slice(0, 2)), repo)
    newest_job = _make_region_job(template_ds, region=slice(3, 4))
    first_file, _ = newest_job.source_file_coords()
    newest_job.process_virtual(repo, [], "main", [first_file])
    store = repo.readonly_session("main").store
    return _virtual_context(
        _make_region_job(template_ds, region=slice(0, 4)),
        store,
        xr.open_zarr(store, decode_timedelta=True),
    )


def test_manifest_completeness_rejects_unpublished_hole_by_default(
    manifest_with_source_gaps: validation.ValidationContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        VirtualTestRegionJob, "discover_available", lambda self, pending: []
    )
    assert (
        not validation.CheckVirtualManifestCompleteness(min_present_fraction=(0.5, 1.0))
        .check(manifest_with_source_gaps)
        .passed
    )


def test_manifest_completeness_excuses_unpublished_files_at_every_position(
    manifest_with_source_gaps: validation.ValidationContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        VirtualTestRegionJob, "discover_available", lambda self, pending: []
    )
    result = validation.CheckVirtualManifestCompleteness(
        source_has_permanent_gaps=True
    ).check(manifest_with_source_gaps)
    assert result.passed, result.message


@pytest.mark.parametrize(
    ("missing_init", "passes"),
    [(2, False), (3, True)],
    ids=["interior-requires-all-published-files", "newest-allows-half-ingested"],
)
def test_manifest_completeness_applies_tiers_to_published_files(
    manifest_with_source_gaps: validation.ValidationContext,
    monkeypatch: pytest.MonkeyPatch,
    missing_init: int,
    passes: bool,
) -> None:
    published = APPEND_DIM_START + missing_init * APPEND_DIM_FREQ

    def discover(
        self: VirtualTestRegionJob, pending: list[VirtualTestSourceFileCoord]
    ) -> list[tuple[VirtualTestSourceFileCoord, int]]:
        return [
            (coord, BLOCK_NBYTES)
            for coord in pending
            if coord.init_time == published and coord.lead_time == LEAD_TIMES[-1]
        ]

    monkeypatch.setattr(VirtualTestRegionJob, "discover_available", discover)
    result = validation.CheckVirtualManifestCompleteness(
        source_has_permanent_gaps=True, min_present_fraction=(0.5, 1.0)
    ).check(manifest_with_source_gaps)
    assert result.passed is passes, result.message


def test_check_virtual_manifest_completeness_ignores_unpublished_newest(
    tmp_path: Path,
) -> None:
    # Ingest inits 0-2 but not the newest (init 3): the window always runs ahead of what
    # the source has published, so the default (1.0,) passes with no tier tuning.
    dataset = _make_dataset(tmp_path)
    template_ds = _create_template_ds(4)
    store = _updated_store(dataset, template_ds, emit=[slice(0, 3)])
    job = _make_region_job(template_ds, region=slice(0, 4))

    result = validation.CheckVirtualManifestCompleteness().check(
        _virtual_context(job, store, xr.open_zarr(store, decode_timedelta=True))
    )
    assert result.passed, result.message


def test_check_virtual_manifest_completeness_thresholds_apply_to_ingested(
    tmp_path: Path,
) -> None:
    # Tiers index the ingested positions, so the newest *ingested* init (2) takes the
    # leading tier -- init 3 is unpublished and out of the picture entirely.
    dataset = _make_dataset(tmp_path)
    template_ds = _create_template_ds(4)
    template_utils.write_metadata(_create_template_ds(0), dataset.store_factory)
    repo = _primary_repo(dataset.store_factory)
    _process_virtual(_make_region_job(template_ds, region=slice(0, 2)), repo)
    partial_job = _make_region_job(template_ds, region=slice(2, 3))
    coords = partial_job.source_file_coords()
    partial_job.process_virtual(repo, [], "main", coords[: len(coords) // 2])
    store = repo.readonly_session("main").store
    job = _make_region_job(template_ds, region=slice(0, 4))
    context = _virtual_context(job, store, xr.open_zarr(store, decode_timedelta=True))

    assert (
        validation.CheckVirtualManifestCompleteness(min_present_fraction=(0.4, 1.0))
        .check(context)
        .passed
    )
    result = validation.CheckVirtualManifestCompleteness().check(context)
    assert not result.passed
    assert "Incomplete" in result.message


def test_check_virtual_manifest_completeness_fails_when_window_too_short(
    tmp_path: Path,
) -> None:
    # A 1-position window can't satisfy a 2-tier threshold: fail loudly, never silently pass.
    dataset = _make_dataset(tmp_path)
    template_ds = _create_template_ds(4)
    store = _backfilled_store(dataset, template_ds, emit=slice(0, 1))
    job = _make_region_job(template_ds, region=slice(0, 1))

    result = validation.CheckVirtualManifestCompleteness(
        min_present_fraction=(0.5, 1.0)
    ).check(_virtual_context(job, store, xr.open_zarr(store, decode_timedelta=True)))
    assert not result.passed
    assert "need at least 2" in result.message


def test_check_virtual_manifest_completeness_zero_tier_excuses_newest(
    tmp_path: Path,
) -> None:
    # A 0.0 leading tier is how a position whose files have not published yet is
    # excused, while every older position is still held to a whole 1.0.
    dataset = _make_dataset(tmp_path)
    template_ds = _create_template_ds(4)
    template_utils.write_metadata(_create_template_ds(0), dataset.store_factory)
    repo = _primary_repo(dataset.store_factory)
    _process_virtual(_make_region_job(template_ds, region=slice(0, 2)), repo)
    partial_job = _make_region_job(template_ds, region=slice(2, 3))
    coords = partial_job.source_file_coords()
    partial_job.process_virtual(repo, [], "main", coords[: len(coords) // 2])
    store = repo.readonly_session("main").store
    job = _make_region_job(template_ds, region=slice(0, 4))
    ds = xr.open_zarr(store, decode_timedelta=True)

    context = _virtual_context(job, store, ds)
    assert (
        validation.CheckVirtualManifestCompleteness(min_present_fraction=(0.0, 1.0))
        .check(context)
        .passed
    )
    assert not validation.CheckVirtualManifestCompleteness().check(context).passed


def test_check_virtual_manifest_completeness_selects_files_by_variable(
    tmp_path: Path,
) -> None:
    # An instance checks only the files carrying its own variables, and a filter
    # matching nothing raises as a config error rather than vacuously passing.
    dataset = _make_dataset(tmp_path)
    template_ds = _create_template_ds(4)
    store = _backfilled_store(dataset, template_ds, emit=slice(0, 4))
    job = _make_region_job(template_ds, region=slice(0, 4))
    context = _virtual_context(job, store, xr.open_zarr(store, decode_timedelta=True))
    (var_path,) = [var.path for var in job.data_vars]

    assert (
        validation.CheckVirtualManifestCompleteness(include_vars=[var_path])
        .check(context)
        .passed
    )

    with pytest.raises(ValueError, match="selects no variables"):
        validation.CheckVirtualManifestCompleteness(exclude_vars=[var_path]).check(
            context
        )
    with pytest.raises(ValueError, match="unknown variables"):
        validation.CheckVirtualManifestCompleteness(include_vars=["not_a_var"]).check(
            context
        )


def test_check_virtual_manifest_completeness_rejects_loose_last_tier() -> None:
    # The last tier holds for every older append-dim position, so anything under 1.0
    # would permanently accept incomplete data rather than ever failing on it.
    with pytest.raises(ValidationError, match=r"must be 1\.0"):
        validation.CheckVirtualManifestCompleteness(min_present_fraction=(1.0, 0.8))


def test_check_virtual_decode_health_passes(tmp_path: Path) -> None:
    dataset = _make_dataset(tmp_path)
    template_ds = _create_template_ds(4)
    store = _backfilled_store(dataset, template_ds, emit=slice(0, 4))
    job = _make_region_job(template_ds, region=slice(0, 4))
    ds = xr.open_zarr(store, decode_timedelta=True)

    result = validation.CheckVirtualDecodeHealth().check(
        _virtual_context(job, store, ds)
    )
    assert result.passed, result.message
    assert "all readable" in result.message
    # Default positions=1: targets the newest present position, not an older one.
    assert str(ds.get_index("init_time")[-1]) in result.message


def test_check_virtual_decode_health_only_decodes_present_refs(tmp_path: Path) -> None:
    # Emit inits 0-1 of a 4-init window. The absent inits 2-3 must NOT be decoded (which
    # would read fill-value NaN and false-fail); decode-health checks the latest *present*
    # init (1), whose refs decode to real data -> passes.
    dataset = _make_dataset(tmp_path)
    template_ds = _create_template_ds(4)
    store = _backfilled_store(dataset, template_ds, emit=slice(0, 2))
    job = _make_region_job(template_ds, region=slice(0, 4))
    ds = xr.open_zarr(store, decode_timedelta=True)

    result = validation.CheckVirtualDecodeHealth().check(
        _virtual_context(job, store, ds)
    )
    assert result.passed, result.message
    assert str(ds.get_index("init_time")[1]) in result.message


def test_check_virtual_decode_health_fails_when_no_present_refs(tmp_path: Path) -> None:
    # Pre-sized but empty store: source files are expected but none are ingested, so there
    # is nothing to decode -> fail loudly rather than silently pass.
    dataset = _make_dataset(tmp_path)
    template_ds = _create_template_ds(4)
    template_utils.write_metadata(template_ds, dataset.store_factory)
    store = _primary_repo(dataset.store_factory).readonly_session("main").store
    job = _make_region_job(template_ds, region=slice(0, 4))

    result = validation.CheckVirtualDecodeHealth().check(
        _virtual_context(job, store, xr.open_zarr(store, decode_timedelta=True))
    )
    assert not result.passed
    assert "No present references" in result.message


def _overwrite_messages_with_nan(tmp_path: Path, *, init_idx: int) -> None:
    """Replace every lead's message block for one init with all-NaN values."""
    messages = tmp_path / "messages.bin"
    data = bytearray(messages.read_bytes())
    nan_block = np.full(N_LAT * N_LON, np.nan, dtype="<f8").tobytes()
    for lead_idx in range(N_LEADS):
        offset, length = _message_offset_length(init_idx, lead_idx)
        data[offset : offset + length] = nan_block
    messages.write_bytes(bytes(data))


def test_check_virtual_decode_health_detects_unreadable_ref(tmp_path: Path) -> None:
    # A present ref whose bytes decode to all-NaN is unreadable data. Overwrite init 0's
    # message blocks with NaN, emit only init 0, and assert decode-health flags the var.
    dataset = _make_dataset(tmp_path)
    _overwrite_messages_with_nan(tmp_path, init_idx=0)

    template_ds = _create_template_ds(1)
    store = _backfilled_store(dataset, template_ds, emit=slice(0, 1))
    job = _make_region_job(template_ds, region=slice(0, 1))

    result = validation.CheckVirtualDecodeHealth().check(
        _virtual_context(job, store, xr.open_zarr(store, decode_timedelta=True))
    )
    assert not result.passed
    assert "entirely NaN" in result.message


def test_check_virtual_decode_health_requires_explicit_all_nan_allowlist(
    tmp_path: Path,
) -> None:
    dataset = _make_dataset(tmp_path)
    _overwrite_messages_with_nan(tmp_path, init_idx=0)

    template_ds = _create_template_ds(1, fill_value=-50.0)
    store = _backfilled_store(dataset, template_ds, emit=slice(0, 1))
    job = _make_region_job(template_ds, region=slice(0, 1))
    ds = xr.open_zarr(store, decode_timedelta=True)
    assert ds["temperature_2m"].encoding["_FillValue"] == -50.0

    automatic = validation.CheckVirtualDecodeHealth().check(
        _virtual_context(job, store, ds)
    )
    assert not automatic.passed
    assert "entirely NaN" in automatic.message

    explicit = validation.CheckVirtualDecodeHealth(
        allow_all_nan_vars=("temperature_2m",)
    ).check(_virtual_context(job, store, ds))
    assert explicit.passed, explicit.message


def test_check_virtual_decode_health_all_nan_allowlist_requires_present_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _make_dataset(tmp_path)
    _overwrite_messages_with_nan(tmp_path, init_idx=0)
    template_ds = _create_template_ds(1)
    store = _backfilled_store(dataset, template_ds, emit=slice(0, 1))
    job = _make_region_job(template_ds, region=slice(0, 1))
    monkeypatch.setattr(
        validation.CheckVirtualDecodeHealth,
        "_sampled_refs_present",
        staticmethod(lambda *args: False),
    )

    result = validation.CheckVirtualDecodeHealth(
        allow_all_nan_vars=("temperature_2m",)
    ).check(_virtual_context(job, store, xr.open_zarr(store, decode_timedelta=True)))
    assert not result.passed
    assert "sampled chunk reference is missing" in result.message


def test_check_virtual_decode_health_rejects_unknown_all_nan_var(
    tmp_path: Path,
) -> None:
    dataset = _make_dataset(tmp_path)
    template_ds = _create_template_ds(1)
    store = _backfilled_store(dataset, template_ds, emit=slice(0, 1))
    job = _make_region_job(template_ds, region=slice(0, 1))

    with pytest.raises(ValueError, match="unknown allow_all_nan_vars"):
        validation.CheckVirtualDecodeHealth(allow_all_nan_vars=("not_a_var",)).check(
            _virtual_context(job, store, xr.open_zarr(store, decode_timedelta=True))
        )


def test_check_virtual_decode_health_skips_vars_without_reference(
    tmp_path: Path,
) -> None:
    # An all-absent presence map fails without decoding; a present NaN ref fails
    # after decoding its fill values.
    dataset = _make_dataset(tmp_path)
    messages = tmp_path / "messages.bin"
    data = bytearray(messages.read_bytes())
    nan_block = np.full(N_LAT * N_LON, np.nan, dtype="<f8").tobytes()
    for lead_idx in range(N_LEADS):
        offset, length = _message_offset_length(0, lead_idx)
        data[offset : offset + length] = nan_block
    messages.write_bytes(bytes(data))

    template_ds = _create_template_ds(1)
    store = _backfilled_store(dataset, template_ds, emit=slice(0, 1))
    job = _make_region_job(template_ds, region=slice(0, 1))
    context = _virtual_context(job, store, xr.open_zarr(store, decode_timedelta=True))

    skipped = validation.CheckVirtualDecodeHealth(
        reference_presence=lambda var_path, out_loc: {None: False}
    ).check(context)
    assert not skipped.passed
    assert skipped.checked_count == 0
    assert "No sampled variable had a reference" in skipped.message

    present = validation.CheckVirtualDecodeHealth(
        reference_presence=lambda var_path, out_loc: {None: True}
    ).check(context)
    assert not present.passed
    assert "entirely NaN" in present.message


def test_validate_dataset_requires_region_job_for_virtual_validator(
    tmp_path: Path,
) -> None:
    dataset = _make_dataset(tmp_path)
    store = _backfilled_store(dataset, _create_template_ds(4), emit=slice(0, 4))
    with pytest.raises(AssertionError, match="require a region_job"):
        validation.validate_dataset(
            [validation.CheckVirtualManifestCompleteness()],
            store=store,
            append_dim="init_time",
            dataset_id="test",
        )


def test_validate_dataset_wires_virtual_validators(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The dataset lists the virtual validators in validators(); validate_dataset must
    # build the operational-window region job and dispatch the context to them.
    dataset = _make_dataset(tmp_path)
    template_ds = _create_template_ds(4)
    _backfilled_store(dataset, template_ds, emit=slice(0, 4))
    job = _make_region_job(template_ds, region=slice(0, 4), processing_mode="update")

    monkeypatch.setattr(
        VirtualTestRegionJob,
        "operational_update_jobs",
        classmethod(lambda cls, **kwargs: ([job], template_ds)),
    )
    monkeypatch.setattr(
        VirtualTestDataset,
        "validators",
        lambda self: (
            validation.CheckVirtualManifestCompleteness(),
            validation.CheckVirtualDecodeHealth(),
        ),
    )
    dataset.validate_dataset("test")  # must not raise


def test_process_virtual_writes_refs_to_replica(tmp_path: Path) -> None:
    # Replica emit path + replicas-then-primary commit: both stores get every ref.
    dataset = _make_dataset(tmp_path)
    template_utils.write_metadata(_create_template_ds(0), dataset.store_factory)
    primary_repo = _primary_repo(dataset.store_factory)
    replica_repo = _make_replica_repo(tmp_path, dataset)
    template_utils.write_metadata(
        _create_template_ds(0), replica_repo.writable_session("main").store, mode="w-"
    )

    job = _make_region_job(_create_template_ds(4), region=slice(0, 4))
    _process_virtual(job, primary_repo, [replica_repo])

    for repo in (primary_repo, replica_repo):
        _assert_store_values(repo.readonly_session("main").store, n_inits=4)


def test_process_virtual_recovers_when_replica_ahead(tmp_path: Path) -> None:
    # Replicas commit before the primary, so a partial commit can leave a replica
    # ahead. The next fire derives work from the (behind) primary and replays on
    # both stores; the replica replay is idempotent (no duplicate positions).
    dataset = _make_dataset(tmp_path)
    template_utils.write_metadata(_create_template_ds(0), dataset.store_factory)
    primary_repo = _primary_repo(dataset.store_factory)
    replica_repo = _make_replica_repo(tmp_path, dataset)
    template_utils.write_metadata(
        _create_template_ds(0), replica_repo.writable_session("main").store, mode="w-"
    )

    # Partial commit: the replica committed (grew to 4 + refs); the primary did not.
    _process_virtual(
        _make_region_job(_create_template_ds(4), region=slice(0, 4)), replica_repo
    )
    primary_now = xr.open_zarr(
        primary_repo.readonly_session("main").store, decode_timedelta=True
    )
    assert primary_now.sizes["init_time"] == 0
    _assert_store_values(replica_repo.readonly_session("main").store, n_inits=4)

    # Next fire catches the primary up and idempotently replays on the replica.
    _process_virtual(
        _make_region_job(_create_template_ds(4), region=slice(0, 4)),
        primary_repo,
        [replica_repo],
    )
    for repo in (primary_repo, replica_repo):
        _assert_store_values(repo.readonly_session("main").store, n_inits=4)


def test_refresh_metadata_applies_to_replica_repos(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A deployed template fix must reach every repo, not just the primary; a
    # replica left stale would drift from what primary readers see.
    dataset = _make_dataset(tmp_path)
    template_ds = _create_template_ds(2)
    template_utils.write_metadata(template_ds, dataset.store_factory)
    primary_repo = _primary_repo(dataset.store_factory)
    replica_repo = _make_replica_repo(tmp_path, dataset)
    template_utils.write_metadata(
        _create_template_ds(2), replica_repo.writable_session("main").store, mode="w-"
    )
    _process_virtual(
        _make_region_job(template_ds, region=slice(0, 2)), primary_repo, [replica_repo]
    )

    # The test harness collapses a dataset's replicas onto the primary path, so
    # route refresh_store_metadata's store enumeration to the independent replica.
    def fake_replica_stores(
        _self: StoreFactory, writable: bool = False, branch: str = "main"
    ) -> list[Any]:
        assert writable
        return [replica_repo.writable_session(branch).store]

    monkeypatch.setattr(StoreFactory, "replica_stores", fake_replica_stores)

    fixed = _create_template_ds(2)
    fixed["temperature_2m"].attrs["comment"] = "deployed metadata fix"
    fixed["temperature_2m"].encoding.update(fill_value=-9999.0, _FillValue=-9999.0)
    job = _make_region_job(fixed, region=slice(0, 2), processing_mode="update")
    replica_snapshots_before = _snapshot_count(replica_repo)
    job.refresh_metadata(dataset.store_factory, tmp_path / "refresh_tmp.zarr")

    assert _snapshot_count(replica_repo) == replica_snapshots_before + 1
    for repo in (primary_repo, replica_repo):
        ds = xr.open_zarr(repo.readonly_session("main").store, decode_timedelta=True)
        assert ds["temperature_2m"].attrs["comment"] == "deployed metadata fix"
        assert ds["temperature_2m"].encoding["fill_value"] == -9999.0
        assert ds["temperature_2m"].encoding["_FillValue"] == -9999.0


def test_refresh_metadata_empty_store_returns_without_commit(tmp_path: Path) -> None:
    # Initial sizing is the backfill's job: a refresh on a store whose append dim is
    # size 0 must write and commit nothing, even when the template carries a fix.
    dataset = _make_dataset(tmp_path)
    template_utils.write_metadata(_create_template_ds(0), dataset.store_factory)
    repo = _primary_repo(dataset.store_factory)

    fixed = _create_template_ds(4)
    fixed["temperature_2m"].attrs["comment"] = "deployed metadata fix"
    job = _make_region_job(fixed, region=slice(0, 4), processing_mode="update")
    snapshots_before = _snapshot_count(repo)
    job.refresh_metadata(dataset.store_factory, tmp_path / "refresh_tmp.zarr")
    assert _snapshot_count(repo) == snapshots_before


def test_virtual_operational_second_fire_sees_no_new_work(tmp_path: Path) -> None:
    dataset = _make_dataset(tmp_path)
    template_utils.write_metadata(_create_template_ds(0), dataset.store_factory)
    full_template = _create_template_ds(4)

    def fire() -> None:
        job = _make_region_job(
            full_template, region=slice(0, 4), processing_mode="update"
        )
        dataset._run_virtual_operational_update(
            [job], worker_index=0, workers_total=1, poll_deadline=pd.Timestamp.max
        )

    fire()
    repo = _primary_repo(dataset.store_factory)
    snapshots_after_first = _snapshot_count(repo)
    # The first fire's append must not delete spatial_ref (value == fill_value),
    # or the next fire's refresh would restore it and commit every fire.
    spatial_ref_chunk = _main_store_bytes(dataset.store_factory, "spatial_ref/c")
    assert spatial_ref_chunk is not None

    # No new data and no template drift -> no new commits: the metadata refresh's
    # unconsolidated render is byte-identical to what appends leave in the store.
    fire()
    assert _snapshot_count(repo) == snapshots_after_first
    assert (
        _main_store_bytes(dataset.store_factory, "spatial_ref/c") == spatial_ref_chunk
    )


def test_virtual_backfill_then_fire_leaves_metadata_stable(tmp_path: Path) -> None:
    # The prod sequence that exposed writer misalignment: a backfill through
    # parallel_setup/finalize, then an operational fire whose refresh should
    # find nothing to fix.
    dataset = _make_dataset(tmp_path)
    template_ds = _create_template_ds(4)
    # Seed with consolidated metadata (as older code wrote) to prove the
    # backfill's own metadata writes remove it.
    template_utils.write_metadata(template_ds, dataset.store_factory)

    all_jobs = VirtualTestRegionJob.get_jobs(
        tmp_store=dataset._tmp_store(),
        template_ds=template_ds,
        append_dim="init_time",
        all_data_vars=dataset.template_config.data_vars,
        reformat_job_name="test",
    )
    dataset._process_region_jobs(
        all_jobs=all_jobs,
        worker_index=0,
        workers_total=1,
        reformat_job_name="test",
        template_ds=template_ds,
        tmp_store=tmp_path / "worker-tmp.zarr",
        update_template_with_results=False,
    )

    root_metadata = _main_store_bytes(dataset.store_factory, "zarr.json")
    assert root_metadata is not None
    assert json.loads(root_metadata).get("consolidated_metadata") is None
    assert _main_store_bytes(dataset.store_factory, "spatial_ref/c") is not None

    repo = _primary_repo(dataset.store_factory)
    snapshots_after_backfill = _snapshot_count(repo)
    job = _make_region_job(template_ds, region=slice(0, 4), processing_mode="update")
    dataset._run_virtual_operational_update(
        [job], worker_index=0, workers_total=1, poll_deadline=pd.Timestamp.max
    )
    assert _snapshot_count(repo) == snapshots_after_backfill


def test_serializer_threads_through_expansion_without_decoding(tmp_path: Path) -> None:
    """A GribberishCodec serializer (decode-only) must survive dimension expansion
    and ref emit without ever being invoked. We never decode here (no real GRIB) -
    we assert the codec persists in metadata and the ref lands in the manifest."""
    dataset = _make_dataset(tmp_path)
    serializer = GribberishCodec(var="TMP").to_dict()
    template_utils.write_metadata(
        _create_template_ds(1, serializer=serializer), dataset.store_factory
    )
    repo = _primary_repo(dataset.store_factory)

    full_template = _create_template_ds(2, serializer=serializer)
    job = _make_region_job(full_template, region=slice(0, 2))

    session = repo.writable_session("main")
    job.sync_dims_to([session.store], 2)
    new_init = APPEND_DIM_START + APPEND_DIM_FREQ
    job._emit_refs(
        [session.store],
        [
            VirtualRef(
                job.data_vars[0],
                {"init_time": new_init, "lead_time": LEAD_TIMES[0]},
                VirtualTestRegionJob.messages_url,
                *_message_offset_length(1, 0),
            )
        ],
    )
    session.commit("expand + ref")

    readonly = repo.readonly_session("main").store
    array = zarr.open_group(readonly, mode="r")["temperature_2m"]
    assert isinstance(array, zarr.Array)
    assert isinstance(array.metadata, ArrayV3Metadata)
    codec_dicts = [
        codec.to_dict() if hasattr(codec, "to_dict") else codec
        for codec in array.metadata.codecs
    ]
    assert {"name": "gribberish", "configuration": {"var": "TMP"}} in codec_dicts
    assert asyncio.run(readonly.exists("temperature_2m/c/1/0/0/0")) is True


def test_exists_many_retries_only_failed_keys() -> None:
    """A transient error on one key re-probes only that key, not the whole batch."""
    calls: dict[str, int] = {}

    class FlakyStore:
        async def exists(self, key: str) -> bool:
            calls[key] = calls.get(key, 0) + 1
            if key == "b" and calls[key] == 1:
                raise RuntimeError("transient")
            return key != "c"  # "c" is genuinely absent

    result = _exists_many(cast("icechunk.IcechunkStore", FlakyStore()), ["a", "b", "c"])
    assert result == {"a": True, "b": True, "c": False}
    # "a"/"c" succeeded on the first attempt and are not re-probed; only "b" retries.
    assert calls == {"a": 1, "b": 2, "c": 1}


def test_exists_many_raises_after_exhausting_attempts() -> None:
    class DeadStore:
        async def exists(self, _key: str) -> bool:
            raise RuntimeError("object store down")

    with pytest.raises(RuntimeError, match="object store down"):
        _exists_many(cast("icechunk.IcechunkStore", DeadStore()), ["a"], max_attempts=2)


def test_virtual_poll_deadline_anchors_to_scheduled_fire(tmp_path: Path) -> None:
    # The fixture's update fires daily at 00:00 with a 5 minute pod deadline, so polling
    # runs to 30s before that deadline.
    dataset = _make_dataset(tmp_path)
    fire_deadline = pd.Timestamp("2026-08-02T00:04:30")

    assert dataset._virtual_poll_deadline(pd.Timestamp("2026-08-02T00:00")) == (
        fire_deadline
    )
    # A pod replacing an evicted one stops when the pod it replaced would have, rather
    # than polling on from its own later start.
    assert dataset._virtual_poll_deadline(pd.Timestamp("2026-08-02T00:01")) == (
        fire_deadline
    )


def test_update_window_ends_at_the_scheduled_fire(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _make_dataset(tmp_path)
    template_utils.write_metadata(_create_template_ds(6), dataset.store_factory)

    # A pod replacing an evicted one: it starts after the step following its fire has
    # published, but covers the steps its fire was given.
    fire_time = APPEND_DIM_START + 5 * APPEND_DIM_FREQ + pd.Timedelta("1h")
    monkeypatch.setattr(
        pd.Timestamp,
        "now",
        classmethod(lambda *args, **kwargs: fire_time + APPEND_DIM_FREQ),
    )
    monkeypatch.setattr(
        ReformatCronJob, "previous_fire_time", lambda self, now: fire_time
    )
    monkeypatch.setattr(
        VirtualTestDataset,
        "_get_template",
        lambda self, end: _create_template_ds(
            len(
                pd.date_range(
                    APPEND_DIM_START, end, freq=APPEND_DIM_FREQ, inclusive="left"
                )
            )
        ),
    )
    driven: list[VirtualTestRegionJob] = []
    monkeypatch.setattr(
        VirtualTestRegionJob,
        "process_virtual_worker_jobs",
        classmethod(
            lambda cls, worker_jobs, *args, **kwargs: (
                driven.extend(worker_jobs) or False
            )
        ),
    )

    dataset.update("test-update")

    job = item(driven)
    init_times = job.template_ds.to_dataset().get_index("init_time")
    assert init_times[-1] == APPEND_DIM_START + 5 * APPEND_DIM_FREQ
    # The fixture's 24h window over 6h steps, ending at the fire's step.
    assert job.region == slice(2, 6)


def test_update_stops_polling_at_poll_deadline(tmp_path: Path) -> None:
    dataset = _make_dataset(tmp_path)
    template_utils.write_metadata(_create_template_ds(0), dataset.store_factory)
    full_template = _create_template_ds(4)

    class PartiallyPublishedJob(VirtualTestRegionJob):
        """Drives the base poll loop (the test job replaces it) with only the lead 0
        files ever published."""

        process_virtual_refs = VirtualRegionJob.process_virtual_refs

        def discover_available(
            self, pending: list[VirtualTestSourceFileCoord]
        ) -> list[tuple[VirtualTestSourceFileCoord, int]]:
            return [
                (coord, BLOCK_NBYTES)
                for coord in pending
                if coord.lead_time == LEAD_TIMES[0]
            ]

        def file_refs(
            self,
            coord: VirtualTestSourceFileCoord,
            file_size: int,  # noqa: ARG002
        ) -> list[VirtualRef]:
            root = self.template_ds.to_dataset()
            init_idx = int(
                root.get_index("init_time").get_indexer(pd.Index([coord.init_time]))[0]
            )
            lead_idx = int(
                root.get_index("lead_time").get_indexer(pd.Index([coord.lead_time]))[0]
            )
            offset, length = _message_offset_length(init_idx, lead_idx)
            return [
                VirtualRef(
                    data_var=self.data_vars[0],
                    out_loc=coord.out_loc(),
                    location=self.messages_url,
                    offset=offset,
                    length=length,
                )
            ]

    job = PartiallyPublishedJob(
        tmp_store=Path("unused-tmp.zarr"),
        template_ds=full_template,
        data_vars=[VirtualTestDataVar(name="temperature_2m")],
        append_dim="init_time",
        region=slice(0, 4),
        reformat_job_name="test",
        processing_mode="update",
        poll_deadline=pd.Timestamp.now() - pd.Timedelta("1s"),
    )

    # Returns instead of polling for the never-published lead 6h files.
    batches = list(job.process_virtual_refs(job.source_file_coords()))

    ingested = [coord for batch in batches for coord, _ in batch]
    assert {coord.lead_time for coord in ingested} == {LEAD_TIMES[0]}
    assert len(ingested) == 4  # 4 inits x lead 0


class _NothingPublishedJob(VirtualTestRegionJob):
    """Drives the base poll loop with no file ever available."""

    process_virtual_refs = VirtualRegionJob.process_virtual_refs

    def discover_available(
        self,
        pending: list[VirtualTestSourceFileCoord],  # noqa: ARG002
    ) -> list[tuple[VirtualTestSourceFileCoord, int]]:
        return []


def _polling_job(poll_for: str) -> _NothingPublishedJob:
    return _NothingPublishedJob(
        tmp_store=Path("unused-tmp.zarr"),
        template_ds=_create_template_ds(4),
        data_vars=[VirtualTestDataVar(name="temperature_2m")],
        append_dim="init_time",
        region=slice(0, 4),
        reformat_job_name="test",
        processing_mode="update",
        poll_deadline=pd.Timestamp.now() + pd.Timedelta(poll_for),
    )


def test_polling_heartbeats_while_waiting(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Hand the loop a clock that jumps a minute per reading, so it crosses the four
    # minute heartbeat threshold without the test waiting for it, and pace its ticks
    # so a handful run before the (wall clock) poll deadline.
    clock = count(0, 60)
    sleep = time.sleep
    monkeypatch.setattr(time, "monotonic", lambda: float(next(clock)))
    monkeypatch.setattr(time, "sleep", lambda _seconds: sleep(0.05))
    job = _polling_job("0.2s")

    with caplog.at_level("INFO"):
        assert list(job.process_virtual_refs(job.source_file_coords())) == []

    assert "Waiting on 8 source files" in caplog.text


def test_polling_is_quiet_within_the_heartbeat_interval(
    caplog: pytest.LogCaptureFixture,
) -> None:
    job = _polling_job("1.2s")

    with caplog.at_level("INFO"):
        assert list(job.process_virtual_refs(job.source_file_coords())) == []

    assert "Waiting on" not in caplog.text


def test_operational_update_passes_poll_deadline_to_the_write_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _make_dataset(tmp_path)
    template_utils.write_metadata(_create_template_ds(0), dataset.store_factory)
    job = _make_region_job(
        _create_template_ds(4), region=slice(0, 4), processing_mode="update"
    )
    assert job.poll_deadline == pd.Timestamp.max

    deadline = pd.Timestamp("2026-08-02T00:02")
    driven: list[VirtualTestRegionJob] = []
    monkeypatch.setattr(
        VirtualTestRegionJob,
        "process_virtual_worker_jobs",
        classmethod(
            lambda cls, worker_jobs, *args, **kwargs: (
                driven.extend(worker_jobs) or False
            )
        ),
    )
    dataset._run_virtual_operational_update(
        [job], worker_index=0, workers_total=1, poll_deadline=deadline
    )

    assert [j.poll_deadline for j in driven] == [deadline]


def test_exists_many_bounds_concurrent_probes() -> None:
    """Probes go out in bounded batches, so memory does not scale with the key count.

    A whole-archive manifest scan passes a region job's every expected source file at
    once -- tens of thousands for a large ensemble archive. Gathering them all held
    every pending request at once and exhausted the host.
    """
    in_flight = 0
    peak = 0

    class SlowStore:
        async def exists(self, _key: str) -> bool:
            nonlocal in_flight, peak
            in_flight += 1
            peak = max(peak, in_flight)
            await asyncio.sleep(0)
            in_flight -= 1
            return True

    keys = [f"key-{i}" for i in range(1_000 * 2 + 5)]
    result = _exists_many(cast("icechunk.IcechunkStore", SlowStore()), keys)

    assert result == dict.fromkeys(keys, True)
    assert peak <= 1_000


def test_exists_many_batch_size_bounds_concurrent_probes() -> None:
    """An explicit batch_size, not the module default, bounds the probes in flight."""
    in_flight = 0
    peak = 0

    class SlowStore:
        async def exists(self, _key: str) -> bool:
            nonlocal in_flight, peak
            in_flight += 1
            peak = max(peak, in_flight)
            await asyncio.sleep(0)
            in_flight -= 1
            return True

    batch_size = 7
    keys = [f"key-{i}" for i in range(batch_size * 3 + 2)]
    result = _exists_many(
        cast("icechunk.IcechunkStore", SlowStore()), keys, batch_size=batch_size
    )

    assert result == dict.fromkeys(keys, True)
    assert peak <= batch_size


@pytest.mark.parametrize("private", [False, True])
def test_source_authentication_failure_skips_only_public_files(
    private: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = _make_region_job(_create_template_ds(1), region=slice(0, 1))
    coord = job.source_file_coords()[0]

    def denied(*args: object) -> list[VirtualRef]:
        if private:
            with source_access():
                raise PermissionDeniedError("denied")
        raise PermissionDeniedError("denied")

    monkeypatch.setattr(VirtualTestRegionJob, "file_refs", denied)
    if private:
        with pytest.raises(SourceAccessError):
            job._file_refs_or_skip(coord, BLOCK_NBYTES)
    else:
        assert job._file_refs_or_skip(coord, BLOCK_NBYTES) == []
