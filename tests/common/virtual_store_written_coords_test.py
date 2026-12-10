from pathlib import Path

import icechunk
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr

from reformatters.common import template_utils
from reformatters.common.storage import commit_if_icechunk
from reformatters.common.virtual_region_job import VirtualRef
from tests.common.virtual_region_job_pipeline_test import BatchJob
from tests.common.virtual_region_job_test import (
    APPEND_DIM_START,
    N_LEADS,
    VirtualTestDataVar,
    VirtualTestSourceFileCoord,
    _block_values,
    _create_template_ds,
    _make_dataset,
    _make_replica_repo,
    _queue_stale_sessions,
)

_FIRST_STAMP = pd.Timestamp("2023-12-31T23:59:43")
_SECOND_STAMP = pd.Timestamp("2024-01-01T11:59:57")


class PreciseTimeJob(BatchJob):
    def file_refs(
        self, coord: VirtualTestSourceFileCoord, file_size: int
    ) -> list[VirtualRef]:
        (ref,) = super().file_refs(coord, file_size)
        return [
            ref._replace(
                coord_values={
                    "precise_time": coord.init_time - pd.Timedelta(seconds=17)
                }
            )
        ]


def _template(n_inits: int) -> xr.DataTree:
    ds = (
        _create_template_ds(n_inits)
        .to_dataset()
        .assign_coords(
            precise_time=(
                ("init_time", "lead_time"),
                np.full((n_inits, N_LEADS), np.datetime64("NaT", "s")),
            )
        )
    )
    ds["precise_time"].encoding.update(
        dtype="float64",
        fill_value=np.nan,
        chunks=(4, N_LEADS),
        units="seconds since 1970-01-01 00:00:00",
        calendar="proleptic_gregorian",
    )
    return xr.DataTree(ds)


def _job(tmp_path: Path) -> PreciseTimeJob:
    return PreciseTimeJob(
        tmp_store=tmp_path / "worker-tmp.zarr",
        template_ds=_template(3),
        data_vars=[VirtualTestDataVar(name="temperature_2m")],
        append_dim="init_time",
        region=slice(0, 3),
        reformat_job_name="precise-time-test",
        processing_mode="update",
    )


def _publish_initial_metadata(repo: icechunk.Repository, n_inits: int) -> str:
    template_utils.write_metadata(
        _template(n_inits),
        repo.writable_session("main").store,
        mode="w-",
        consolidated=False,
    )
    return repo.lookup_branch("main")


def _read(repo: icechunk.Repository, snapshot: str | None = None) -> xr.Dataset:
    session = (
        repo.readonly_session("main")
        if snapshot is None
        else repo.readonly_session(snapshot_id=snapshot)
    )
    return xr.open_zarr(session.store, chunks=None, consolidated=False)


def _field(ds: xr.Dataset, init: int, lead: int) -> xr.DataArray:
    return ds["temperature_2m"].isel(init_time=init, lead_time=lead)


def test_snapshot_contains_both_reference_and_time_on_primary_and_replica(
    tmp_path: Path,
) -> None:
    dataset = _make_dataset(tmp_path)
    primary, _ = dataset.store_factory.icechunk_primary_and_replica_repos()
    replica = _make_replica_repo(tmp_path, dataset)
    primary_before = _publish_initial_metadata(primary, 1)
    replica_before = _publish_initial_metadata(replica, 1)
    job = _job(tmp_path)
    job.process_virtual(primary, [replica], "main", job.source_file_coords()[:1])

    for repo, before in ((primary, primary_before), (replica, replica_before)):
        head, parent, *_ = repo.ancestry(branch="main")
        assert parent.id == before
        with _read(repo, parent.id) as ds:
            assert _field(ds, 0, 0).isnull().all()
            assert ds.precise_time.isel(init_time=0, lead_time=0).isnull()
        with _read(repo, head.id) as ds:
            np.testing.assert_array_equal(_field(ds, 0, 0), _block_values(0, 0))
            assert ds.precise_time.isel(init_time=0, lead_time=0) == _FIRST_STAMP


def test_disjoint_positions_in_one_coordinate_chunk_require_replay() -> None:
    repo = icechunk.Repository.create(icechunk.in_memory_storage())
    initial = repo.writable_session("main")
    zarr.open_group(initial.store, mode="w").create_array(
        "precise_time", shape=(4,), chunks=(4,), dtype="float64", fill_value=np.nan
    )
    initial.commit("Initialize coordinate")

    first = repo.writable_session("main")
    second = repo.writable_session("main")
    zarr.open_array(first.store, path="precise_time", mode="r+")[0] = 1
    zarr.open_array(second.store, path="precise_time", mode="r+")[2] = 3
    commit_if_icechunk("Write first time", first.store, [], allow_rebase=True)
    with pytest.raises(icechunk.ConflictError):
        commit_if_icechunk("Write second time", second.store, [], allow_rebase=True)

    replay = repo.writable_session("main")
    zarr.open_array(replay.store, path="precise_time", mode="r+")[2] = 3
    commit_if_icechunk("Replay second time", replay.store, [], allow_rebase=True)
    coordinate = zarr.open_array(
        repo.readonly_session("main").store, path="precise_time", mode="r"
    )
    np.testing.assert_equal(coordinate[:], [1, np.nan, 3, np.nan])


@pytest.mark.parametrize("include_committed_file", [False, True])
def test_conflict_replay_preserves_same_chunk_times_and_skips_committed_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, include_committed_file: bool
) -> None:
    dataset = _make_dataset(tmp_path)
    repo, _ = dataset.store_factory.icechunk_primary_and_replica_repos()
    _publish_initial_metadata(repo, 3)
    job = _job(tmp_path)
    coords = job.source_file_coords()
    stale = repo.writable_session("main")
    job.process_virtual(repo, [], "main", [coords[0]])
    queued = _queue_stale_sessions(monkeypatch, repo, [stale])
    monkeypatch.setattr(
        "reformatters.common.retry.exponential_backoff_time", lambda _: 0.0
    )

    class NewObservationJob(PreciseTimeJob):
        def file_refs(
            self, coord: VirtualTestSourceFileCoord, file_size: int
        ) -> list[VirtualRef]:
            (ref,) = super().file_refs(coord, file_size)
            if coord == coords[0]:
                value = APPEND_DIM_START + pd.Timedelta(seconds=10)
            else:
                value = _SECOND_STAMP
            return [ref._replace(coord_values={"precise_time": value})]

    second_writer = NewObservationJob(**job.model_dump())
    second_writer.process_virtual(
        repo,
        [],
        "main",
        [coords[0], coords[-1]] if include_committed_file else [coords[-1]],
    )
    assert len(queued) == 2
    with _read(repo) as ds:
        np.testing.assert_array_equal(_field(ds, 0, 0), _block_values(0, 0))
        np.testing.assert_array_equal(_field(ds, 2, 1), _block_values(2, 1))
        assert ds.precise_time.isel(init_time=0, lead_time=0) == _FIRST_STAMP
        assert ds.precise_time.isel(init_time=2, lead_time=1) == _SECOND_STAMP


def test_growth_keeps_neighbor_time_and_leaves_skipped_and_unreadable_cells_empty(
    tmp_path: Path,
) -> None:
    dataset = _make_dataset(tmp_path)
    repo, _ = dataset.store_factory.icechunk_primary_and_replica_repos()
    _publish_initial_metadata(repo, 1)
    job = _job(tmp_path)
    coords = job.source_file_coords()
    job.process_virtual(repo, [], "main", [coords[0]])

    class SkipsFilesJob(PreciseTimeJob):
        def file_refs(
            self, coord: VirtualTestSourceFileCoord, file_size: int
        ) -> list[VirtualRef]:
            if coord == coords[2]:
                raise ValueError("unreadable source")
            if coord == coords[3]:
                return []
            (first,) = super().file_refs(coord, file_size)
            return [
                first,
                first._replace(coord_values={"precise_time": APPEND_DIM_START}),
            ]

    next_sweep = SkipsFilesJob(**job.model_dump())
    next_sweep.process_virtual(repo, [], "main", coords[2:])
    with _read(repo) as ds:
        assert ds.precise_time.isel(init_time=0, lead_time=0) == _FIRST_STAMP
        assert ds.precise_time.isel(init_time=1).isnull().all()
        assert ds["temperature_2m"].isel(init_time=1).isnull().all()
        assert ds.precise_time.isel(init_time=2, lead_time=1) == (
            coords[-1].init_time - pd.Timedelta(seconds=17)
        )


def test_metadata_refresh_preserves_written_times_when_attributes_change(
    tmp_path: Path,
) -> None:
    dataset = _make_dataset(tmp_path)
    repo, _ = dataset.store_factory.icechunk_primary_and_replica_repos()
    _publish_initial_metadata(repo, 1)
    job = _job(tmp_path)
    job.process_virtual(repo, [], "main", job.source_file_coords()[:1])
    job.template_ds.attrs["title"] = "Updated title"
    job.refresh_metadata(dataset.store_factory, job.tmp_store)

    with _read(repo) as ds:
        assert ds.attrs["title"] == "Updated title"
        assert ds.precise_time.isel(init_time=0, lead_time=0) == _FIRST_STAMP


def test_writer_rejects_values_for_a_template_populated_coordinate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _make_dataset(tmp_path)
    repo, _ = dataset.store_factory.icechunk_primary_and_replica_repos()
    before = _publish_initial_metadata(repo, 1)
    job = _job(tmp_path)

    def refs(
        self: PreciseTimeJob, coord: VirtualTestSourceFileCoord, file_size: int
    ) -> list[VirtualRef]:
        (ref,) = BatchJob.file_refs(self, coord, file_size)
        return [ref._replace(coord_values={"valid_time": _FIRST_STAMP})]

    monkeypatch.setattr(PreciseTimeJob, "file_refs", refs)
    with pytest.raises(AssertionError):
        job.process_virtual(repo, [], "main", job.source_file_coords()[:1])
    assert repo.lookup_branch("main") == before


def test_conflicting_times_for_one_coordinate_cell_abort_the_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _make_dataset(tmp_path)
    repo, _ = dataset.store_factory.icechunk_primary_and_replica_repos()
    job = _job(tmp_path)
    ds = job.template_ds.to_dataset()
    ds["precise_time"] = ds.precise_time.isel(lead_time=0, drop=True)
    ds.precise_time.encoding["chunks"] = (4,)
    job = job.model_copy(update={"template_ds": xr.DataTree(ds)})
    template_utils.write_metadata(
        job.template_ds,
        repo.writable_session("main").store,
        mode="w-",
        consolidated=False,
    )
    before = repo.lookup_branch("main")

    def refs(
        self: PreciseTimeJob, coord: VirtualTestSourceFileCoord, file_size: int
    ) -> list[VirtualRef]:
        (ref,) = BatchJob.file_refs(self, coord, file_size)
        return [
            ref._replace(coord_values={"precise_time": _FIRST_STAMP + coord.lead_time})
        ]

    monkeypatch.setattr(PreciseTimeJob, "file_refs", refs)
    with pytest.raises(AssertionError):
        job.process_virtual(repo, [], "main", job.source_file_coords()[:2])
    assert repo.lookup_branch("main") == before
