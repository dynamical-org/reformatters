"""Worker coordination for parallel writes across Kubernetes indexed jobs.

See docs/parallel_processing.md for the overall design.
"""

import json
import re
import time
from collections.abc import Collection, Mapping, Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal, TypedDict

import icechunk
import pandas as pd
import xarray as xr
from kubernetes import client
from pydantic import TypeAdapter

from reformatters.common import kubernetes, storage, template_utils
from reformatters.common.logging import get_logger
from reformatters.common.region_job import RegionJob, SourceFileResult
from reformatters.common.storage import StoreFactory
from reformatters.common.zarr import copy_zarr_metadata

log = get_logger(__name__)

_JOB_POLL_INTERVAL = timedelta(seconds=30)

_RESULT_FILE_PATTERN = re.compile(r"worker-(?P<worker_index>\d+)\.json")

_WORKER_RESULTS_ADAPTER: TypeAdapter[dict[str, list[SourceFileResult]]] = TypeAdapter(
    dict[str, list[SourceFileResult]]
)


def dump_worker_results_json(
    worker_results: Mapping[str, Sequence[SourceFileResult]],
) -> bytes:
    return _WORKER_RESULTS_ADAPTER.dump_json(
        {k: list(v) for k, v in worker_results.items()}
    )


class SetupInfo(TypedDict, total=False):
    repo_snapshots: dict[str, str]


type JobState = Literal["run", "skip", "finalized"]


def read_job_state(store_factory: StoreFactory, job: client.V1Job) -> JobState | None:
    decision = read_job_decision(store_factory, job)
    return None if decision is None else decision[0]


def read_job_decision(
    store_factory: StoreFactory, job: client.V1Job
) -> tuple[JobState, str | None] | None:
    """The Job's state, and the source snapshot ID a `run` was recorded with."""
    assert job.metadata is not None
    assert job.metadata.name is not None
    assert job.metadata.uid is not None
    files = store_factory.read_all_coordination_files(job.metadata.name, "state.json")
    if files:
        state = json.loads(files[0])
        if state["uid"] == job.metadata.uid:
            assert state["state"] in {"run", "skip", "finalized"}
            return state["state"], state.get("source_snapshot_id")
    return None


def write_job_state(
    store_factory: StoreFactory,
    job_name: str,
    job_uid: str,
    state: JobState,
    source_snapshot_id: str | None = None,
) -> None:
    content = {"uid": job_uid, "state": state}
    if source_snapshot_id is not None:
        content["source_snapshot_id"] = source_snapshot_id
    store_factory.write_coordination_file(
        job_name, "state.json", json.dumps(content).encode()
    )


def choose_source_snapshot(
    store_factory: StoreFactory, job_name: str, job_uid: str, candidate_id: str
) -> str:
    """The Job's source snapshot ID: the candidate of whichever pod calls this first."""
    chosen_id = store_factory.create_coordination_file(
        job_name, f"source_snapshot/{job_uid}", candidate_id.encode()
    )
    return chosen_id.decode()


def job_is_writing(store_factory: StoreFactory, job: client.V1Job) -> bool:
    return not kubernetes.job_is_terminal(job) and read_job_state(
        store_factory, job
    ) in {None, "run"}


def wait_for_older_jobs(
    store_factory: StoreFactory, cronjob_name: str, job: client.V1Job
) -> None:
    while any(
        kubernetes.job_order(other) < kubernetes.job_order(job)
        and job_is_writing(store_factory, other)
        for other in kubernetes.list_cronjob_jobs(cronjob_name)
    ):
        log.info("Waiting for older Jobs before %s", kubernetes.job_order(job)[1])
        time.sleep(_JOB_POLL_INTERVAL.total_seconds())


def backoff_before_repass(
    store_factory: StoreFactory,
    cronjob_name: str,
    job: client.V1Job,
    retry_number: int,
) -> bool:
    backoff = timedelta(minutes=min(5 * 2 ** (retry_number - 1), 30))
    for _ in range(backoff // _JOB_POLL_INTERVAL):
        time.sleep(_JOB_POLL_INTERVAL.total_seconds())
        if any(
            kubernetes.job_order(other) > kubernetes.job_order(job)
            and not kubernetes.job_is_terminal(other)
            and read_job_state(store_factory, other) == "run"
            for other in kubernetes.list_cronjob_jobs(cronjob_name)
        ):
            log.info("Yielding %s to a newer run", kubernetes.job_order(job)[1])
            return False
    return True


def parallel_setup(
    store_factory: StoreFactory,
    *,
    is_first: bool,
    workers_total: int,
    reformat_job_name: str,
    branch_name: str,
    template_ds: xr.DataTree,
    tmp_store: Path,
    icechunk_repos: list[tuple[str, icechunk.Repository]],
    consolidated: bool,
    exclude_coord_value_chunks: Collection[str] = (),
    keep_branch: bool = False,
    from_branch: str = "main",
) -> SetupInfo:
    if is_first:
        template_utils.write_metadata(template_ds, tmp_store, consolidated=consolidated)

        # On retry, reuse snapshots from the prior attempt's ready.json so
        # original_snapshot stays stable. This keeps finalize's
        # from_snapshot_id check correct if main was written externally
        # between the first attempt and the retry.
        existing_setup = store_factory.read_all_coordination_files(
            reformat_job_name, "setup"
        )
        setup_info: SetupInfo = json.loads(existing_setup[0]) if existing_setup else {}

        # Icechunk: create temp branch, write full metadata, commit on branch.
        # This expands the dataset on the temp branch while readers on "main" are unaffected.
        # Generated branch names are deterministic so worker 0 retries reuse them.
        if icechunk_repos:
            repo_snapshots = setup_info.setdefault("repo_snapshots", {})
            for role, repo in icechunk_repos:
                snapshot = repo_snapshots.setdefault(
                    role, repo.lookup_branch(from_branch)
                )
                if not keep_branch and branch_name in repo.list_branches():
                    # Branch already exists from a previous worker 0 attempt — reuse it.
                    log.info(f"Branch {branch_name} already exists on {role}, reusing")
                else:
                    repo.create_branch(branch_name, snapshot)
            # Copy metadata from local tmp_store to icechunk stores,
            # expanding dimensions by writing updated zarr.json and coordinate arrays.
            ic_stores = [
                repo.writable_session(branch_name).store
                for _role, repo in icechunk_repos
            ]
            for ic_store in ic_stores:
                copy_zarr_metadata(
                    template_ds,
                    tmp_store,
                    ic_store,
                    exclude_coord_value_chunks=exclude_coord_value_chunks,
                )
            storage.commit_if_icechunk(
                "Expand dataset",
                ic_stores[0],
                ic_stores[1:],
            )
            # Persist virtual chunk containers so repo stays in sync with in-code config
            store_factory.persist_virtual_config()
        # Zarr v3: do NOT expand (readers would see empty holes)

        if workers_total > 1:
            store_factory.write_coordination_file(
                reformat_job_name,
                "setup/ready.json",
                json.dumps(setup_info).encode(),
            )
        return setup_info

    # Poll until worker 0 completes setup. Rely on kubernetes pod_active_deadline for timeout.
    if workers_total > 1:
        setup_files = store_factory.read_all_coordination_files(
            reformat_job_name, "setup"
        )
        while not setup_files:
            log.info("Waiting for worker 0 to complete setup...")
            time.sleep(5)
            setup_files = store_factory.read_all_coordination_files(
                reformat_job_name, "setup"
            )
        return json.loads(setup_files[0])

    return SetupInfo()


def wait_for_workers(
    store_factory: StoreFactory, reformat_job_name: str, workers_total: int
) -> None:
    # Poll result filenames for every worker index without reading file contents.
    # Rely on kubernetes pod_active_deadline for timeout.
    if workers_total <= 1:
        return
    while True:
        result_files = store_factory.list_coordination_files(
            reformat_job_name, "results"
        )
        reported_workers = {
            int(match["worker_index"])
            for result_file in result_files
            if (match := _RESULT_FILE_PATTERN.fullmatch(result_file)) is not None
        }
        missing_workers = sorted(set(range(workers_total)) - reported_workers)
        if not missing_workers:
            return
        log.info(
            f"Waiting for {len(missing_workers)} of {workers_total} workers to "
            f"complete; missing worker indexes: {missing_workers[:50]}"
        )
        time.sleep(10)


def collect_results(
    store_factory: StoreFactory, reformat_job_name: str, workers_total: int
) -> Mapping[str, Sequence[SourceFileResult]]:
    wait_for_workers(store_factory, reformat_job_name, workers_total)
    result_files = store_factory.read_all_coordination_files(
        reformat_job_name, "results"
    )

    merged: dict[str, list[SourceFileResult]] = {}
    for data in result_files:
        for var_name, coords in _WORKER_RESULTS_ADAPTER.validate_json(data).items():
            merged.setdefault(var_name, []).extend(coords)
    return merged


def finalize(  # noqa: PLR0912
    store_factory: StoreFactory,
    *,
    all_jobs: Sequence[RegionJob[Any, Any]],
    merged_results: Mapping[str, Sequence[SourceFileResult]],
    reformat_job_name: str,
    branch_name: str,
    template_ds: xr.DataTree,
    tmp_store: Path,
    setup_info: SetupInfo,
    workers_total: int,
    update_template_with_results: bool,
    consolidated: bool,
    publish_zarr3_metadata: bool | None = None,
    exclude_coord_value_chunks: Collection[str] = (),
    job_uid: str | None = None,
    keep_branch: bool = False,
) -> None:
    assert job_uid is None or branch_name != "main"
    publish_zarr3_metadata = (
        update_template_with_results
        if publish_zarr3_metadata is None
        else publish_zarr3_metadata
    )
    if update_template_with_results:
        assert len(all_jobs) > 0
        updated_template = all_jobs[0].update_template_with_results(merged_results)
        template_utils.assert_no_append_dim_retraction(
            updated_template,
            store_factory.open_primary_datatree(),
            all_jobs[0].append_dim,
        )
    else:
        updated_template = template_ds
    # Ensure tmp_store has written metadata. Virtual workers (besides worker 0)
    # do not otherwise write to tmp_store.
    template_utils.write_metadata(
        updated_template, tmp_store, consolidated=consolidated
    )

    now = pd.Timestamp.now(tz="UTC")
    commit_message = f"Update at {now.strftime('%Y-%m-%dT%H:%M:%SZ')}"

    # Zarr v3: copy metadata now (makes data visible to readers). Updates defer the
    # metadata write to here; overwrite backfills publish here so a metadata change
    # (new variable, extension) appears only after all chunk data is written. Fresh-store
    # backfills wrote metadata before workers started and skip this.
    # A zarr v3 store is never the primary of an icechunk replica, so publishing this
    # format before the icechunk stores below keeps the primary the last store to advance.
    if publish_zarr3_metadata:
        primary_store = store_factory.primary_store(writable=True)
        replica_stores = store_factory.replica_stores(writable=True)
        copy_zarr_metadata(
            updated_template,
            tmp_store,
            primary_store,
            replica_stores=replica_stores,
            zarr3_only=True,
            skip_unchanged=not update_template_with_results,
            exclude_coord_value_chunks=exclude_coord_value_chunks,
        )

    # Icechunk: write final (possibly trimmed) metadata on temp branch, commit, reset main.
    # Uses copy_zarr_metadata (not write_metadata) because the zarr arrays already exist
    # on the temp branch from parallel_setup — we only need to update the metadata files.
    # Process replicas before primary so primary (which drives future work) is last to update.
    if branch_name != "main":
        replicas_first = store_factory.icechunk_repos(sort="primary-last")
        # First pass: commit final metadata and reset main on each repo.
        diverged_roles: list[str] = []
        for role, repo in replicas_first:
            original_snapshot = setup_info.get("repo_snapshots", {}).get(role)
            current_main = repo.lookup_branch("main")
            if not keep_branch and current_main != original_snapshot:
                if branch_name not in repo.list_branches() or _snapshot_is_on_branch(
                    repo, branch_name, current_main, original_snapshot
                ):
                    log.info(f"{role}: main already reset by a previous attempt")
                    continue
                # Another job (e.g. an operational update) moved main while this job
                # was running. Icechunk can't merge a committed branch onto the moved
                # main, so this job's writes cannot be published without discarding
                # the other job's; the other job wins and this one fails.
                log.error(
                    f"{role}: main moved past this job's starting snapshot; "
                    f"branch {branch_name} will not be published"
                )
                diverged_roles.append(role)
                continue
            session = repo.writable_session(branch_name)
            copy_zarr_metadata(
                updated_template,
                tmp_store,
                session.store,
                icechunk_only=True,
                exclude_coord_value_chunks=exclude_coord_value_chunks,
            )
            new_snapshot = session.commit(
                commit_message, rebase_with=icechunk.ConflictDetector()
            )
            if not keep_branch:
                repo.reset_branch(
                    "main", new_snapshot, from_snapshot_id=original_snapshot
                )
        if diverged_roles:
            # Leave the temp branches and coordination files in place for inspection.
            raise RuntimeError(
                f"main moved during this job on {diverged_roles}; its writes remain "
                f"unpublished on branch {branch_name}. Another job (e.g. an "
                "operational update) published concurrently and wins; re-run this "
                "job to reprocess and publish."
            )
        if job_uid is not None:
            write_job_state(store_factory, reformat_job_name, job_uid, "finalized")

        # Second pass: clean up temp branches.
        for _role, repo in replicas_first:
            if not keep_branch and branch_name in repo.list_branches():
                repo.delete_branch(branch_name)

    if workers_total > 1:
        store_factory.clear_coordination_files(reformat_job_name)


def _snapshot_is_on_branch(
    repo: icechunk.Repository,
    branch_name: str,
    snapshot_id: str,
    stop_snapshot_id: str | None,
) -> bool:
    """Whether snapshot_id is among the branch's commits since stop_snapshot_id
    (the snapshot the branch was created from)."""
    for snap in repo.ancestry(branch=branch_name):
        if snap.id == snapshot_id:
            return True
        if snap.id == stop_snapshot_id:
            return False
    return False
