import asyncio
import json
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import cache, cached_property, partial
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from typing import Any, ClassVar, Final, Generic, Literal, NamedTuple, Never, Self, cast

import icechunk
import numpy as np
import pandas as pd
import xarray as xr
import zarr
from icechunk import VirtualChunkSpec
from icechunk.store import IcechunkStore
from pydantic import PrivateAttr
from xarray.coding.times import decode_cf_datetime, encode_cf_datetime
from zarr.abc.store import Store
from zarr.core.metadata import ArrayV3Metadata

from reformatters.common import storage, template_utils
from reformatters.common.config_models import DataVar
from reformatters.common.download import SourceAccessError
from reformatters.common.iterating import node_group_name, node_path_prefix
from reformatters.common.logging import get_logger
from reformatters.common.region_job import (
    DATA_VAR,
    SOURCE_FILE_COORD,
    CoordinateValue,
    RegionJob,
    SourceFileResult,
)
from reformatters.common.retry import exponential_backoff_time, retry
from reformatters.common.types import AppendDim, DatetimeLike, Dim, Timedelta, Timestamp
from reformatters.common.zarr import virtual_reference_shape

log = get_logger(__name__)


type StoreWrittenCoordinateValue = pd.Timestamp


class VirtualRef(NamedTuple):
    """A reference to one stored Zarr object (a chunk or a whole shard).
    `out_loc` gives its origin labels (e.g. {init_time, lead_time}).
    `coord_values` maps store-written coordinate paths to values at the labels
    in `out_loc` for each coordinate's dimensions.
    """

    data_var: DataVar[Any]
    out_loc: Mapping[Dim, CoordinateValue]
    location: str
    offset: int
    length: int
    etag_checksum: str | None = None
    coord_values: Mapping[str, StoreWrittenCoordinateValue] | None = None


class VirtualRegionJob(
    RegionJob[DATA_VAR, SOURCE_FILE_COORD], Generic[DATA_VAR, SOURCE_FILE_COORD]
):
    """Base class for processing a region of virtual Icechunk datasets that point to external files.

    See docs/virtual_datasets.md for the write loop, filtering, and reader-safety guarantees.
    """

    # ----- Class attributes -----

    # Locked to None: an int would split one file's vars across independently
    # committing jobs, breaking the per-file commit atomicity readers rely on.
    max_vars_per_job: ClassVar[int | None] = None
    allow_shard_references: ClassVar[bool] = False

    # Contiguous blocks keep each worker's commits within 1-2 manifest windows per array
    # (scattered regions rewrite most windows every flush), see docs/parallel_processing.md.
    worker_assignment: ClassVar[Literal["spread", "contiguous"]] = "contiguous"

    # Virtual stores carry no consolidated metadata so every metadata writer
    # (setup/finalize, appends, refresh) produces byte-identical documents,
    # see "Metadata refresh" in docs/virtual_datasets.md.
    consolidated_metadata: ClassVar[bool] = False

    # Virtual jobs resume: files whose refs the store already holds are skipped unless
    # the caller asks for a rewrite.
    rewrites_whole_region: ClassVar[bool] = False

    # Updates wait for source files as the provider publishes them, backfills check once
    processing_mode: Literal["backfill", "update"] = "backfill"
    rolling_positions: int | None = None

    # Stop polling after this time, leaving unpublished files to the next fire.
    poll_deadline: Timestamp = pd.Timestamp.max

    _ingested_through: Timestamp | None = PrivateAttr(default=None)

    # When polling, pace each discovery sweep to at most one per tick.
    tick_interval: ClassVar[Timedelta] = pd.Timedelta("1s")
    # Concurrent file downloads while building refs; small .idx files, so IO-bound.
    download_concurrency: ClassVar[int] = 64

    # Pending-dependent discovery gates must allow retained files after siblings commit.
    retain_failed_files: ClassVar[bool] = False

    # The recent span of the append dim each operational update fire re-sweeps.
    operational_update_window: ClassVar[Timedelta]

    @property
    def ingested_through(self) -> Timestamp | None:
        """The newest append-dim label the store covers, including this run's commits, or
        None when it is empty. Lets discover_available tell a coord that fills in an
        existing position from one that extends the array.
        """
        return self._ingested_through

    # ----- Overridable methods -----
    # A dataset implements file_refs and generate_source_file_coords (from
    # RegionJob) and sets operational_update_window; the rest have working defaults.

    @classmethod
    def operational_update_jobs(
        cls,
        primary_store: Store,  # noqa: ARG003 - the icechunk manifest, not a coordinate, tracks ingested data
        tmp_store: Path,
        get_template_fn: Callable[[DatetimeLike], xr.DataTree],
        append_dim: AppendDim,
        all_data_vars: Sequence[DATA_VAR],
        reformat_job_name: str,
        job_fire_time: Timestamp | None = None,
    ) -> tuple[Sequence[RegionJob[DATA_VAR, SOURCE_FILE_COORD]], xr.DataTree]:
        """A single polling job over the operational_update_window of recent steps.

        Polls until every expected file is ingested or the caller's poll_deadline
        passes; filter_already_present derives the remaining work from the manifest.
        The window ends at `job_fire_time`, or at now for a caller with no schedule.
        See "Operational updates" in docs/virtual_datasets.md.
        """
        append_dim_end = job_fire_time or pd.Timestamp.now()
        template_ds = get_template_fn(append_dim_end)
        append_dim_index = template_ds.to_dataset().get_index(append_dim)
        window_start = int(
            append_dim_index.searchsorted(
                append_dim_end - cls.operational_update_window
            )
        )
        job = cls(
            tmp_store=tmp_store,
            template_ds=template_ds,
            data_vars=all_data_vars,
            append_dim=append_dim,
            region=slice(window_start, len(append_dim_index)),
            reformat_job_name=reformat_job_name,
            processing_mode="update",
        )
        return [job], template_ds

    def file_refs(self, coord: SOURCE_FILE_COORD, file_size: int) -> list[VirtualRef]:
        """Build every virtual ref a single source file contributes (or [] to skip it).

        Resolve each message's byte range however the source allows — parse a sidecar
        index (`coord.get_index_url()`), scan the data file, or (one message per file)
        point at the whole file — and return a VirtualRef per (out cell, variable) in
        coordinate-label space; the chunk index is resolved centrally later (see
        _emit_refs). Return [] to skip an unreadable or stale file; retain_failed_files
        keeps it pending for later sweeps. `file_size` is whatever discover_available
        reported (a listed size, a Content-Length), e.g.
        to supply the missing final end byte of an index that omits it. Return every
        message the source offers for a cell, keeping messages for the same cell in
        source order: when more than one claims a cell, the write loop keeps the first
        and logs an error.
        """
        raise NotImplementedError(
            "Return the VirtualRefs for one source file, or [] to skip it."
        )

    def discover_available(
        self, pending: list[SOURCE_FILE_COORD]
    ) -> list[tuple[SOURCE_FILE_COORD, int]]:
        """Of the not-yet-present files, the subset fetchable now, each with its data-file size.

        Return the same coord objects from `pending` (the loop drops them by
        identity). For an obstore-listable backend, delegate to
        `virtual_source_listing.discover_available_by_obstore_listing`; for a source
        obstore can't list (an HTML directory index, a frontier to probe,
        assume-all) implement it directly.

        Withholding a fetchable file defers it: it stays pending and is offered again
        next tick, which is how a dataset orders writes that have to land together.
        """
        raise NotImplementedError(
            "Return the (coord, file_size) pairs ready to fetch now."
        )

    def representative_var(self, coord: SOURCE_FILE_COORD) -> DATA_VAR:
        """The variable whose chunk presence means `coord`'s file is fully ingested.

        Probed by filter_already_present and asserted by the write loop, so it must
        be a variable the file's refs actually cover. Default: the first instant var
        (most likely to have data at every step) among the vars the file carries —
        `coord.data_vars` if it declares which subset it packs, else all of
        self.data_vars — falling back to the first such var. Override for a packing
        neither rule captures (e.g. one variable per file keyed off the coord rather
        than its data_vars), or to name variables the source has published in every
        era when the default pick would land on one it added partway through.
        """
        file_vars = getattr(coord, "data_vars", None) or self.data_vars
        return next(
            (var for var in file_vars if var.attrs.step_type == "instant"),
            file_vars[0],
        )

    @cached_property
    def _multi_chunk_dim_first_labels(
        self,
    ) -> Callable[[str], Mapping[Dim, CoordinateValue]]:
        """The first label along each dim spanning multiple references, by variable path.

        Memoized for the life of the job: a job probes thousands of coords against a
        handful of variables, and repeating this DataTree lookup per coord dominates
        probe CPU.
        """

        @cache
        def first_labels(var_path: str) -> Mapping[Dim, CoordinateValue]:
            template_var = self.template_ds[var_path]
            chunks = virtual_reference_shape(template_var.encoding)
            return {
                (dim := cast("Dim", str(dim_name))): template_var.get_index(dim)[0]
                for dim_name, chunk_size in zip(template_var.dims, chunks, strict=True)
                if chunk_size < int(template_var.sizes[str(dim_name)])
            }

        return first_labels

    def representative_probe_loc(
        self, coord: SOURCE_FILE_COORD, var: DataVar[Any]
    ) -> Mapping[Dim, CoordinateValue]:
        """The cell whose manifest presence means `coord`'s file is ingested: its
        out_loc plus the first label along each unpinned dim that spans multiple
        references. Override when a file covers only part of such a dim.
        """
        out_loc = cast("Mapping[Dim, CoordinateValue]", coord.out_loc())
        return {**self._multi_chunk_dim_first_labels(var.path), **out_loc}

    def filter_already_present(
        self,
        candidates: Sequence[SOURCE_FILE_COORD],
        store: IcechunkStore,
    ) -> list[SOURCE_FILE_COORD]:
        """Drop candidates whose representative chunk is already in the manifest.

        Probes ref existence (store.exists) - never reads or decodes a chunk, which
        would trigger a download + decode.
        """
        if self.rolling_positions is not None:
            return self.for_store(store).filter_already_present(candidates, store)
        group = zarr.open_group(store, mode="r")
        rep_vars = [self.representative_var(coord) for coord in candidates]
        indices = self._resolve_chunk_keys(
            [
                (self.representative_probe_loc(coord, var), var)
                for coord, var in zip(candidates, rep_vars, strict=True)
            ]
        )
        # Resolved per distinct variable, not per candidate: each group lookup is a
        # zarr metadata read, and a job probes thousands of files against a handful
        # of variables.
        encode_key = {
            var_path: _chunk_key_encoder(group, var_path)
            for var_path in {var.path for var in rep_vars}
        }
        keyed: list[tuple[SOURCE_FILE_COORD, str | None]] = []
        for coord, var, index in zip(candidates, rep_vars, indices, strict=True):
            if index is None:
                keyed.append((coord, None))
                continue
            keyed.append((coord, encode_key[var.path](index)))

        present = _exists_many(store, [key for _, key in keyed if key is not None])
        return [coord for coord, key in keyed if key is None or not present[key]]

    def for_store(self, store: IcechunkStore) -> Self:
        if self.rolling_positions is None:
            return self
        array = zarr.open_array(store, path=self.append_dim, mode="r")
        template = self.template_ds
        if array.shape[0]:
            origin = decode_cf_datetime(
                array[:1],
                cast("str", array.attrs["units"]),
                calendar=cast("str", array.attrs.get("calendar", "standard")),
            )[0]
            template = template.sel({self.append_dim: slice(origin, None)})
        job = self.model_copy(
            update={
                "template_ds": template,
                "region": slice(0, template.sizes[self.append_dim]),
                "rolling_positions": None,
            }
        )
        job.__dict__.pop("_multi_chunk_dim_first_labels", None)
        return job

    # ----- Common write-loop machinery: subclasses do not implement these -----

    def process_virtual_refs(
        self,
        remaining: Sequence[SOURCE_FILE_COORD],
    ) -> Iterator[Sequence[tuple[SOURCE_FILE_COORD, Sequence[VirtualRef]]]]:
        """Drive discovery and yield whole source files for atomic commits.

        By default, one yield per sweep contains every file available in that sweep:
        a backfill sweeps once and exits, an update polls until everything is ingested
        or its poll_deadline passes. Each yield is whole source files as (coord, refs)
        pairs — never split a file, never yield empty. Source-agnostic: it only asks
        discover_available which coords are ready. Override only for a different
        batching policy. The consumer closes a close-capable iterator on exit.
        See "The write loop" in docs/virtual_datasets.md.
        """
        pending = list(remaining)
        last_log = time.monotonic()
        with ThreadPoolExecutor(self.download_concurrency) as pool:
            while pending:
                tick_start = time.monotonic()
                available = self.discover_available(pending)
                discover_s = time.monotonic() - tick_start
                if available:
                    coords, sizes = zip(*available, strict=True)
                    build_start = time.monotonic()
                    refs_per_file = pool.map(self._file_refs_or_skip, coords, sizes)
                    # Exclude files that yielded no refs from this tick's batch.
                    batch = [
                        (coord, refs)
                        for coord, refs in zip(coords, refs_per_file, strict=True)
                        if refs
                    ]
                    build_s = time.monotonic() - build_start
                    ready = (
                        {id(coord) for coord, _ in batch}
                        if self.retain_failed_files
                        else {id(coord) for coord in coords}
                    )
                    pending = [coord for coord in pending if id(coord) not in ready]
                    skipped = len(coords) - len(batch)
                    log.info(
                        f"Ingesting {len(batch)} files"
                        f"{f' ({skipped} skipped)' if skipped else ''}, "
                        f"{len(pending)} still pending "
                        f"(discover {discover_s:.1f}s, build {build_s:.1f}s)"
                    )
                    last_log = time.monotonic()
                    if batch:
                        yield batch
                if self.processing_mode == "backfill":
                    if pending:
                        log.info(
                            f"{len(pending)} source files not ingested, skipping "
                            f"(first: {pending[0].get_url()})"
                        )
                    return
                if pending:
                    if pd.Timestamp.now() >= self.poll_deadline:
                        log.info(
                            f"Poll deadline reached with {len(pending)} source files "
                            f"not yet ingested, leaving them to the next update "
                            f"(first: {pending[0].get_url()})"
                        )
                        return
                    # Break the silence under the 350s network idle timeout.
                    if time.monotonic() - last_log >= 4 * 60:
                        log.info(f"Waiting on {len(pending)} source files")
                        last_log = time.monotonic()
                    elapsed = time.monotonic() - tick_start
                    time.sleep(max(0.0, self.tick_interval.total_seconds() - elapsed))

    def _file_refs_or_skip(
        self, coord: SOURCE_FILE_COORD, file_size: int
    ) -> list[VirtualRef]:
        return self._file_refs_and_built_count(coord, file_size)[0]

    def _file_refs_and_built_count(
        self, coord: SOURCE_FILE_COORD, file_size: int
    ) -> tuple[list[VirtualRef], int]:
        """The refs to commit (empty to skip the file) and how many the file built."""
        # Skip a file we can't build refs for rather than sink the job; AssertionError
        # is our own invariant, so let it propagate.
        refs: list[VirtualRef] = []
        try:
            refs = self._first_ref_per_cell(coord, self.file_refs(coord, file_size))
            if refs and not self._refs_cover_probe_chunk(coord, refs):
                log.error(
                    f"Skipping {coord.get_url()}: refs do not cover representative "
                    "chunk used to detect ingestion"
                )
                return [], len(refs)
            return refs, len(refs)
        except AssertionError, SourceAccessError:
            raise
        except Exception:
            log.exception(f"Skipping {coord.get_url()}: could not build virtual refs")
            return [], len(refs)

    def _first_ref_per_cell(
        self, coord: SOURCE_FILE_COORD, refs: list[VirtualRef]
    ) -> list[VirtualRef]:
        by_cell: dict[
            tuple[str, tuple[tuple[Dim, CoordinateValue], ...]], list[VirtualRef]
        ] = {}
        for ref in refs:
            by_cell.setdefault(_ref_cell(ref), []).append(ref)
        repeated = [cell_refs for cell_refs in by_cell.values() if len(cell_refs) > 1]
        if not repeated:
            return refs
        log.error(
            "Using the first of several source messages for %d cells in %s: %s",
            len(repeated),
            coord.get_url(),
            "; ".join(
                f"{kept.data_var.path} {dict(kept.out_loc)} kept bytes "
                f"{kept.offset}+{kept.length}, ignored "
                + ", ".join(f"{ref.offset}+{ref.length}" for ref in ignored)
                for kept, *ignored in repeated[:_MAX_LOGGED_REPEATED_CELLS]
            ),
        )
        return [cell_refs[0] for cell_refs in by_cell.values()]

    @classmethod
    def process_worker_jobs(
        cls,
        worker_jobs: Sequence[RegionJob[DATA_VAR, SOURCE_FILE_COORD]],
        store_factory: storage.StoreFactory,
        branch_name: str,
        worker_index: int,  # noqa: ARG003 - per-batch commit messages don't carry it
        *,
        overwrite_chunks: bool,
    ) -> dict[str, list[SourceFileResult]]:
        """Drive the whole worker's virtual write loop on ``branch_name``.

        Gathers the source files across all the worker's jobs against a single readonly
        view, then runs one write loop over their union. Files whose refs the store
        already holds are skipped unless ``overwrite_chunks`` asks for a rewrite.
        A backfill worker's generator yields a single batch (one commit for the
        whole worker), an update job's generator polls and yields incremental batches.
        Always returns an empty dict: virtual refs live in the icechunk manifest,
        so there is nothing to thread back to finalize.
        """
        cls.process_virtual_worker_jobs(
            worker_jobs, store_factory, branch_name, overwrite_chunks=overwrite_chunks
        )
        return {}

    @classmethod
    def process_virtual_worker_jobs(
        cls,
        worker_jobs: Sequence[RegionJob[DATA_VAR, SOURCE_FILE_COORD]],
        store_factory: storage.StoreFactory,
        branch_name: str,
        *,
        overwrite_chunks: bool,
    ) -> bool:
        """Return whether a pending update window completed before its poll deadline."""
        assert worker_jobs, "process_worker_jobs requires at least one job"
        assert all(isinstance(job, VirtualRegionJob) for job in worker_jobs)
        jobs = cast(
            "Sequence[VirtualRegionJob[DATA_VAR, SOURCE_FILE_COORD]]", worker_jobs
        )
        del worker_jobs

        primary_repo, replica_repos = store_factory.icechunk_primary_and_replica_repos()
        readonly_store = primary_repo.readonly_session(branch_name).store
        remaining = [
            coord
            for job in jobs
            for coord in (
                job.source_file_coords()
                if overwrite_chunks
                else job.filter_already_present(
                    job.source_file_coords(), readonly_store
                )
            )
        ]
        # An all-already-present worker writes nothing; an empty icechunk commit
        # would raise, so skip the write loop entirely.
        if remaining:
            # A worker's jobs share template_ds/processing_mode/tick_interval, so any
            # one drives the write loop over the union of their coords; its region is
            # poisoned because the loop spans every job's region (see _NoRegion).
            driver = jobs[0].model_copy(update={"region": _NO_REGION})
            driver._ingested_through = jobs[0].read_ingested_through(  # noqa: SLF001
                readonly_store
            )
            return driver.process_virtual(
                primary_repo,
                list(replica_repos),
                branch_name,
                remaining,
                overwrite_chunks=overwrite_chunks,
            )
        return False

    def process_virtual(
        self,
        primary_repo: icechunk.Repository,
        replica_repos: Sequence[icechunk.Repository],
        branch: str,
        remaining: Sequence[SOURCE_FILE_COORD],
        *,
        overwrite_chunks: bool = False,
    ) -> bool:
        """Run the virtual write loop over `remaining`, committing each yielded batch atomically.

        `remaining` is the union of the worker's source files, pre-filtered unless
        `overwrite_chunks` requests a rewrite. The same loop serves backfill
        (temp branch, one batch -> one commit) and operational updates
        ("main", incremental commits); see "The write loop" in
        docs/virtual_datasets.md. Return whether every initially pending file was
        ingested before the poll deadline.
        """
        processed: set[int] = set()
        ref_iterator = self.process_virtual_refs(remaining)
        try:
            for batch_number, file_refs_batch in enumerate(ref_iterator):
                assert file_refs_batch, "process_virtual_refs yielded an empty batch"
                for coord, file_refs in file_refs_batch:
                    self._assert_probe_chunk_covered(coord, file_refs)
                batch_id = f"{self.reformat_job_name}:{batch_number}"
                if self.processing_mode == "update":
                    log_virtual_event(
                        "batch",
                        batch_id=batch_id,
                        files=[coord.get_url() for coord, _ in file_refs_batch],
                        selected_at=pd.Timestamp.now(tz="UTC").isoformat(),
                    )
                for repo in (*replica_repos, primary_repo):
                    commit = partial(
                        self._commit_virtual_batch,
                        repo,
                        branch,
                        file_refs_batch,
                        overwrite_chunks=overwrite_chunks,
                    )
                    if self.processing_mode == "update" and repo is primary_repo:
                        commit = partial(commit, pipeline_batch_id=batch_id)
                    retry(
                        commit,
                        max_attempts=5,
                        retryable_exceptions=(icechunk.ConflictError,),
                    )
                processed.update(id(coord) for coord, _ in file_refs_batch)
                committed_size = self._needed_append_dim_size(
                    [ref for _, file_refs in file_refs_batch for ref in file_refs]
                )
                committed_through = self._append_dim_index()[committed_size - 1]
                self._ingested_through = max(
                    self._ingested_through or committed_through, committed_through
                )
        finally:
            if (close := getattr(ref_iterator, "close", None)) is not None:
                close()
        return (
            self.processing_mode == "update"
            and bool(remaining)
            and all(id(coord) in processed for coord in remaining)
            and pd.Timestamp.now() < self.poll_deadline
        )

    def _commit_virtual_batch(
        self,
        repo: icechunk.Repository,
        branch: str,
        file_refs_batch: Sequence[tuple[SOURCE_FILE_COORD, Sequence[VirtualRef]]],
        *,
        overwrite_chunks: bool,
        pipeline_batch_id: str | None = None,
    ) -> None:
        prepare_start = time.monotonic()
        # Reopen on conflict so filtering and extent use the new snapshot.
        session = retry(partial(repo.writable_session, branch), max_attempts=2)
        mapper = self.for_store(session.store)
        if self.rolling_positions is not None:
            labels = mapper.template_ds.to_dataset().get_index(self.append_dim)
            file_refs_batch = [
                (coord, refs)
                for coord, refs in file_refs_batch
                if coord.out_loc()[self.append_dim] in labels
            ]
        if not overwrite_chunks:
            candidates = [coord for coord, _ in file_refs_batch]
            remaining = mapper.filter_already_present(candidates, session.store)
            remaining_ids = {id(coord) for coord in remaining}
            file_refs_batch = [
                (coord, refs)
                for coord, refs in file_refs_batch
                if id(coord) in remaining_ids
            ]
        if not file_refs_batch:
            return

        refs = [ref for _, file_refs in file_refs_batch for ref in file_refs]
        current_size = mapper._committed_append_dim_size(session.store)  # noqa: SLF001
        needed_size = mapper._needed_append_dim_size(refs)  # noqa: SLF001
        resized = needed_size > current_size
        if resized:
            mapper.sync_dims_to([session.store], needed_size)
            mismatched_sizes = {
                path: size
                for path, array in zarr.open_group(session.store, mode="r").members(
                    max_depth=None
                )
                if isinstance(array, zarr.Array)
                and isinstance(array.metadata, ArrayV3Metadata)
                and self.append_dim in (dims := array.metadata.dimension_names or ())
                and (size := array.shape[dims.index(self.append_dim)]) != needed_size
            }
            assert not mismatched_sizes, (
                f"Cannot grow {self.append_dim} to {needed_size}: arrays have "
                f"mismatched sizes {mismatched_sizes}; update the writer's template"
            )

        emit_start = time.monotonic()
        prepare_s = emit_start - prepare_start
        mapper._emit_refs([session.store], refs)  # noqa: SLF001
        mapper._write_coord_values(session.store, refs)  # noqa: SLF001
        emit_s = time.monotonic() - emit_start

        now = pd.Timestamp.now(tz="UTC")
        commit_start = time.monotonic()
        storage.commit_if_icechunk(
            f"Update at {now.strftime('%Y-%m-%dT%H:%M:%SZ')}",
            session.store,
            [],
            allow_rebase=self.rolling_positions is None and not resized,
        )
        if pipeline_batch_id is not None:
            log_virtual_event(
                "primary_committed",
                batch_id=pipeline_batch_id,
                files=[coord.get_url() for coord, _ in file_refs_batch],
                committed_at=pd.Timestamp.now(tz="UTC").isoformat(),
                duration_s=time.monotonic() - prepare_start,
                commit_s=time.monotonic() - commit_start,
                ref_count=len(refs),
                resized=resized,
            )
        log.info(
            f"Committed {len(refs)} refs "
            f"(emit {emit_s:.1f}s, commit {time.monotonic() - commit_start:.1f}s) "
            f"arrays={len({ref.data_var.path for ref in refs})} "
            f"prepare={prepare_s:.1f}s resized={resized}"
        )

    def trim_rolling_window(self, repo: icechunk.Repository, branch: str) -> None:
        assert self.rolling_positions is not None
        assert self.rolling_positions > 0
        session = repo.writable_session(branch)
        root = zarr.open_group(session.store, mode="r+")
        append_array = root[self.append_dim]
        assert isinstance(append_array, zarr.Array)
        size = append_array.shape[0]
        removed = size - self.rolling_positions
        if removed <= 0:
            return
        coordinate_paths = {
            f"{node_path_prefix(node)}{name}"
            for node in self.template_ds.subtree
            for name in node.coords
        }
        for path, array in root.members(max_depth=None):
            if not isinstance(array, zarr.Array):
                continue
            assert isinstance(array.metadata, ArrayV3Metadata)
            dims = array.metadata.dimension_names or ()
            if self.append_dim not in dims:
                continue
            axis = dims.index(self.append_dim)
            assert array.shape[axis] == size
            selection = [slice(None)] * array.ndim
            selection[axis] = slice(removed, None)
            values = array[tuple(selection)] if path in coordinate_paths else None
            if path not in coordinate_paths:
                assert array.shards is None
                assert array.chunks[axis] == 1
                offset = [0] * array.ndim
                offset[axis] = -removed
                session.shift_array(f"/{path}", offset)
            shape = list(array.shape)
            shape[axis] = self.rolling_positions
            array.resize(tuple(shape))
            if values is not None:
                array[:] = values
        storage.commit_if_icechunk(
            "Rolling retention window trim", session.store, [], allow_rebase=False
        )

    def _assert_probe_chunk_covered(
        self, coord: SOURCE_FILE_COORD, file_refs: Sequence[VirtualRef]
    ) -> None:
        """A file's refs must cover the chunk filter_already_present probes
        (representative_var at the file's representative_probe_loc)."""
        assert file_refs, f"empty refs for source file {coord}"
        assert self._refs_cover_probe_chunk(coord, file_refs), (
            f"refs for {coord} do not cover representative chunk; "
            "the filter would re-ingest this file forever. Override "
            "representative_var or representative_probe_loc to name a cell "
            "the file actually contains."
        )

    def _refs_cover_probe_chunk(
        self, coord: SOURCE_FILE_COORD, file_refs: Sequence[VirtualRef]
    ) -> bool:
        rep = self.representative_var(coord)
        probe_loc = self.representative_probe_loc(coord, rep)
        probe = self.chunk_key(probe_loc, rep)
        return any(
            ref.data_var.path == rep.path and self.chunk_key(ref.out_loc, rep) == probe
            for ref in file_refs
        )

    def _emit_refs(
        self, stores: Sequence[IcechunkStore], refs: Sequence[VirtualRef]
    ) -> None:
        indices = self._resolve_chunk_keys(
            [(ref.out_loc, ref.data_var) for ref in refs]
        )
        specs_by_var: dict[str, list[VirtualChunkSpec]] = {}
        for ref, index in zip(refs, indices, strict=True):
            assert index is not None, (
                f"ref {ref.data_var.name} {dict(ref.out_loc)} did not resolve to a "
                "chunk index after expansion"
            )
            specs_by_var.setdefault(ref.data_var.path, []).append(
                VirtualChunkSpec(
                    index=list(index),
                    location=ref.location,
                    offset=ref.offset,
                    length=ref.length,
                    etag_checksum=ref.etag_checksum,
                )
            )
        for store in stores:
            for array_path, specs in specs_by_var.items():
                # array_path is group-qualified (e.g. "pressure_level/temperature").
                failed = store.set_virtual_refs(
                    array_path, specs, validate_containers=True
                )
                assert failed is None, (
                    f"{len(failed)} virtual ref(s) for {array_path} did not match a "
                    f"registered container, e.g. {failed[:3]}"
                )

    def _write_coord_values(
        self, store: IcechunkStore, refs: Sequence[VirtualRef]
    ) -> None:
        values_by_path: dict[
            str, list[tuple[Mapping[Dim, CoordinateValue], StoreWrittenCoordinateValue]]
        ] = {}
        for ref in refs:
            for path, value in (ref.coord_values or {}).items():
                values_by_path.setdefault(path, []).append((ref.out_loc, value))

        for path, items in values_by_path.items():
            group, _, name = path.rpartition("/")
            node = self.template_ds[group] if group else self.template_ds
            assert isinstance(node, xr.DataTree)
            assert name in node.coords
            coord = node.coords[name]
            assert bool(coord.isnull().all()), (
                f"{path} is not a store-written coordinate"
            )
            assert coord.dims

            positions = tuple(
                coord.get_index(dim).get_indexer(
                    pd.Index([loc[cast("Dim", dim)] for loc, _ in items])
                )
                for dim in coord.dims
            )
            assert all((indices >= 0).all() for indices in positions)
            cells: dict[tuple[int, ...], StoreWrittenCoordinateValue] = {}
            for row, (_, value) in enumerate(items):
                cell = tuple(int(indices[row]) for indices in positions)
                first = cells.setdefault(cell, value)
                assert first == value or (pd.isna(first) and pd.isna(value)), (
                    f"Conflicting values for {path} at {cell}"
                )

            array = zarr.open_array(store, path=path, mode="r+")
            match next(iter(cells.values())):
                case pd.Timestamp():
                    values = pd.Index(list(cells.values())).to_numpy()
                    assert values.dtype.kind == "M"
                    units = cast("str", array.attrs["units"])
                    values, encoded_units, _ = encode_cf_datetime(
                        values,
                        units,
                        cast("str | None", array.attrs.get("calendar")),
                        dtype=array.dtype,
                    )
                    assert encoded_units.split()[0] == units.split()[0]
                case _ as unsupported:
                    _unsupported_store_written_coordinate_value(unsupported)
            array.vindex[
                tuple(np.asarray(axis) for axis in zip(*cells, strict=True))
            ] = values

    def chunk_key(
        self, out_loc: Mapping[Dim, CoordinateValue], var: DataVar[Any]
    ) -> tuple[int, ...] | None:
        """Map a source message's coordinate labels to its zarr chunk index, or None
        if a label is not yet in the template's coords."""
        return self._resolve_chunk_keys([(out_loc, var)])[0]

    def _resolve_chunk_keys(
        self, items: Sequence[tuple[Mapping[Dim, CoordinateValue], DataVar[Any]]]
    ) -> list[tuple[int, ...] | None]:
        """Map each (out_loc, var) pair to its zarr chunk index, or None if a label
        is not yet in the template's coords.

        Items are grouped by var.path and each group's labels resolve with one
        vectorized pandas.Index.get_indexer call per dim.
        """
        order = sorted(range(len(items)), key=lambda i: items[i][1].path)
        results: list[tuple[int, ...] | None] = [None] * len(items)

        for var_path, idx_group in groupby(order, key=lambda i: items[i][1].path):
            idxs = list(idx_group)
            template_var = self.template_ds[var_path]
            dims = tuple(str(d) for d in template_var.dims)
            chunks = virtual_reference_shape(template_var.encoding)
            kind = (
                "shard" if template_var.encoding.get("shards") is not None else "chunk"
            )
            assert len(chunks) == len(dims)

            group_labels = [
                {str(dim): label for dim, label in items[i][0].items()} for i in idxs
            ]
            labeled_dims = set(group_labels[0])
            assert all(set(labels) == labeled_dims for labels in group_labels), (
                f"every ref for {var_path} must label the same set of dims"
            )

            n = len(idxs)
            chunk_indices = np.zeros((n, len(dims)), dtype=np.int64)
            present = np.ones(n, dtype=bool)
            for dim_i, (dim, chunk_size) in enumerate(zip(dims, chunks, strict=True)):
                if dim in labeled_dims:
                    labels = pd.Index([lbl[dim] for lbl in group_labels])
                    positions = template_var.get_index(dim).get_indexer(labels)
                    present &= positions >= 0
                    chunk_idx, remainder = np.divmod(
                        np.where(positions >= 0, positions, 0), chunk_size
                    )
                    assert np.all(remainder[positions >= 0] == 0), (
                        f"a ref's {dim} label does not fall on a {kind} boundary "
                        f"({kind} size {chunk_size})"
                    )
                else:
                    # Without a label, all refs map to index zero along the dim.
                    size = int(template_var.sizes[dim])
                    assert chunk_size >= size, (
                        f"dim {dim} is absent from out_loc but spans multiple {kind}s "
                        f"(size {size}, {kind} {chunk_size}); out_loc must locate every "
                        f"multi-{kind} dim."
                    )
                    chunk_idx = np.zeros(n, dtype=np.int64)
                chunk_indices[:, dim_i] = chunk_idx

            for local_i, item_i in enumerate(idxs):
                results[item_i] = (
                    tuple(int(v) for v in chunk_indices[local_i])
                    if present[local_i]
                    else None
                )
        return results

    def refresh_metadata(
        self, store_factory: storage.StoreFactory, tmp_store: Path
    ) -> None:
        """Rewrite attrs + coordinate values from the current template, trimmed to the
        store's committed extent, so checked-in template metadata fixes deploy on the
        next operational update. Trimming preserves lazy growth: the
        append dim is never sized past ingested data. Commits only when something
        actually changed, so an in-sync store adds no history noise.
        """
        # consolidated_metadata=False matches how sync_dims_to's appends serialize group
        # docs: embedded consolidated metadata carries every array's shape, which changes
        # on each append and would force a refresh commit per fire.
        template_utils.refresh_store_metadata(
            store_factory,
            self.template_ds,
            self.append_dim,
            tmp_store,
            consolidated=self.consolidated_metadata,
            align_append_dim=self.rolling_positions is not None,
        )

    def sync_dims_to(
        self, stores: Sequence[IcechunkStore], needed_append_dim_size: int
    ) -> None:
        """Grow the append dim (and its dependent coords) to `needed_append_dim_size`
        in every group (DataTree.to_zarr has no append_dim, so each node is appended
        on its own)."""
        # compute=False keeps data vars dask-lazy so the decode-only serializer is
        # never invoked. Each (store, group)'s missing slice is read from its own
        # committed size.
        for store in stores:
            for node in self.template_ds.subtree:
                group = node_group_name(node)
                current_size = self._append_dim_size(store, group)
                if needed_append_dim_size <= current_size:
                    continue
                slice_ds = node.to_dataset().isel(
                    {self.append_dim: slice(current_size, needed_append_dim_size)}
                )
                # to_zarr(append_dim=...) overwrites variables without the append dim,
                # deleting chunks that equal fill_value (e.g. spatial_ref) since it
                # writes with write_empty_chunks=False. Append only what grows.
                slice_ds = slice_ds.drop_vars(
                    [
                        name
                        for name, variable in slice_ds.variables.items()
                        if self.append_dim not in variable.dims
                    ]
                )
                slice_ds.to_zarr(
                    store,
                    group=group,
                    append_dim=self.append_dim,
                    compute=False,
                    consolidated=False,
                )

    def _append_dim_index(self) -> pd.DatetimeIndex:
        index = self.template_ds.to_dataset().get_index(self.append_dim)
        assert isinstance(index, pd.DatetimeIndex)
        return index

    def _needed_append_dim_size(self, refs: Sequence[VirtualRef]) -> int:
        positions = self._append_dim_index().get_indexer(
            pd.Index([ref.out_loc[self.append_dim] for ref in refs])
        )
        assert (positions >= 0).all(), (
            "a ref's append-dim label is not present in the template"
        )
        return int(positions.max()) + 1

    def read_ingested_through(self, store: IcechunkStore) -> Timestamp | None:
        """The newest append-dim label `store` covers, or None when it is empty."""
        mapper = self.for_store(store)
        size = mapper._committed_append_dim_size(store)  # noqa: SLF001
        if size == 0:
            return None
        return mapper._append_dim_index()[size - 1]  # noqa: SLF001

    def _committed_append_dim_size(self, store: IcechunkStore) -> int:
        """The store's append dim size, asserting every group agrees."""
        sizes = {
            node_group_name(node): self._append_dim_size(store, node_group_name(node))
            for node in self.template_ds.subtree
        }
        assert len(set(sizes.values())) == 1, (
            f"append dim size differs across groups: {sizes}; every group grows in "
            "one atomic commit, so this store requires manual repair"
        )
        return next(iter(sizes.values()))

    def _append_dim_size(self, store: IcechunkStore, group: str | None = None) -> int:
        node = zarr.open_group(store, mode="r")
        if group is not None:
            node = node[group]
            assert isinstance(node, zarr.Group)
        array = node[self.append_dim]
        assert isinstance(array, zarr.Array)
        return int(array.shape[0])

    def source_file_coords(self) -> Sequence[SOURCE_FILE_COORD]:
        """Every source file coord this job's region covers — the write loop's inputs,
        before filtering. Reused by operational validation to probe manifest completeness."""
        return self.generate_source_file_coords(
            self._processing_region_ds(), self.data_vars
        )

    def _processing_region_ds(self) -> xr.Dataset:
        processing_region = self.get_processing_region()
        # Virtual refs point at raw source bytes, so no surrounding buffer is needed.
        assert processing_region == self.region, (
            "VirtualRegionJob.get_processing_region must equal self.region"
        )
        # generate_source_file_coords reads only coordinate values, so pass the region's
        # coords from every group — never the data vars, whose names can collide across
        # vertical groups.
        coords = {
            name: coord
            for node in self.template_ds.subtree
            for name, coord in node.to_dataset().coords.items()
        }
        return xr.Dataset(coords=coords).isel({self.append_dim: processing_region})


class _NoRegion:
    """Poison `region` for the batched write-loop driver (see process_worker_jobs).

    process_worker_jobs runs one write loop over the union of all its jobs'
    coords, so the driver's own region is meaningless. process_virtual and every
    method it calls must act on the coords passed to them, never self.region;
    reading it would silently narrow the batch to a single job. Any access raises
    instead, so a future edit that reintroduces region-dependence fails loudly.
    """

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401
        raise AssertionError(
            "the batched virtual write loop read self.region; process_virtual and "
            "the methods it calls must use the coords passed to them, not self.region"
        )


_NO_REGION: Final = _NoRegion()


_MAX_LOGGED_REPEATED_CELLS: Final = 10


def _ref_cell(
    ref: VirtualRef,
) -> tuple[str, tuple[tuple[Dim, CoordinateValue], ...]]:
    return ref.data_var.path, tuple(sorted(ref.out_loc.items(), key=itemgetter(0)))


def _unsupported_store_written_coordinate_value(value: Never) -> Never:
    raise AssertionError(
        f"Values of type {type(value).__name__} are not yet supported for "
        "store-written coordinates"
    )


def log_virtual_event(event: str, **fields: object) -> None:
    """Log an event with at most ten file URLs and millisecond-precision durations."""
    files = fields.get("files")
    if isinstance(files, list):
        fields["file_count"] = len(files)
        if len(files) > 10:
            fields["files"] = files[:10]
    fields = {
        name: round(value, 3)
        if name.endswith("_s") and isinstance(value, float)
        else value
        for name, value in fields.items()
    }
    log.info("Virtual pipeline %s", json.dumps({"event": event, **fields}))


def _chunk_key_encoder(
    group: zarr.Group, var_path: str
) -> Callable[[tuple[int, ...]], str]:
    """Map a chunk index of `var_path` to its store key."""
    array = group[var_path]
    assert isinstance(array, zarr.Array)
    metadata = array.metadata
    assert isinstance(metadata, ArrayV3Metadata)
    return lambda index: (
        f"{array.path}/{metadata.chunk_key_encoding.encode_chunk_key(index)}"
    )


def _exists_many(
    store: IcechunkStore,
    keys: Sequence[str],
    *,
    max_attempts: int = 8,
    batch_size: int = 1_000,  # manifest cache locality + bound memory
) -> dict[str, bool]:
    """Probe many chunk keys concurrently, at most `batch_size` at a time."""
    if not keys:
        return {}

    async def _check(probe_keys: Sequence[str]) -> list[bool | BaseException]:
        outcomes: list[bool | BaseException] = []
        for start in range(0, len(probe_keys), batch_size):
            batch = probe_keys[start : start + batch_size]
            outcomes.extend(
                await asyncio.gather(
                    *(store.exists(key) for key in batch), return_exceptions=True
                )
            )
        return outcomes

    result: dict[str, bool] = {}
    pending: Sequence[str] = keys
    last_exception: BaseException | None = None
    for attempt in range(max_attempts):
        failed: list[str] = []
        for key, outcome in zip(pending, asyncio.run(_check(pending)), strict=True):
            if isinstance(outcome, BaseException):
                last_exception = outcome
                failed.append(key)
            else:
                result[key] = outcome
        if not failed:
            return result
        pending = failed
        if attempt < max_attempts - 1:
            time.sleep(exponential_backoff_time(attempt))

    assert last_exception is not None
    raise last_exception
