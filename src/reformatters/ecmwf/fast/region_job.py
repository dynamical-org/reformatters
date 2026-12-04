import time
from collections import Counter
from collections.abc import Buffer, Callable, Generator, Iterator, Sequence
from concurrent.futures import (
    FIRST_COMPLETED,
    FIRST_EXCEPTION,
    Future,
    ThreadPoolExecutor,
    wait,
)
from contextvars import copy_context
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from queue import Empty, SimpleQueue
from threading import Event, Thread
from time import monotonic
from typing import ClassVar, NamedTuple

import obstore
import pandas as pd
import xarray as xr
from obstore.exceptions import GenericError, PermissionDeniedError, UnauthenticatedError
from obstore.store import ObjectStore
from pydantic import PrivateAttr

from reformatters.common.download import (
    SourceAccessError,
    s3_store_from_secret,
    source_access,
)
from reformatters.common.logging import get_logger
from reformatters.common.retry import exponential_backoff_time
from reformatters.common.types import Timedelta
from reformatters.common.virtual_region_job import (
    VirtualRef,
    VirtualRegionJob,
    log_virtual_event,
)
from reformatters.ecmwf.ecmwf_config_models import EcmwfDataVar

from .grib import (
    InterruptedGribStreamError,
    SourceContractError,
    StreamReader,
    inventory,
)
from .source import (
    ENDPOINT,
    SOURCE_PREFIX,
    SOURCE_SECRET,
    EcmwfFastSourceFileCoord,
    list_prefix_or_defer,
    listing_client,
)
from .template_config import FastModel, lead_hours

log = get_logger(__name__)


TARGET_RANGE_CHUNK = 64 * 1024**2
SLOW_RANGE_SECONDS = 8.0
# Each read of a range is one request with no internal retries and a read timeout equal
# to its total timeout, so a pause in the response does not end it early.
RANGE_READ_TIMEOUTS = ("15 seconds", "15 seconds", "60 seconds")
RANGE_RETRY_PAUSE_SECONDS = 1.0


class _RangeTiming(NamedTuple):
    range_index: int
    range_start: int
    range_end_exclusive: int
    started_at: str
    headers_s: float | None
    body_s: float | None
    elapsed_s: float
    bytes_received: int | None
    phase: str
    error_type: str | None
    cause_type: str | None
    body_bytes_per_s: float | None
    range_attempt: int


@dataclass
class _FetchTiming:
    ranges: list[_RangeTiming] = field(default_factory=list)
    drain_s: float | None = None


class EcmwfFastRegionJob(VirtualRegionJob[EcmwfDataVar, EcmwfFastSourceFileCoord]):
    model: ClassVar[FastModel]
    retain_failed_files: ClassVar[bool] = True
    operational_update_window: ClassVar[Timedelta] = pd.Timedelta("24h")
    update_download_concurrency: ClassVar[int] = 5
    # A file's nth failure waits the nth interval; the last one repeats.
    failed_file_retry_intervals: ClassVar[tuple[Timedelta, ...]] = (
        pd.Timedelta("30s"),
        pd.Timedelta("45s"),
        pd.Timedelta("1min"),
        pd.Timedelta("90s"),
        pd.Timedelta("2min"),
    )
    failed_file_retry_margin: ClassVar[Timedelta] = pd.Timedelta("10min")
    _listed_etags: dict[str, tuple[int, str | None]] = PrivateAttr(default_factory=dict)
    _last_modified: dict[str, datetime] = PrivateAttr(default_factory=dict)

    def generate_source_file_coords(
        self,
        processing_region_ds: xr.Dataset,
        data_var_group: Sequence[EcmwfDataVar],
    ) -> Sequence[EcmwfFastSourceFileCoord]:
        leads = set(pd.to_timedelta(processing_region_ds.lead_time.values))
        members = set(processing_region_ds.ensemble_member.values)
        source_members = tuple(int(m) for m in self.template_ds.ensemble_member.values)
        return [
            EcmwfFastSourceFileCoord(
                model=self.model,
                family=family,
                init_time=init,
                lead_time=lead,
                data_vars=data_var_group,
                source_members=family_members,
            )
            for init in pd.to_datetime(processing_region_ds.init_time.values)
            for hours in lead_hours(self.model, init.hour)
            if (lead := pd.Timedelta(hours=hours)) in leads
            for family in ("cf", "pf")
            if members.intersection(
                family_members := tuple(
                    m for m in source_members if (m == 0) == (family == "cf")
                )
            )
        ]

    def discover_available(
        self, pending: list[EcmwfFastSourceFileCoord]
    ) -> list[tuple[EcmwfFastSourceFileCoord, int]]:
        by_key = {coord.key: coord for coord in pending}
        prefixes = sorted({coord.prefix for coord in pending})
        if not prefixes:
            return []
        client = listing_client()
        available: dict[str, tuple[EcmwfFastSourceFileCoord, int]] = {}
        # A model_copy shares this dict with its source job.
        self._last_modified = self._last_modified.copy()
        self._listed_etags = self._listed_etags.copy()
        with ThreadPoolExecutor(max_workers=len(prefixes)) as pool:
            for rows in pool.map(
                partial(list_prefix_or_defer, client=client), prefixes
            ):
                for key, size, last_modified, etag in rows:
                    if (
                        size > 0
                        and (coord := by_key.get(key)) is not None
                        and self._last_modified.get(key) != last_modified
                    ):
                        available[key] = (coord, size)
                        self._last_modified[key] = last_modified
                        self._listed_etags[key] = (size, etag)
                        if self.processing_mode == "update" and size > 1_200_000_000:
                            log.error(
                                f"Source file {key} is {size} bytes; check memory headroom"
                            )
        return list(available.values())

    def process_virtual_refs(
        self, remaining: Sequence[EcmwfFastSourceFileCoord]
    ) -> Iterator[Sequence[tuple[EcmwfFastSourceFileCoord, Sequence[VirtualRef]]]]:
        """Yield finished whole files while polling; drain admitted work at cutoff."""
        if self.processing_mode == "backfill":
            yield from super().process_virtual_refs(remaining)
            return
        handoff: SimpleQueue[
            Sequence[tuple[EcmwfFastSourceFileCoord, Sequence[VirtualRef]]]
            | BaseException
            | None
        ] = SimpleQueue()
        stop = Event()

        def poll() -> None:
            try:
                self._poll_ready_files(remaining, handoff.put, stop)
            except BaseException as error:  # noqa: BLE001 - re-raised by the consumer
                handoff.put(error)
            finally:
                handoff.put(None)

        poller = Thread(target=poll, name="ecmwf-fast-poller", context=copy_context())
        poller.start()
        try:
            done = False
            while not done:
                items = [handoff.get()]
                while True:
                    try:
                        items.append(handoff.get_nowait())
                    except Empty:
                        break
                batch = []
                for item in items:
                    if isinstance(item, BaseException):
                        raise item
                    if item is None:
                        done = True
                    else:
                        batch.extend(item)
                if batch:
                    yield batch
        finally:
            stop.set()
            poller.join()

    def _poll_ready_files(  # noqa: PLR0912, PLR0915
        self,
        remaining: Sequence[EcmwfFastSourceFileCoord],
        publish: Callable[
            [
                Sequence[tuple[EcmwfFastSourceFileCoord, Sequence[VirtualRef]]]
                | BaseException
            ],
            None,
        ],
        stop: Event,
    ) -> None:
        pending = list(remaining)
        futures: dict[
            Future[tuple[list[VirtualRef], int]], EcmwfFastSourceFileCoord
        ] = {}
        retry_at: dict[str, float] = {}
        failures: Counter[str] = Counter()
        next_sweep = next_sweep_log = time.monotonic()
        first_sweep = True
        pool = ThreadPoolExecutor(self.update_download_concurrency)
        try:
            while pending and not stop.is_set():
                for future in futures:
                    if future.done():
                        future.result()
                cutoff = not first_sweep and pd.Timestamp.now() >= self.poll_deadline
                if cutoff:
                    while any(not future.done() for future in futures):
                        wait(
                            futures,
                            timeout=self.tick_interval.total_seconds(),
                            return_when=FIRST_EXCEPTION,
                        )
                        if stop.is_set():
                            return
                        for future in futures:
                            if future.done():
                                future.result()
                completed = [
                    (futures.pop(future), *future.result())
                    for future in list(futures)
                    if future.done()
                ]
                batch = [(coord, refs) for coord, refs, _ in completed if refs]
                removed = {
                    id(coord)
                    for coord, refs, _ in completed
                    if refs or not self.retain_failed_files
                }
                pending = [coord for coord in pending if id(coord) not in removed]
                # A file that built some refs is partial, so a retry would read the same.
                for coord, _, built_count in completed:
                    if built_count == 0:
                        failures[coord.key] += 1
                        retry_at[coord.key] = (
                            time.monotonic()
                            + self._failed_file_retry_interval(
                                failures[coord.key]
                            ).total_seconds()
                        )
                if batch:
                    publish(batch)
                if not pending or cutoff:
                    if pending:
                        log.info(
                            f"Poll deadline reached with {len(pending)} source files "
                            f"not yet ingested, leaving them to the next update "
                            f"(first: {pending[0].get_url()})"
                        )
                    return
                if not cutoff and (first_sweep or time.monotonic() >= next_sweep):
                    sweep_start = time.monotonic()
                    # A retry can stall for minutes, so none starts where it would hold
                    # the poll past its deadline.
                    retry_open = (
                        pd.Timestamp.now() + self.failed_file_retry_margin
                        < self.poll_deadline
                    )
                    if retry_open and (
                        due := {k for k, at in retry_at.items() if at <= sweep_start}
                    ):
                        retry_at = {k: at for k, at in retry_at.items() if k not in due}
                        # Forgetting the observation lets discovery offer it unchanged.
                        self._last_modified = {
                            k: v for k, v in self._last_modified.items() if k not in due
                        }
                    in_flight = {id(coord) for coord in futures.values()}
                    available = self.discover_available(
                        [coord for coord in pending if id(coord) not in in_flight]
                    )
                    if stop.is_set():
                        return
                    received_at = pd.Timestamp.now(tz="UTC").isoformat()
                    if available or futures or sweep_start >= next_sweep_log:
                        log_virtual_event(
                            "discovery_sweep",
                            received_at=received_at,
                            duration_s=time.monotonic() - sweep_start,
                            files=len(available),
                            active_streams=sum(f.running() for f in futures),
                            outstanding_files=len(futures),
                        )
                        next_sweep_log = sweep_start + 10
                    for coord, size in available:
                        log_virtual_event(
                            "discovered",
                            file=coord.get_url(),
                            received_at=received_at,
                            bytes=size,
                        )
                        retry_at.pop(coord.key, None)
                        futures[pool.submit(self._ready_file_refs, coord, size)] = coord
                    next_sweep = sweep_start + self.tick_interval.total_seconds()
                    first_sweep = False
                if pd.Timestamp.now() >= self.poll_deadline:
                    continue
                timeout = max(
                    0.0,
                    min(
                        next_sweep - time.monotonic(),
                        (self.poll_deadline - pd.Timestamp.now()).total_seconds(),
                    ),
                )
                if futures:
                    wait(futures, timeout=timeout, return_when=FIRST_COMPLETED)
                else:
                    stop.wait(timeout)
        except BaseException as error:  # noqa: BLE001 - re-raised by the consumer
            publish(error)
        finally:
            pool.shutdown(wait=True, cancel_futures=True)

    def _failed_file_retry_interval(self, failure_count: int) -> Timedelta:
        intervals = self.failed_file_retry_intervals
        return intervals[min(failure_count, len(intervals)) - 1]

    def _ready_file_refs(
        self, coord: EcmwfFastSourceFileCoord, file_size: int
    ) -> tuple[list[VirtualRef], int]:
        refs, built_count = self._file_refs_and_built_count(coord, file_size)
        log_virtual_event(
            "ready",
            file=coord.get_url(),
            ready_at=pd.Timestamp.now(tz="UTC").isoformat(),
            ref_count=len(refs),
        )
        return refs, built_count

    def file_refs(
        self, coord: EcmwfFastSourceFileCoord, file_size: int
    ) -> list[VirtualRef]:
        listed = self._listed_etags.get(coord.key)
        assert listed is None or listed[0] == file_size, (
            "File size differs from its discovery observation"
        )
        # An update reads each range again itself; a backfill reads the file again.
        attempts = 2 if self.processing_mode == "backfill" else 1
        for attempt in range(1, attempts + 1):
            started = monotonic()
            timing = _FetchTiming()
            retrying = False
            backoff = None
            error_type = cause_type = None
            try:
                refs = self._stream_file_refs(
                    coord,
                    file_size,
                    listed[1] if listed else None,
                    timing=timing,
                )
            except BaseException as error:
                error_type = type(error).__name__
                cause_type = (
                    type(error.__cause__).__name__
                    if error.__cause__ is not None
                    else None
                )
                retrying = attempt < attempts and isinstance(
                    error, (InterruptedGribStreamError, GenericError)
                )
                backoff = exponential_backoff_time(0) if retrying else None
                if not retrying:
                    raise
            else:
                return refs
            finally:
                slowest = max(timing.ranges, key=lambda r: r.elapsed_s, default=None)
                log_virtual_event(
                    "fetch_attempt",
                    key=coord.key,
                    application_attempt=attempt,
                    elapsed_s=monotonic() - started,
                    range_count=len({r.range_index for r in timing.ranges}),
                    slowest_range_index=slowest.range_index if slowest else None,
                    slowest_range_s=slowest.elapsed_s if slowest else None,
                    drain_s=timing.drain_s,
                    retrying=retrying,
                    backoff_s=backoff,
                    error_type=error_type,
                    cause_type=cause_type,
                )
            assert backoff is not None
            time.sleep(backoff)
        raise AssertionError("unreachable")

    def _stream_file_refs(
        self,
        coord: EcmwfFastSourceFileCoord,
        file_size: int,
        etag: str | None,
        *,
        timing: _FetchTiming | None = None,
    ) -> list[VirtualRef]:
        source_store = partial(
            s3_store_from_secret,
            SOURCE_PREFIX,
            region="auto",
            k8s_secret_name=SOURCE_SECRET,
            endpoint=ENDPOINT,
        )
        stores = (
            [
                source_store(
                    connect_timeout="3 seconds",
                    read_timeout=timeout,
                    timeout=timeout,
                    max_retries=0,
                )
                for timeout in RANGE_READ_TIMEOUTS
            ]
            if self.processing_mode == "update"
            else [source_store()]
        )
        with source_access():
            last_modified = self._last_modified.get(coord.key)
            age_at_start = (
                f"{(datetime.now(UTC) - last_modified).total_seconds():.1f}s"
                if last_modified is not None
                else "unknown"
            )
            request_started = monotonic()
            if self.processing_mode == "update":
                log_virtual_event(
                    "request",
                    file=coord.get_url(),
                    key=coord.key,
                    requested_at=datetime.now(UTC).isoformat(),
                    last_modified=last_modified.isoformat()
                    if last_modified is not None
                    else None,
                    bytes=file_size,
                )
            chunks = None
            response = None
            reader = None
            try:
                if self.processing_mode == "update":
                    chunks = _ranged_chunks(
                        stores,
                        coord.key,
                        file_size,
                        etag,
                        timing=timing,
                    )
                    reader = StreamReader(chunks)
                    request_seconds = 0.0
                else:
                    response = obstore.get(stores[0], coord.key)
                    request_seconds = monotonic() - request_started
                    if response.meta["size"] != file_size:
                        raise SourceContractError("Source size differs from listing")
                    reader = StreamReader(
                        iter(response.stream(min_chunk_size=64 * 1024))
                    )
                scan_started = monotonic()
                messages = inventory(reader, file_size, coord)
                scan_seconds = monotonic() - scan_started
            finally:
                if reader is not None:
                    reader.buffer = memoryview(b"")
                    reader.chunks = iter(())
                if chunks is not None:
                    chunks.close()
                response = None
        variables = {
            var.internal_attrs.grib_index_param: var for var in coord.data_vars
        }
        members = set(self.template_ds.ensemble_member.values)
        path_suffix = " ranges" if self.processing_mode == "update" else ""
        log.info(
            f"Scanned {coord.key}: {len(messages)} fields, {reader.position} bytes"
            f" (age_at_start={age_at_start}, request={request_seconds:.3f}s,"
            f" stream_scan={scan_seconds:.3f}s,"
            f" stream_wait={reader.stream_wait_seconds:.3f}s){path_suffix}"
        )
        return [
            VirtualRef(
                data_var=variables[message.param],
                out_loc={
                    "init_time": coord.init_time,
                    "lead_time": coord.lead_time,
                    "ensemble_member": message.member,
                },
                location=coord.get_url(),
                offset=message.offset,
                length=message.length,
            )
            for message in messages
            if message.param in variables and message.member in members
        ]


def _ranged_chunks(
    stores: Sequence[ObjectStore],
    key: str,
    size: int,
    etag: str | None,
    *,
    timing: _FetchTiming | None = None,
) -> Generator[Buffer]:
    """Each range is read on each of `stores` in turn, pausing between reads, until
    one read succeeds or fails with an error a new read would not fix."""
    if not etag or etag.startswith("W/"):
        raise SourceContractError("Source listing lacks a strong ETag")
    count = min(10, (size + TARGET_RANGE_CHUNK - 1) // TARGET_RANGE_CHUNK)
    assert count > 0
    timing = timing if timing is not None else _FetchTiming()
    buffers: list[Buffer] = [b""] * count
    futures: list[Future[None]] = []
    errors: list[BaseException] = []

    fetch = partial(
        _fetch_range,
        key=key,
        size=size,
        etag=etag,
        buffers=buffers,
        timing=timing,
    )

    def read(index: int) -> None:
        for range_attempt, store in enumerate(stores, start=1):
            if range_attempt > 1:
                time.sleep(RANGE_RETRY_PAUSE_SECONDS)
            try:
                return fetch(index, store=store, range_attempt=range_attempt)
            except InterruptedGribStreamError, GenericError:
                if range_attempt == len(stores):
                    raise

    try:
        with ThreadPoolExecutor(count) as pool:
            futures.extend(pool.submit(read, index) for index in range(count))
            drain_started = monotonic()
        timing.drain_s = monotonic() - drain_started
        for future in futures:
            error = future.exception()
            if error is not None:
                errors.append(error)
        for error in errors:
            if isinstance(
                error,
                (
                    AssertionError,
                    SourceAccessError,
                    PermissionDeniedError,
                    UnauthenticatedError,
                ),
            ) or not isinstance(error, Exception):
                raise error
        for error in errors:
            if not isinstance(error, (InterruptedGribStreamError, GenericError)):
                raise error
        if errors:
            raise errors[0]
        yield from buffers
    finally:
        buffers.clear()
        futures.clear()
        errors.clear()


def _fetch_range(
    index: int,
    *,
    store: ObjectStore,
    key: str,
    size: int,
    etag: str,
    buffers: list[Buffer],
    range_attempt: int,
    timing: _FetchTiming,
) -> None:
    count = len(buffers)
    start, end = size * index // count, size * (index + 1) // count
    started = monotonic()
    started_at = datetime.now(UTC).isoformat()
    phase = "headers"
    headers_s = body_s = None
    received = None
    error_type = cause_type = None
    response = payload = None
    try:
        response = obstore.get(
            store, key, options={"range": (start, end), "if_match": etag}
        )
        headers_s = monotonic() - started
        phase = "response_validation"
        if response.range != (start, end):
            raise SourceContractError("Source returned a different range")
        if response.meta["size"] != size:
            raise SourceContractError("Source size differs from listing")
        if response.meta["e_tag"] != etag:
            raise SourceContractError("Source ETag differs from pinned version")
        phase = "body"
        payload = response.bytes()
        received = len(payload)
        body_s = monotonic() - started
        phase = "body_validation"
        if len(payload) < end - start:
            raise InterruptedGribStreamError("Source range body was truncated")
        if len(payload) > end - start:
            raise SourceContractError("Source range body exceeds requested interval")
        buffers[index] = payload
        phase = "complete"
    except BaseException as error:
        error_type = type(error).__name__
        cause_type = (
            type(error.__cause__).__name__ if error.__cause__ is not None else None
        )
        raise
    finally:
        response = payload = None
        result = _RangeTiming(
            index,
            start,
            end,
            started_at,
            headers_s,
            body_s,
            monotonic() - started,
            received,
            phase,
            error_type,
            cause_type,
            received / (body_s - headers_s)
            if received is not None
            and body_s is not None
            and headers_s is not None
            and body_s > headers_s
            else None,
            range_attempt,
        )
        timing.ranges.append(result)
        if error_type is not None or result.elapsed_s >= SLOW_RANGE_SECONDS:
            log_virtual_event(
                "range_fetch",
                key=key,
                range_bytes=end - start,
                **result._asdict(),
            )
