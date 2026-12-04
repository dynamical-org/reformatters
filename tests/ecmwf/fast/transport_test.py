import builtins
import json
import re
import time
import weakref
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import pairwise
from pathlib import Path
from threading import Barrier, Event, Lock, Thread, local
from typing import Any, cast
from unittest.mock import MagicMock

import obstore
import pandas as pd
import pytest
from obstore.exceptions import (
    GenericError,
    PermissionDeniedError,
    PreconditionError,
    UnauthenticatedError,
)
from obstore.store import ObjectStore

from reformatters.common.download import SourceAccessError, s3_store
from reformatters.common.virtual_region_job import VirtualRef
from reformatters.ecmwf.aifs_ens.forecast_fast.region_job import (
    EcmwfAifsEnsForecastFastRegionJob,
)
from reformatters.ecmwf.fast import grib, region_job
from reformatters.ecmwf.fast.grib import (
    InterruptedGribStreamError,
    SourceContractError,
    StreamReader,
    inventory,
)
from reformatters.ecmwf.fast.region_job import EcmwfFastRegionJob
from reformatters.ecmwf.fast.source import EcmwfFastSourceFileCoord, Family
from reformatters.ecmwf.ifs_ens.forecast_0_25_degree_fast.region_job import (
    EcmwfIfsEnsForecast025DegreeFastRegionJob,
)
from tests.ecmwf.fast.grib_test import grib1, source_bytes
from tests.ecmwf.fast.region_job_test import LAST_MODIFIED, make_job, source_response

ETAG = '"opaque-multipart-17"'
STORE = cast(ObjectStore, object())


class Payload(bytearray):
    pass


class Response:
    def __init__(
        self,
        data: builtins.bytes,
        interval: tuple[int, int],
        owners: list[weakref.ReferenceType[Payload]],
    ) -> None:
        self.data = data
        self.range = interval
        self.meta: dict[str, Any] = {"size": len(data), "e_tag": ETAG}
        self.owners = owners
        self.failure: Exception | None = None
        self.length_change = 0

    def bytes(self) -> Payload:
        start, end = self.range
        payload = Payload(self.data[start:end])
        if self.length_change < 0:
            del payload[self.length_change :]
        elif self.length_change > 0:
            payload.extend(b"x" * self.length_change)
        self.owners.append(weakref.ref(payload))
        if self.failure is not None:
            raise self.failure
        return payload


@pytest.fixture
def ranged_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[EcmwfFastRegionJob, EcmwfFastSourceFileCoord, bytes]:
    job = make_job(tmp_path, EcmwfIfsEnsForecast025DegreeFastRegionJob).model_copy(
        update={"processing_mode": "update"}
    )
    coord = next(
        c
        for c in job.source_file_coords()
        if c.family == "cf" and c.lead_time == pd.Timedelta("6h")
    )
    data = source_bytes("ifs")
    job._last_modified[coord.key] = LAST_MODIFIED
    job._listed_etags[coord.key] = (len(data), ETAG)
    monkeypatch.setattr(region_job, "TARGET_RANGE_CHUNK", (len(data) + 3) // 4)
    monkeypatch.setattr(
        region_job, "s3_store_from_secret", lambda *args, **kwargs: STORE
    )
    monkeypatch.setattr("reformatters.common.retry.time.sleep", lambda _: None)
    return job, coord, data


def getter(
    data: bytes, owners: list[weakref.ReferenceType[Payload]]
) -> Callable[..., Response]:
    def get(store: ObjectStore, key: str, *, options: dict[str, Any]) -> Response:
        assert options["if_match"] == ETAG
        return Response(data, options["range"], owners)

    return get


@pytest.mark.parametrize(
    ("size", "expected_count"),
    [
        (1, 1),
        (64 * 1024**2, 1),
        (64 * 1024**2 + 1, 2),
        (620_000_003, 10),
        (640 * 1024**2, 10),
        (640 * 1024**2 + 1, 10),
        (3 * 1024**3, 10),
    ],
)
def test_balanced_range_partition_and_request_cap(
    size: int, expected_count: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    class SizedPayload:
        def __len__(self) -> int:
            return self.size

        def __init__(self, size: int) -> None:
            self.size = size

    def get(store: ObjectStore, key: str, *, options: dict[str, Any]) -> MagicMock:
        start, end = options["range"]
        calls.append((start, end))
        assert options["if_match"] == ETAG
        return MagicMock(
            range=(start, end),
            meta={"size": size, "e_tag": ETAG},
            bytes=lambda: SizedPayload(end - start),
        )

    monkeypatch.setattr(region_job.obstore, "get", get)
    assert (
        len(list(region_job._ranged_chunks((STORE,), "key", size, ETAG)))
        == expected_count
    )
    assert len(calls) == expected_count
    intervals = sorted(calls)
    assert intervals[0][0] == 0
    assert intervals[-1][1] == size
    assert all(a[1] == b[0] for a, b in pairwise(intervals))
    lengths = [end - start for start, end in intervals]
    if size <= 640 * 1024**2:
        assert max(lengths) <= 64 * 1024**2
    else:
        assert max(lengths) > 64 * 1024**2
    assert max(lengths) - min(lengths) <= 1


@pytest.mark.parametrize(
    "cls",
    [EcmwfIfsEnsForecast025DegreeFastRegionJob, EcmwfAifsEnsForecastFastRegionJob],
)
@pytest.mark.parametrize("family", ["cf", "pf"])
def test_all_update_files_use_conditional_ranges(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cls: type[EcmwfFastRegionJob],
    family: Family,
) -> None:
    job = make_job(tmp_path, cls).model_copy(update={"processing_mode": "update"})
    coord = next(
        c
        for c in job.source_file_coords()
        if c.family == family and c.lead_time == pd.Timedelta("6h")
    )
    data = source_bytes(cls.model, family=family)
    job._listed_etags = {coord.key: (len(data), ETAG)}
    owners: list[weakref.ReferenceType[Payload]] = []
    get = MagicMock(side_effect=getter(data, owners))
    factory = MagicMock(return_value=STORE)
    monkeypatch.setattr(region_job, "s3_store_from_secret", factory)
    monkeypatch.setattr(region_job.obstore, "get", get)
    assert job.file_refs(coord, len(data))
    get.assert_called_once_with(
        STORE, coord.key, options={"range": (0, len(data)), "if_match": ETAG}
    )
    assert all(owner() is None for owner in owners)

    source = {
        "region": "auto",
        "k8s_secret_name": region_job.SOURCE_SECRET,
        "endpoint": region_job.ENDPOINT,
        "connect_timeout": "3 seconds",
        "max_retries": 0,
    }
    assert [call.kwargs for call in factory.call_args_list] == [
        {**source, "read_timeout": timeout, "timeout": timeout}
        for timeout in ("15 seconds", "15 seconds", "60 seconds")
    ]


@pytest.mark.parametrize("damage", ["range", "size", "etag", "extra", "short"])
def test_response_contract_and_range_retry(
    ranged_job: tuple[EcmwfFastRegionJob, EcmwfFastSourceFileCoord, bytes],
    monkeypatch: pytest.MonkeyPatch,
    damage: str,
) -> None:
    job, coord, data = ranged_job
    owners: list[weakref.ReferenceType[Payload]] = []
    calls = []

    def get(store: ObjectStore, key: str, *, options: dict[str, Any]) -> Response:
        calls.append(options["range"])
        result = Response(data, options["range"], owners)
        if damage == "range":
            result.range = (0, 1)
        elif damage == "size":
            result.meta["size"] += 1
        elif damage == "etag":
            result.meta["e_tag"] = '"different"'
        else:
            result.length_change = -1 if damage == "short" else 1
        return result

    monkeypatch.setattr(region_job.obstore, "get", get)
    with pytest.raises(
        InterruptedGribStreamError if damage == "short" else SourceContractError
    ):
        job.file_refs(coord, len(data))
    assert len(calls) == (12 if damage == "short" else 4)
    assert all(owner() is None for owner in owners)


def test_fetch_attempt_event_measures_the_attempt_without_error_text(
    ranged_job: tuple[EcmwfFastRegionJob, EcmwfFastSourceFileCoord, bytes],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    job, coord, data = ranged_job
    clock = 0.0
    error = GenericError(
        "https://user:password@example.invalid/?token=secret Authorization: hidden"
    )
    error.__cause__ = TimeoutError("private cause")

    def stream(
        self: EcmwfFastRegionJob,
        source: EcmwfFastSourceFileCoord,
        size: int,
        etag: str | None,
        *,
        timing: region_job._FetchTiming,
    ) -> list[VirtualRef]:
        nonlocal clock
        assert source is coord
        assert size == len(data)
        assert etag == ETAG
        clock += 2
        timing.ranges.extend(
            region_job._RangeTiming(
                index,
                index * 10,
                (index + 1) * 10,
                "start",
                0.2,
                elapsed,
                elapsed,
                10,
                "complete",
                None,
                None,
                None,
                range_attempt,
            )
            for index, range_attempt, elapsed in (
                (0, 1, 15.0),
                (0, 2, 1.0),
                (1, 1, 3.0),
            )
        )
        timing.drain_s = 1.5
        raise error

    monkeypatch.setattr(type(job), "_stream_file_refs", stream)
    monkeypatch.setattr(region_job, "monotonic", lambda: clock)
    with caplog.at_level("INFO"), pytest.raises(GenericError):
        job.file_refs(coord, len(data))
    events = [
        json.loads(r.getMessage().split("Virtual pipeline ", 1)[1])
        for r in caplog.records
    ]
    assert [e["event"] for e in events] == ["fetch_attempt"]
    (event,) = events
    assert event["elapsed_s"] == 2.0
    assert event["range_count"] == 2
    assert event["slowest_range_index"] == 0
    assert event["slowest_range_s"] == 15.0
    assert event["drain_s"] == 1.5
    assert event["error_type"] == "GenericError"
    assert event["cause_type"] == "TimeoutError"
    assert not any(
        word in caplog.text
        for word in (
            "password",
            "token",
            "secret",
            "Authorization",
            "private cause",
            "example.invalid",
        )
    )


@pytest.mark.parametrize(
    "error",
    [
        GenericError("hidden"),
        InterruptedGribStreamError("hidden"),
        SourceContractError("hidden"),
        SourceAccessError("hidden"),
        AssertionError("hidden"),
        KeyboardInterrupt("hidden"),
    ],
)
def test_file_is_read_once_and_its_error_reraised(
    ranged_job: tuple[EcmwfFastRegionJob, EcmwfFastSourceFileCoord, bytes],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    error: BaseException,
) -> None:
    job, coord, data = ranged_job
    stream = MagicMock(side_effect=error)
    monkeypatch.setattr(type(job), "_stream_file_refs", stream)
    with caplog.at_level("INFO"), pytest.raises(type(error)) as caught:
        job.file_refs(coord, len(data))
    assert caught.value is error
    stream.assert_called_once()
    failures = [
        json.loads(r.getMessage().split("Virtual pipeline ", 1)[1])
        for r in caplog.records
        if '"event": "fetch_attempt"' in r.getMessage()
    ]
    assert len(failures) == 1
    assert failures[0]["error_type"] == type(error).__name__
    assert "hidden" not in caplog.text


@pytest.mark.parametrize(
    "failure_phase", [None, "headers", "body", "response_validation", "body_validation"]
)
def test_range_events_measure_headers_body_and_failure_without_secrets(
    ranged_job: tuple[EcmwfFastRegionJob, EcmwfFastSourceFileCoord, bytes],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    failure_phase: str | None,
) -> None:
    _, coord, data = ranged_job
    clock = 0.0
    owners: list[weakref.ReferenceType[Payload]] = []
    error = GenericError("https://private.invalid/?credential=secret")
    error.__cause__ = ConnectionError("Authorization: private")

    class MeasuredResponse(Response):
        def bytes(self) -> Payload:
            nonlocal clock
            clock = 5.0
            if failure_phase == "body":
                raise error
            return super().bytes()

    def get(store: ObjectStore, key: str, *, options: dict[str, Any]) -> Response:
        nonlocal clock
        clock = 2.0
        if failure_phase == "headers":
            raise error
        response = MeasuredResponse(data, options["range"], owners)
        if failure_phase == "response_validation":
            response.range = (0, 1)
        if failure_phase == "body_validation":
            response.length_change = -1
        return response

    monkeypatch.setattr(region_job, "TARGET_RANGE_CHUNK", len(data))
    monkeypatch.setattr(region_job, "monotonic", lambda: clock)
    monkeypatch.setattr(region_job.obstore, "get", get)
    timing = region_job._FetchTiming()
    with caplog.at_level("INFO"):
        if failure_phase is None:
            assert (
                b"".join(
                    region_job._ranged_chunks(
                        (STORE,),
                        coord.key,
                        len(data),
                        ETAG,
                        timing=timing,
                    )
                )
                == data
            )
        else:
            with pytest.raises(
                (GenericError, SourceContractError, InterruptedGribStreamError)
            ):
                list(
                    region_job._ranged_chunks(
                        (STORE,),
                        coord.key,
                        len(data),
                        ETAG,
                        timing=timing,
                    )
                )
    events = [
        json.loads(r.getMessage().split("Virtual pipeline ", 1)[1])
        for r in caplog.records
    ]
    assert len(events) == (failure_phase is not None)
    (result,) = timing.ranges
    assert result.range_index == result.range_start == 0
    assert result.range_end_exclusive == len(data)
    assert result.headers_s == (None if failure_phase == "headers" else 2.0)
    assert result.body_s == (
        5.0 if failure_phase in (None, "body_validation") else None
    )
    assert result.phase == (failure_phase or "complete")
    assert result.bytes_received == (
        len(data) - (failure_phase == "body_validation")
        if failure_phase in (None, "body_validation")
        else None
    )
    assert result.body_bytes_per_s == (
        None if result.bytes_received is None else result.bytes_received / 3.0
    )
    assert all(
        value is None or isinstance(value, (str, int, float)) for value in result
    )
    assert timing.drain_s is not None
    if events:
        assert events[0]["event"] == "range_fetch"
        assert events[0]["range_attempt"] == 1
        assert events[0]["phase"] == failure_phase
        assert events[0]["bytes_received"] == result.bytes_received
    assert all(owner() is None for owner in owners)
    assert not any(
        word in caplog.text
        for word in ("private", "credential", "secret", "Authorization")
    )


@pytest.mark.parametrize("elapsed", [7.999, 8.0, 8.001])
def test_slow_range_details_include_threshold_boundary_and_body_rate(
    ranged_job: tuple[EcmwfFastRegionJob, EcmwfFastSourceFileCoord, bytes],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    elapsed: float,
) -> None:
    _, coord, data = ranged_job
    clock = 0.0
    owners: list[weakref.ReferenceType[Payload]] = []

    class TimedResponse(Response):
        def bytes(self) -> Payload:
            nonlocal clock
            clock = elapsed
            return super().bytes()

    def get(store: ObjectStore, key: str, *, options: dict[str, Any]) -> Response:
        return TimedResponse(data, options["range"], owners)

    monkeypatch.setattr(region_job, "TARGET_RANGE_CHUNK", len(data))
    monkeypatch.setattr(region_job, "monotonic", lambda: clock)
    monkeypatch.setattr(region_job.obstore, "get", get)
    with caplog.at_level("INFO"):
        assert (
            b"".join(region_job._ranged_chunks((STORE,), coord.key, len(data), ETAG))
            == data
        )
    details = [
        json.loads(r.getMessage().split("Virtual pipeline ", 1)[1])
        for r in caplog.records
    ]
    assert len(details) == (elapsed >= 8.0)
    if details:
        assert details[0]["event"] == "range_fetch"
        assert details[0]["elapsed_s"] == elapsed
        assert details[0]["error_type"] is None
        assert details[0]["body_bytes_per_s"] == round(len(data) / elapsed, 3)


@pytest.mark.parametrize("failed", [False, True])
def test_slow_or_failed_range_detail_precedes_sibling_drain(
    ranged_job: tuple[EcmwfFastRegionJob, EcmwfFastSourceFileCoord, bytes],
    monkeypatch: pytest.MonkeyPatch,
    failed: bool,
) -> None:
    _, coord, data = ranged_job
    clock = local()
    blocked, reported, release = Event(), Event(), Event()
    owners: list[weakref.ReferenceType[Payload]] = []
    details = []

    class TimedResponse(Response):
        def bytes(self) -> Payload:
            clock.value = 30.0
            return super().bytes()

    def get(store: ObjectStore, key: str, *, options: dict[str, Any]) -> Response:
        if options["range"][0] == 0:
            if failed:
                raise GenericError("not logged")
            return TimedResponse(data, options["range"], owners)
        blocked.set()
        assert release.wait(5)
        return Response(data, options["range"], owners)

    def event(name: str, **fields: object) -> None:
        assert name == "range_fetch"
        details.append(fields)
        reported.set()

    monkeypatch.setattr(region_job, "TARGET_RANGE_CHUNK", (len(data) + 1) // 2)
    monkeypatch.setattr(region_job, "monotonic", lambda: getattr(clock, "value", 0.0))
    monkeypatch.setattr(region_job.obstore, "get", get)
    monkeypatch.setattr(region_job, "log_virtual_event", event)
    with ThreadPoolExecutor(1) as driver:
        pending = driver.submit(
            lambda: list(
                region_job._ranged_chunks((STORE,), coord.key, len(data), ETAG)
            )
        )
        try:
            assert blocked.wait(5)
            assert reported.wait(5)
            assert not pending.done()
            assert len(details) == 1
        finally:
            release.set()
        if failed:
            with pytest.raises(GenericError):
                pending.result(timeout=5)
        else:
            assert b"".join(pending.result(timeout=5)) == data
    assert len(details) == 1


def test_failed_range_is_read_again_on_each_store_in_turn(
    ranged_job: tuple[EcmwfFastRegionJob, EcmwfFastSourceFileCoord, bytes],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _, coord, data = ranged_job
    stores = [cast(ObjectStore, object()) for _ in range(3)]
    reads: list[tuple[int, ObjectStore]] = []
    owners: list[weakref.ReferenceType[Payload]] = []
    lock = Lock()

    def get(store: ObjectStore, key: str, *, options: dict[str, Any]) -> Response:
        start = options["range"][0]
        with lock:
            reads.append((start, store))
            tries = sum(read_start == start for read_start, _ in reads)
        response = Response(data, options["range"], owners)
        if start == 0 and tries == 1:
            raise GenericError("secret error text")
        if start == 0 and tries == 2:
            response.length_change = -1
        return response

    monkeypatch.setattr(region_job.obstore, "get", get)
    timing = region_job._FetchTiming()
    with caplog.at_level("INFO"):
        assert (
            b"".join(
                region_job._ranged_chunks(
                    stores, coord.key, len(data), ETAG, timing=timing
                )
            )
            == data
        )
    assert [store for start, store in reads if start == 0] == stores
    assert all(store is stores[0] for start, store in reads if start != 0)
    assert len(reads) == 6
    attempts = sorted(
        (result.range_attempt, result.error_type)
        for result in timing.ranges
        if result.range_index == 0
    )
    assert attempts == [
        (1, "GenericError"),
        (2, "InterruptedGribStreamError"),
        (3, None),
    ]
    events = [
        json.loads(r.getMessage().split("Virtual pipeline ", 1)[1])
        for r in caplog.records
    ]
    assert sorted((e["range_index"], e["range_attempt"]) for e in events) == [
        (0, 1),
        (0, 2),
    ]
    assert "secret error text" not in caplog.text
    assert all(owner() is None for owner in owners)


@pytest.mark.parametrize(
    ("error", "reads"),
    [
        (GenericError("transient"), 3),
        (InterruptedGribStreamError("transient"), 3),
        (SourceContractError("contract"), 1),
        (PreconditionError("changed"), 1),
        (PermissionDeniedError("denied"), 1),
    ],
)
def test_range_fails_after_its_last_store_or_at_once_on_a_lasting_error(
    ranged_job: tuple[EcmwfFastRegionJob, EcmwfFastSourceFileCoord, bytes],
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    reads: int,
) -> None:
    _, coord, data = ranged_job
    stores = [cast(ObjectStore, object()) for _ in range(3)]
    calls: list[ObjectStore] = []

    def get(store: ObjectStore, key: str, *, options: dict[str, Any]) -> Response:
        calls.append(store)
        raise error

    monkeypatch.setattr(region_job, "TARGET_RANGE_CHUNK", len(data))
    monkeypatch.setattr(region_job.obstore, "get", get)
    with pytest.raises(type(error)) as caught:
        list(region_job._ranged_chunks(stores, coord.key, len(data), ETAG))
    assert caught.value is error
    assert calls == stores[:reads]


def test_update_reads_a_failing_range_at_15_15_then_60_seconds_with_pauses(
    ranged_job: tuple[EcmwfFastRegionJob, EcmwfFastSourceFileCoord, bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job, coord, data = ranged_job
    by_timeout = {
        timeout: cast(ObjectStore, object()) for timeout in ("15 seconds", "60 seconds")
    }
    calls: list[ObjectStore] = []
    sleeps: list[float] = []
    owners: list[weakref.ReferenceType[Payload]] = []

    def get(store: ObjectStore, key: str, *, options: dict[str, Any]) -> Response:
        if options["range"][0] != 0:
            return Response(data, options["range"], owners)
        calls.append(store)
        if len(calls) < 3:
            raise GenericError("timed out")
        return Response(data, options["range"], owners)

    def factory(
        *args: object, timeout: str, max_retries: int, **kwargs: object
    ) -> ObjectStore:
        assert max_retries == 0
        return by_timeout[timeout]

    monkeypatch.setattr(region_job, "s3_store_from_secret", factory)
    monkeypatch.setattr(region_job.obstore, "get", get)
    monkeypatch.setattr(region_job.time, "sleep", sleeps.append)
    assert job.file_refs(coord, len(data))
    assert calls == [
        by_timeout["15 seconds"],
        by_timeout["15 seconds"],
        by_timeout["60 seconds"],
    ]
    assert sleeps == [region_job.RANGE_RETRY_PAUSE_SECONDS] * 2
    assert all(owner() is None for owner in owners)


def test_store_without_retries_ends_a_trickling_read_at_its_timeout() -> None:
    requests: list[str | None] = []
    stop = Event()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:
            requests.append(self.headers.get("Range"))
            self.send_response(200)
            self.send_header("Content-Length", "100")
            self.send_header("ETag", ETAG)
            self.send_header("Last-Modified", "Thu, 03 Dec 2026 00:00:00 GMT")
            self.end_headers()
            for _ in range(100):
                if stop.wait(0.2):
                    return
                try:
                    self.wfile.write(b"x")
                    self.wfile.flush()
                except OSError:
                    return

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    Thread(target=server.serve_forever, daemon=True).start()
    try:
        store = s3_store(
            "s3://bucket",
            region="auto",
            endpoint=f"http://127.0.0.1:{server.server_address[1]}",
            virtual_hosted_style_request=False,
            read_timeout="3 seconds",
            timeout="1 second",
            max_retries=0,
        )
        started = time.monotonic()
        with pytest.raises(GenericError):
            obstore.get(store, "key").bytes()
        elapsed = time.monotonic() - started
    finally:
        stop.set()
        server.shutdown()
        server.server_close()
    assert elapsed < 5
    assert len(requests) == 1


def test_store_without_retries_reads_through_a_pause_shorter_than_its_timeout() -> None:
    requests: list[str | None] = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:
            requests.append(self.headers.get("Range"))
            self.send_response(200)
            self.send_header("Content-Length", "100")
            self.send_header("ETag", ETAG)
            self.send_header("Last-Modified", "Thu, 03 Dec 2026 00:00:00 GMT")
            self.end_headers()
            self.wfile.write(b"x" * 50)
            self.wfile.flush()
            time.sleep(1.5)
            self.wfile.write(b"x" * 50)
            self.wfile.flush()

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    Thread(target=server.serve_forever, daemon=True).start()
    try:
        store = s3_store(
            "s3://bucket",
            region="auto",
            endpoint=f"http://127.0.0.1:{server.server_address[1]}",
            virtual_hosted_style_request=False,
            read_timeout="3 seconds",
            timeout="3 seconds",
            max_retries=0,
        )
        data = obstore.get(store, "key").bytes()
    finally:
        server.shutdown()
        server.server_close()
    assert bytes(data) == b"x" * 100
    assert len(requests) == 1


@pytest.mark.parametrize(
    "fatal",
    [PermissionDeniedError, UnauthenticatedError, SourceAccessError, AssertionError],
)
def test_transient_sibling_cannot_mask_part_three_fatal(
    ranged_job: tuple[EcmwfFastRegionJob, EcmwfFastSourceFileCoord, bytes],
    monkeypatch: pytest.MonkeyPatch,
    fatal: type[Exception],
) -> None:
    job, coord, data = ranged_job
    count = (
        len(data) + region_job.TARGET_RANGE_CHUNK - 1
    ) // region_job.TARGET_RANGE_CHUNK
    gate = Barrier(count, timeout=5)
    calls = []
    owners: list[weakref.ReferenceType[Payload]] = []

    def get(store: ObjectStore, key: str, *, options: dict[str, Any]) -> Response:
        start = options["range"][0]
        if start not in calls:
            gate.wait()
        calls.append(start)
        if start == 0:
            raise GenericError("transient")
        if start == len(data) * 2 // count:
            raise fatal("fatal part three")
        return Response(data, options["range"], owners)

    monkeypatch.setattr(region_job.obstore, "get", get)
    with pytest.raises(
        AssertionError if fatal is AssertionError else SourceAccessError
    ):
        job._file_refs_or_skip(coord, len(data))
    assert sorted(calls) == [0, 0, *sorted(set(calls))]
    assert all(owner() is None for owner in owners)


@pytest.mark.parametrize("token", [None, "", 'W/"weak"'])
def test_missing_or_weak_listing_etag_skips_without_head(
    ranged_job: tuple[EcmwfFastRegionJob, EcmwfFastSourceFileCoord, bytes],
    monkeypatch: pytest.MonkeyPatch,
    token: str | None,
) -> None:
    job, coord, data = ranged_job
    job._listed_etags[coord.key] = (len(data), token)
    get, head = MagicMock(), MagicMock()
    monkeypatch.setattr(region_job.obstore, "get", get)
    monkeypatch.setattr(region_job.obstore, "head", head)
    assert job._file_refs_or_skip(coord, len(data)) == []
    get.assert_not_called()
    head.assert_not_called()


@pytest.mark.parametrize("changed", [False, True])
def test_412_nonretryable_last_modified_reoffer_and_copy_isolation(
    ranged_job: tuple[EcmwfFastRegionJob, EcmwfFastSourceFileCoord, bytes],
    monkeypatch: pytest.MonkeyPatch,
    changed: bool,
) -> None:
    parent, coord, data = ranged_job
    job = parent.model_copy()
    get = MagicMock(side_effect=PreconditionError("changed"))
    monkeypatch.setattr(region_job.obstore, "get", get)
    assert job._file_refs_or_skip(coord, len(data)) == []
    assert get.call_count == 4
    monkeypatch.setattr(region_job, "listing_client", object)
    modified = LAST_MODIFIED + pd.Timedelta(seconds=int(changed))
    monkeypatch.setattr(
        region_job,
        "list_prefix_or_defer",
        lambda prefix, client: [(coord.key, len(data), modified, '"new"')],
    )
    assert job.discover_available([coord]) == ([(coord, len(data))] if changed else [])
    assert parent._listed_etags == {coord.key: (len(data), ETAG)}
    assert parent._last_modified == {coord.key: LAST_MODIFIED}
    assert job._listed_etags is not parent._listed_etags
    if changed:
        assert job._listed_etags[coord.key][1] == '"new"'


@pytest.mark.parametrize("scanner_failure", [False, True])
def test_owned_payloads_released_before_ready(
    ranged_job: tuple[EcmwfFastRegionJob, EcmwfFastSourceFileCoord, bytes],
    monkeypatch: pytest.MonkeyPatch,
    scanner_failure: bool,
) -> None:
    job, coord, data = ranged_job
    owners: list[weakref.ReferenceType[Payload]] = []
    if scanner_failure:
        data = b"bad!" + data[4:]
    monkeypatch.setattr(region_job.obstore, "get", getter(data, owners))

    def event(name: str, **fields: object) -> None:
        if name == "ready":
            assert len(owners) == 4
            assert all(owner() is None for owner in owners)

    monkeypatch.setattr(region_job, "log_virtual_event", event)
    monkeypatch.setattr(type(job), "_refs_cover_probe_chunk", lambda *args: True)
    assert bool(job._ready_file_refs(coord, len(data))[0]) is not scanner_failure


@pytest.mark.parametrize(
    "cls",
    [EcmwfIfsEnsForecast025DegreeFastRegionJob, EcmwfAifsEnsForecastFastRegionJob],
)
def test_backfill_streams_at_existing_concurrency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cls: type[EcmwfFastRegionJob]
) -> None:
    job = make_job(tmp_path, cls)
    coord = next(
        c
        for c in job.source_file_coords()
        if c.family == "cf" and c.lead_time == pd.Timedelta("6h")
    )
    data = source_bytes(cls.model)
    get = MagicMock(return_value=source_response(data))
    factory = MagicMock(return_value=STORE)
    monkeypatch.setattr(region_job, "s3_store_from_secret", factory)
    monkeypatch.setattr(region_job.obstore, "get", get)
    monkeypatch.setattr(
        region_job, "_ranged_chunks", lambda *a: pytest.fail("backfill ranged")
    )
    assert len(job.file_refs(coord, len(data))) == 9
    get.assert_called_once_with(STORE, coord.key)
    assert cls.download_concurrency == 64
    assert cls.update_download_concurrency == 5

    assert factory.call_args.kwargs == {
        "region": "auto",
        "k8s_secret_name": region_job.SOURCE_SECRET,
        "endpoint": region_job.ENDPOINT,
    }


@pytest.mark.parametrize("model", ["ifs", "aifs"])
def test_native_local_fixture_refs_equal_serial_and_ranged(
    model: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    fixtures = Path(__file__).parent / "fixtures"
    rows = json.loads((fixtures / "metadata.json").read_text())
    cls = (
        EcmwfIfsEnsForecast025DegreeFastRegionJob
        if model == "ifs"
        else EcmwfAifsEnsForecastFastRegionJob
    )
    job = make_job(tmp_path, cls)
    local = obstore.store.LocalStore(str(fixtures))
    monkeypatch.setattr(region_job, "s3_store_from_secret", lambda *a, **kw: local)
    for row in rows:
        if row["model"] != model:
            continue
        coord = EcmwfFastSourceFileCoord(
            model=cls.model,
            family=row["family"],
            init_time=pd.Timestamp(row["init_time"]),
            lead_time=pd.Timedelta(hours=row["hours"]),
            data_vars=job.data_vars,
            source_params=frozenset({"2t"}),
            source_members=tuple(row["members"]),
        )
        monkeypatch.setattr(region_job, "TARGET_RANGE_CHUNK", (row["bytes"] + 3) // 4)
        with caplog.at_level("WARNING"):
            serial = job.file_refs(coord, row["bytes"])
        update = job.model_copy(update={"processing_mode": "update"})
        update._listed_etags = {
            coord.key: (row["bytes"], obstore.head(local, coord.key)["e_tag"])
        }
        with caplog.at_level("INFO"):
            ranged = update.file_refs(coord, row["bytes"])
        assert ranged == serial
        assert len(ranged) == 1
        assert ranged[0].etag_checksum is None
    scans = [r.getMessage() for r in caplog.records if "Scanned " in r.getMessage()]
    assert len(scans) == 8
    assert all("request=0.000s" in line and line.endswith(") ranges") for line in scans)


def test_range_boundary_inside_grib_header(
    ranged_job: tuple[EcmwfFastRegionJob, EcmwfFastSourceFileCoord, bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job, coord, _ = ranged_job
    data = grib1("2t", 0) + grib1("10u", 0) + grib1("10v", 0)
    coord = coord.model_copy(update={"source_params": frozenset({"2t", "10u", "10v"})})
    owners: list[weakref.ReferenceType[Payload]] = []
    job._listed_etags[coord.key] = (len(data), ETAG)
    monkeypatch.setattr(region_job, "TARGET_RANGE_CHUNK", (len(data) + 3) // 4)
    monkeypatch.setattr(region_job.obstore, "get", getter(data, owners))
    messages = inventory(StreamReader(iter([data])), len(data), coord)
    assert any(
        m.offset < len(data) * i // 4 < m.offset + 36
        for m in messages
        for i in range(1, 4)
    )
    refs = job.file_refs(coord, len(data))
    assert [(r.offset, r.length) for r in refs] == [
        (m.offset, m.length) for m in messages
    ]


@pytest.mark.parametrize(
    "cls",
    [EcmwfIfsEnsForecast025DegreeFastRegionJob, EcmwfAifsEnsForecastFastRegionJob],
)
def test_five_file_slots_drain_queued_work_at_cutoff_without_queued_payloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cls: type[EcmwfFastRegionJob]
) -> None:
    job = make_job(tmp_path, cls).model_copy(
        update={
            "processing_mode": "update",
            "poll_deadline": pd.Timestamp.now() - pd.Timedelta("1s"),
        }
    )
    coords = list(job.source_file_coords())[:12]
    release = Event()
    full = Event()
    state_lock = Lock()
    admitted = []
    owners: list[weakref.ReferenceType[Payload]] = []
    peak = 0
    active = 0
    sweeps = []

    def discover(
        self: EcmwfFastRegionJob, pending: list[EcmwfFastSourceFileCoord]
    ) -> list[tuple[EcmwfFastSourceFileCoord, int]]:
        sweeps.append(list(pending))
        return [(coord, 1) for coord in pending]

    def refs(
        self: EcmwfFastRegionJob, coord: EcmwfFastSourceFileCoord, size: int
    ) -> list[VirtualRef]:
        nonlocal active, peak
        payload = Payload(b"x")
        with state_lock:
            owners.append(weakref.ref(payload))
            admitted.append(coord)
            active += 1
            peak = max(peak, active)
            if active == 5:
                full.set()
        try:
            assert release.wait(5)
            return [
                VirtualRef(self.data_vars[0], coord.out_loc(), coord.get_url(), 0, size)
            ]
        finally:
            payload = None
            with state_lock:
                active -= 1

    monkeypatch.setattr(type(job), "discover_available", discover)
    monkeypatch.setattr(type(job), "file_refs", refs)
    monkeypatch.setattr(type(job), "_refs_cover_probe_chunk", lambda *args: True)
    with ThreadPoolExecutor(1) as driver:
        result = driver.submit(lambda: list(job.process_virtual_refs(coords)))
        try:
            assert full.wait(5)
            assert len(admitted) == len(owners) == 5
            assert sum(owner() is not None for owner in owners) == 5
        finally:
            release.set()
        batches = result.result(timeout=5)
    assert len(batches) == 1
    assert {id(coord) for coord, _ in batches[0]} == {id(coord) for coord in coords}
    assert len(admitted) == 12
    assert peak == 5
    assert len(sweeps) == 1
    assert all(owner() is None for owner in owners)


def test_lazy_fetch_preserves_scanned_regex_and_phase_metrics(
    ranged_job: tuple[EcmwfFastRegionJob, EcmwfFastSourceFileCoord, bytes],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    job, coord, data = ranged_job
    clock = 0.0
    owners: list[weakref.ReferenceType[Payload]] = []

    def get(store: ObjectStore, key: str, *, options: dict[str, Any]) -> Response:
        nonlocal clock
        clock = 2.5
        return Response(data, options["range"], owners)

    original_inventory = inventory

    def scan(
        reader: StreamReader, size: int, coord: EcmwfFastSourceFileCoord
    ) -> list[grib.Message]:
        nonlocal clock
        messages = original_inventory(reader, size, coord)
        assert reader.position == size
        clock += 0.25
        return messages

    monkeypatch.setattr(region_job, "monotonic", lambda: clock)
    monkeypatch.setattr(grib, "monotonic", lambda: clock)
    monkeypatch.setattr(region_job.obstore, "get", get)
    monkeypatch.setattr(region_job, "inventory", scan)
    with caplog.at_level("INFO"):
        assert job.file_refs(coord, len(data))
    pattern = re.compile(
        r"Scanned (\S+): (\d+) fields, (\d+) bytes \(age_at_start=(?:([\d.]+)s|unknown), request=([\d.]+)s, stream_scan=([\d.]+)s, stream_wait=([\d.]+)s\)"
    )
    matches = [
        match for r in caplog.records if (match := pattern.search(r.getMessage()))
    ]
    assert len(matches) == 1
    match = matches[0]
    assert match.group(1) == coord.key
    assert int(match.group(3)) == len(data)
    assert tuple(float(match.group(i)) for i in (5, 6, 7)) == (0.0, 2.75, 2.5)
    assert all(owner() is None for owner in owners)
    events = [
        json.loads(r.getMessage().split("Virtual pipeline ", 1)[1])
        for r in caplog.records
        if r.getMessage().startswith("Virtual pipeline ")
    ]
    assert [e["event"] for e in events] == ["request", "fetch_attempt"]
    assert events[-1]["range_count"] == 4
    assert events[-1]["drain_s"] is not None


def test_single_range_conditional_206_covers_whole_file(
    ranged_job: tuple[EcmwfFastRegionJob, EcmwfFastSourceFileCoord, bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job, coord, data = ranged_job
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            requests.append((self.headers.get("Range"), self.headers.get("If-Match")))
            self.send_response(206)
            self.send_header("Content-Range", f"bytes 0-{len(data) - 1}/{len(data)}")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("ETag", ETAG)
            self.send_header("Last-Modified", "Wed, 04 Nov 2026 00:00:00 GMT")
            self.end_headers()
            self.wfile.write(data)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            store = obstore.store.HTTPStore(
                f"http://127.0.0.1:{server.server_port}",
                client_options={"allow_http": True},
            )
            monkeypatch.setattr(
                region_job, "s3_store_from_secret", lambda *a, **kw: store
            )
            monkeypatch.setattr(region_job, "TARGET_RANGE_CHUNK", 64 * 1024**2)
            assert len(job.file_refs(coord, len(data))) == 9
        finally:
            server.shutdown()
            thread.join(timeout=5)
    assert requests == [(f"bytes=0-{len(data) - 1}", ETAG)]


def test_scanner_assertion_releases_resident_payloads(
    ranged_job: tuple[EcmwfFastRegionJob, EcmwfFastSourceFileCoord, bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job, coord, data = ranged_job
    owners: list[weakref.ReferenceType[Payload]] = []

    def fail(
        reader: StreamReader, size: int, coord: EcmwfFastSourceFileCoord
    ) -> list[grib.Message]:
        reader.read(1)
        assert len(owners) == 4
        raise AssertionError("scanner invariant")

    monkeypatch.setattr(region_job.obstore, "get", getter(data, owners))
    monkeypatch.setattr(region_job, "inventory", fail)
    with pytest.raises(AssertionError, match="scanner invariant"):
        job.file_refs(coord, len(data))
    assert all(owner() is None for owner in owners)
