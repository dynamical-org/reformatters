import json
import logging
import runpy
import signal
from collections.abc import Callable, Generator
from contextlib import contextmanager
from datetime import timedelta
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from time import monotonic
from typing import Any, cast
from unittest.mock import Mock
from unittest.mock import call as mock_call
from uuid import uuid4

import pytest
import sentry_sdk
import sentry_sdk.crons
import typer
from sentry_sdk.envelope import Envelope
from sentry_sdk.transport import Transport
from sentry_sdk.types import Event
from sentry_sdk.utils import event_from_exception, json_dumps
from typer.testing import CliRunner

from reformatters.__main__ import startup
from reformatters.common import monitoring
from reformatters.common.config import Config
from reformatters.common.kubernetes import CronJob
from reformatters.common.monitoring import (
    SENTRY_EVENT_BUDGET_BYTES,
    install_sigterm_logger,
    log_peak_memory,
    monitor_cron,
    trim_oversized_event,
)

_CRON_JOB = CronJob(
    command=["archive-grib-files"],
    workers_total=1,
    parallelism=1,
    name="example-archive-grib-files",
    schedule="0 4 * * *",
    pod_active_deadline=timedelta(hours=2),
    image="test-image:tag",
    dataset_id="example",
    cpu="1",
    memory="1G",
)


def _sentry_init_options(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    init = Mock()
    monkeypatch.setattr(type(Config), "is_sentry_enabled", True)
    monkeypatch.setattr(sentry_sdk, "init", init)
    monkeypatch.setattr(sentry_sdk, "set_tag", Mock())
    runpy.run_path(
        str(Path(__file__).parents[2] / "src/reformatters/__main__.py"),
        run_name="sentry_configuration_test",
    )
    return dict(init.call_args.kwargs)


def _configured_sentry_options(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    return _sentry_init_options(monkeypatch) | {
        "dsn": None,
        "default_integrations": False,
        "integrations": [],
    }


@contextmanager
def _serve_sentry_checkins(
    monkeypatch: pytest.MonkeyPatch, *responses: HTTPStatus | None
) -> Generator[tuple[list[int], list[str]]]:
    responses_iter = iter(responses)
    request_ports: list[int] = []
    received_checkins: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass

        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers["Content-Length"]))
            request_ports.append(self.client_address[1])
            status = next(responses_iter, HTTPStatus.OK)
            if status is None:
                self.close_connection = True
                return
            if status == HTTPStatus.OK:
                received_checkins.extend(
                    json.loads(item.get_bytes())["status"]
                    for item in Envelope.deserialize(body).items
                    if item.type == "check_in"
                )
            self.send_response(status)
            self.send_header("Content-Length", "0")
            if status == HTTPStatus.TOO_MANY_REQUESTS:
                self.send_header("Retry-After", "60")
            self.end_headers()

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        options: dict[str, Any] = _configured_sentry_options(monkeypatch) | {
            "dsn": f"http://public@127.0.0.1:{server.server_port}/1",
            "http_proxy": "",
            "_experiments": {"transport_compression_level": 0},
        }
        client = sentry_sdk.Client(**options)
        thread = Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        thread.start()
        try:
            with sentry_sdk.isolation_scope(), sentry_sdk.new_scope() as scope:
                scope.set_client(client)
                yield request_ports, received_checkins
        finally:
            client.close(timeout=0)
            server.shutdown()
            thread.join()


def test_terminal_checkin_retried_and_warned_on_broken_keepalive(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv("JOB_INDEX_FAILURE_COUNT", raising=False)
    monkeypatch.delenv("JOB_INDEX_IGNORED_FAILURE_COUNT", raising=False)
    with (
        _serve_sentry_checkins(monkeypatch, HTTPStatus.OK, None) as (
            request_ports,
            received_checkins,
        ),
        caplog.at_level(logging.WARNING, logger="urllib3.connectionpool"),
        monitor_cron(_CRON_JOB, "job-name"),
    ):
        pass

    assert request_ports[0] == request_ports[1]
    assert received_checkins == ["in_progress", "ok"]
    assert any(
        record.name == "urllib3.connectionpool"
        and record.levelno == logging.WARNING
        and "RemoteDisconnected" in record.getMessage()
        for record in caplog.records
    )


def test_checkin_resubmitted_after_service_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _serve_sentry_checkins(monkeypatch, HTTPStatus.SERVICE_UNAVAILABLE) as (
        _,
        received_checkins,
    ):
        sentry_sdk.crons.capture_checkin(monitor_slug=_CRON_JOB.name, status="ok")
        sentry_sdk.flush(timeout=15)

    assert received_checkins == ["ok"]


def test_checkin_rate_limit_does_not_retry_or_delay_flush(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _serve_sentry_checkins(monkeypatch, HTTPStatus.TOO_MANY_REQUESTS) as (
        request_ports,
        _,
    ):
        sentry_sdk.crons.capture_checkin(monitor_slug=_CRON_JOB.name, status="ok")
        start = monotonic()
        sentry_sdk.flush(timeout=3)
        elapsed = monotonic() - start

    assert len(request_ports) == 1
    assert elapsed < 2


def _prepared_error_event(
    options: dict[str, Any], raise_error: Callable[[], None]
) -> Event:
    client = sentry_sdk.Client(**options)
    try:
        with sentry_sdk.new_scope() as scope:
            scope.set_client(client)
            with pytest.raises(AssertionError) as raised:
                raise_error()
            event, hint = event_from_exception(raised.value)
            prepared = client._prepare_event(event, hint, scope)
    finally:
        client.close()
    assert prepared is not None
    return prepared


class _LargeRepr:
    def __repr__(self) -> str:
        return "x" * 20_000


def _fail() -> None:
    detail = "kept"
    raise AssertionError(f"synthetic failure, {detail}")


def _hold_locals(depth: int, size: int) -> None:
    pending = [_LargeRepr() for _ in range(size)]
    assert len(pending) == size
    if depth == 0:
        _fail()
    else:
        _hold_locals(depth - 1, size)


_CREDENTIAL = uuid4().hex


def _small_outer(depth: int, size: int, marker: str = "outer") -> None:
    storage = {"options": {"secret_access_key": _CREDENTIAL, "region": "example"}}
    assert marker
    assert storage
    _hold_locals(depth, size)


def _frames(event: Event) -> list[dict[str, Any]]:
    return event["exception"]["values"][0]["stacktrace"]["frames"]


def _frames_meta(event: Event) -> dict[str, Any]:
    meta = cast("dict[str, Any]", event).get("_meta", {})
    return meta["exception"]["values"]["0"]["stacktrace"]["frames"]


def _frame(event: Event, function: str) -> dict[str, Any]:
    return next(f for f in _frames(event) if f["function"] == function)


def test_oversized_error_event_is_scrubbed_then_trimmed_to_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    options = _configured_sentry_options(monkeypatch)

    def raise_error() -> None:
        _small_outer(depth=7, size=10)

    untrimmed = _prepared_error_event(options | {"before_send": None}, raise_error)
    assert len(json_dumps(untrimmed)) > 1024 * 1024
    untrimmed_meta = _frames_meta(untrimmed)
    holding = [
        str(i)
        for i, f in enumerate(_frames(untrimmed))
        if f["function"] == "_hold_locals"
    ]
    assert all("vars" in untrimmed_meta[i] for i in holding)

    event = _prepared_error_event(options, raise_error)

    assert len(json_dumps(event)) <= SENTRY_EVENT_BUDGET_BYTES
    assert [f["function"] for f in _frames(event)] == [
        f["function"] for f in _frames(untrimmed)
    ]
    assert event["exception"]["values"][0]["value"] == "synthetic failure, kept"
    assert _frame(event, "_fail")["vars"] == _frame(untrimmed, "_fail")["vars"]
    outer = _frame(event, "_small_outer")["vars"]
    assert outer["marker"] == "'outer'"
    assert outer["storage"]["options"] == {
        "secret_access_key": "[Filtered]",
        "region": "'example'",
    }
    assert _CREDENTIAL in json_dumps(untrimmed).decode()
    assert _CREDENTIAL not in json_dumps(event).decode()
    trimmed = [i for i in holding if "vars" not in _frames(event)[int(i)]]
    assert trimmed
    assert len(trimmed) < len(holding)
    assert all("vars" not in _frames_meta(event).get(i, {}) for i in trimmed)


def _hold_bulky_secret(marker: str = "kept") -> None:
    bulk = {
        "token": [[f"{i}-{j}-" + "x" * 15_000 for j in range(10)] for i in range(10)]
    }
    assert marker
    assert bulk
    _fail()


def test_error_event_is_scrubbed_before_it_is_measured_for_trimming(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    options = _configured_sentry_options(monkeypatch)
    unscrubbed = _prepared_error_event(
        options | {"before_send": None}, _hold_bulky_secret
    )
    assert len(json_dumps(unscrubbed)) > SENTRY_EVENT_BUDGET_BYTES

    event = _prepared_error_event(options, _hold_bulky_secret)

    assert len(json_dumps(event)) <= SENTRY_EVENT_BUDGET_BYTES
    assert _frame(event, "_hold_bulky_secret")["vars"] == {
        "marker": "'kept'",
        "bulk": {"token": "[Filtered]"},
    }
    assert _frame(event, "_fail")["vars"] == _frame(unscrubbed, "_fail")["vars"]


def test_containers_flattened_past_the_depth_limit_are_filtered_if_sensitive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = uuid4().hex

    def nest(leaf: dict[str, str]) -> dict[str, Any]:
        return {"a": {"b": {"c": {"d": {"e": leaf}}}}}

    def raise_error() -> None:
        sensitive = nest({"api_key": secret})
        harmless = nest({"region": "example"})
        scope = sentry_sdk.get_current_scope()
        scope.set_extra("sensitive", sensitive)
        scope.set_extra("harmless", harmless)
        _fail()

    event = _prepared_error_event(_configured_sentry_options(monkeypatch), raise_error)

    serialized = json_dumps(event).decode()
    assert secret not in serialized
    assert "[Filtered]" in json.dumps(event["extra"]["sensitive"])
    assert "example" in json.dumps(event["extra"]["harmless"])
    frame_vars = _frame(event, "raise_error")["vars"]
    assert "[Filtered]" in json.dumps(frame_vars["sensitive"])
    assert "example" in json.dumps(frame_vars["harmless"])


def test_filtering_a_value_drops_its_truncation_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def raise_error() -> None:
        scope = sentry_sdk.get_current_scope()
        scope.set_extra("session", {"region": "x" * 20_000})
        scope.set_extra("notes", "y" * 20_000)
        _fail()

    event = _prepared_error_event(_configured_sentry_options(monkeypatch), raise_error)

    assert event["extra"]["session"] == "[Filtered]"
    extra_meta = cast("dict[str, Any]", event)["_meta"]["extra"]
    assert "session" not in extra_meta
    assert "notes" in extra_meta


def test_error_event_within_budget_keeps_every_frames_locals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    event = _prepared_error_event(
        _configured_sentry_options(monkeypatch),
        lambda: _hold_locals(depth=7, size=1),
    )

    assert all(
        "vars" in f
        for f in _frames(event)
        if f["function"] in {"_hold_locals", "_fail"}
    )


def _large_frames() -> dict[str, Any]:
    return {
        "frames": [
            {"function": f"f{i}", "vars": {"v": "x" * 400_000}} for i in range(3)
        ]
    }


@pytest.mark.parametrize(
    "event",
    [
        {"stacktrace": _large_frames()},
        {
            "threads": {
                "values": [None, {"stacktrace": None}, {"stacktrace": _large_frames()}]
            }
        },
        {
            "exception": {
                "values": [
                    {"stacktrace": {"frames": None}},
                    {"stacktrace": _large_frames()},
                ]
            }
        },
    ],
    ids=["top_level", "threads", "exception"],
)
def test_trim_reaches_locals_in_every_stacktrace_location(
    event: dict[str, Any],
) -> None:
    trimmed = json_dumps(trim_oversized_event(cast("Event", event), {}))

    assert len(trimmed) <= SENTRY_EVENT_BUDGET_BYTES
    assert trimmed.count(b'"vars"') == 2


def test_trim_returns_oversized_event_without_stacktraces() -> None:
    event = {
        "exception": {"values": None},
        "threads": {"values": None},
        "extra": {"padding": "x" * 1_000_000},
    }

    assert trim_oversized_event(cast("Event", event), {}) is event


@pytest.mark.parametrize(
    "field_name",
    [
        "secret_access_key",
        "ACCESS_KEY",
        "Access_Key_Id",
        "SESSION_TOKEN",
        "token",
        "Password",
        "API_KEY",
        "Authorization",
        "aws_secret_access_key",
        "private-token",
        "RCLONE_SAMPLE_SECRET_VALUE",
        "rclone_example_secret_key",
        "Rclone_Example_Access_Key_Id",
        "RCLONE_SAMPLE_TOKEN",
        "cookie",
        "X-Forwarded-For",
        "csrftoken",
        "PHPSESSID",
    ],
)
def test_sentry_exception_events_scrub_nested_fields(
    monkeypatch: pytest.MonkeyPatch,
    field_name: str,
) -> None:
    client = sentry_sdk.Client(**_configured_sentry_options(monkeypatch))
    env = {"settings": [{field_name: uuid4().hex, "region": "example"}]}
    ordinary = 17
    dataset_id = "example-dataset"
    try:
        with sentry_sdk.new_scope() as scope:
            scope.set_client(client)
            try:
                raise OSError("synthetic failure")
            except OSError as error:
                event, hint = event_from_exception(error)
            event = client._prepare_event(event, hint, scope)
    finally:
        client.close()

    assert event is not None
    frames = event["exception"]["values"][0]["stacktrace"]["frames"]
    assert frames
    frame = next(
        frame
        for frame in frames
        if frame["function"] == "test_sentry_exception_events_scrub_nested_fields"
    )
    assert frame["vars"]["ordinary"] == repr(ordinary)
    assert frame["vars"]["dataset_id"] == repr(dataset_id)
    settings = frame["vars"]["env"]["settings"][0]
    assert settings[field_name] == "[Filtered]"
    assert settings["region"] == "'example'"
    assert env["settings"][0][field_name] not in json.dumps(event, default=str)
    assert event["exception"]["values"][0]["value"] == "synthetic failure"


def test_scrub_covers_request_user_extra_breadcrumbs_and_spans() -> None:
    secret = uuid4().hex
    event = {
        "request": {"headers": {"Authorization": secret, "Accept": "*/*"}},
        "user": {"id": "1", "ip_address": secret},
        "extra": {"job": {"aws_session_token": secret, "region": "example"}},
        "breadcrumbs": {
            "values": [{"data": {"url": "https://example.com", "api_key": secret}}]
        },
        "spans": [{"data": {"db.password": secret, "op": "query"}}],
        "message": "kept",
    }

    monitoring.scrub_sensitive_values(cast("Event", event))

    assert secret not in json.dumps(event)
    assert event["request"]["headers"]["Accept"] == "*/*"
    assert event["user"]["id"] == "1"
    assert event["extra"]["job"]["region"] == "example"
    assert event["breadcrumbs"]["values"][0]["data"]["url"] == "https://example.com"
    assert event["spans"][0]["data"]["op"] == "query"
    assert event["message"] == "kept"


class _RecordingTransport(Transport):
    def __init__(self) -> None:
        super().__init__()
        self.envelopes: list[Envelope] = []

    def capture_envelope(self, envelope: Envelope) -> None:
        self.envelopes.append(envelope)

    def payloads(self, item_type: str) -> list[dict[str, Any]]:
        return [
            payload
            for envelope in self.envelopes
            for item in envelope.items
            if item.type == item_type
            if (payload := item.payload.json) is not None
        ]


def test_logging_sends_scrubbed_info_logs_and_error_events(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("JOB_NAME", "example-job")
    transport = _RecordingTransport()
    client_options: dict[str, Any] = _sentry_init_options(monkeypatch) | {
        "dsn": "https://public@sentry.invalid/1",
        "transport": transport,
        "default_integrations": False,
    }
    client = sentry_sdk.Client(**client_options)
    logger_name = "reformatters.monitoring_test.sentry_logging"
    caplog.set_level(logging.INFO, logger=logger_name)
    canary = uuid4().hex
    try:
        with sentry_sdk.isolation_scope(), sentry_sdk.new_scope() as scope:
            scope.set_client(client)
            logger = logging.getLogger(logger_name)
            logger.info("routine progress")
            logger.error(
                "needs attention",
                extra={"workflow": {"session": canary, "region": "example"}},
            )
            client.flush()
    finally:
        client.close()

    assert all(
        canary not in envelope.serialize().decode() for envelope in transport.envelopes
    )
    logs = [log for payload in transport.payloads("log") for log in payload["items"]]
    assert [(log["level"], log["body"]) for log in logs] == [
        ("info", "routine progress"),
        ("error", "needs attention"),
    ]
    for log in logs:
        assert log["attributes"]["job_name"]["value"] == "example-job"
        assert log["attributes"]["logger.name"]["value"] == logger_name
    workflow = logs[1]["attributes"]["workflow"]["value"]
    assert "'session': '[Filtered]'" in workflow
    assert "'region': 'example'" in workflow
    [event] = transport.payloads("event")
    assert event["logentry"]["message"] == "needs attention"
    assert event["extra"]["workflow"] == {"session": "[Filtered]", "region": "example"}


def test_log_cgroup_peak_memory(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def read_text(path: Path) -> str:
        assert path == Path("/sys/fs/cgroup/memory.peak")
        return str(3 * 2**29) + "\n"

    monkeypatch.setattr(Path, "read_text", read_text)

    with caplog.at_level(logging.INFO):
        log_peak_memory()

    assert caplog.messages == [
        "Peak memory: 1.500 GiB (container cgroup, /sys/fs/cgroup/memory.peak)"
    ]


@pytest.mark.parametrize("error", [FileNotFoundError, PermissionError, OSError])
def test_log_peak_memory_unreadable(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    error: type[OSError],
) -> None:
    read_text = Mock(side_effect=error)
    monkeypatch.setattr(Path, "read_text", read_text)

    with caplog.at_level(logging.INFO):
        log_peak_memory()

    assert caplog.messages == []
    read_text.assert_called_once_with()


@pytest.mark.parametrize(
    "outcome", ["success", "error", "exit", "interrupt", "sigterm"]
)
def test_cli_logs_peak_memory_on_exit(
    monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    events = []
    monkeypatch.setattr(monitoring, "log_peak_memory", lambda: events.append("peak"))
    monkeypatch.setattr(sentry_sdk, "flush", Mock())
    app = typer.Typer(callback=startup)

    @app.command()
    def attempt() -> None:
        events.append("attempt")
        try:
            if outcome == "error":
                raise ValueError("job failed")
            if outcome == "exit":
                raise SystemExit(7)
            if outcome == "interrupt":
                raise KeyboardInterrupt
            if outcome == "sigterm":
                signal.raise_signal(signal.SIGTERM)
        finally:
            events.append("cleanup")

    original_handler = signal.getsignal(signal.SIGTERM)
    try:
        result = CliRunner().invoke(app, ["attempt"])
    finally:
        signal.signal(signal.SIGTERM, original_handler)

    assert events == ["attempt", "cleanup", "peak"]
    assert (
        result.exit_code
        == {
            "success": 0,
            "error": 1,
            "exit": 7,
            "interrupt": 130,
            "sigterm": 143,
        }[outcome]
    )
    if outcome == "error":
        assert isinstance(result.exception, ValueError)
        assert str(result.exception) == "job failed"


@pytest.fixture
def cron_telemetry(monkeypatch: pytest.MonkeyPatch) -> Mock:
    monkeypatch.setattr(type(Config), "is_sentry_enabled", True)
    monkeypatch.delenv("JOB_INDEX_FAILURE_COUNT", raising=False)
    monkeypatch.delenv("JOB_INDEX_IGNORED_FAILURE_COUNT", raising=False)
    telemetry = Mock()
    monkeypatch.setattr(sentry_sdk.crons, "capture_checkin", telemetry.capture_checkin)
    monkeypatch.setattr(sentry_sdk, "flush", telemetry.flush)
    return telemetry


@pytest.mark.parametrize(
    ("failure_count", "ignored_failure_count"),
    [(None, None), ("", ""), ("0", "0")],
    ids=["absent", "empty", "zero"],
)
def test_monitor_cron_first_attempt_success_reports_only_the_run_checkin(
    cron_telemetry: Mock,
    monkeypatch: pytest.MonkeyPatch,
    failure_count: str | None,
    ignored_failure_count: str | None,
) -> None:
    if failure_count is not None:
        monkeypatch.setenv("JOB_INDEX_FAILURE_COUNT", failure_count)
    if ignored_failure_count is not None:
        monkeypatch.setenv("JOB_INDEX_IGNORED_FAILURE_COUNT", ignored_failure_count)

    with monitor_cron(_CRON_JOB, "job-name"):
        pass

    checkins = [call.kwargs for call in cron_telemetry.capture_checkin.call_args_list]
    assert [checkin["status"] for checkin in checkins] == ["in_progress", "ok"]
    started, succeeded = checkins
    assert succeeded["check_in_id"] == started["check_in_id"]
    cron_telemetry.flush.assert_called_once_with(timeout=15)


@pytest.mark.parametrize(
    "count_env",
    ["JOB_INDEX_FAILURE_COUNT", "JOB_INDEX_IGNORED_FAILURE_COUNT"],
    ids=["counted_failure", "ignored_failure"],
)
def test_monitor_cron_replacement_success_also_reports_a_fresh_checkin(
    cron_telemetry: Mock, monkeypatch: pytest.MonkeyPatch, count_env: str
) -> None:
    monkeypatch.setenv(count_env, "1")

    with monitor_cron(_CRON_JOB, "job-name"):
        pass

    checkins = [call.kwargs for call in cron_telemetry.capture_checkin.call_args_list]
    assert [checkin["status"] for checkin in checkins] == [
        "in_progress",
        "ok",
        "ok",
    ]
    started, succeeded, recovery = checkins
    assert succeeded["check_in_id"] == started["check_in_id"]
    assert recovery.get("check_in_id") != started["check_in_id"]
    assert recovery["monitor_slug"] == succeeded["monitor_slug"]
    assert cron_telemetry.mock_calls[-1] == mock_call.flush(timeout=15)


def test_monitor_cron_replacement_error_does_not_resolve_the_monitor(
    cron_telemetry: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("JOB_INDEX_FAILURE_COUNT", "1")
    failure = ValueError()

    with (
        pytest.raises(ValueError, check=lambda error: error is failure),
        monitor_cron(_CRON_JOB, "job-name"),
    ):
        raise failure

    checkins = [call.kwargs for call in cron_telemetry.capture_checkin.call_args_list]
    assert [checkin["status"] for checkin in checkins] == ["in_progress", "error"]
    started, failed = checkins
    assert failed["check_in_id"] == started["check_in_id"]
    cron_telemetry.flush.assert_called_once_with(timeout=15)


def test_monitor_cron_replacement_without_send_result_does_not_resolve_the_monitor(
    cron_telemetry: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("JOB_INDEX_FAILURE_COUNT", "1")

    with monitor_cron(_CRON_JOB, "job-name", send_result=False):
        pass

    assert [
        call.kwargs["status"] for call in cron_telemetry.capture_checkin.call_args_list
    ] == ["in_progress"]


def test_monitor_cron_without_sentry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(type(Config), "is_sentry_enabled", False)
    mock_capture = Mock()
    monkeypatch.setattr(sentry_sdk.crons, "capture_checkin", mock_capture)

    # Should not raise, and should not call out to sentry at all.
    with monitor_cron(_CRON_JOB, "job-name"):
        pass
    mock_capture.assert_not_called()


@pytest.mark.parametrize(
    ("deadline", "max_runtime"),
    [
        (timedelta(hours=2), 120),
        (timedelta(hours=2, seconds=1), 121),
        (timedelta(minutes=63, seconds=31), 64),
        (timedelta(minutes=62, seconds=37), 63),
    ],
)
def test_monitor_rounds_runtime_up_to_the_pod_deadline(
    deadline: timedelta,
    max_runtime: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(type(Config), "is_sentry_enabled", True)
    capture = Mock()
    monkeypatch.setattr(sentry_sdk.crons, "capture_checkin", capture)
    monkeypatch.setattr(sentry_sdk, "flush", Mock())
    cron = _CRON_JOB.model_copy(update={"pod_active_deadline": deadline})

    with monitor_cron(cron, "job-name"):
        pass

    assert [
        call.kwargs["monitor_config"]["max_runtime"] for call in capture.call_args_list
    ] == [max_runtime, max_runtime]


def test_monitor_schedule_override_keeps_runtime_at_the_pod_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(type(Config), "is_sentry_enabled", True)
    capture = Mock()
    monkeypatch.setattr(sentry_sdk.crons, "capture_checkin", capture)
    monkeypatch.setattr(sentry_sdk, "flush", Mock())
    cron = _CRON_JOB.model_copy(update={"pod_active_deadline": timedelta(hours=2)})

    with monitor_cron(cron, "job-name", schedule="30 5 * * *", checkin_margin=131):
        pass

    assert capture.call_count == 2
    for call in capture.call_args_list:
        config = call.kwargs["monitor_config"]
        assert config["schedule"] == {"type": "crontab", "value": "30 5 * * *"}
        assert config["checkin_margin"] == 131
        assert config["max_runtime"] == 120


def test_install_sigterm_logger(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    original_handler = signal.getsignal(signal.SIGTERM)
    try:
        install_sigterm_logger()

        mock_flush = Mock()
        monkeypatch.setattr(sentry_sdk, "flush", mock_flush)

        with (
            caplog.at_level(logging.WARNING),
            pytest.raises(SystemExit) as exit_info,
        ):
            signal.raise_signal(signal.SIGTERM)
    finally:
        signal.signal(signal.SIGTERM, original_handler)

    assert "SIGTERM" in caplog.text
    assert mock_flush.call_count == 1
    assert exit_info.value.code == 128 + signal.SIGTERM


def test_routine_info_stays_local_while_warnings_and_download_summaries_reach_sentry(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    transport = _RecordingTransport()
    options: dict[str, Any] = _sentry_init_options(monkeypatch) | {
        "dsn": "https://public@sentry.invalid/1",
        "transport": transport,
        "default_integrations": False,
    }
    client = sentry_sdk.Client(**options)
    routine = [
        "reformatters.common.virtual_region_job",
        "reformatters.common.zarr",
        "reformatters.common.shared_memory_utils",
    ]
    downloads = "reformatters.common.materialized_region_job"
    caplog.set_level(logging.INFO, logger="reformatters.common")
    try:
        with sentry_sdk.isolation_scope(), sentry_sdk.new_scope() as scope:
            scope.set_client(client)
            for name in routine:
                logger = logging.getLogger(name)
                logger.info("progress")
                logger.warning("warning")
            logging.getLogger(downloads).info("download summary")
            client.flush()
    finally:
        client.close()

    assert [r.name for r in caplog.records if r.levelno == logging.INFO] == [
        *routine,
        downloads,
    ]
    assert [
        (log["attributes"]["logger.name"]["value"], log["level"])
        for payload in transport.payloads("log")
        for log in payload["items"]
    ] == [(name, "warn") for name in routine] + [(downloads, "info")]
