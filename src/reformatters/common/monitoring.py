import math
import os
import signal
from collections.abc import Generator, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from types import FrameType
from typing import Any, Literal, NoReturn, cast

import sentry_sdk
import sentry_sdk.crons
from sentry_sdk.data_collection import _SENSITIVE_DENYLIST
from sentry_sdk.transport import HttpTransport
from sentry_sdk.types import Event, Hint, Log, MonitorConfig
from sentry_sdk.utils import SENSITIVE_DATA_SUBSTITUTE, json_dumps
from urllib3.util.retry import Retry

from reformatters.common.config import Config
from reformatters.common.iterating import digest
from reformatters.common.kubernetes import CronJob, is_replacement_pod
from reformatters.common.logging import get_logger

log = get_logger(__name__)

# Sentry rejects events over 1 MiB; trimming targets a size safely below that.
SENTRY_EVENT_BUDGET_BYTES = 900 * 1024


# Matched as case-insensitive substrings of a key, as sentry-sdk matches its own list.
SENSITIVE_KEY_TERMS = (
    *_SENSITIVE_DENYLIST,
    "cookie",
    "ip_address",
    "remote_addr",
    "symfony",
    "x_forwarded_for",
    "x_real_ip",
)


class RetryingSentryTransport(HttpTransport):
    def _get_pool_options(self) -> dict[str, Any]:
        options = super()._get_pool_options()
        options["retries"] = Retry(
            total=3,
            backoff_factor=0.5,
            status_forcelist=(502, 503, 504),
            allowed_methods=None,
            raise_on_status=False,
            respect_retry_after_header=False,
        )
        return options


def before_send(event: Event, hint: Hint) -> Event:
    scrub_sensitive_values(event)
    return trim_oversized_event(event, hint)


def scrub_sensitive_values(event: Event) -> None:
    """Filter the value of every key containing a SENSITIVE_KEY_TERMS term, in every
    dict and list of stack frame locals and the request, user, extra, breadcrumbs and
    spans, and drop the `_meta` annotations under each filtered value."""
    event_dict = cast("dict[str, Any]", event)
    meta = event_dict.get("_meta") or {}
    for frame, frame_meta in _frames_with_locals(event_dict):
        frame["vars"] = _scrubbed(frame["vars"], frame_meta.get("vars"))
    for key in ("request", "user", "extra", "breadcrumbs", "spans"):
        if key in event_dict:
            event_dict[key] = _scrubbed(event_dict[key], meta.get(key))


def scrub_log_attributes(log: Log) -> Log:
    log["attributes"] = _scrubbed(log["attributes"], None)
    return log


def filtered_container_repr(value: object) -> str | None:
    """For sentry_sdk's `custom_repr`: filter a whole container the serializer
    flattens to a string (e.g. past its depth limit) if any key in it is sensitive."""
    if isinstance(value, Mapping | list | tuple) and _has_sensitive_key(value, set()):
        return SENSITIVE_DATA_SUBSTITUTE
    return None


def _scrubbed(value: object, meta: dict[str, Any] | None) -> Any:  # noqa: ANN401
    if isinstance(value, Mapping):
        scrubbed = {}
        for key, item in value.items():
            if isinstance(key, str) and _is_sensitive_key(key):
                scrubbed[key] = SENSITIVE_DATA_SUBSTITUTE
                if meta is not None:
                    meta.pop(key, None)
            else:
                scrubbed[key] = _scrubbed(item, meta and meta.get(str(key)))
        return scrubbed
    if isinstance(value, list | tuple):
        return [
            _scrubbed(item, meta and meta.get(str(i))) for i, item in enumerate(value)
        ]
    return value


def _has_sensitive_key(value: object, seen: set[int]) -> bool:
    if id(value) in seen:
        return False
    seen.add(id(value))
    if isinstance(value, Mapping):
        return any(
            (isinstance(key, str) and _is_sensitive_key(key))
            or _has_sensitive_key(item, seen)
            for key, item in value.items()
        )
    if isinstance(value, list | tuple):
        return any(_has_sensitive_key(item, seen) for item in value)
    return False


def _is_sensitive_key(key: str) -> bool:
    normalized = key.lower().replace("-", "_")
    return any(term in normalized for term in SENSITIVE_KEY_TERMS)


def trim_oversized_event(event: Event, _hint: Hint) -> Event:
    """Best effort to fit SENTRY_EVENT_BUDGET_BYTES: remove stack frame locals and
    their annotations, largest frame first, until the event fits or no locals remain.
    Events already within the budget are returned unchanged."""
    if len(json_dumps(event)) <= SENTRY_EVENT_BUDGET_BYTES:
        return event
    frames = sorted(
        _frames_with_locals(cast("dict[str, Any]", event)),
        key=lambda pair: len(json_dumps([pair[0]["vars"], pair[1].get("vars")])),
        reverse=True,
    )
    for frame, frame_meta in frames:
        del frame["vars"]
        frame_meta.pop("vars", None)
        if len(json_dumps(event)) <= SENTRY_EVENT_BUDGET_BYTES:
            break
    return event


def _frames_with_locals(
    event: dict[str, Any],
) -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
    """Yield each stack frame that has locals, paired with its node in the event's
    `_meta` annotations, or a new empty dict when it has none."""
    meta = event.get("_meta") or {}
    stacktraces = [(event.get("stacktrace"), meta.get("stacktrace"))]
    for key in ("exception", "threads"):
        values_meta = (meta.get(key) or {}).get("values") or {}
        stacktraces += [
            (
                (value or {}).get("stacktrace"),
                (values_meta.get(str(i)) or {}).get("stacktrace"),
            )
            for i, value in enumerate((event.get(key) or {}).get("values") or [])
        ]
    for stacktrace, stacktrace_meta in stacktraces:
        frames_meta = (stacktrace_meta or {}).get("frames") or {}
        for i, frame in enumerate((stacktrace or {}).get("frames") or []):
            if frame and "vars" in frame:
                yield frame, frames_meta.get(str(i)) or {}


def log_peak_memory() -> None:
    path = Path("/sys/fs/cgroup/memory.peak")
    try:
        peak_bytes = int(path.read_text())
    except OSError:
        return

    log.info("Peak memory: %.3f GiB (container cgroup, %s)", peak_bytes / 2**30, path)


def install_sigterm_logger() -> None:
    """Log and flush telemetry when the process is signalled to stop, then exit."""

    def handle_sigterm(signal_number: int, _frame: FrameType | None) -> NoReturn:
        log.warning("Received SIGTERM, exiting")
        sentry_sdk.flush()
        raise SystemExit(128 + signal_number)

    signal.signal(signal.SIGTERM, handle_sigterm)


@contextmanager
def monitor_cron(
    cron_job: CronJob,
    reformat_job_name: str,
    *,
    send_in_progress: bool = True,
    send_result: bool = True,
    monitor_name: str | None = None,
    schedule: str | None = None,
    checkin_margin: int = 10,
) -> Generator[None]:
    """Send Sentry cron check-ins for `cron_job` around the wrapped block, so a
    missed or overrunning run alerts, not just a raised exception."""
    if not Config.is_sentry_enabled:
        yield
        return

    # Use the actual cronjob name from k8s env when available. This ensures
    # staging cronjobs report to their own Sentry monitor, not production's.
    monitor_slug = monitor_name or os.getenv("CRON_JOB_NAME") or cron_job.name
    monitor_config: MonitorConfig = {
        "schedule": {
            "type": "crontab",
            "value": schedule or cron_job.schedule,
        },
        "timezone": "UTC",
        "checkin_margin": checkin_margin,
        "max_runtime": math.ceil(cron_job.pod_active_deadline.total_seconds() / 60),
        "failure_issue_threshold": 1,
        "recovery_threshold": 1,
    }

    def capture_checkin(status: Literal["ok", "in_progress", "error"]) -> None:
        sentry_sdk.crons.capture_checkin(
            monitor_slug=monitor_slug,
            check_in_id=digest([monitor_slug, reformat_job_name], length=32),
            status=status,
            monitor_config=monitor_config,
        )
        if status == "ok" and is_replacement_pod():
            # Sentry keeps check-ins closed after an error or timeout.
            sentry_sdk.crons.capture_checkin(
                monitor_slug=monitor_slug, status="ok", monitor_config=monitor_config
            )
        if status != "in_progress":
            sentry_sdk.flush(timeout=15)  # make sure final events reach sentry

    if send_in_progress:
        capture_checkin("in_progress")
    try:
        yield
    except Exception:
        if send_result:
            capture_checkin("error")
        raise
    else:
        if send_result:
            capture_checkin("ok")
