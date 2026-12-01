import math
import os
import signal
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import FrameType
from typing import Any, Literal, NoReturn, cast

import sentry_sdk
import sentry_sdk.crons
from sentry_sdk.scrubber import DEFAULT_DENYLIST, EventScrubber
from sentry_sdk.types import Event, Hint
from sentry_sdk.utils import AnnotatedValue, json_dumps

from reformatters.common.config import Config
from reformatters.common.iterating import digest
from reformatters.common.kubernetes import CronJob
from reformatters.common.logging import get_logger

log = get_logger(__name__)

# Sentry rejects events over 1 MiB; trimming targets a size safely below that.
SENTRY_EVENT_BUDGET_BYTES = 900 * 1024


class CredentialScrubber(EventScrubber):
    def __init__(self) -> None:
        super().__init__(
            denylist=[
                *DEFAULT_DENYLIST,
                "access_key",
                "access_key_id",
                "secret_access_key",
                "session_token",
                "aws_access_key_id",
                "aws_secret_access_key",
                "aws_session_token",
                "private-token",
            ],
            recursive=True,
        )

    def scrub_dict(self, d: object) -> None:
        if isinstance(d, dict):
            for key in d:
                if (
                    isinstance(key, str)
                    and key.lower().startswith("rclone_")
                    and any(
                        part in key.lower()
                        for part in (
                            "_secret",
                            "_access_key",
                            "_session_token",
                            "_password",
                            "_api_key",
                            "_token",
                        )
                    )
                ):
                    d[key] = (
                        AnnotatedValue.substituted_because_contains_sensitive_data()
                    )
        super().scrub_dict(d)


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

    def capture_checkin(status: Literal["ok", "in_progress", "error"]) -> None:
        sentry_sdk.crons.capture_checkin(
            monitor_slug=monitor_slug,
            check_in_id=digest([monitor_slug, reformat_job_name], length=32),
            status=status,
            monitor_config={
                "schedule": {
                    "type": "crontab",
                    "value": schedule or cron_job.schedule,
                },
                "timezone": "UTC",
                "checkin_margin": checkin_margin,
                "max_runtime": math.ceil(
                    cron_job.pod_active_deadline.total_seconds() / 60
                ),
                "failure_issue_threshold": 1,
                "recovery_threshold": 1,
            },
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
