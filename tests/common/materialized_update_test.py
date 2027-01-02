import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import sentry_sdk
import sentry_sdk.crons
import typer
import xarray as xr
from kubernetes import client
from sentry_sdk.envelope import Envelope
from sentry_sdk.integrations.logging import LoggingIntegration
from sentry_sdk.transport import Transport
from zarr.storage import MemoryStore

from reformatters.__main__ import DYNAMICAL_DATASETS
from reformatters.common import (
    dynamical_dataset,
    kubernetes,
    monitoring,
    operational,
    validation,
)
from reformatters.common import parallel_coordination as pc
from reformatters.common.config import Config, Env
from reformatters.common.iterating import digest, get_worker_jobs
from reformatters.common.materialized_region_job import MaterializedRegionJob
from reformatters.common.region_job import RegionJob
from reformatters.common.storage import (
    JOB_STATE_RETENTION,
    DatasetFormat,
    StorageConfig,
    StoreFactory,
)
from reformatters.noaa.hrrr.forecast_48_hour.dynamical_dataset import (
    NoaaHrrrForecast48HourDataset,
)
from tests.common.dynamical_dataset_test import _recording_monitor
from tests.common.parallel_coordination_test import FakeRepo
from tests.common.validation_test import _replica_and_primary

_CRON = "noaa-hrrr-forecast-48-hour-update"


def _job(
    name: str,
    created: str = "2026-10-26T07:53Z",
    *,
    kind: Literal["scheduled", "trigger", "manual"] = "scheduled",
    terminal: str | None = None,
) -> client.V1Job:
    annotations = {}
    if kind != "scheduled":
        annotations["cronjob.kubernetes.io/instantiate"] = "manual"
    if kind == "trigger":
        annotations["dynamical.org/run-kind"] = "trigger"
    return client.V1Job(
        metadata=client.V1ObjectMeta(
            name=name,
            uid=f"uid-{name}",
            creation_timestamp=pd.Timestamp(created).to_pydatetime(),
            annotations=annotations,
            labels={"dynamical.org/cronjob-name": _CRON},
        ),
        status=client.V1JobStatus(
            conditions=[client.V1JobCondition(type=terminal, status="True")]
            if terminal
            else [],
        ),
    )


def _job_positions(jobs: Sequence[RegionJob]) -> list[tuple[pd.Timestamp, ...]]:
    return [
        tuple(
            pd.Timestamp(value)
            for value in job.template_ds.init_time.isel(init_time=job.region).values
        )
        for job in jobs
    ]


@dataclass
class Pilot:
    dataset: NoaaHrrrForecast48HourDataset
    jobs: list[client.V1Job]
    api: Mock
    compute: Mock
    process: Mock
    validate: Mock
    sleep: Mock

    def state(self, job: client.V1Job) -> pc.JobState | None:
        return pc.read_job_state(self.dataset.store_factory, job)

    def write(self, job: client.V1Job, state: pc.JobState) -> None:
        assert job.metadata is not None
        assert job.metadata.name is not None
        assert job.metadata.uid is not None
        pc.write_job_state(
            self.dataset.store_factory, job.metadata.name, job.metadata.uid, state
        )

    def prepare(self, job: client.V1Job, *, is_first: bool = True) -> bool:
        state, _ = self.dataset._prepare_and_wait_materialized_update(
            job,
            self.dataset._operational_cron_job(kubernetes.ReformatCronJob),
            is_first=is_first,
        )
        return state == "run"


@pytest.fixture
def pilot(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Pilot:
    dataset = NoaaHrrrForecast48HourDataset(
        primary_storage_config=StorageConfig(
            base_path=str(tmp_path), format=DatasetFormat.ICECHUNK
        )
    )
    jobs: list[client.V1Job] = []
    api = Mock()
    api.list_namespaced_job.side_effect = lambda *args, **kwargs: client.V1JobList(
        items=list(jobs)
    )
    api.read_namespaced_job.side_effect = lambda name, namespace: next(
        job for job in jobs if kubernetes.job_order(job)[1] == name
    )
    monkeypatch.setattr(kubernetes.config, "load_incluster_config", Mock())
    monkeypatch.setattr(kubernetes.client, "BatchV1Api", Mock(return_value=api))
    monkeypatch.setenv("CRON_JOB_NAME", _CRON)
    monkeypatch.setenv("POD_NAMESPACE", "pilot")
    monkeypatch.setattr(Config, "env", Env.prod)
    compute = Mock(return_value=([], xr.DataTree()))
    process = Mock()
    validate = Mock()
    sleep = Mock(side_effect=AssertionError("unexpected wait"))
    monkeypatch.setattr(
        NoaaHrrrForecast48HourDataset, "_tmp_store", lambda self: tmp_path
    )
    monkeypatch.setattr(
        NoaaHrrrForecast48HourDataset, "_operational_update_jobs", compute
    )
    monkeypatch.setattr(NoaaHrrrForecast48HourDataset, "_process_region_jobs", process)
    monkeypatch.setattr(NoaaHrrrForecast48HourDataset, "_validate_dataset", validate)
    monkeypatch.setattr(pc.time, "sleep", sleep)
    monkeypatch.setattr(StoreFactory, "primary_store", Mock(return_value=MemoryStore()))
    monkeypatch.setattr(StoreFactory, "replica_stores", Mock(return_value=[]))
    return Pilot(dataset, jobs, api, compute, process, validate, sleep)


@pytest.fixture
def telemetry(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[Mock, Mock]]:
    checkins, events = Mock(), Mock()
    monkeypatch.setattr(type(Config), "is_sentry_enabled", True)
    monkeypatch.setattr(sentry_sdk.crons, "capture_checkin", checkins)
    monkeypatch.setattr(sentry_sdk, "flush", Mock())
    operational.register_run_monitor(monitoring.monitor_cron)

    class RecordingTransport(Transport):
        def capture_envelope(self, envelope: Envelope) -> None:
            if envelope.get_event() is not None:
                events(envelope)

    sdk_client = sentry_sdk.Client(
        dsn="https://key@example.invalid/1",
        transport=RecordingTransport(),
        default_integrations=False,
        integrations=[LoggingIntegration(event_level=logging.ERROR)],
    )
    try:
        with sentry_sdk.new_scope() as scope:
            scope.set_client(sdk_client)
            yield checkins, events
    finally:
        sdk_client.close()


def test_job_state_retention_has_margin_above_queued_materialized_deadlines() -> None:
    for dataset in DYNAMICAL_DATASETS:
        if not issubclass(dataset.region_job_class, MaterializedRegionJob):
            continue
        for cron in dataset.operational_kubernetes_resources("test-image"):
            if (
                isinstance(cron, kubernetes.ReformatCronJob)
                and cron.concurrency_policy == "Allow"
            ):
                assert cron.active_deadline is not None, cron.name
                assert cron.pod_active_deadline <= JOB_STATE_RETENTION / 2, cron.name
                assert cron.active_deadline <= JOB_STATE_RETENTION / 2, cron.name


@pytest.mark.parametrize("state", ["run", "skip", "finalized"])
@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_state_cleanup_runs_after_update_checkin_closes(
    pilot: Pilot,
    monkeypatch: pytest.MonkeyPatch,
    state: pc.JobState,
    cleanup_fails: bool,
) -> None:
    job = _job("job")
    pilot.jobs[:] = [job]
    pilot.write(job, state)
    events: list[tuple[str, str]] = []
    operational.register_run_monitor(_recording_monitor(events))

    def cleanup(name: str) -> None:
        assert ("ok", _CRON) in events
        assert ("error", _CRON) not in events
        if cleanup_fails:
            raise PermissionError("cleanup denied")

    cleanup_mock = Mock(side_effect=cleanup)
    monkeypatch.setattr(StoreFactory, "clear_expired_job_states", cleanup_mock)

    if cleanup_fails:
        with pytest.raises(PermissionError, match="cleanup denied"):
            pilot.dataset.update("job")
    else:
        pilot.dataset.update("job")

    cleanup_mock.assert_called_once_with("job")
    assert ("error", _CRON) not in events


def test_only_last_index_cleans_expired_states_after_publication_and_validation(
    pilot: Pilot, monkeypatch: pytest.MonkeyPatch
) -> None:
    pilot.jobs[:] = [_job("job")]
    events: list[str] = []
    pilot.process.side_effect = lambda **kwargs: events.append("publish")
    pilot.validate.side_effect = lambda *args, **kwargs: events.append("validate")
    cleanup = Mock(side_effect=lambda name: events.append("cleanup"))
    monkeypatch.setattr(StoreFactory, "clear_expired_job_states", cleanup)

    for worker_index in range(3):
        pilot.dataset.update("job", worker_index=worker_index, workers_total=3)

    assert events == ["publish", "publish", "publish", "validate", "cleanup"]
    cleanup.assert_called_once_with("job")


@pytest.mark.parametrize("state", ["skip", "finalized"])
def test_only_last_exiting_index_cleans_expired_states_for_nonwriting_job(
    pilot: Pilot, monkeypatch: pytest.MonkeyPatch, state: pc.JobState
) -> None:
    job = _job("job")
    pilot.jobs[:] = [job]
    pilot.write(job, state)
    cleanup = Mock()
    monkeypatch.setattr(StoreFactory, "clear_expired_job_states", cleanup)

    for worker_index in range(2):
        pilot.dataset.update("job", worker_index=worker_index, workers_total=3)
        pilot.validate.assert_not_called()
        cleanup.assert_not_called()

    pilot.dataset.update("job", worker_index=2, workers_total=3)

    if state == "finalized":
        pilot.validate.assert_called_once()
    else:
        pilot.validate.assert_not_called()
    cleanup.assert_called_once_with("job")
    pilot.process.assert_not_called()


def test_replaced_last_worker_submits_repass_when_finalized_update_fails_validation(
    pilot: Pilot, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = _job("job")
    pilot.jobs[:] = [job]
    pilot.write(job, "finalized")
    pilot.validate.side_effect = validation.OperationalValidationError("late data")
    pilot.sleep.side_effect = None
    submit = Mock(return_value=True)
    monkeypatch.setattr(kubernetes, "create_job_from_cronjob", submit)

    with pytest.raises(typer.Exit) as exc:
        pilot.dataset.update("job", worker_index=2, workers_total=3)

    assert exc.value.exit_code == kubernetes.VALIDATION_FAILURE_EXIT_CODE
    pilot.validate.assert_called_once()
    pilot.sleep.assert_called()
    submit.assert_called_once_with(
        _CRON, "job-r1", skip_if_next_run_within_deadline=False
    )


def test_failed_publication_does_not_clean_expired_states(
    pilot: Pilot, monkeypatch: pytest.MonkeyPatch
) -> None:
    pilot.jobs[:] = [_job("job")]
    pilot.process.side_effect = RuntimeError("publication failed")
    cleanup = Mock()
    monkeypatch.setattr(StoreFactory, "clear_expired_job_states", cleanup)

    with pytest.raises(RuntimeError, match="publication failed"):
        pilot.dataset.update("job")

    cleanup.assert_not_called()


@pytest.mark.parametrize("outcome", ["submit", "yield", "retry-cap"])
def test_expired_state_cleanup_follows_validation_failure_and_repass_decision(
    pilot: Pilot, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    name = "job-r16" if outcome == "retry-cap" else "job"
    job = _job(name)
    pilot.jobs[:] = [job]
    events: list[str] = []
    pilot.process.side_effect = lambda **kwargs: pilot.write(job, "finalized")

    def validate(*args: object, **kwargs: object) -> None:
        events.append("validation failed")
        raise validation.OperationalValidationError("late data")

    pilot.validate.side_effect = validate

    def backoff(*args: object) -> bool:
        assert pilot.state(job) == "finalized"
        events.append("backoff")
        return outcome == "submit"

    monkeypatch.setattr(pc, "backoff_before_repass", backoff)
    submit = Mock(side_effect=lambda *args, **kwargs: events.append("submit"))
    monkeypatch.setattr(kubernetes, "create_job_from_cronjob", submit)
    cleanup = Mock(side_effect=lambda name: events.append("cleanup"))
    monkeypatch.setattr(StoreFactory, "clear_expired_job_states", cleanup)

    with pytest.raises(typer.Exit) as exc:
        pilot.dataset.update(name)

    assert exc.value.exit_code == 20
    expected = ["validation failed"]
    if outcome != "retry-cap":
        expected.append("backoff")
    if outcome == "submit":
        expected.append("submit")
    assert events == [*expected, "cleanup"]
    cleanup.assert_called_once_with(name)


def test_job_listing_uses_cronjob_label_and_stable_order(pilot: Pilot) -> None:
    older = _job("a")
    newer = _job("b")
    latest = _job("z", "2026-10-26T07:54Z")
    pilot.jobs[:] = [latest, newer, older]

    assert kubernetes.list_cronjob_jobs(_CRON) == [older, newer, latest]
    pilot.api.list_namespaced_job.assert_called_once_with(
        "pilot", label_selector=f"dynamical.org/cronjob-name={_CRON}"
    )
    assert kubernetes.get_job("b") == newer
    pilot.api.read_namespaced_job.assert_called_once_with("b", "pilot")
    template = pilot.dataset._operational_cron_job(kubernetes.ReformatCronJob)
    assert template.as_kubernetes_object()["spec"]["jobTemplate"]["metadata"][
        "labels"
    ] == {"dynamical.org/cronjob-name": _CRON}


@pytest.mark.parametrize("kind", ["scheduled", "trigger", "manual"])
def test_job_kinds_use_annotations_including_cronjob_owned_operator_jobs(
    kind: Literal["scheduled", "trigger", "manual"],
) -> None:
    job = _job("operator", kind=kind)
    assert job.metadata is not None
    job.metadata.owner_references = [
        client.V1OwnerReference(
            api_version="batch/v1", kind="CronJob", name=_CRON, uid="cron-uid"
        )
    ]
    assert kubernetes.job_kind(job) == kind


@pytest.mark.parametrize("state", [None, "run", "skip", "finalized"])
@pytest.mark.parametrize("terminal", [None, "Complete", "Failed"])
def test_writing_requires_nonterminal_job_and_absent_or_run_state(
    pilot: Pilot, state: pc.JobState | None, terminal: str | None
) -> None:
    job = _job("job", terminal=terminal)
    if state is not None:
        pilot.write(job, state)
    assert pc.job_is_writing(pilot.dataset.store_factory, job) == (
        terminal is None and state in {None, "run"}
    )


def test_failed_index_with_running_sibling_is_still_writing(pilot: Pilot) -> None:
    job = _job("job")
    newer = _job("newer", "2026-10-26T07:54Z")
    pilot.jobs[:] = [job, newer]
    assert job.status is not None
    job.status.failed = 1
    job.status.active = 1
    job.status.failed_indexes = "0"
    pilot.write(job, "run")
    assert pc.job_is_writing(pilot.dataset.store_factory, job)

    def deadline(seconds: int) -> None:
        assert seconds == 30
        assert pilot.state(newer) == "run"
        assert job.status is not None
        job.status.conditions = [client.V1JobCondition(type="Failed", status="True")]

    pilot.sleep.side_effect = deadline
    assert pilot.prepare(newer)
    pilot.sleep.assert_called_once_with(30)


@pytest.mark.parametrize("state", ["run", "skip", "finalized"])
def test_stale_uid_is_absent(pilot: Pilot, state: pc.JobState) -> None:
    old = _job("job")
    pilot.write(old, state)
    new = _job("job")
    assert new.metadata is not None
    new.metadata.uid = "replacement-job-uid"
    assert pilot.state(new) is None
    assert pc.job_is_writing(pilot.dataset.store_factory, new)
    pilot.jobs[:] = [new]
    assert pilot.prepare(new)
    assert pilot.state(new) == "run"


@pytest.mark.parametrize(
    "kinds",
    [("scheduled", "scheduled"), ("manual", "scheduled"), ("manual", "trigger")],
)
def test_same_second_jobs_run_in_name_order_and_newer_records_run_before_queue(
    pilot: Pilot,
    kinds: tuple[
        Literal["scheduled", "trigger", "manual"],
        Literal["scheduled", "trigger", "manual"],
    ],
) -> None:
    older, newer = _job("a", kind=kinds[0]), _job("b", kind=kinds[1])
    pilot.jobs[:] = [newer, older]
    assert pilot.prepare(older)
    assert pilot.state(older) == "run"

    def finish_older(seconds: int) -> None:
        assert seconds == 30
        assert pilot.state(newer) == "run"
        assert pilot.state(older) == "run"
        pilot.write(older, "finalized")

    pilot.sleep.side_effect = finish_older
    assert pilot.prepare(newer)
    pilot.sleep.assert_called_once_with(30)


def test_every_index_computes_after_predecessor_finalizes_and_reuses_decision(
    pilot: Pilot,
) -> None:
    older, current = _job("a"), _job("b")
    pilot.jobs[:] = [older, current]
    assert current.metadata is not None
    computed: list[str] = []
    events: list[tuple[str, str]] = []
    operational.register_run_monitor(_recording_monitor(events))
    published = "old"

    def finish_older(seconds: int) -> None:
        nonlocal published
        assert seconds == 30
        assert events[-1] == ("enter", _CRON)
        pilot.compute.assert_not_called()
        published = "new"
        pilot.write(older, "finalized")

    def compute(*args: object, **kwargs: object) -> tuple[list[object], xr.DataTree]:
        assert pilot.state(older) == "finalized"
        computed.append(published)
        return [], xr.DataTree()

    pilot.sleep.side_effect = finish_older
    pilot.compute.side_effect = compute
    pilot.dataset.update("b", worker_index=0, workers_total=3)
    # Replacement pod 0 and a highest index starting late must reuse the decision.
    pilot.dataset.update("b", worker_index=0, workers_total=3)
    pilot.dataset.update("b", worker_index=2, workers_total=3)

    assert computed == ["new", "new", "new"]
    pilot.sleep.assert_called_once_with(30)
    pilot.validate.assert_called_once()
    assert all(
        call.kwargs["job_uid"] == current.metadata.uid
        for call in pilot.process.call_args_list
    )


def test_late_index_waits_for_pod_zero_state(pilot: Pilot) -> None:
    job = _job("job")
    pilot.jobs[:] = [job]

    def pod_zero_decides(seconds: int) -> None:
        assert seconds == 5
        pilot.compute.assert_not_called()
        pilot.write(job, "run")

    pilot.sleep.side_effect = pod_zero_decides
    pilot.dataset.update("job", worker_index=2, workers_total=3)
    pilot.compute.assert_called_once()
    pilot.validate.assert_called_once()


@pytest.mark.parametrize("worker_index", [0, 2])
@pytest.mark.parametrize("state", ["skip", "finalized"])
def test_replacement_in_nonwriting_job_skips_planning_and_processing(
    pilot: Pilot, worker_index: int, state: pc.JobState
) -> None:
    job = _job("job")
    pilot.jobs[:] = [job]
    pilot.write(job, state)
    pilot.dataset.update("job", worker_index=worker_index, workers_total=3)
    pilot.compute.assert_not_called()
    pilot.process.assert_not_called()
    pilot.sleep.assert_not_called()


@pytest.mark.parametrize("manual_name", ["operator", "job-r1"])
def test_manual_jobs_never_take_backstop_check(
    pilot: Pilot, monkeypatch: pytest.MonkeyPatch, manual_name: str
) -> None:
    trigger = _job("trigger", "2026-10-26T07:00Z", kind="trigger", terminal="Complete")
    manual = _job(manual_name, kind="manual")
    assert manual.metadata is not None
    manual.metadata.owner_references = [
        client.V1OwnerReference(
            api_version="batch/v1", kind="CronJob", name=_CRON, uid="cron-uid"
        )
    ]
    pilot.jobs[:] = [trigger, manual]
    currency = Mock(side_effect=AssertionError("manual Job took backstop check"))
    monkeypatch.setattr(
        NoaaHrrrForecast48HourDataset, "_current_data_is_published", currency
    )
    assert pilot.prepare(manual)
    assert pilot.state(manual) == "run"
    currency.assert_not_called()


def _currency_dataset(
    pilot: Pilot, monkeypatch: pytest.MonkeyPatch, latest: str
) -> None:
    monkeypatch.setattr(
        validation,
        "open_flattened_dataset",
        Mock(
            return_value=xr.Dataset(
                coords={"init_time": pd.date_range("2026-10-25", latest, freq="6h")}
            )
        ),
    )
    monkeypatch.setattr(
        pd.Timestamp, "now", lambda **kwargs: pd.Timestamp("2026-10-26T08:12:35")
    )


@pytest.mark.parametrize(
    ("latest", "expected"), [("2026-10-26T06:00", "skip"), ("2026-10-26T00:00", "run")]
)
def test_successful_trigger_skips_backstop_and_early_empty_trigger_runs_backstop(
    pilot: Pilot, monkeypatch: pytest.MonkeyPatch, latest: str, expected: pc.JobState
) -> None:
    trigger = _job("trigger", "2026-10-26T07:00Z", kind="trigger")
    backstop = _job("backstop", "2026-10-26T08:12Z")
    pilot.jobs[:] = [trigger, backstop]
    pilot.write(trigger, "finalized")
    events: list[tuple[str, str]] = []
    operational.register_run_monitor(_recording_monitor(events))
    _currency_dataset(pilot, monkeypatch, latest)
    pilot.dataset.update("backstop", worker_index=0, workers_total=1)
    assert pilot.state(backstop) == expected
    if expected == "skip":
        pilot.compute.assert_not_called()
        pilot.validate.assert_not_called()
        assert events == [("enter", _CRON), ("ok", _CRON)]
    else:
        pilot.compute.assert_called_once()
        pilot.validate.assert_called_once()
    pilot.sleep.assert_not_called()


@pytest.mark.parametrize("older_state", ["finalized", "run"])
def test_backstop_does_not_record_run_before_currency_check_and_waits_only_for_writers(
    pilot: Pilot, monkeypatch: pytest.MonkeyPatch, older_state: pc.JobState
) -> None:
    trigger = _job("trigger", "2026-10-26T07:00Z", kind="trigger", terminal="Complete")
    repass = _job("trigger-r1", "2026-10-26T07:30Z", kind="manual")
    backstop = _job("backstop")
    pilot.jobs[:] = [trigger, repass, backstop]
    pilot.write(repass, older_state)

    def currency() -> bool:
        assert pilot.state(backstop) is None
        assert pilot.state(repass) == "finalized"
        return True

    def finish(seconds: int) -> None:
        assert seconds == 30
        assert pilot.state(backstop) is None
        pilot.write(repass, "finalized")

    monkeypatch.setattr(
        NoaaHrrrForecast48HourDataset,
        "_current_data_is_published",
        lambda self: currency(),
    )
    pilot.sleep.side_effect = finish
    assert not pilot.prepare(backstop)
    assert pilot.state(backstop) == "skip"
    assert pilot.sleep.call_count == (1 if older_state == "run" else 0)


@pytest.mark.parametrize(
    ("schedule", "trigger_time", "skips"),
    [
        ("12 2,8,14,20 * * *", "2026-10-26T04:53Z", True),
        ("12 2,8,14,20 * * *", "2026-10-26T04:52Z", False),
        ("12 2,8,14,20 * * *", "2026-10-26T07:54Z", False),
        ("12 8 * * *", "2026-10-26T01:53Z", True),
        ("12 8 * * *", "2026-10-25T19:53Z", True),
        ("12 8 * * *", "2026-10-25T19:52Z", False),
    ],
)
def test_replacement_pod_zero_backstop_window_uses_job_creation_not_pod_start(
    pilot: Pilot,
    monkeypatch: pytest.MonkeyPatch,
    schedule: str,
    trigger_time: str,
    skips: bool,
) -> None:
    cron = pilot.dataset._operational_cron_job(kubernetes.ReformatCronJob).model_copy(
        update={"schedule": schedule}
    )
    monkeypatch.setattr(
        NoaaHrrrForecast48HourDataset,
        "operational_kubernetes_resources",
        lambda self, image_tag: [cron],
    )
    trigger = _job("trigger", trigger_time, kind="trigger", terminal="Complete")
    backstop = _job("backstop")
    pilot.jobs[:] = [trigger, backstop]
    monkeypatch.setattr(
        pd.Timestamp, "now", lambda **kwargs: pd.Timestamp("2026-10-26T12:00")
    )
    currency = Mock(return_value=True)
    monkeypatch.setattr(
        NoaaHrrrForecast48HourDataset, "_current_data_is_published", currency
    )
    assert pilot.prepare(backstop) == (not skips)
    assert pilot.state(backstop) == ("skip" if skips else "run")
    assert currency.call_count == int(skips)


@pytest.mark.parametrize(
    ("retry", "minutes"), [(1, 5), (2, 10), (3, 20), (4, 30), (16, 30)]
)
def test_repass_backoff_steps_and_final_check(
    pilot: Pilot, retry: int, minutes: int
) -> None:
    current = _job("current")
    pilot.jobs[:] = [current]
    pilot.write(current, "finalized")
    pilot.sleep.side_effect = None
    assert pc.backoff_before_repass(pilot.dataset.store_factory, _CRON, current, retry)
    assert pilot.sleep.call_count == 2 * minutes
    assert sum(call.args[0] for call in pilot.sleep.call_args_list) == minutes * 60
    assert pilot.api.list_namespaced_job.call_count == pilot.sleep.call_count
    assert all(call.args == (30,) for call in pilot.sleep.call_args_list)


@pytest.mark.parametrize("newer_terminal", [None, "Failed", "Complete"])
def test_backoff_yields_only_after_newer_nonterminal_job_records_matching_run(
    pilot: Pilot, newer_terminal: str | None
) -> None:
    current = _job("a")
    newer = _job("b", kind="trigger", terminal=newer_terminal)
    pilot.jobs[:] = [current]
    pilot.write(current, "finalized")
    ticks = 0

    def advance(seconds: int) -> None:
        nonlocal ticks
        assert seconds == 30
        ticks += 1
        if ticks == 1:
            pilot.jobs.append(newer)
            pc.write_job_state(pilot.dataset.store_factory, "b", "stale-uid", "run")
        if ticks == 2:
            pilot.write(newer, "finalized")
        if ticks == 3:
            pilot.write(newer, "run")

    pilot.sleep.side_effect = advance
    assert pc.backoff_before_repass(pilot.dataset.store_factory, _CRON, current, 1) == (
        newer_terminal is not None
    )
    assert ticks == (10 if newer_terminal else 3)


def test_queued_trigger_releases_backing_off_job_within_thirty_seconds(
    pilot: Pilot,
) -> None:
    current = _job("old")
    trigger = _job("trigger", "2026-10-26T07:54Z", kind="trigger")
    pilot.jobs[:] = [current, trigger]
    pilot.write(current, "finalized")

    def start_trigger(seconds: int) -> None:
        assert seconds == 30
        assert pilot.prepare(trigger)

    pilot.sleep.side_effect = start_trigger
    assert not pc.backoff_before_repass(pilot.dataset.store_factory, _CRON, current, 1)
    pilot.sleep.assert_called_once_with(30)


def test_healthy_untriggered_update_validates_without_repass(
    pilot: Pilot, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = _job("job")
    pilot.jobs[:] = [job]
    _currency_dataset(pilot, monkeypatch, "2026-10-26T06:00")

    def validate(*args: object, **kwargs: object) -> None:
        assert kwargs == {"job_fire_time": None}
        assert pilot.dataset._current_data_is_published()

    pilot.validate.side_effect = validate
    pilot.dataset.update("job")
    pilot.validate.assert_called_once()
    pilot.api.create_namespaced_job.assert_not_called()
    pilot.sleep.assert_not_called()


@pytest.mark.parametrize(
    "failure",
    [
        validation.OperationalValidationError("missing late file"),
        RuntimeError("store read failed"),
    ],
)
@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("job-12345", "scheduled"),
        ("job-t202610260600z", "trigger"),
        ("operator-job", "manual"),
        ("a" * 52, "manual"),
    ],
)
def test_first_validation_failure_is_quiet_only_after_repass_submission(
    pilot: Pilot,
    telemetry: tuple[Mock, Mock],
    failure: Exception,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    name: str,
    kind: Literal["scheduled", "trigger", "manual"],
) -> None:
    checkins, events = telemetry
    job = _job(name, kind=kind)
    pilot.jobs[:] = [job]
    pilot.validate.side_effect = failure
    pilot.process.side_effect = lambda **kwargs: pilot.write(job, "finalized")
    submit = Mock(return_value=True)
    monkeypatch.setattr(kubernetes, "create_job_from_cronjob", submit)
    validation_retries = (
        0 if isinstance(failure, validation.OperationalValidationError) else 2
    )

    def backoff(seconds: int) -> None:
        if seconds == 5:
            return
        assert seconds == 30
        assert pilot.state(job) == "finalized"
        assert [call.kwargs["status"] for call in checkins.call_args_list] == [
            "in_progress",
            "ok",
        ]
        assert all(
            call.kwargs["monitor_slug"] == _CRON for call in checkins.call_args_list
        )
        assert not any(record.levelno >= logging.ERROR for record in caplog.records)

    pilot.sleep.side_effect = backoff
    with pytest.raises(typer.Exit) as exc:
        pilot.dataset.update(name)
    assert exc.value.exit_code == 20
    assert exc.value.__cause__ is failure
    submit.assert_called_once_with(
        _CRON,
        kubernetes.retry_job_name(name, max_retries=16)[1],
        skip_if_next_run_within_deadline=False,
    )
    assert pilot.sleep.call_count == 10 + validation_retries
    assert len(checkins.call_args_list) == 2
    events.assert_not_called()
    warnings = [
        record for record in caplog.records if record.levelno >= logging.WARNING
    ]
    assert len(warnings) == 1 + validation_retries
    assert all(record.levelno == logging.WARNING for record in warnings)
    assert str(failure) in warnings[-1].getMessage()


@pytest.mark.parametrize("name", ["job", "job-t202610260600z", "job-r1", "job-r2"])
def test_validation_success_checkins_keep_per_job_ids(
    pilot: Pilot, telemetry: tuple[Mock, Mock], name: str
) -> None:
    checkins, events = telemetry
    monitor = _CRON.removesuffix("-update") + "-validate"
    pilot.dataset._validate_after_update(name, materialized_job=_job(name))
    statuses = [call.kwargs["status"] for call in checkins.call_args_list]
    assert statuses == (["in_progress", "ok"] if "-r" in name else ["ok"])
    for call in checkins.call_args_list:
        assert call.kwargs["check_in_id"] == digest([monitor, name], length=32)
        assert call.kwargs["monitor_config"]["max_runtime"] == 360
        assert call.kwargs["monitor_config"]["checkin_margin"] == 370
    events.assert_not_called()


@pytest.mark.parametrize("name", ["job-r1", "job-r2", "job-r16"])
def test_every_repass_validation_failure_pages_before_backoff(
    pilot: Pilot,
    telemetry: tuple[Mock, Mock],
    monkeypatch: pytest.MonkeyPatch,
    name: str,
) -> None:
    checkins, events = telemetry
    pilot.validate.side_effect = validation.OperationalValidationError("missing data")
    monkeypatch.setattr(kubernetes, "create_job_from_cronjob", Mock(return_value=True))

    def backoff(seconds: int) -> None:
        assert [call.kwargs["status"] for call in checkins.call_args_list] == [
            "in_progress",
            "error",
        ]
        assert events.called

    pilot.sleep.side_effect = backoff
    with pytest.raises(typer.Exit) as exc:
        pilot.dataset._validate_after_update(name, materialized_job=_job(name))
    assert exc.value.exit_code == 20
    assert [call.kwargs["status"] for call in checkins.call_args_list] == [
        "in_progress",
        "error",
    ]
    assert checkins.call_args.kwargs["check_in_id"] == digest(
        [_CRON.removesuffix("-update") + "-validate", name], length=32
    )
    assert events.called


@pytest.mark.parametrize(("name", "quiet"), [("job-r1", True), ("job-r2", False)])
def test_materialized_quiet_validation_failures_sets_first_paging_repass(
    pilot: Pilot,
    telemetry: tuple[Mock, Mock],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    name: str,
    quiet: bool,
) -> None:
    checkins, events = telemetry
    monkeypatch.setattr(
        type(pilot.dataset), "materialized_quiet_validation_failures", 2
    )
    pilot.validate.side_effect = validation.OperationalValidationError("missing data")
    submit = Mock(return_value=True)
    monkeypatch.setattr(kubernetes, "create_job_from_cronjob", submit)
    pilot.sleep.side_effect = None

    with pytest.raises(typer.Exit) as exc:
        pilot.dataset._validate_after_update(name, materialized_job=_job(name))

    assert exc.value.exit_code == 20
    submit.assert_called_once()
    statuses = [call.kwargs["status"] for call in checkins.call_args_list]
    if quiet:
        assert statuses == []
        events.assert_not_called()
        assert any(record.levelno == logging.WARNING for record in caplog.records)
        assert all(record.levelno < logging.ERROR for record in caplog.records)
    else:
        assert statuses == ["in_progress", "error"]
        assert events.called


@pytest.mark.parametrize(
    "reason", ["superseded", "suspended", "submission-error", "budget"]
)
def test_first_validation_failure_pages_without_submitted_repass(
    pilot: Pilot,
    telemetry: tuple[Mock, Mock],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    reason: str,
) -> None:
    checkins, events = telemetry
    failure = validation.OperationalValidationError("missing data")
    pilot.validate.side_effect = failure
    submit = Mock(return_value=reason != "suspended")
    if reason == "submission-error":
        submit.side_effect = RuntimeError("submission failed")
    monkeypatch.setattr(kubernetes, "create_job_from_cronjob", submit)
    backoff = Mock(return_value=reason != "superseded")
    monkeypatch.setattr(pc, "backoff_before_repass", backoff)
    if reason == "budget":
        monkeypatch.setattr(
            kubernetes, "retry_job_name", Mock(return_value=(False, "job-r1"))
        )
    with pytest.raises(typer.Exit) as exc:
        pilot.dataset._validate_after_update("job", materialized_job=_job("job"))
    assert exc.value.exit_code == 20
    assert exc.value.__cause__ is failure
    assert [call.kwargs["status"] for call in checkins.call_args_list] == ["error"]
    assert events.called
    assert any(
        record.levelno == logging.ERROR
        and record.getMessage() == "Operational validation failed for job"
        for record in caplog.records
    )
    if reason in {"superseded", "budget"}:
        submit.assert_not_called()


@pytest.mark.parametrize("mismatch", ["coordinate", "variable"])
@pytest.mark.parametrize(
    ("name", "submitted"), [("job", True), ("job", False), ("job-r1", True)]
)
def test_real_replica_mismatch_alerts_only_without_first_repass(
    pilot: Pilot,
    telemetry: tuple[Mock, Mock],
    monkeypatch: pytest.MonkeyPatch,
    rng: np.random.Generator,
    caplog: pytest.LogCaptureFixture,
    mismatch: str,
    name: str,
    submitted: bool,
) -> None:
    checkins, events = telemetry
    replica, primary = _replica_and_primary(rng)
    if mismatch == "coordinate":
        replica = replica.isel(time=slice(None, -1))
    else:
        replica["temperature"].values[-8:, 0, 0] = 999.0
    primary = primary.rename(time="init_time")
    replica = replica.rename(time="init_time")
    monkeypatch.setattr(
        type(pilot.dataset),
        "_validate_dataset",
        dynamical_dataset.DynamicalDataset._validate_dataset,
    )
    monkeypatch.setattr(type(pilot.dataset), "validators", lambda self: ())
    monkeypatch.setattr(
        validation.CheckExpectedShards,
        "check",
        Mock(return_value=validation.ValidationResult(passed=True, message="ok")),
    )
    monkeypatch.setattr(
        StoreFactory, "replica_stores", Mock(return_value=[MemoryStore()])
    )
    open_dataset = Mock(side_effect=[primary, primary, replica, replica])
    monkeypatch.setattr(validation, "open_flattened_dataset", open_dataset)
    submit = Mock(return_value=submitted)
    monkeypatch.setattr(kubernetes, "create_job_from_cronjob", submit)
    pilot.sleep.side_effect = None

    with pytest.raises(typer.Exit) as exc:
        pilot.dataset._validate_after_update(name, materialized_job=_job(name))

    assert exc.value.exit_code == 20
    assert isinstance(exc.value.__cause__, validation.OperationalValidationError)
    assert "CheckReplicaMatchesPrimary" in str(exc.value.__cause__)
    assert ("coords" if mismatch == "coordinate" else "vars") in str(
        exc.value.__cause__
    )
    assert open_dataset.call_count == 4
    submit.assert_called_once()
    statuses = [call.kwargs["status"] for call in checkins.call_args_list]
    if name == "job" and submitted:
        assert statuses == []
        events.assert_not_called()
        assert all(record.levelno < logging.ERROR for record in caplog.records)
    else:
        assert statuses == (["error"] if name == "job" else ["in_progress", "error"])
        assert events.called


def test_late_file_repass_succeeds_and_chain_stops_at_r16(
    pilot: Pilot, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _job("job")
    pilot.jobs[:] = [first]
    pilot.validate.side_effect = validation.OperationalValidationError("late file")
    pilot.sleep.side_effect = None
    submit = Mock()
    monkeypatch.setattr(kubernetes, "create_job_from_cronjob", submit)
    with pytest.raises(typer.Exit):
        pilot.dataset.update("job")
    submit.assert_called_once_with(
        _CRON, "job-r1", skip_if_next_run_within_deadline=False
    )

    assert first.status is not None
    first.status.conditions = [client.V1JobCondition(type="Failed", status="True")]
    repass = _job("job-r1", "2026-10-26T07:59Z", kind="manual")
    pilot.jobs.append(repass)
    pilot.validate.side_effect = None
    pilot.dataset.update("job-r1")
    assert pilot.validate.call_count == 2
    assert submit.call_count == 1

    assert repass.status is not None
    repass.status.conditions = [client.V1JobCondition(type="Complete", status="True")]
    last = _job("job-r16", "2026-10-26T08:30Z", kind="manual")
    pilot.jobs.append(last)
    pilot.validate.side_effect = validation.OperationalValidationError("still missing")
    pilot.sleep.reset_mock()
    with pytest.raises(typer.Exit) as exc:
        pilot.dataset.update("job-r16")
    assert exc.value.exit_code == 20
    pilot.sleep.assert_not_called()
    assert submit.call_count == 1


@pytest.mark.parametrize("phase", ["after-cas", "validation", "backoff"])
def test_eviction_after_finalize_releases_queue_and_replacement_validates(
    pilot: Pilot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, phase: str
) -> None:
    job = _job("job")
    newer = _job("newer", "2026-10-26T07:54Z")
    pilot.jobs[:] = [job, newer]
    repo = FakeRepo()
    repo.create_branch("_job_job", "snap-initial")
    reset = repo.reset_branch

    def reset_branch(name: str, snapshot: str, from_snapshot_id: str) -> None:
        assert pilot.state(job) == "run"
        reset(name, snapshot, from_snapshot_id)

    monkeypatch.setattr(repo, "reset_branch", reset_branch)
    monkeypatch.setattr(
        StoreFactory, "icechunk_repos", Mock(return_value=[("primary", repo)])
    )
    monkeypatch.setattr(pc.template_utils, "write_metadata", Mock())
    monkeypatch.setattr(pc, "copy_zarr_metadata", Mock())

    def evict(*args: object, **kwargs: object) -> None:
        assert pilot.state(job) == "finalized"
        raise KeyboardInterrupt("pod evicted")

    def finalize(**kwargs: object) -> None:
        assert job.metadata is not None
        assert kwargs["job_uid"] == job.metadata.uid
        pc.finalize(
            pilot.dataset.store_factory,
            all_jobs=[],
            merged_results={},
            reformat_job_name="job",
            branch_name="_job_job",
            template_ds=xr.DataTree(),
            tmp_store=tmp_path,
            setup_info={"repo_snapshots": {"primary": "snap-initial"}},
            workers_total=3,
            update_template_with_results=False,
            consolidated=True,
            job_uid=job.metadata.uid,
        )

    pilot.process.side_effect = finalize
    if phase == "after-cas":
        monkeypatch.setattr(repo, "delete_branch", evict)
    elif phase == "validation":
        pilot.validate.side_effect = evict
    else:
        pilot.validate.side_effect = validation.OperationalValidationError("late file")
        pilot.sleep.side_effect = evict
    pilot.write(job, "run")
    pilot.dataset.store_factory.write_coordination_file(
        "job", "setup/ready.json", b"ready"
    )
    pilot.dataset.store_factory.write_coordination_file(
        "job", "results/worker-0.json", b"data"
    )
    with pytest.raises(KeyboardInterrupt, match="pod evicted"):
        pilot.dataset.update("job", worker_index=2, workers_total=3)

    assert len(repo.reset_calls) == 1
    assert pilot.state(job) == "finalized"
    assert not kubernetes.job_is_terminal(job)
    assert pilot.prepare(newer)
    pilot.compute.reset_mock()
    pilot.process.reset_mock()
    pilot.validate.reset_mock(side_effect=True)
    pilot.dataset.update("job", worker_index=2, workers_total=3)
    pilot.compute.assert_not_called()
    pilot.process.assert_not_called()
    pilot.validate.assert_called_once()
    if phase != "after-cas":
        assert (
            pilot.dataset.store_factory.read_all_coordination_files("job", "setup")
            == []
        )
        assert (
            pilot.dataset.store_factory.read_all_coordination_files("job", "results")
            == []
        )


def test_highest_index_with_zero_work_finalizes_and_validates(
    pilot: Pilot, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = _job("job")
    pilot.jobs[:] = [job]
    pilot.write(job, "run")
    region_job = Mock()
    tree = xr.DataTree()
    region_job.update_template_with_results.return_value = tree
    pilot.compute.return_value = ([region_job], tree)
    monkeypatch.setattr(
        NoaaHrrrForecast48HourDataset,
        "_process_region_jobs",
        dynamical_dataset.DynamicalDataset._process_region_jobs,
    )
    repo = FakeRepo()
    repo.create_branch("_job_job", "snap-initial")
    monkeypatch.setattr(
        StoreFactory, "icechunk_repos", Mock(return_value=[("primary", repo)])
    )
    monkeypatch.setattr(
        pc,
        "parallel_setup",
        Mock(return_value={"repo_snapshots": {"primary": "snap-initial"}}),
    )
    monkeypatch.setattr(pc, "collect_results", Mock(return_value={}))
    monkeypatch.setattr(pc.template_utils, "write_metadata", Mock())
    monkeypatch.setattr(pc.template_utils, "assert_no_append_dim_retraction", Mock())
    monkeypatch.setattr(StoreFactory, "open_primary_datatree", Mock(return_value=tree))
    monkeypatch.setattr(pc, "copy_zarr_metadata", Mock())
    process_worker = Mock(side_effect=AssertionError("highest index has no work"))
    monkeypatch.setattr(
        pilot.dataset.region_job_class, "process_worker_jobs", process_worker
    )

    pilot.dataset.update("job", worker_index=2, workers_total=3)

    process_worker.assert_not_called()
    region_job.update_template_with_results.assert_called_once_with({})
    assert pilot.state(job) == "finalized"
    pilot.validate.assert_called_once()
    assert (
        pilot.dataset.store_factory.read_all_coordination_files("job", "results") == []
    )


def test_next_fire_queues_behind_repass_and_publishes_new_unit(
    pilot: Pilot, monkeypatch: pytest.MonkeyPatch
) -> None:
    repass = _job("job-r1", "2026-10-26T13:50Z", kind="manual")
    scheduled = _job("scheduled", "2026-10-26T13:53Z")
    pilot.jobs[:] = [repass, scheduled]
    pilot.write(repass, "run")
    published: list[str] = []
    currency = Mock(side_effect=AssertionError("no recent trigger: cannot skip"))
    monkeypatch.setattr(
        NoaaHrrrForecast48HourDataset, "_current_data_is_published", currency
    )

    def finish_repass(seconds: int) -> None:
        assert seconds == 30
        pilot.compute.assert_not_called()
        assert pilot.state(scheduled) == "run"
        published.append("06Z")
        pilot.write(repass, "finalized")

    def compute(*args: object, **kwargs: object) -> tuple[list[object], xr.DataTree]:
        assert published == ["06Z"]
        return [], xr.DataTree()

    pilot.sleep.side_effect = finish_repass
    pilot.compute.side_effect = compute
    pilot.process.side_effect = lambda **kwargs: published.append("12Z")
    pilot.dataset.update("scheduled")

    assert published == ["06Z", "12Z"]
    pilot.validate.assert_called_once()
    pilot.sleep.assert_called_once_with(30)


def test_persistent_failure_submits_each_repass_through_r16(
    pilot: Pilot, monkeypatch: pytest.MonkeyPatch
) -> None:
    pilot.validate.side_effect = validation.OperationalValidationError("still missing")
    pilot.sleep.side_effect = None
    submit = Mock()
    monkeypatch.setattr(kubernetes, "create_job_from_cronjob", submit)
    for retry in range(17):
        name = f"job-r{retry}" if retry else "job"
        job = _job(name, f"2026-10-26T08:{retry:02d}Z", kind="manual")
        pilot.jobs.append(job)
        with pytest.raises(typer.Exit) as exc:
            pilot.dataset.update(name)
        assert exc.value.exit_code == 20
        assert job.status is not None
        job.status.conditions = [client.V1JobCondition(type="Failed", status="True")]

    assert [call.args[1] for call in submit.call_args_list] == [
        f"job-r{retry}" for retry in range(1, 17)
    ]
    assert pilot.sleep.call_count == 2 * (5 + 10 + 20 + 13 * 30)


@pytest.mark.parametrize("state", [None, "skip", "finalized"])
def test_backoff_does_not_yield_to_undecided_or_nonwriting_newer_jobs(
    pilot: Pilot, state: pc.JobState | None
) -> None:
    current, newer = _job("a"), _job("b")
    pilot.jobs[:] = [current, newer]
    if state is not None:
        pilot.write(newer, state)
    pilot.sleep.side_effect = None
    assert pc.backoff_before_repass(pilot.dataset.store_factory, _CRON, current, 1)
    assert pilot.sleep.call_count == 10


def test_final_backoff_check_prevents_repass_submission(
    pilot: Pilot, monkeypatch: pytest.MonkeyPatch
) -> None:
    current, newer = _job("a"), _job("b", kind="trigger")
    pilot.jobs[:] = [current, newer]
    pilot.validate.side_effect = validation.OperationalValidationError("late file")
    submit = Mock()
    monkeypatch.setattr(kubernetes, "create_job_from_cronjob", submit)
    ticks = 0

    def advance(seconds: int) -> None:
        nonlocal ticks
        ticks += 1
        if ticks == 10:
            pilot.write(newer, "run")

    pilot.sleep.side_effect = advance
    with pytest.raises(typer.Exit) as exc:
        pilot.dataset._validate_after_update("a", materialized_job=current)
    assert exc.value.exit_code == 20
    assert ticks == 10
    submit.assert_not_called()


def test_replacement_pod_zero_reuses_run_when_trigger_appears_after_decision(
    pilot: Pilot, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = _job("scheduled")
    pilot.jobs[:] = [job]
    assert pilot.prepare(job)
    trigger = _job("trigger", "2026-10-26T07:00Z", kind="trigger", terminal="Complete")
    pilot.jobs.append(trigger)
    currency = Mock(return_value=True)
    monkeypatch.setattr(
        NoaaHrrrForecast48HourDataset, "_current_data_is_published", currency
    )

    assert pilot.prepare(job)
    assert pilot.prepare(job, is_first=False)
    assert pilot.state(job) == "run"
    currency.assert_not_called()
    pilot.sleep.assert_not_called()


def test_pod_0_resolves_the_source_snapshot_once_for_every_pod(
    pilot: Pilot, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A source that changes between any two lookups
    resolve = Mock(side_effect=["first", "second"])
    monkeypatch.setattr(
        pilot.dataset.region_job_class, "resolve_source_snapshot", resolve
    )
    job = _job("job", "2026-10-01T08:50Z")
    pilot.jobs[:] = [job]

    def pod_0_records_its_decision(_seconds: float) -> None:
        pilot.dataset.update("job", worker_index=0, workers_total=3)

    # Pod 1 starts first, and waits for pod 0 rather than resolving a snapshot itself
    pilot.sleep.side_effect = pod_0_records_its_decision
    pilot.dataset.update("job", worker_index=1, workers_total=3)
    pilot.sleep.assert_called_once()
    replacement_pods = [0, 1]
    for worker_index in replacement_pods:
        pilot.dataset.update("job", worker_index=worker_index, workers_total=3)

    resolve.assert_called_once_with(pd.Timestamp("2026-10-01T08:50"))
    used = [call.kwargs["source_snapshot_id"] for call in pilot.compute.mock_calls]
    assert used == ["first"] * 4


def test_overlapping_pod_0s_agree_on_one_source_snapshot(
    pilot: Pilot, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = _job("job")
    pilot.jobs[:] = [job]

    def resolve_while_another_pod_0_decides(_time: pd.Timestamp) -> str:
        resolve.side_effect = ["second pod"]
        pilot.dataset.update("job", worker_index=0, workers_total=3)
        pilot.dataset.update("job", worker_index=1, workers_total=3)
        return "first pod"

    resolve = Mock(side_effect=resolve_while_another_pod_0_decides)
    monkeypatch.setattr(
        pilot.dataset.region_job_class, "resolve_source_snapshot", resolve
    )
    pilot.dataset.update("job", worker_index=0, workers_total=3)
    pilot.dataset.update("job", worker_index=2, workers_total=3)

    used = [call.kwargs["source_snapshot_id"] for call in pilot.compute.mock_calls]
    assert used == ["second pod"] * 4


def test_pod_0_replaced_before_recording_run_reuses_the_chosen_snapshot(
    pilot: Pilot, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        pilot.dataset.region_job_class,
        "resolve_source_snapshot",
        Mock(side_effect=["chosen", "later"]),
    )
    pilot.jobs[:] = [_job("job")]
    with monkeypatch.context() as context:
        context.setattr(pc, "write_job_state", Mock(side_effect=OSError("pod died")))
        with pytest.raises(OSError, match="pod died"):
            pilot.dataset.update("job")
    pilot.dataset.update("job")
    assert pilot.compute.call_args.kwargs["source_snapshot_id"] == "chosen"


def test_workers_without_shared_job_state_cannot_resolve_a_source_snapshot(
    pilot: Pilot, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Config, "env", Env.test)
    monkeypatch.setattr(
        pilot.dataset.region_job_class,
        "resolve_source_snapshot",
        Mock(return_value="snapshot"),
    )
    with pytest.raises(AssertionError, match="concurrency_policy Allow"):
        pilot.dataset.update("job", worker_index=0, workers_total=2)
    pilot.dataset.update("job")
    assert pilot.compute.call_args.kwargs["source_snapshot_id"] == "snapshot"


def test_source_snapshot_of_another_job_uid_is_not_reused(
    pilot: Pilot, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        pilot.dataset.region_job_class,
        "resolve_source_snapshot",
        Mock(return_value="current"),
    )
    job = _job("job")
    pilot.jobs[:] = [job]
    pc.write_job_state(pilot.dataset.store_factory, "job", "stale-uid", "run", "stale")
    pc.choose_source_snapshot(pilot.dataset.store_factory, "job", "stale-uid", "stale")
    pilot.dataset.update("job")
    assert pilot.compute.call_args.kwargs["source_snapshot_id"] == "current"


@pytest.mark.parametrize("policy", ["Replace", "Forbid"])
def test_non_allow_update_keeps_immediate_single_retry(
    pilot: Pilot, monkeypatch: pytest.MonkeyPatch, policy: str
) -> None:
    cron = pilot.dataset._operational_cron_job(kubernetes.ReformatCronJob).model_copy(
        update={"concurrency_policy": policy, "active_deadline": None}
    )
    monkeypatch.setattr(
        NoaaHrrrForecast48HourDataset,
        "operational_kubernetes_resources",
        lambda self, image_tag: [cron],
    )
    unexpected = AssertionError("legacy update entered materialized coordination")
    pilot.api.list_namespaced_job.side_effect = unexpected
    pilot.api.read_namespaced_job.side_effect = unexpected
    monkeypatch.setattr(pc, "read_job_state", Mock(side_effect=unexpected))
    monkeypatch.setattr(pc, "write_job_state", Mock(side_effect=unexpected))
    cleanup = Mock(side_effect=unexpected)
    monkeypatch.setattr(StoreFactory, "clear_expired_job_states", cleanup)
    pilot.validate.side_effect = validation.OperationalValidationError("missing data")
    submit = Mock()
    monkeypatch.setattr(kubernetes, "create_job_from_cronjob", submit)

    for name in ("job", "job-r1"):
        with pytest.raises(typer.Exit) as exc:
            pilot.dataset.update(name)
        assert exc.value.exit_code == 20

    submit.assert_called_once_with(
        _CRON, "job-r1", skip_if_next_run_within_deadline=True
    )
    pilot.api.list_namespaced_job.assert_not_called()
    pilot.api.read_namespaced_job.assert_not_called()
    pilot.sleep.assert_not_called()
    cleanup.assert_not_called()


def test_nonzero_index_waits_for_writing_predecessor_before_computing(
    pilot: Pilot,
) -> None:
    older, current = _job("a"), _job("b")
    pilot.jobs[:] = [older, current]
    pilot.write(older, "run")
    pilot.write(current, "run")
    published = xr.Dataset(coords={"init_time": pd.to_datetime(["2026-10-26T06:00"])})

    def finalize_older(seconds: int) -> None:
        nonlocal published
        assert seconds == 30
        pilot.compute.assert_not_called()
        assert pilot.state(older) == "run"
        pilot.write(older, "finalized")
        published = xr.Dataset(
            coords={"init_time": pd.to_datetime(["2026-10-26T12:00"])}
        )

    def compute(*args: object, **kwargs: object) -> tuple[list[object], xr.DataTree]:
        assert pilot.state(older) == "finalized"
        assert pd.Timestamp(published.init_time.values[0]) == pd.Timestamp(
            "2026-10-26T12:00"
        )
        return [], xr.DataTree(published)

    pilot.sleep.side_effect = finalize_older
    pilot.compute.side_effect = compute
    pilot.dataset.update("b", worker_index=2, workers_total=3)
    pilot.sleep.assert_called_once_with(30)
    pilot.compute.assert_called_once()
    pilot.validate.assert_called_once()


def test_backoff_error_is_not_logged_as_submission_failure(
    pilot: Pilot,
    telemetry: tuple[Mock, Mock],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    checkins, events = telemetry
    job = _job("job")
    pilot.jobs[:] = [job]
    pilot.validate.side_effect = validation.OperationalValidationError("missing data")
    interrupted = RuntimeError("Job listing failed during backoff")
    monkeypatch.setattr(pc, "backoff_before_repass", Mock(side_effect=interrupted))
    submit = Mock()
    monkeypatch.setattr(kubernetes, "create_job_from_cronjob", submit)

    with pytest.raises(RuntimeError, match="Job listing failed during backoff"):
        pilot.dataset.update("job")

    submit.assert_not_called()
    assert "Operational validation failed for job" in caplog.text
    assert "Could not submit" not in caplog.text
    assert [
        call.kwargs["status"]
        for call in checkins.call_args_list
        if call.kwargs["monitor_slug"].endswith("-validate")
    ] == ["error"]
    assert events.called


def test_finalized_marker_requires_temporary_branch(
    pilot: Pilot, tmp_path: Path
) -> None:
    with pytest.raises(AssertionError):
        pc.finalize(
            pilot.dataset.store_factory,
            all_jobs=[],
            merged_results={},
            reformat_job_name="job",
            branch_name="main",
            template_ds=xr.DataTree(),
            tmp_store=tmp_path,
            setup_info={},
            workers_total=1,
            update_template_with_results=False,
            consolidated=True,
            job_uid="uid-job",
        )


def test_hrrr_job_reference_keeps_all_indices_and_replacements_on_same_window(
    pilot: Pilot, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = _job("queued", "2026-10-26T13:53Z")
    pilot.jobs[:] = [job]
    pilot.write(job, "run")
    monkeypatch.setattr(
        NoaaHrrrForecast48HourDataset,
        "_operational_update_jobs",
        dynamical_dataset.DynamicalDataset._operational_update_jobs,
    )
    monkeypatch.setattr(
        xr,
        "open_zarr",
        Mock(
            return_value=xr.Dataset(
                coords={"init_time": pd.date_range("2026-10-26", periods=2, freq="6h")}
            )
        ),
    )
    now = pd.Timestamp("2026-10-26T17:59:50")
    monkeypatch.setattr(pd.Timestamp, "now", lambda *args, **kwargs: now)
    for index, instant in [
        (0, "2026-10-26T17:59:50"),
        (1, "2026-10-26T18:00:10"),
        (0, "2026-10-26T19:00"),
    ]:
        now = pd.Timestamp(instant)
        pilot.dataset.update("queued", worker_index=index, workers_total=2)

    calls = pilot.process.call_args_list
    jobs = [call.kwargs["all_jobs"] for call in calls]
    templates = [call.kwargs["template_ds"] for call in calls]
    expected = [
        (pd.Timestamp("2026-10-26T06:00"),),
        (pd.Timestamp("2026-10-26T12:00"),),
    ]
    assert [_job_positions(batch) for batch in jobs] == [expected] * 3
    assert all(
        dict(template.sizes) == dict(templates[0].sizes) for template in templates
    )
    assert all(
        template.init_time.equals(templates[0].init_time) for template in templates
    )
    assert pd.Timestamp(templates[0].init_time.values[-1]) == pd.Timestamp(
        "2026-10-26T12:00"
    )
    assigned = [
        _job_positions(
            get_worker_jobs(
                jobs[index],
                index,
                2,
                worker_assignment=pilot.dataset.region_job_class.worker_assignment,
            )
        )
        for index in (0, 1)
    ]
    assert set(assigned[0]).isdisjoint(assigned[1])
    assert set(assigned[0]) | set(assigned[1]) == set(expected)
    assert (pd.Timestamp("2026-10-26T12:00"),) in assigned[1]
    pilot.sleep.assert_not_called()


def test_newly_created_job_without_status_is_writing(pilot: Pilot) -> None:
    job = _job("newborn")
    job.status = None
    assert pc.job_is_writing(pilot.dataset.store_factory, job)


@pytest.mark.parametrize(
    ("name", "created", "expected"),
    [
        ("job", "2026-10-26T15:53+02:00", "2026-10-26T13:53"),
        ("job-r1", "2026-10-26T16:02+02:00", "2026-10-26T14:02"),
    ],
)
def test_update_forwards_current_jobs_utc_creation_time_only_to_planning(
    pilot: Pilot,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    name: str,
    created: str,
    expected: str,
) -> None:
    current = _job(
        name, created, kind="manual" if name.endswith("-r1") else "scheduled"
    )
    pilot.jobs[:] = [current]
    if name.endswith("-r1"):
        pilot.jobs.insert(0, _job("job", "2026-10-26T13:53Z", terminal="Failed"))
    wall_clock = pd.Timestamp("2026-10-26T18:00:10")
    monkeypatch.setattr(pd.Timestamp, "now", lambda *args, **kwargs: wall_clock)

    def check_current_clock(*args: object, **kwargs: object) -> None:
        assert pd.Timestamp.now() == wall_clock

    pilot.process.side_effect = check_current_clock
    pilot.validate.side_effect = check_current_clock
    pilot.dataset.update(name)

    pilot.compute.assert_called_once_with(
        name,
        tmp_path,
        job_fire_time=None,
        job_reference_time=pd.Timestamp(expected),
        source_snapshot_id=None,
    )
    pilot.api.read_namespaced_job.assert_called_once_with(name, "pilot")
    pilot.process.assert_called_once()
    pilot.validate.assert_called_once()
    pilot.sleep.assert_not_called()


def test_materialized_planning_rejects_missing_reference_time(
    pilot: Pilot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        NoaaHrrrForecast48HourDataset,
        "_operational_update_jobs",
        dynamical_dataset.DynamicalDataset._operational_update_jobs,
    )
    with pytest.raises(
        AssertionError, match="Materialized updates require job_reference_time"
    ):
        pilot.dataset._operational_update_jobs("local", tmp_path)
    pilot.process.assert_not_called()
    pilot.validate.assert_not_called()


@pytest.mark.parametrize("environment", [Env.test, Env.prod])
def test_local_and_non_allow_entrypoints_capture_one_utc_reference(
    pilot: Pilot,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    environment: Env,
) -> None:
    monkeypatch.setattr(Config, "env", environment)
    if environment == Env.prod:
        cron = pilot.dataset._operational_cron_job(
            kubernetes.ReformatCronJob
        ).model_copy(update={"concurrency_policy": "Replace", "active_deadline": None})
        monkeypatch.setattr(
            NoaaHrrrForecast48HourDataset,
            "operational_kubernetes_resources",
            lambda self, image_tag: [cron],
        )
    reference = pd.Timestamp("2026-10-26T13:53Z")
    clock = Mock(return_value=reference)
    monkeypatch.setattr(pd.Timestamp, "now", clock)
    pilot.dataset.update("local")
    utc_captures = [
        call for call in clock.call_args_list if call.kwargs == {"tz": "UTC"}
    ]
    assert len(utc_captures) == 1
    assert utc_captures[0].args == ()
    pilot.compute.assert_called_once_with(
        "local",
        tmp_path,
        job_fire_time=None,
        job_reference_time=reference.tz_localize(None),
        source_snapshot_id=None,
    )
    pilot.api.read_namespaced_job.assert_not_called()
    pilot.api.list_namespaced_job.assert_not_called()
    pilot.process.assert_called_once()
    pilot.validate.assert_called_once()
