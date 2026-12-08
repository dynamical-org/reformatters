from collections.abc import Sequence
from pathlib import Path
from unittest.mock import Mock

import icechunk
import pandas as pd
import pytest
import typer
import zarr
from zarr.storage import MemoryStore

from reformatters.common import kubernetes, validation
from reformatters.common.storage import StoreFactory
from reformatters.google.weathernext3.forecast_virtual.dynamical_dataset import (
    GoogleWeathernext3ForecastVirtualDataset,
)
from reformatters.google.weathernext3.forecast_virtual.region_job import (
    OPERATIONAL_SOURCE_LANDING_DELAY,
    GoogleWeathernext3ForecastVirtualRegionJob,
)
from tests.google.weathernext3.forecast_virtual.datasets_test import DATASETS


@pytest.mark.parametrize("dataset", DATASETS, ids=lambda ds: ds.dataset_id)
@pytest.mark.parametrize("minutes_after_fire", [0, 15, 30])
def test_update_reserves_time_for_inline_validation(
    dataset: GoogleWeathernext3ForecastVirtualDataset,
    minutes_after_fire: int,
) -> None:
    (update,) = dataset.operational_kubernetes_resources("test")
    fire = update.previous_fire_time(pd.Timestamp("2026-10-05T12:59:00"))
    now = fire + pd.Timedelta(minutes=minutes_after_fire)
    interval = dataset.region_job_class.init_frequency
    assert dataset._virtual_poll_deadline(now) == fire + interval + pd.Timedelta(
        minutes=1, seconds=16
    )
    schedule, grace, deadline = {
        "google-weathernext3-forecast-48-hour-0-1-degree-virtual": (
            "16 * * * *",
            "4m28s",
            "1h5m44s",
        ),
        "google-weathernext3-forecast-48-hour-0-05-degree-virtual": (
            "16 * * * *",
            "3m19s",
            "1h4m35s",
        ),
        "google-weathernext3-forecast-15-day-0-1-degree-virtual": (
            "33 0,6,12,18 * * *",
            "4m23s",
            "6h5m39s",
        ),
        "google-weathernext3-forecast-15-day-0-05-degree-virtual": (
            "33 0,6,12,18 * * *",
            "3m22s",
            "6h4m38s",
        ),
    }[dataset.dataset_id]
    assert update.schedule == schedule
    (completeness,) = [
        check
        for check in dataset.validators()
        if isinstance(check, validation.CheckVirtualManifestCompleteness)
    ]
    assert completeness.min_present_fraction == (
        (0.0, 0.0, 1.0) if dataset.template_config.horizon_hours == 48 else (1.0,)
    )
    assert any(
        isinstance(check, validation.CheckVirtualCellCompleteness)
        for check in dataset.validators()
    )
    assert not update.suspend
    assert update.concurrency_policy == "Allow"
    expected_deadline = pd.Timedelta(deadline)
    assert update.active_deadline == update.pod_active_deadline == expected_deadline
    assert dataset.virtual_poll_deadline_grace == pd.Timedelta(grace)
    job = update.as_kubernetes_object()["spec"]["jobTemplate"]["spec"]
    assert (
        job["activeDeadlineSeconds"]
        == job["template"]["spec"]["activeDeadlineSeconds"]
        == expected_deadline.total_seconds()
    )


@pytest.mark.parametrize("dataset", DATASETS, ids=lambda ds: ds.dataset_id)
@pytest.mark.parametrize("validation_fails", [False, True])
@pytest.mark.parametrize("validation_minutes_after_fire", [30, 65])
def test_inline_validation_does_not_move_tip(
    dataset: GoogleWeathernext3ForecastVirtualDataset,
    validation_fails: bool,
    validation_minutes_after_fire: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (update,) = dataset.operational_kubernetes_resources("test")
    fire = update.previous_fire_time(pd.Timestamp("2026-10-05T12:59:00"))
    clock = [fire + pd.Timedelta(minutes=1)]
    monkeypatch.setattr(
        pd.Timestamp, "now", classmethod(lambda cls, *args, **kwargs: clock[0])
    )
    repo = icechunk.Repository.create(icechunk.in_memory_storage())
    monkeypatch.setattr(
        StoreFactory,
        "primary_store",
        Mock(side_effect=lambda **_: repo.readonly_session("main").store),
    )
    monkeypatch.setattr(type(dataset), "_tmp_store", Mock(return_value=tmp_path))
    monkeypatch.setattr(type(dataset), "_assert_no_structural_drift", Mock())
    snapshot_ids: list[str] = []

    def publish(
        all_jobs: Sequence[GoogleWeathernext3ForecastVirtualRegionJob],
        worker_index: int,
        workers_total: int,
        *,
        poll_deadline: pd.Timestamp,
    ) -> None:
        (job,) = all_jobs
        session = repo.writable_session("main")
        group = zarr.open_group(session.store, mode="w")
        group.attrs["test_publication"] = job.reformat_job_name
        snapshot_ids.append(session.commit("published"))
        clock[0] = fire + pd.Timedelta(minutes=validation_minutes_after_fire)

    monkeypatch.setattr(
        type(dataset), "_run_virtual_operational_update", Mock(side_effect=publish)
    )
    checks = Mock(
        side_effect=validation.OperationalValidationError("corrupt p90")
        if validation_fails
        else None
    )
    monkeypatch.setattr(validation, "validate_dataset", checks)

    if validation_fails:
        with pytest.raises(typer.Exit) as exc:
            dataset.update("wn3-inline-test")
        assert exc.value.exit_code == kubernetes.VALIDATION_FAILURE_EXIT_CODE
    else:
        dataset.update("wn3-inline-test")

    checks.assert_called_once()
    checked_job = checks.call_args.kwargs["region_job"]
    assert isinstance(checked_job, GoogleWeathernext3ForecastVirtualRegionJob)
    assert snapshot_ids == [repo.lookup_branch("main")]


@pytest.mark.parametrize(
    ("dataset", "hour"),
    [
        pytest.param(dataset, hour, id=f"{dataset.dataset_id}-{hour:02}")
        for dataset in DATASETS
        for hour in range(24)
        if dataset.template_config.horizon_hours == 48 or hour % 6 == 0
    ],
)
def test_scheduled_window_selects_arriving_init_and_keeps_overlap(
    dataset: GoogleWeathernext3ForecastVirtualDataset, hour: int
) -> None:
    config = dataset.template_config
    anchor = pd.Timestamp("2026-10-28") + pd.Timedelta(hours=hour)
    (cron,) = dataset.operational_kubernetes_resources("test")
    first_arrival = pd.Timedelta(
        {
            "google-weathernext3-forecast-48-hour-0-1-degree-virtual": "6h19m50.616s",
            "google-weathernext3-forecast-48-hour-0-05-degree-virtual": "6h20m5.028s",
            "google-weathernext3-forecast-15-day-0-1-degree-virtual": "6h48m17.086s",
            "google-weathernext3-forecast-15-day-0-05-degree-virtual": "6h48m48.705s",
        }[dataset.dataset_id]
    )
    fire = cron.previous_fire_time(anchor + first_arrival)
    successor = cron.next_fire_time(fire)
    assert successor - fire == config.append_dim_frequency
    for selected_fire in (fire, successor):
        jobs, template = dataset.region_job_class.operational_update_jobs(
            MemoryStore(),
            Path("unused"),
            config.get_template,
            "init_time",
            config.data_vars[:1],
            "window-test",
            selected_fire,
        )
        (job,) = jobs
        inits = template.to_dataset().get_index("init_time")[job.region]
        assert anchor in inits
        assert anchor - config.append_dim_frequency in inits
        assert inits[-1] == anchor + (selected_fire - fire)
    assert fire - anchor >= OPERATIONAL_SOURCE_LANDING_DELAY
