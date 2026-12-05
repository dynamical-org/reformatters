from datetime import timedelta
from pathlib import Path
from unittest.mock import Mock

import icechunk
import pandas as pd
import pytest
import xarray as xr
from kubernetes import client
from zarr.storage import MemoryStore

from reformatters.__main__ import DYNAMICAL_DATASETS
from reformatters.common import validation
from reformatters.common.kubernetes import create_job_from_cronjob
from reformatters.common.storage import DatasetFormat, StorageConfig
from reformatters.common.types import DatetimeLike
from reformatters.common.virtual_region_job import VirtualRegionJob
from reformatters.noaa.refs.forecast_3_hourly_virtual.dynamical_dataset import (
    NoaaRefsForecast3HourlyVirtualDataset,
)
from reformatters.noaa.refs.forecast_hourly_virtual.dynamical_dataset import (
    NoaaRefsForecastHourlyVirtualDataset,
)
from reformatters.noaa.rrfs.forecast_18_hour_virtual.dynamical_dataset import (
    NoaaRrfsForecast18HourVirtualDataset,
)
from reformatters.noaa.rrfs.forecast_84_hour_virtual.dynamical_dataset import (
    NoaaRrfsForecast84HourVirtualDataset,
)
from reformatters.noaa.rrfs.forecast_sub_hourly_virtual.dynamical_dataset import (
    NoaaRrfsForecastSubHourlyVirtualDataset,
)
from reformatters.noaa.rrfs_ens.forecast_virtual.dynamical_dataset import (
    NoaaRrfsEnsForecastVirtualDataset,
)

type DatasetClass = type[
    NoaaRrfsForecast84HourVirtualDataset
    | NoaaRrfsForecast18HourVirtualDataset
    | NoaaRrfsForecastSubHourlyVirtualDataset
    | NoaaRrfsEnsForecastVirtualDataset
    | NoaaRefsForecastHourlyVirtualDataset
    | NoaaRefsForecast3HourlyVirtualDataset
]

CLASSES = (
    NoaaRrfsForecast84HourVirtualDataset,
    NoaaRrfsForecast18HourVirtualDataset,
    NoaaRrfsForecastSubHourlyVirtualDataset,
    NoaaRrfsEnsForecastVirtualDataset,
)


@pytest.mark.parametrize("cls", CLASSES)
def test_operational_jobs_are_enabled_and_use_the_source_container(
    cls: DatasetClass, tmp_path: Path
) -> None:
    dataset = cls(
        primary_storage_config=StorageConfig(
            base_path=str(tmp_path), format=DatasetFormat.ICECHUNK
        )
    )
    jobs = dataset.operational_kubernetes_resources("test")
    assert len(jobs) == 1
    assert all(not job.suspend for job in jobs)
    assert all(job.dataset_id == dataset.dataset_id for job in jobs)
    assert all(job.as_kubernetes_object()["spec"]["suspend"] is False for job in jobs)
    assert dataset.icechunk_virtual_config is not None
    assert (
        dataset.icechunk_virtual_config.containers[0].url_prefix
        == "s3://noaa-rrfs-ops-pds/"
    )


@pytest.mark.parametrize(
    ("cls", "offset", "duration", "grace", "schedule", "cutoff", "max_delay"),
    [
        (
            NoaaRrfsForecast84HourVirtualDataset,
            57,
            timedelta(hours=6, minutes=6, seconds=16),
            timedelta(minutes=4, seconds=29),
            "57 0,6,12,18 * * *",
            timedelta(hours=6, minutes=58, seconds=47),
            timedelta(minutes=133),
        ),
        (
            NoaaRrfsForecast18HourVirtualDataset,
            56,
            timedelta(hours=3, minutes=5, seconds=20),
            timedelta(minutes=4, seconds=4),
            "56 0,3,6,9,12,15,18,21 * * *",
            timedelta(hours=3, minutes=57, seconds=16),
            timedelta(minutes=133),
        ),
        (
            NoaaRrfsForecastSubHourlyVirtualDataset,
            73,
            timedelta(hours=1, minutes=2, seconds=57),
            timedelta(minutes=1, seconds=41),
            "13 * * * *",
            timedelta(hours=2, minutes=14, seconds=16),
            timedelta(minutes=138),
        ),
        (
            NoaaRrfsEnsForecastVirtualDataset,
            56,
            timedelta(hours=6, minutes=5, seconds=47),
            timedelta(minutes=4, seconds=31),
            "56 0,6,12,18 * * *",
            timedelta(hours=6, minutes=57, seconds=16),
            timedelta(minutes=127),
        ),
    ],
)
def test_poll_deadline_update_schedule_and_decode_health(
    cls: DatasetClass,
    offset: int,
    duration: timedelta,
    grace: timedelta,
    schedule: str,
    cutoff: timedelta,
    max_delay: timedelta,
    tmp_path: Path,
) -> None:
    dataset = cls(
        primary_storage_config=StorageConfig(
            base_path=str(tmp_path), format=DatasetFormat.ICECHUNK
        )
    )
    (update,) = dataset.operational_kubernetes_resources("test")
    assert update.schedule == schedule
    assert dataset.update_offset_minutes == offset
    assert dataset.update_deadline == duration
    spec = update.as_kubernetes_object()["spec"]
    assert spec["concurrencyPolicy"] == "Allow"
    job = spec["jobTemplate"]["spec"]
    pod = job["template"]["spec"]
    assert (
        job["activeDeadlineSeconds"]
        == pod["activeDeadlineSeconds"]
        == int(duration.total_seconds())
    )
    assert update.cpu == "1.5"
    assert update.memory == "3.7G"
    init = pd.Timestamp("2026-10-02T00")
    fire = init + pd.Timedelta(minutes=dataset.update_offset_minutes)
    end = fire + dataset.update_deadline
    assert update.previous_fire_time(fire) == fire
    assert update.pod_active_deadline == duration
    poll_end = init + cutoff
    assert dataset.virtual_poll_deadline_grace == grace
    assert dataset._virtual_poll_deadline(fire) == end - grace == poll_end
    termination_end = end + pd.Timedelta(seconds=pod["terminationGracePeriodSeconds"])
    assert (
        update.next_fire_time(fire)
        == fire + dataset.template_config.append_dim_frequency
    )
    gap = update.next_fire_time(fire) - termination_end
    assert gap == (
        dataset.template_config.append_dim_frequency
        - duration
        - pd.Timedelta(seconds=30)
    )
    assert gap < pd.Timedelta(0)
    validators = dataset.validators()
    assert len(validators) == 4
    checks = {type(check): check for check in validators}
    assert checks.keys() == {
        validation.CheckCurrentData,
        validation.CheckVirtualManifestCompleteness,
        validation.CheckVirtualDecodeHealth,
        validation.CheckVirtualCellCompleteness,
    }
    current = checks[validation.CheckCurrentData]
    assert isinstance(current, validation.CheckCurrentData)
    assert current.max_delay == max_delay
    completeness = checks[validation.CheckVirtualManifestCompleteness]
    assert isinstance(completeness, validation.CheckVirtualManifestCompleteness)
    assert completeness.min_present_fraction == (
        (6 / 18, 1.0) if cls is NoaaRrfsForecastSubHourlyVirtualDataset else (1.0,)
    )
    decode = checks[validation.CheckVirtualDecodeHealth]
    assert isinstance(decode, validation.CheckVirtualDecodeHealth)
    assert decode.max_workers == 2
    assert decode.allow_all_nan_vars == (
        ("new_snow_density_surface",)
        if cls
        in {NoaaRrfsForecast18HourVirtualDataset, NoaaRrfsForecast84HourVirtualDataset}
        else ()
    )


@pytest.mark.parametrize(
    "cls",
    [
        *CLASSES,
        NoaaRefsForecastHourlyVirtualDataset,
        NoaaRefsForecast3HourlyVirtualDataset,
    ],
)
@pytest.mark.parametrize("across_midnight", [False, True])
def test_consecutive_fires_keep_init_selection_and_restart_cutoff(
    cls: DatasetClass,
    across_midnight: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = cls(
        primary_storage_config=StorageConfig(
            base_path=str(tmp_path), format=DatasetFormat.ICECHUNK
        )
    )
    (update,) = dataset.operational_kubernetes_resources("test")
    cadence = dataset.template_config.append_dim_frequency
    init = pd.Timestamp("2026-10-11")
    if across_midnight:
        init += pd.Timedelta("24h") - cadence

    def get_template(self: object, end: DatetimeLike) -> xr.DataTree:
        return xr.DataTree(
            xr.Dataset(
                coords={
                    "init_time": pd.date_range(
                        init - pd.Timedelta("24h"), end, freq=cadence, inclusive="left"
                    )
                }
            )
        )

    monkeypatch.setattr(cls, "_get_template", get_template)
    monkeypatch.setattr(
        type(dataset.store_factory), "primary_store", lambda self: MemoryStore()
    )
    for due_init in pd.date_range(init, periods=3, freq=cadence):
        fire = due_init + pd.Timedelta(minutes=dataset.update_offset_minutes)
        assert update.previous_fire_time(fire) == fire
        cutoff = fire + dataset.update_deadline - dataset.virtual_poll_deadline_grace
        for now in (
            fire,
            fire + pd.Timedelta("10min"),
            cutoff + pd.Timedelta("1s")
            if cutoff < update.next_fire_time(fire)
            else update.next_fire_time(fire) - pd.Timedelta("1s"),
        ):
            monkeypatch.setattr(
                pd.Timestamp, "now", classmethod(lambda cls, now=now: now)
            )
            assert update.previous_fire_time(now) == fire
            assert dataset._virtual_poll_deadline(now) == cutoff
            (job,), _ = dataset._operational_update_jobs("test", tmp_path)
            expected = pd.date_range(
                end=due_init, periods=int(pd.Timedelta("18h") / cadence), freq=cadence
            )
            actual = (
                job.template_ds.to_dataset()
                .isel(init_time=job.region)
                .get_index("init_time")
            )
            pd.testing.assert_index_equal(actual, expected.rename("init_time"))


@pytest.mark.parametrize(
    (
        "variant",
        "retry_elapsed",
        "created",
        "poll_time_remaining",
        "offset",
        "duration",
        "grace_minutes",
    ),
    [
        ("rrfs-forecast-18-hour", "70m", True, "2h40m", 65, "2h50m", 5),
        ("rrfs-forecast-18-hour", "80m", False, "150m", 65, "2h50m", 5),
        ("rrfs-forecast-18-hour", "3h53m", False, "-3m", 65, "2h50m", 5),
        ("rrfs-forecast-84-hour", "6h03m", False, "-3m", 65, "5h", 5),
        ("rrfs-ens-forecast", "6h03m", False, "-3m", 70, "4h55m", 5),
        ("refs-forecast-hourly", "6h03m", False, "-3m", 105, "4h22m", 7),
        ("refs-forecast-3-hourly", "6h03m", False, "-3m", 105, "4h22m", 7),
    ],
)
def test_legacy_virtual_retry_admission_and_fire_anchored_cutoff(
    monkeypatch: pytest.MonkeyPatch,
    variant: str,
    retry_elapsed: str,
    created: bool,
    poll_time_remaining: str,
    offset: int,
    duration: str,
    grace_minutes: int,
) -> None:
    dataset = next(
        dataset
        for dataset in DYNAMICAL_DATASETS
        if dataset.dataset_id == f"noaa-{variant}-virtual"
    )
    (update,) = dataset.operational_kubernetes_resources("test")
    deadline = pd.Timedelta(duration)
    grace = timedelta(minutes=grace_minutes)
    hours = "1,4,7,10,13,16,19,22" if "18-hour" in variant else "1,7,13,19"
    update = update.model_copy(
        update={
            "schedule": f"{offset % 60} {hours} * * *",
            "pod_active_deadline": deadline,
            "active_deadline": deadline,
            "concurrency_policy": "Replace",
        }
    )
    monkeypatch.setattr(
        type(dataset), "operational_kubernetes_resources", Mock(return_value=[update])
    )
    monkeypatch.setattr(type(dataset), "virtual_poll_deadline_grace", grace)
    spec = update.as_kubernetes_object()["spec"]["jobTemplate"]["spec"]
    cronjob = Mock()
    cronjob.metadata.uid = "rrfs-cronjob-uid"
    cronjob.spec.suspend = False
    cronjob.spec.schedule = update.schedule
    cronjob.spec.job_template.metadata = None
    cronjob.spec.job_template.spec = client.V1JobSpec(
        active_deadline_seconds=spec["activeDeadlineSeconds"],
        template=client.V1PodTemplateSpec(
            spec=client.V1PodSpec(
                containers=[client.V1Container(name="worker")],
                active_deadline_seconds=spec["template"]["spec"][
                    "activeDeadlineSeconds"
                ],
            )
        ),
    )
    now = pd.Timestamp("2026-10-15T00:00:00Z") + pd.Timedelta(retry_elapsed)
    batch = Mock()
    batch.read_namespaced_cron_job.return_value = cronjob
    monkeypatch.setenv("POD_NAMESPACE", "weather")
    monkeypatch.setattr(
        "reformatters.common.kubernetes.config.load_incluster_config", Mock()
    )
    monkeypatch.setattr(
        "reformatters.common.kubernetes.client.BatchV1Api", lambda: batch
    )
    monkeypatch.setattr(
        "reformatters.common.kubernetes.datetime", Mock(now=lambda tz: now)
    )

    assert (
        create_job_from_cronjob(
            update.name, "weather-retry-r1", skip_if_next_run_within_deadline=True
        )
        is created
    )
    assert batch.create_namespaced_job.called is created
    assert dataset._virtual_poll_deadline(now) - now == pd.Timedelta(
        poll_time_remaining
    )
    if created:
        retry = batch.create_namespaced_job.call_args.args[1]
        assert retry.spec.active_deadline_seconds == spec["activeDeadlineSeconds"]
        assert (
            retry.spec.template.spec.active_deadline_seconds
            == retry.spec.active_deadline_seconds
        )


def test_sub_hourly_partial_cycle_passes_completeness_at_poll_cutoff(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = NoaaRrfsForecastSubHourlyVirtualDataset(
        primary_storage_config=StorageConfig(
            base_path=str(tmp_path), format=DatasetFormat.ICECHUNK
        )
    )
    init = pd.Timestamp("2026-09-23T18")
    fire = init + pd.Timedelta(minutes=dataset.update_offset_minutes)
    cutoff = dataset._virtual_poll_deadline(fire)
    assert cutoff == pd.Timestamp("2026-09-23T20:14:16")
    arrivals = dict(
        zip(
            pd.timedelta_range("1h", "18h", freq="1h"),
            [
                5006,
                5108,
                5102,
                5207,
                5304,
                5419,
                18704,
                18705,
                18693,
                18709,
                18715,
                18724,
                18705,
                18734,
                18737,
                18739,
                18741,
                18742,
            ],
            strict=True,
        )
    )
    store = (
        icechunk.Repository.create(
            icechunk.local_filesystem_storage(str(tmp_path / "store"))
        )
        .writable_session("main")
        .store
    )

    def template(end: DatetimeLike) -> xr.DataTree:
        return xr.DataTree(
            xr.Dataset(
                coords={
                    "init_time": pd.date_range(
                        init - pd.Timedelta("24h"), end, freq="1h", inclusive="left"
                    ),
                    "lead_time": pd.timedelta_range("15min", "18h", freq="15min"),
                }
            )
        )

    (job,), _ = dataset.region_job_class.operational_update_jobs(
        store,
        tmp_path,
        template,
        "init_time",
        dataset.template_config.data_vars,
        "test",
        fire,
    )
    assert isinstance(job, VirtualRegionJob)
    monkeypatch.setattr(
        type(job),
        "filter_already_present",
        lambda self, coords, store: [
            coord
            for coord in coords
            if coord.init_time == init
            and arrivals[coord.lead_time] > (cutoff - init).total_seconds()
        ],
    )
    check = next(
        v
        for v in dataset.validators()
        if isinstance(v, validation.CheckVirtualManifestCompleteness)
    )
    context = validation.ValidationContext(
        store=store,
        ds=xr.Dataset(coords={"init_time": [init]}),
        append_dim="init_time",
        region_job=job,
    )
    assert check.check(context).passed
    assert (
        not check.model_copy(update={"min_present_fraction": (7 / 18, 1.0)})
        .check(context)
        .passed
    )
