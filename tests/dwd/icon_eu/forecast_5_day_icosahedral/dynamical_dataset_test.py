from datetime import timedelta
from unittest.mock import Mock, patch

import pytest
from typer.testing import CliRunner

from reformatters.dwd.icon_eu.forecast_5_day_icosahedral import (
    DwdIconEuForecast5DayIcosahedralDataset,
)
from reformatters.dwd.icon_eu.forecast_5_day_icosahedral.dynamical_dataset import (
    ARCHIVE_GRIB_FILES_DEADLINE,
    ICOSAHEDRAL_LEVEL_TYPES,
    ICOSAHEDRAL_NWP_INIT_HOURS,
    ICOSAHEDRAL_RUN_ALLOWANCE,
)
from tests.common.dynamical_dataset_test import NOOP_STORAGE_CONFIG


@pytest.fixture
def dataset() -> DwdIconEuForecast5DayIcosahedralDataset:
    return DwdIconEuForecast5DayIcosahedralDataset(
        primary_storage_config=NOOP_STORAGE_CONFIG
    )


def test_native_update_uses_native_timing_and_runs(
    dataset: DwdIconEuForecast5DayIcosahedralDataset,
) -> None:
    _archive_job, update = dataset.operational_kubernetes_resources("test-image")
    assert update.name == f"{dataset.dataset_id}-update"
    assert update.suspend is False
    assert update.schedule == "17 3,9,15,21 * * *"
    assert update.pod_active_deadline == timedelta(hours=6)
    assert update.active_deadline == timedelta(hours=6)


def test_archive_job_keeps_its_name_and_runs_this_datasets_cli(
    dataset: DwdIconEuForecast5DayIcosahedralDataset,
) -> None:
    archive_job, _update = dataset.operational_kubernetes_resources("test-image")

    assert archive_job.name == "dwd-icon-eu-forecast-5-day-archive-grib-files"
    assert archive_job.dataset_id == dataset.dataset_id
    assert archive_job.command == ["archive-grib-files"]
    assert archive_job.suspend is False
    assert archive_job.schedule == "0 4,10,16,22 * * *"
    assert archive_job.pod_active_deadline == ARCHIVE_GRIB_FILES_DEADLINE
    # The next fire is 6h later, and the CronJob's concurrencyPolicy is Replace.
    assert archive_job.pod_active_deadline < timedelta(hours=6)


MODULE = "reformatters.dwd.icon_eu.forecast_5_day_icosahedral.dynamical_dataset"


def test_archive_grib_files_does_not_scan_or_copy_other_sources(
    dataset: DwdIconEuForecast5DayIcosahedralDataset,
) -> None:
    with (
        patch(f"{MODULE}.copy_icosahedral_files_from_dwd_https"),
        patch(f"{MODULE}.kubernetes.load_secret", return_value={}),
        patch(
            "reformatters.common.rclone.subprocess.Popen",
            side_effect=lambda cmd, **_kwargs: pytest.fail(f"Unexpected rclone: {cmd}"),
        ),
    ):
        dataset.archive_grib_files(reformat_job_name="test")


def _archive_grib_files(
    dataset: DwdIconEuForecast5DayIcosahedralDataset,
    copier: Mock | None = None,
    secret: dict[str, str] | None = None,
) -> Mock:
    copier = copier or Mock()
    with (
        patch(f"{MODULE}.copy_icosahedral_files_from_dwd_https", copier),
        patch(f"{MODULE}.kubernetes.load_secret", return_value=secret or {}),
    ):
        dataset.archive_grib_files(reformat_job_name="test")
    return copier


def test_archive_grib_files_calls_icosahedral_copier_once_with_deadline_allowance(
    dataset: DwdIconEuForecast5DayIcosahedralDataset,
) -> None:
    copier = _archive_grib_files(dataset)

    copier.assert_called_once_with(
        dst_root_path=dataset.dynamical_icosahedral_grib_archive_rclone_root,
        nwp_init_hours=ICOSAHEDRAL_NWP_INIT_HOURS,
        level_types=ICOSAHEDRAL_LEVEL_TYPES,
        params=(),
        time_budget=ARCHIVE_GRIB_FILES_DEADLINE - ICOSAHEDRAL_RUN_ALLOWANCE,
        transfer_parallelism=64,
        checkers=32,
        stats_logging_freq="1m",
        env_vars=None,
    )


def test_archive_grib_files_passes_s3_credentials(
    dataset: DwdIconEuForecast5DayIcosahedralDataset,
) -> None:
    secret = {"key": "test-key", "secret": "test-secret"}
    copier = _archive_grib_files(dataset, secret=secret)

    env_vars = copier.call_args.kwargs["env_vars"]
    assert env_vars["RCLONE_S3_ACCESS_KEY_ID"] == secret["key"]
    assert env_vars["RCLONE_S3_SECRET_ACCESS_KEY"] == secret["secret"]
    assert env_vars["RCLONE_S3_PROVIDER"] == "AWS"


def test_archive_grib_files_propagates_icosahedral_copy_error(
    dataset: DwdIconEuForecast5DayIcosahedralDataset,
) -> None:
    error = RuntimeError("icosahedral copy failed")
    with pytest.raises(RuntimeError, check=lambda exc: exc is error):
        _archive_grib_files(dataset, copier=Mock(side_effect=error))


def test_cli_runs_the_archive_jobs_command(
    dataset: DwdIconEuForecast5DayIcosahedralDataset,
) -> None:
    archive_job, _update = dataset.operational_kubernetes_resources("test-image")
    result = CliRunner().invoke(dataset.get_cli(), [*archive_job.command, "--help"])
    assert result.exit_code == 0, result.output
