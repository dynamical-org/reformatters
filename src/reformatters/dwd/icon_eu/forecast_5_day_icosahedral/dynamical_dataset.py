from collections.abc import Sequence
from datetime import timedelta
from typing import Annotated, ClassVar, Final

import typer

from reformatters.common import kubernetes, validation
from reformatters.common.dynamical_dataset import DynamicalDataset
from reformatters.common.kubernetes import CronJob, ReformatCronJob
from reformatters.dwd.archive_gribs.copy_icosahedral_files_from_dwd import (
    copy_icosahedral_files_from_dwd_https,
)
from reformatters.dwd.icon_eu.icon_eu_template_config import DwdIconEuDataVar

from .region_job import (
    DwdIconEuForecast5DayIcosahedralRegionJob,
    DwdIconEuForecast5DayIcosahedralSourceFileCoord,
)
from .template_config import DwdIconEuForecast5DayIcosahedralTemplateConfig

ARCHIVE_GRIB_FILES_DEADLINE: Final[timedelta] = timedelta(hours=4)
# The copier starts no listing or run within this long of the pod deadline.
ICOSAHEDRAL_RUN_ALLOWANCE: Final[timedelta] = timedelta(minutes=30)
ICOSAHEDRAL_NWP_INIT_HOURS: Final[tuple[int, ...]] = (0, 3, 6, 9, 12, 15, 18, 21)
# DWD `lvt1` level types archived alongside single-level parameters: pressure and soil.
# Model levels (150) are excluded for their storage cost.
ICOSAHEDRAL_LEVEL_TYPES: Final[tuple[int, ...]] = (100, 106)


class DwdIconEuForecast5DayIcosahedralDataset(
    DynamicalDataset[DwdIconEuDataVar, DwdIconEuForecast5DayIcosahedralSourceFileCoord]
):
    template_config: DwdIconEuForecast5DayIcosahedralTemplateConfig = (
        DwdIconEuForecast5DayIcosahedralTemplateConfig()
    )
    region_job_class: type[DwdIconEuForecast5DayIcosahedralRegionJob] = (
        DwdIconEuForecast5DayIcosahedralRegionJob
    )

    # The leading colon in `:s3:<bucket>/<path>` tells rclone to configure the backend
    # from the environment. There is no double slash after `:s3:`.
    dynamical_icosahedral_grib_archive_rclone_root: ClassVar[str] = (
        ":s3:us-west-2.opendata.source.coop/dynamical/dwd-icon-grib/icon-eu/icosahedral/"
    )

    def operational_kubernetes_resources(self, image_tag: str) -> Sequence[CronJob]:
        archive_grib_files_job = CronJob(
            command=["archive-grib-files"],
            workers_total=1,
            parallelism=1,
            name="dwd-icon-eu-forecast-5-day-archive-grib-files",
            # Each fire checks all configured icosahedral init hours, so it can pick up runs missed by earlier fires.
            schedule="0 4,10,16,22 * * *",
            pod_active_deadline=ARCHIVE_GRIB_FILES_DEADLINE,
            image=image_tag,
            dataset_id=self.dataset_id,
            cpu="1.5",
            memory="6G",
            ephemeral_storage="1G",  # not used
            # Credentials to write to Source Coop
            secret_names=["source-coop-storage-options-key"],
        )

        workers = 2 * self.num_variable_groups()
        update_cron_job = ReformatCronJob(
            name=f"{self.dataset_id}-update",
            # Hand-set from 5 complete native-grid runs over about one day; the latest last file was init+3:13:53.
            schedule="17 3,9,15,21 * * *",
            concurrency_policy="Allow",
            pod_active_deadline=timedelta(hours=6),
            active_deadline=timedelta(hours=6),
            image=image_tag,
            dataset_id=self.dataset_id,
            cpu="3",
            memory="14G",
            shared_memory="400M",
            ephemeral_storage="30G",
            secret_names=self.store_factory.k8s_secret_names(),
            workers_total=workers,
            parallelism=workers,
        )

        return [archive_grib_files_job, update_cron_job]

    def validators(self) -> Sequence[validation.Validator]:
        return (
            # Equals the cron offset above.
            validation.CheckCurrentData(max_delay=timedelta(hours=3, minutes=17)),
            validation.CheckRecentNans(),
        )

    def archive_grib_files(
        self,
        reformat_job_name: Annotated[str, typer.Argument(envvar="JOB_NAME")],
        icosahedral_dst_root_path: str = dynamical_icosahedral_grib_archive_rclone_root,
        # The `ty: ignore` on the line below is because Typer doesn't understand the type hints
        # `tuple[int, ...]` or `Sequence[int]`, so we have to use `list[int]`.
        icosahedral_nwp_init_hours: list[int] = ICOSAHEDRAL_NWP_INIT_HOURS,  # ty: ignore[invalid-parameter-default]
        icosahedral_level_types: list[int] = ICOSAHEDRAL_LEVEL_TYPES,  # ty: ignore[invalid-parameter-default]
        icosahedral_params: list[str] = (),  # ty: ignore[invalid-parameter-default]
        transfer_parallelism: int = 64,
        checkers: int = 32,
        stats_logging_freq: str = "1m",
    ) -> None:
        """Archive DWD's icosahedral ICON-EU GRIB files in directories named by init time.

        Args:
            icosahedral_dst_root_path: Destination root directory, e.g. ':s3:bucket/foo/bar'.
            icosahedral_nwp_init_hours: The ICON-EU NWP model runs to transfer on the icosahedral grid.
            icosahedral_level_types: DWD `lvt1` level types to transfer in addition to
                single-level parameters: 100 pressure levels, 106 soil levels, 150 model levels.
            icosahedral_params: DWD parameter names to transfer, e.g. T_2M. Empty transfers all of them.
            transfer_parallelism: Number of concurrent workers during the copy operation.
                Each worker fetches a file from DWD, copies it to the destination, and waits for
                the destination to acknowledge completion before fetching another file from the source.
                When fetching from HTTPS and writing to object storage, this could be set arbitrarily
                high, although setting it too high (>256?) might be detrimental to performance.
            checkers: This number is passed to the `rclone --checkers` argument.
                In the context of recursive file listing, it appears `checkers` controls the number of
                directories that are listed in parallel. Note that more is not always better. For
                example, on a small VM with only 2 CPUs, `rclone` maxes out the CPUs if `checkers` is
                above 32, and this actually slows down file listing.
                For more info, see the rclone docs: https://rclone.org/docs/#checkers-int
            stats_logging_freq: The period between each stats log. e.g. "1m" to log stats every minute.
                See https://rclone.org/docs/#stats-duration
        """
        with self._monitor(
            CronJob,
            reformat_job_name,
            cron_job_name="dwd-icon-eu-forecast-5-day-archive-grib-files",
        ):
            # When running in prod, `secret` will be {'key': 'xxx', 'secret': 'xxxx'}.
            # When not running in prod, `secret` will be empty.
            secret = kubernetes.load_secret("source-coop-storage-options-key")
            if secret:
                s3_credentials_env_vars_for_rclone = {
                    "RCLONE_S3_PROVIDER": "AWS",
                    "RCLONE_S3_ACCESS_KEY_ID": secret["key"],
                    "RCLONE_S3_SECRET_ACCESS_KEY": secret["secret"],
                    "RCLONE_S3_REGION": "us-west-2",
                    "RCLONE_S3_FORCE_PATH_STYLE": "false",
                }
            else:
                s3_credentials_env_vars_for_rclone = None

            copy_icosahedral_files_from_dwd_https(
                dst_root_path=icosahedral_dst_root_path,
                nwp_init_hours=icosahedral_nwp_init_hours,
                level_types=icosahedral_level_types,
                params=icosahedral_params,
                time_budget=ARCHIVE_GRIB_FILES_DEADLINE - ICOSAHEDRAL_RUN_ALLOWANCE,
                transfer_parallelism=transfer_parallelism,
                checkers=checkers,
                stats_logging_freq=stats_logging_freq,
                env_vars=s3_credentials_env_vars_for_rclone,
            )

    def get_cli(self) -> typer.Typer:
        """Create a CLI app with dataset commands."""
        app = super().get_cli()
        app.command()(self.archive_grib_files)
        return app
