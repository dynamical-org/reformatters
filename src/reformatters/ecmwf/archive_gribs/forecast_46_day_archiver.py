"""The operational surface of the ECMWF IFS ENS 46-day GRIB archive.

The archive is upstream of every dataset built from it: it has its own bucket, its own
retrieval schedule and no store, so it deploys as its own cron rather than as part of a
dataset's operational resources. `ECDS_VARIABLES` is the archive's contract with those
datasets — what a reformatter reading this bucket can expect to find.
"""

import os
from collections.abc import Sequence
from datetime import timedelta
from time import monotonic
from typing import Annotated, Any, ClassVar, Final, Literal

import pandas as pd
import typer

from reformatters.common import kubernetes
from reformatters.common.config import Config
from reformatters.common.kubernetes import CronJob
from reformatters.common.logging import get_logger
from reformatters.common.materialized_update_trigger import MaterializedUpdateTrigger
from reformatters.common.operational import OperationalResources
from reformatters.ecmwf.archive_gribs.archive import (
    DEFAULT_CONCURRENT_REQUESTS,
    archive_initialization,
)
from reformatters.ecmwf.archive_gribs.request_shards import initialization_selections

log = get_logger(__name__)

ARCHIVE_PREFIX: Final = "dynamical/ecmwf-ifs-grib/ecmwf-ifs-ens-forecast-46-day"
ARCHIVE_RCLONE_ROOT: Final = f":s3:us-west-2.opendata.source.coop/{ARCHIVE_PREFIX}/"
ARCHIVE_BASE_URL: Final = f"https://s3-us-west-2.amazonaws.com/us-west-2.opendata.source.coop/{ARCHIVE_PREFIX}"

# The earliest an initialization is looked for after its 00 UTC reference time. ECDS
# published 51.4-52.1 h after it (measured daily, 2026-06-26 to 2026-08-11; 52.1 h for
# 2026-10-01, with some selections visible about 2 minutes before the rest).
PUBLICATION_DELAY: Final = pd.Timedelta("51h")
# How long after its 00 UTC reference time a run keeps polling for the newest initialization.
PUBLICATION_DEADLINE: Final = pd.Timedelta("56h")
LICENCE_DELAY: Final = pd.Timedelta("48h")
# ECMWF IFS ENS 46-day initializes at 00 UTC only.
INIT_FREQUENCY: Final = pd.Timedelta("1D")
EARLIEST_INIT_TIME: Final = pd.Timestamp("2023-06-28")

SOURCE_COOP_SECRET_NAME: Final = "source-coop-storage-options-key"  # noqa: S105
ECDS_API_KEY_SECRET_NAME: Final = "ecmwf-ecds-api-key"  # noqa: S105

type MaterializedProductFrequency = Literal["6-hourly", "daily"]

MATERIALIZED_PRODUCT_ECDS_VARIABLES: Final[
    dict[MaterializedProductFrequency, tuple[str, ...]]
] = {
    "6-hourly": (
        "10_m_u_component_of_wind",
        "10_m_v_component_of_wind",
        "maximum_2_m_temperature_in_the_last_6_hours",
        "minimum_2_m_temperature_in_the_last_6_hours",
        "total_precipitation",
    ),
    "daily": (
        "10_m_u_component_of_wind",
        "10_m_v_component_of_wind",
        "2_m_dewpoint_temperature",
        "2_m_temperature",
        "convective_available_potential_energy",
        "convective_precipitation",
        "eastward_turbulent_surface_stress",
        "geopotential_height",
        "maximum_2_m_temperature_in_the_last_6_hours",
        "mean_sea_level_pressure",
        "minimum_2_m_temperature_in_the_last_6_hours",
        "northward_turbulent_surface_stress",
        "sea_ice_area_fraction",
        "sea_surface_temperature",
        "skin_temperature",
        "snow_albedo",
        "snow_density",
        "snow_depth_water_equivalent",
        "snow_fall_water_equivalent",
        "soil_moisture_top_100_cm",
        "soil_moisture_top_20_cm",
        "soil_temperature_top_100_cm",
        "soil_temperature_top_20_cm",
        "specific_humidity",
        "surface_latent_heat_flux",
        "surface_net_solar_radiation",
        "surface_net_thermal_radiation",
        "surface_pressure",
        "surface_runoff",
        "surface_sensible_heat_flux",
        "surface_solar_radiation_downwards",
        "surface_thermal_radiation_downwards",
        "temperature",
        "top_net_thermal_radiation",
        "total_cloud_cover",
        "total_column_water",
        "total_precipitation",
        "u_component_of_wind",
        "v_component_of_wind",
        "vertical_velocity",
        "water_runoff_and_drainage",
    ),
}

ECDS_VARIABLES: Final[tuple[str, ...]] = tuple(
    sorted(
        {
            variable
            for product_variables in MATERIALIZED_PRODUCT_ECDS_VARIABLES.values()
            for variable in product_variables
        }
    )
)


def latest_init_time(now: pd.Timestamp, delay: pd.Timedelta) -> pd.Timestamp:
    """Newest daily initialization at least delay old, as timezone-naive UTC."""
    now = now.tz_localize("UTC") if now.tz is None else now.tz_convert("UTC")
    return (now - delay).normalize().tz_localize(None)


class EcmwfIfsEns46DayGribArchiver(OperationalResources):
    """Retrieves ECMWF IFS ENS 46-day initializations from ECDS into dynamical's GRIB archive."""

    materialized_update_triggers: ClassVar[tuple[MaterializedUpdateTrigger, ...]] = (
        MaterializedUpdateTrigger(target_cronjob="ecmwf-ifs-ens-46-day-daily-update"),
        MaterializedUpdateTrigger(
            target_cronjob="ecmwf-ifs-ens-46-day-6-hourly-update"
        ),
        MaterializedUpdateTrigger(target_cronjob="ecmwf-ifs-subs-46-day-daily-update"),
        MaterializedUpdateTrigger(
            target_cronjob="ecmwf-ifs-subs-46-day-6-hourly-update"
        ),
    )

    @property
    def dataset_id(self) -> str:
        return "ecmwf-ifs-ens-46-day-gribs"

    def operational_kubernetes_resources(self, image_tag: str) -> Sequence[CronJob]:
        return [
            CronJob(
                command=["archive-grib-files"],
                workers_total=1,
                parallelism=1,
                name=f"{self.dataset_id}-archive-grib-files",
                schedule="0 3 * * *",
                pod_active_deadline=timedelta(hours=6),
                image=image_tag,
                dataset_id=self.dataset_id,
                cpu="1.5",
                memory="8G",
                ephemeral_storage="60G",
                secret_names=[SOURCE_COOP_SECRET_NAME, ECDS_API_KEY_SECRET_NAME],
                service_account_name=kubernetes.SERVICE_ACCOUNT,
            )
        ]

    def archive_grib_files(
        self,
        reformat_job_name: Annotated[str, typer.Argument(envvar="JOB_NAME")],
        # Typer does not handle PurePosixPath, so the rclone destination stays a str.
        dst_root_path: str = ARCHIVE_RCLONE_ROOT,
        init_times_back: int = 21,
        checkers: int = 32,
        concurrent_requests: int = DEFAULT_CONCURRENT_REQUESTS,
    ) -> None:
        """Retrieve `ECDS_VARIABLES` for recent initializations into the archive.

        Archive oldest first so interrupted runs prioritize dates closest to expiry.
        Skip unpublished dates and defer new starts after four hours. Report any
        archive failures after processing the remaining dates and triggering updates.

        Args:
            dst_root_path: The destination root in the form rclone expects,
                e.g. ':s3:bucket/foo/bar'.
            init_times_back: How many initializations back from the newest available
                one to check. Already archived requests are skipped, so re-checking
                recent initializations is how an interrupted transfer resumes.
            checkers: Passed to `rclone --checkers` when listing the destination.
            concurrent_requests: How many ECDS requests to retrieve at once.
        """
        with self._monitor(
            CronJob,
            reformat_job_name,
            cron_job_name=f"{self.dataset_id}-archive-grib-files",
        ):
            _set_ecds_api_key_from_secret()
            selections = initialization_selections(ECDS_VARIABLES)
            # Leave two hours of the six-hour pod deadline for the last retrieval.
            start_deadline = monotonic() + timedelta(hours=4).total_seconds()
            init_times = sorted(self.init_times_to_archive(init_times_back))
            first_error: Exception | None = None
            newest_ready = False
            for init_time in init_times:
                if monotonic() >= start_deadline:
                    log.warning(
                        "Deferring archive from %s through %s",
                        init_time,
                        init_times[-1],
                    )
                    break
                try:
                    ready = archive_initialization(
                        init_time,
                        selections,
                        dst_root_path,
                        checkers=checkers,
                        concurrent_requests=concurrent_requests,
                        env_vars=_source_coop_rclone_env_vars(),
                        publication_deadline=(
                            (init_time + PUBLICATION_DEADLINE).tz_localize("UTC")
                            if init_time == init_times[-1]
                            else None
                        ),
                    )
                except Exception as exc:
                    log.exception("Failed to archive %s", init_time)
                    if first_error is None:
                        first_error = exc
                    ready = False
                if not ready and init_time == init_times[0]:
                    log.error(
                        "%s leaves the archive window incomplete and needs manual recovery",
                        init_time,
                    )
                if init_time == init_times[-1]:
                    newest_ready = ready

            if newest_ready and Config.is_prod and dst_root_path == ARCHIVE_RCLONE_ROOT:
                for trigger in self.materialized_update_triggers:
                    trigger.dispatch(init_times[-1])
            if first_error is not None:
                raise first_error

    def init_times_to_archive(
        self, init_times_back: int, now: pd.Timestamp | None = None
    ) -> Sequence[pd.Timestamp]:
        """The initializations one run checks, newest first."""
        now = now if now is not None else pd.Timestamp.now("UTC")
        newest_init_time = latest_init_time(now, PUBLICATION_DELAY)
        init_times = pd.date_range(
            end=newest_init_time, periods=init_times_back, freq=INIT_FREQUENCY
        )
        return [t for t in reversed(init_times) if t >= EARLIEST_INIT_TIME]

    def get_cli(self) -> typer.Typer:
        app = typer.Typer()
        app.command()(self.archive_grib_files)
        return app


def _set_ecds_api_key_from_secret() -> None:
    """Put the mounted ECDS key where `EcdsRequest` looks for it.

    Outside prod no secret is mounted and the client falls back to `~/.cdsapirc`.
    """
    secret = kubernetes.load_secret(ECDS_API_KEY_SECRET_NAME)
    if secret:
        os.environ["ECDS_API_KEY"] = secret["key"]


def _source_coop_rclone_env_vars() -> dict[str, Any] | None:
    secret = kubernetes.load_secret(SOURCE_COOP_SECRET_NAME)
    if not secret:
        return None
    return {
        "RCLONE_S3_PROVIDER": "AWS",
        "RCLONE_S3_ACCESS_KEY_ID": secret["key"],
        "RCLONE_S3_SECRET_ACCESS_KEY": secret["secret"],
        "RCLONE_S3_REGION": "us-west-2",
        "RCLONE_S3_FORCE_PATH_STYLE": "false",
    }
