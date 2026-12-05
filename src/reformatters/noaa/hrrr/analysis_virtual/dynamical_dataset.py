from collections.abc import Sequence
from datetime import timedelta
from typing import ClassVar

from pydantic import Field

from reformatters.common import validation
from reformatters.common.dynamical_dataset import DynamicalDataset
from reformatters.common.kubernetes import CronJob, ReformatCronJob
from reformatters.common.storage import (
    IcechunkVirtualConfig,
    manifest_append_dim_split,
)
from reformatters.noaa.hrrr.hrrr_config_models import NoaaHrrrDataVar
from reformatters.noaa.hrrr.virtual_region_job import hrrr_virtual_chunk_containers

from .region_job import (
    NoaaHrrrAnalysisVirtualRegionJob,
    NoaaHrrrAnalysisVirtualSourceFileCoord,
)
from .template_config import NoaaHrrrAnalysisVirtualTemplateConfig


class NoaaHrrrAnalysisVirtualDataset(
    DynamicalDataset[NoaaHrrrDataVar, NoaaHrrrAnalysisVirtualSourceFileCoord]
):
    """NOAA HRRR virtual (spatially-chunked, map-optimized icechunk) analysis dataset."""

    template_config: NoaaHrrrAnalysisVirtualTemplateConfig = (
        NoaaHrrrAnalysisVirtualTemplateConfig()
    )
    region_job_class: type[NoaaHrrrAnalysisVirtualRegionJob] = (
        NoaaHrrrAnalysisVirtualRegionJob
    )

    virtual_poll_deadline_grace: ClassVar[timedelta] = timedelta(minutes=2, seconds=16)

    icechunk_virtual_config: IcechunkVirtualConfig = Field(
        default_factory=lambda: IcechunkVirtualConfig(
            containers=hrrr_virtual_chunk_containers(),
            # At ~16.4 bytes/ref, each manifest holds about 0.47 MiB for single-level,
            # 2.7 MiB for pressure-level, or 3.1 MiB for model-level arrays.
            manifest_split=manifest_append_dim_split(
                split_size={
                    r"^/pressure_level/": 4500,
                    r"^/model_level/": 4000,
                    None: 30000,
                },
                dim="time",
            ),
        )
    )

    def operational_kubernetes_resources(self, image_tag: str) -> Sequence[CronJob]:
        # The first visible hour requires both its own-cycle files and prior-cycle f01.
        operational_update_cron_job = ReformatCronJob(
            name=f"{self.dataset_id}-update",
            schedule="31 * * * *",
            concurrency_policy="Allow",
            pod_active_deadline=timedelta(hours=1, minutes=4, seconds=1),
            active_deadline=timedelta(hours=1, minutes=4, seconds=1),
            image=image_tag,
            dataset_id=self.dataset_id,
            cpu="4",
            memory="3.7G",
            secret_names=self.store_factory.k8s_secret_names(),
        )

        return [operational_update_cron_job]

    def validators(self) -> Sequence[validation.Validator]:
        return (
            validation.CheckCurrentData(max_delay=timedelta(minutes=80)),
            # discover_available extends time only to an hour holding every file it
            # needs, so every ingested position is whole.
            validation.CheckVirtualManifestCompleteness(),
            validation.CheckVirtualDecodeHealth(
                allow_all_nan_vars=(
                    "echo_top",
                    "percent_frozen_precipitation_surface",
                )
            ),
            validation.CheckVirtualCellCompleteness(),
        )
