from collections.abc import Sequence
from datetime import timedelta
from typing import ClassVar

import icechunk
from pydantic import Field

from reformatters.common import validation
from reformatters.common.dynamical_dataset import DynamicalDataset
from reformatters.common.kubernetes import CronJob, ReformatCronJob
from reformatters.common.storage import IcechunkVirtualConfig, manifest_append_dim_split

from .grid_005.template_config import Grid005TemplateConfig
from .grid_01.template_config import Grid01TemplateConfig
from .region_job import (
    SOURCE_PREFIX,
    SOURCE_REGION,
    UPDATE_INTERVAL,
    MrmsVirtualSourceFileCoord,
    NoaaMrmsConusAnalysis2MinuteVirtualRegionJob,
)
from .template_config import (
    MrmsVirtualDataVar,
    NoaaMrmsConusAnalysis2MinuteVirtualTemplateConfig,
)

_POD_STARTUP = timedelta(seconds=20)


class NoaaMrmsConusAnalysis2MinuteVirtualDataset(
    DynamicalDataset[MrmsVirtualDataVar, MrmsVirtualSourceFileCoord]
):
    virtual_poll_deadline_grace: ClassVar[timedelta] = timedelta(seconds=125 + 30)
    min_present_fraction: ClassVar[tuple[float, ...]]
    decode_health_positions: ClassVar[int]

    template_config: NoaaMrmsConusAnalysis2MinuteVirtualTemplateConfig
    region_job_class: type[NoaaMrmsConusAnalysis2MinuteVirtualRegionJob] = (
        NoaaMrmsConusAnalysis2MinuteVirtualRegionJob
    )
    icechunk_virtual_config: IcechunkVirtualConfig = Field(
        default_factory=lambda: IcechunkVirtualConfig(
            containers=(
                icechunk.VirtualChunkContainer(
                    url_prefix=SOURCE_PREFIX,
                    store=icechunk.s3_store(region=SOURCE_REGION, anonymous=True),
                ),
            ),
            manifest_split=manifest_append_dim_split(split_size=8192, dim="time"),
        )
    )

    def operational_kubernetes_resources(self, image_tag: str) -> Sequence[CronJob]:
        grid = str(self.template_config.grid_spacing).replace(".", "-")
        interval_minutes = UPDATE_INTERVAL // timedelta(minutes=1)
        update_deadline = (
            UPDATE_INTERVAL
            + _POD_STARTUP
            + timedelta(minutes=1)
            + self.virtual_poll_deadline_grace
        )
        return [
            ReformatCronJob(
                name=f"noaa-mrms-conus-2-minute-{grid}-degree-virtual-update",
                schedule=f"1-59/{interval_minutes} * * * *",
                concurrency_policy="Allow",
                active_deadline=update_deadline,
                pod_active_deadline=update_deadline,
                image=image_tag,
                dataset_id=self.dataset_id,
                cpu="1.7",
                memory="7G",
                secret_names=self.store_factory.k8s_secret_names(),
                workers_total=1,
                parallelism=1,
            )
        ]

    def validators(self) -> Sequence[validation.Validator]:
        return (
            validation.CheckCurrentData(max_delay=timedelta(minutes=9)),
            validation.CheckVirtualManifestCompleteness(
                min_present_fraction=self.min_present_fraction,
                source_has_permanent_gaps=True,
            ),
            validation.CheckVirtualDecodeHealth(
                positions=self.decode_health_positions,
                max_workers=2,
            ),
            validation.CheckVirtualCellCompleteness(),
        )


class NoaaMrmsConusAnalysis2Minute01DegreeVirtualDataset(
    NoaaMrmsConusAnalysis2MinuteVirtualDataset
):
    template_config: Grid01TemplateConfig = Grid01TemplateConfig()
    decode_health_positions: ClassVar[int] = 6
    virtual_poll_deadline_grace: ClassVar[timedelta] = timedelta(seconds=250 + 30)
    # Source arrival replay assumes up to 30 s of ingest lag and 250 s of validation.
    min_present_fraction: ClassVar[tuple[float, ...]] = (
        1 / 4,
        6 / 7,
        6 / 7,
        9 / 10,
        9 / 10,
        1.0,
    )


class NoaaMrmsConusAnalysis2Minute005DegreeVirtualDataset(
    NoaaMrmsConusAnalysis2MinuteVirtualDataset
):
    template_config: Grid005TemplateConfig = Grid005TemplateConfig()
    decode_health_positions: ClassVar[int] = 10
    min_present_fraction: ClassVar[tuple[float, ...]] = (1 / 6, 1.0)
