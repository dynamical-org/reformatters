from datetime import timedelta
from typing import ClassVar

import icechunk
from pydantic import Field

from reformatters.common.storage import IcechunkVirtualConfig, manifest_append_dim_split
from reformatters.noaa.rtma.analysis_virtual.dynamical_dataset import (
    NoaaRtmaAnalysisVirtualDataset,
)
from reformatters.noaa.rtma.analysis_virtual.region_job import SOURCE_REGION

from .region_job import SOURCE_PREFIX, NoaaUrmaAnalysisVirtualRegionJob
from .template_config import NoaaUrmaAnalysisVirtualTemplateConfig


class NoaaUrmaAnalysisVirtualDataset(NoaaRtmaAnalysisVirtualDataset):
    update_schedule: ClassVar[str] = "35 * * * *"
    update_deadline: ClassVar[timedelta] = timedelta(hours=1, minutes=2, seconds=23)
    max_delay: ClassVar[timedelta] = timedelta(hours=7, minutes=17)
    update_cron_suspended: ClassVar[bool] = False
    virtual_poll_deadline_grace: ClassVar[timedelta] = timedelta(seconds=57)

    template_config: NoaaUrmaAnalysisVirtualTemplateConfig = (
        NoaaUrmaAnalysisVirtualTemplateConfig()
    )
    region_job_class: type[NoaaUrmaAnalysisVirtualRegionJob] = (
        NoaaUrmaAnalysisVirtualRegionJob
    )
    icechunk_virtual_config: IcechunkVirtualConfig = Field(
        default_factory=lambda: IcechunkVirtualConfig(
            containers=(
                icechunk.VirtualChunkContainer(
                    url_prefix=SOURCE_PREFIX,
                    store=icechunk.s3_store(region=SOURCE_REGION, anonymous=True),
                ),
            ),
            manifest_split=manifest_append_dim_split(split_size=30000, dim="time"),
        )
    )
