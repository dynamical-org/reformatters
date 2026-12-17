from reformatters.noaa.goes.abi_full_disk_virtual.dynamical_dataset import (
    NoaaGoesAbiFullDiskVirtualDataset,
)

from .region_job import NoaaGoesWestAbiFullDiskVirtualRegionJob
from .template_config import NoaaGoesWestAbiFullDiskVirtualTemplateConfig


class NoaaGoesWestAbiFullDiskVirtualDataset(NoaaGoesAbiFullDiskVirtualDataset):
    template_config: NoaaGoesWestAbiFullDiskVirtualTemplateConfig = (
        NoaaGoesWestAbiFullDiskVirtualTemplateConfig()
    )
    region_job_class: type[NoaaGoesWestAbiFullDiskVirtualRegionJob] = (
        NoaaGoesWestAbiFullDiskVirtualRegionJob
    )
