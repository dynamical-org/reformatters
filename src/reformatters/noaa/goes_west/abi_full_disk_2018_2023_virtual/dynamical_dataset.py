from reformatters.noaa.goes.abi_full_disk_virtual.dynamical_dataset import (
    NoaaGoesAbiFullDiskVirtualDataset,
)

from .region_job import NoaaGoesWestAbiFullDisk20182023VirtualRegionJob
from .template_config import NoaaGoesWestAbiFullDisk20182023VirtualTemplateConfig


class NoaaGoesWestAbiFullDisk20182023VirtualDataset(NoaaGoesAbiFullDiskVirtualDataset):
    template_config: NoaaGoesWestAbiFullDisk20182023VirtualTemplateConfig = (
        NoaaGoesWestAbiFullDisk20182023VirtualTemplateConfig()
    )
    region_job_class: type[NoaaGoesWestAbiFullDisk20182023VirtualRegionJob] = (
        NoaaGoesWestAbiFullDisk20182023VirtualRegionJob
    )
