from reformatters.noaa.goes.abi_full_disk_virtual.dynamical_dataset import (
    NoaaGoesAbiFullDiskVirtualDataset,
)

from .region_job import NoaaGoesEastAbiFullDisk20172023VirtualRegionJob
from .template_config import NoaaGoesEastAbiFullDisk20172023VirtualTemplateConfig


class NoaaGoesEastAbiFullDisk20172023VirtualDataset(NoaaGoesAbiFullDiskVirtualDataset):
    template_config: NoaaGoesEastAbiFullDisk20172023VirtualTemplateConfig = (
        NoaaGoesEastAbiFullDisk20172023VirtualTemplateConfig()
    )
    region_job_class: type[NoaaGoesEastAbiFullDisk20172023VirtualRegionJob] = (
        NoaaGoesEastAbiFullDisk20172023VirtualRegionJob
    )
