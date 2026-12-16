from reformatters.noaa.goes.abi_full_disk_virtual.dynamical_dataset import (
    NoaaGoesAbiFullDiskVirtualDataset,
)

from .region_job import NoaaGoesEastAbiFullDiskVirtualRegionJob
from .template_config import NoaaGoesEastAbiFullDiskVirtualTemplateConfig


class NoaaGoesEastAbiFullDiskVirtualDataset(NoaaGoesAbiFullDiskVirtualDataset):
    template_config: NoaaGoesEastAbiFullDiskVirtualTemplateConfig = (
        NoaaGoesEastAbiFullDiskVirtualTemplateConfig()
    )
    region_job_class: type[NoaaGoesEastAbiFullDiskVirtualRegionJob] = (
        NoaaGoesEastAbiFullDiskVirtualRegionJob
    )
