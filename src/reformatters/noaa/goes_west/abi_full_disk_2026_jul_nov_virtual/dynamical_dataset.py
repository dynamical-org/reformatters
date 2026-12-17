from reformatters.noaa.goes.abi_full_disk_virtual.dynamical_dataset import (
    NoaaGoesAbiFullDiskVirtualDataset,
)

from .region_job import NoaaGoesWestAbiFullDisk2026JulNovVirtualRegionJob
from .template_config import NoaaGoesWestAbiFullDisk2026JulNovVirtualTemplateConfig


class NoaaGoesWestAbiFullDisk2026JulNovVirtualDataset(
    NoaaGoesAbiFullDiskVirtualDataset
):
    template_config: NoaaGoesWestAbiFullDisk2026JulNovVirtualTemplateConfig = (
        NoaaGoesWestAbiFullDisk2026JulNovVirtualTemplateConfig()
    )
    region_job_class: type[NoaaGoesWestAbiFullDisk2026JulNovVirtualRegionJob] = (
        NoaaGoesWestAbiFullDisk2026JulNovVirtualRegionJob
    )
