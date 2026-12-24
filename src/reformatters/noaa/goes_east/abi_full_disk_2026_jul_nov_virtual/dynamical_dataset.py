from reformatters.noaa.goes.abi_full_disk_virtual.dynamical_dataset import (
    NoaaGoesAbiFullDiskVirtualDataset,
)

from .region_job import NoaaGoesEastAbiFullDisk2026JulNovVirtualRegionJob
from .template_config import NoaaGoesEastAbiFullDisk2026JulNovVirtualTemplateConfig


class NoaaGoesEastAbiFullDisk2026JulNovVirtualDataset(
    NoaaGoesAbiFullDiskVirtualDataset
):
    template_config: NoaaGoesEastAbiFullDisk2026JulNovVirtualTemplateConfig = (
        NoaaGoesEastAbiFullDisk2026JulNovVirtualTemplateConfig()
    )
    region_job_class: type[NoaaGoesEastAbiFullDisk2026JulNovVirtualRegionJob] = (
        NoaaGoesEastAbiFullDisk2026JulNovVirtualRegionJob
    )
