from typing import ClassVar

from reformatters.noaa.goes.abi_full_disk_virtual.coverage import (
    GOES_EAST_2026_JUL_NOV,
    Coverage,
)
from reformatters.noaa.goes.abi_full_disk_virtual.region_job import (
    NoaaGoesAbiFullDiskVirtualRegionJob,
)


class NoaaGoesEastAbiFullDisk2026JulNovVirtualRegionJob(
    NoaaGoesAbiFullDiskVirtualRegionJob
):
    coverage: ClassVar[Coverage] = GOES_EAST_2026_JUL_NOV
