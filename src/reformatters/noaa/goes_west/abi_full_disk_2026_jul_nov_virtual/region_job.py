from typing import ClassVar

from reformatters.noaa.goes.abi_full_disk_virtual.coverage import (
    GOES_WEST_2026_JUL_NOV,
    Coverage,
)
from reformatters.noaa.goes.abi_full_disk_virtual.region_job import (
    NoaaGoesAbiFullDiskVirtualRegionJob,
)


class NoaaGoesWestAbiFullDisk2026JulNovVirtualRegionJob(
    NoaaGoesAbiFullDiskVirtualRegionJob
):
    coverage: ClassVar[Coverage] = GOES_WEST_2026_JUL_NOV
