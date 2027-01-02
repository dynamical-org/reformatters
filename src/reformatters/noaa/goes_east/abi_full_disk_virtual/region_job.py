from typing import ClassVar

from reformatters.noaa.goes.abi_full_disk_virtual.coverage import GOES_EAST, Coverage
from reformatters.noaa.goes.abi_full_disk_virtual.region_job import (
    NoaaGoesAbiFullDiskVirtualRegionJob,
)


class NoaaGoesEastAbiFullDiskVirtualRegionJob(NoaaGoesAbiFullDiskVirtualRegionJob):
    coverage: ClassVar[Coverage] = GOES_EAST
