from typing import ClassVar

from reformatters.noaa.goes.abi_full_disk_virtual.coverage import (
    GOES_WEST_2018_2023,
    Coverage,
)
from reformatters.noaa.goes.abi_full_disk_virtual.region_job import (
    NoaaGoesAbiFullDiskVirtualRegionJob,
)


class NoaaGoesWestAbiFullDisk20182023VirtualRegionJob(
    NoaaGoesAbiFullDiskVirtualRegionJob
):
    coverage: ClassVar[Coverage] = GOES_WEST_2018_2023
