from typing import ClassVar

from reformatters.noaa.goes.abi_full_disk_virtual.coverage import (
    GOES_EAST_2017_2023,
    Coverage,
)
from reformatters.noaa.goes.abi_full_disk_virtual.region_job import (
    NoaaGoesAbiFullDiskVirtualRegionJob,
)


class NoaaGoesEastAbiFullDisk20172023VirtualRegionJob(
    NoaaGoesAbiFullDiskVirtualRegionJob
):
    coverage: ClassVar[Coverage] = GOES_EAST_2017_2023
