from typing import ClassVar

from reformatters.common.types import Timestamp
from reformatters.noaa.goes.abi_full_disk_virtual.coverage import (
    GOES_WEST_2018_2023,
    Coverage,
)
from reformatters.noaa.goes.abi_full_disk_virtual.template_config import (
    NoaaGoesAbiFullDiskVirtualTemplateConfig,
)


class NoaaGoesWestAbiFullDisk20182023VirtualTemplateConfig(
    NoaaGoesAbiFullDiskVirtualTemplateConfig
):
    coverage: ClassVar[Coverage] = GOES_WEST_2018_2023
    append_dim_start: Timestamp = GOES_WEST_2018_2023.start
