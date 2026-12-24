from typing import ClassVar

from reformatters.common.types import Timestamp
from reformatters.noaa.goes.abi_full_disk_virtual.coverage import (
    GOES_EAST_2017_2023,
    Coverage,
)
from reformatters.noaa.goes.abi_full_disk_virtual.template_config import (
    NoaaGoesAbiFullDiskVirtualTemplateConfig,
)


class NoaaGoesEastAbiFullDisk20172023VirtualTemplateConfig(
    NoaaGoesAbiFullDiskVirtualTemplateConfig
):
    coverage: ClassVar[Coverage] = GOES_EAST_2017_2023
    append_dim_start: Timestamp = GOES_EAST_2017_2023.start
