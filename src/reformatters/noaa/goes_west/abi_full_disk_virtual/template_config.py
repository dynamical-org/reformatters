from typing import ClassVar

from reformatters.common.types import Timestamp
from reformatters.noaa.goes.abi_full_disk_virtual.coverage import GOES_WEST, Coverage
from reformatters.noaa.goes.abi_full_disk_virtual.template_config import (
    NoaaGoesAbiFullDiskVirtualTemplateConfig,
)


class NoaaGoesWestAbiFullDiskVirtualTemplateConfig(
    NoaaGoesAbiFullDiskVirtualTemplateConfig
):
    coverage: ClassVar[Coverage] = GOES_WEST
    append_dim_start: Timestamp = GOES_WEST.start
