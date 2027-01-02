from typing import ClassVar

from reformatters.common.types import Timestamp
from reformatters.noaa.goes.abi_full_disk_virtual.coverage import GOES_EAST, Coverage
from reformatters.noaa.goes.abi_full_disk_virtual.template_config import (
    NoaaGoesAbiFullDiskVirtualTemplateConfig,
)


class NoaaGoesEastAbiFullDiskVirtualTemplateConfig(
    NoaaGoesAbiFullDiskVirtualTemplateConfig
):
    coverage: ClassVar[Coverage] = GOES_EAST
    append_dim_start: Timestamp = GOES_EAST.start
