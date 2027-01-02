from typing import ClassVar

from reformatters.common.types import Timestamp
from reformatters.noaa.goes.abi_full_disk_virtual.coverage import (
    GOES_WEST_2026_JUL_NOV,
    Coverage,
)
from reformatters.noaa.goes.abi_full_disk_virtual.template_config import (
    NoaaGoesAbiFullDiskVirtualTemplateConfig,
)


class NoaaGoesWestAbiFullDisk2026JulNovVirtualTemplateConfig(
    NoaaGoesAbiFullDiskVirtualTemplateConfig
):
    coverage: ClassVar[Coverage] = GOES_WEST_2026_JUL_NOV
    append_dim_start: Timestamp = GOES_WEST_2026_JUL_NOV.start
