from collections.abc import Mapping
from typing import ClassVar

import icechunk

from reformatters.common.climatology.region_job import ClimatologyRegionJob
from reformatters.common.types import Dim


class NoaaHrrrClimatologyRegionJob(ClimatologyRegionJob):
    subregion_sizes: ClassVar[Mapping[Dim, int]] = {"y": 90, "x": 90}

    def source_storage(self) -> icechunk.Storage:
        return icechunk.s3_storage(
            bucket="dynamical-noaa-hrrr",
            prefix="noaa-hrrr-analysis/v0.2.0.icechunk",
            region="us-west-2",
            anonymous=True,
        )
