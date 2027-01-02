from collections.abc import Mapping
from typing import ClassVar

import icechunk

from reformatters.common.climatology.region_job import ClimatologyRegionJob
from reformatters.common.types import Dim


class NoaaGefsClimatologyRegionJob(ClimatologyRegionJob):
    subregion_sizes: ClassVar[Mapping[Dim, int]] = {"latitude": 128, "longitude": 128}

    def source_storage(self) -> icechunk.Storage:
        return icechunk.s3_storage(
            bucket="dynamical-noaa-gefs",
            prefix="noaa-gefs-analysis/v0.1.2.icechunk",
            region="us-west-2",
            anonymous=True,
        )
