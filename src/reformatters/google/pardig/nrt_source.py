import pandas as pd

from reformatters.common.region_job import SourceFileCoord
from reformatters.common.types import Timestamp

_BUCKET = "pardig_1"
_PREFIX = "NRT/zarr/2026_to_present"
SOURCE_URL = f"gs://{_BUCKET}/{_PREFIX}"
LOCATION_PREFIX = f"https://storage.googleapis.com/{_BUCKET}/{_PREFIX}/"
HISTORICAL_SOURCE_URL = f"gs://{_BUCKET}/NRT/zarr/2016_to_2025/predictions.zarr"
HISTORICAL_START = pd.Timestamp("2016-01-01T07:45:00Z")
CURRENT_START = pd.Timestamp("2026-01-01T00:00:00Z")


class GooglePardigNrtSourceFileCoord(SourceFileCoord):
    time: Timestamp

    @property
    def source_path(self) -> str:
        return f"{self.time:%Y%m%dT%H%M%S}/predictions.zarr"

    @property
    def precipitation_key(self) -> str:
        return f"{self.source_path}/precipitation/c/0/0"

    def get_url(self) -> str:
        return f"{LOCATION_PREFIX}{self.precipitation_key}"
