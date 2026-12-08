from reformatters.common.region_job import SourceFileCoord
from reformatters.common.types import Timestamp

_BUCKET = "pardig_1"
_PREFIX = "NRT/zarr/2026_to_present"
SOURCE_URL = f"gs://{_BUCKET}/{_PREFIX}"
LOCATION_PREFIX = f"https://storage.googleapis.com/{_BUCKET}/{_PREFIX}/"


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
