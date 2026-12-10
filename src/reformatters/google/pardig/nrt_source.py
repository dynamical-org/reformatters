import numpy as np
import pandas as pd
import xarray as xr
import zarr
from zarr.abc.store import Store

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


def validate_nrt_grid(
    coord: GooglePardigNrtSourceFileCoord, template_ds: xr.DataTree, store: Store
) -> None:
    for axis in ("latitude", "longitude"):
        grid = zarr.open_array(
            store,
            path=f"{coord.source_path}/{axis}",
            mode="r",
            zarr_format=3,
            config={"read_missing_chunks": False},
        )
        expected = template_ds.coords[axis].values
        assert grid.shape == expected.shape, (
            f"{coord.time}: PARDIG-NRT {axis} shape {grid.shape} != {expected.shape}"
        )
        # Frame longitudes can differ by float64 roundoff from the historical grid.
        assert np.allclose(grid[:], expected, rtol=0, atol=6e-14), (
            f"{coord.time}: PARDIG-NRT {axis} differs from the output grid"
        )
