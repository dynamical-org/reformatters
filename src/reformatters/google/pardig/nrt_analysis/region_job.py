from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import zarr
from numcodecs import Zstd
from zarr.storage import ObjectStore

from reformatters.common.config_models import BaseInternalAttrs, DataVar
from reformatters.common.download import download_to_disk, gcs_store, get_local_path
from reformatters.common.materialized_region_job import MaterializedRegionJob
from reformatters.common.types import ArrayFloat32
from reformatters.google.pardig.nrt_source import (
    SOURCE_URL,
    GooglePardigNrtSourceFileCoord,
)
from reformatters.google.pardig.template_config import (
    GRID_SHAPE,
    PRECIPITATION_RATE_DIVISOR,
)

_CURRENT_START = pd.Timestamp("2026-01-01T00:00:00Z").tz_convert(None)


class GooglePardigNrtAnalysisRegionJob(
    MaterializedRegionJob[DataVar[BaseInternalAttrs], GooglePardigNrtSourceFileCoord]
):
    def generate_source_file_coords(
        self,
        processing_region_ds: xr.Dataset,
        data_var_group: Sequence[DataVar[BaseInternalAttrs]],
    ) -> Sequence[GooglePardigNrtSourceFileCoord]:
        if not data_var_group:
            return []
        times = processing_region_ds.get_index("time")
        assert times[0] >= _CURRENT_START, "Expected a region of single-frame NRT data"
        return [GooglePardigNrtSourceFileCoord(time=time) for time in times]

    def download_file(self, coord: GooglePardigNrtSourceFileCoord) -> Path:
        source = gcs_store(SOURCE_URL)
        store = ObjectStore(source, read_only=True)
        for axis in ("latitude", "longitude"):
            grid = zarr.open_array(
                store,
                path=f"{coord.source_path}/{axis}",
                mode="r",
                zarr_format=3,
                config={"read_missing_chunks": False},
            )
            expected = self.template_ds.coords[axis].values
            assert grid.shape == expected.shape, (
                f"{coord.time}: PARDIG-NRT {axis} shape {grid.shape} != {expected.shape}"
            )
            # Frame longitudes can differ by float64 roundoff from the historical grid.
            assert np.allclose(grid[:], expected, rtol=0, atol=6e-14), (
                f"{coord.time}: PARDIG-NRT {axis} differs from the output grid"
            )

        key = coord.precipitation_key
        path = get_local_path(self.dataset_id, key)
        download_to_disk(source, key, path)
        return path

    def read_data(
        self,
        coord: GooglePardigNrtSourceFileCoord,
        data_var: DataVar[BaseInternalAttrs],  # noqa: ARG002
    ) -> ArrayFloat32:
        assert coord.downloaded_path is not None
        compressed = coord.downloaded_path.read_bytes()
        rates = np.frombuffer(Zstd().decode(compressed), dtype="<f4").reshape(
            GRID_SHAPE
        )
        return rates / np.float32(PRECIPITATION_RATE_DIVISOR)
