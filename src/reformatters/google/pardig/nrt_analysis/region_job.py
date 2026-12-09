from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Self

import numpy as np
import pandas as pd
import xarray as xr
import zarr
from numcodecs import Zstd
from zarr.abc.store import Store
from zarr.storage import ObjectStore

from reformatters.common.config_models import BaseInternalAttrs, DataVar
from reformatters.common.download import download_to_disk, gcs_store, get_local_path
from reformatters.common.materialized_region_job import MaterializedRegionJob
from reformatters.common.types import AppendDim, ArrayFloat32, DatetimeLike, Timestamp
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
    @classmethod
    def operational_update_jobs(
        cls,
        primary_store: Store,
        tmp_store: Path,
        get_template_fn: Callable[[DatetimeLike], xr.DataTree],
        append_dim: AppendDim,
        all_data_vars: Sequence[DataVar[BaseInternalAttrs]],
        reformat_job_name: str,
        *,
        job_reference_time: Timestamp,
    ) -> tuple[Sequence[Self], xr.DataTree]:
        with xr.open_zarr(primary_store, chunks=None) as existing_ds:
            latest_time = pd.Timestamp(existing_ds.get_index(append_dim)[-1])
        template_ds = get_template_fn(job_reference_time)
        jobs = cls.get_jobs(
            tmp_store=tmp_store,
            template_ds=template_ds,
            append_dim=append_dim,
            all_data_vars=all_data_vars,
            reformat_job_name=reformat_job_name,
            filter_start=latest_time,
        )
        return jobs, template_ds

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
