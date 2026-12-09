from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd
import xarray as xr

from reformatters.common.config_models import BaseInternalAttrs, DataVar
from reformatters.common.materialized_region_job import MaterializedRegionJob
from reformatters.common.region_job import CoordinateValue
from reformatters.common.types import ArrayFloat32, Dim
from reformatters.google.pardig.historical_source import (
    HistoricalMapCoord,
    download_historical_map,
    historical_map_coords,
    read_historical_map,
)
from reformatters.google.pardig.lr_archive import (
    ARCHIVE_END,
    ARCHIVE_START,
    SOURCE_BUCKET,
    SOURCE_MAP_PREFIX,
)


class GooglePardigLrAnalysisRegionJob(
    MaterializedRegionJob[DataVar[BaseInternalAttrs], HistoricalMapCoord]
):
    def generate_source_file_coords(
        self,
        processing_region_ds: xr.Dataset,
        data_var_group: Sequence[DataVar[BaseInternalAttrs]],
    ) -> Sequence[HistoricalMapCoord]:
        if not data_var_group:
            return []
        times = processing_region_ds.get_index("time")
        assert isinstance(times, pd.DatetimeIndex)
        return historical_map_coords(
            times,
            source_url=f"gs://{SOURCE_BUCKET}/{SOURCE_MAP_PREFIX}",
            archive_start=ARCHIVE_START,
            archive_end=ARCHIVE_END,
        )

    def write_indexer(
        self, coord: HistoricalMapCoord
    ) -> Mapping[Dim, CoordinateValue | slice]:
        return coord.write_indexer()

    def download_file(self, coord: HistoricalMapCoord) -> Path:
        return download_historical_map(coord, self.template_ds, self.dataset_id)

    def read_data(
        self,
        coord: HistoricalMapCoord,
        data_var: DataVar[BaseInternalAttrs],  # noqa: ARG002
    ) -> ArrayFloat32:
        return read_historical_map(coord)
