from collections.abc import Callable, Sequence
from pathlib import Path
from typing import ClassVar

import pandas as pd
import xarray as xr
from pydantic import PrivateAttr
from zarr.abc.store import Store
from zarr.storage import ObjectStore

from reformatters.common.config_models import BaseInternalAttrs, DataVar
from reformatters.common.download import SourceAccessError, gcs_store
from reformatters.common.iterating import group_by, item
from reformatters.common.logging import get_logger
from reformatters.common.region_job import RegionJob
from reformatters.common.types import AppendDim, DatetimeLike, Timedelta, Timestamp
from reformatters.common.virtual_region_job import VirtualRef, VirtualRegionJob
from reformatters.google.pardig.nrt_source import (
    SOURCE_URL,
    GooglePardigNrtSourceFileCoord,
    validate_nrt_grid,
)
from reformatters.google.pardig.source_listing import list_available_chunks

log = get_logger(__name__)

# The :47 fire selects the batch ending at :30, before the next batch starts at :45.
_BATCH_END_LAG = pd.Timedelta(minutes=75)


class GooglePardigNrtAnalysisVirtualRegionJob(
    VirtualRegionJob[DataVar[BaseInternalAttrs], GooglePardigNrtSourceFileCoord]
):
    operational_update_window: ClassVar[Timedelta] = pd.Timedelta(hours=24)
    retain_failed_files: ClassVar[bool] = True
    _grid_checked: bool = PrivateAttr(default=False)

    @classmethod
    def operational_update_jobs(
        cls,
        primary_store: Store,
        tmp_store: Path,
        get_template_fn: Callable[[DatetimeLike], xr.DataTree],
        append_dim: AppendDim,
        all_data_vars: Sequence[DataVar[BaseInternalAttrs]],
        reformat_job_name: str,
        job_fire_time: Timestamp | None = None,
    ) -> tuple[
        Sequence[RegionJob[DataVar[BaseInternalAttrs], GooglePardigNrtSourceFileCoord]],
        xr.DataTree,
    ]:
        return super().operational_update_jobs(
            primary_store,
            tmp_store,
            get_template_fn,
            append_dim,
            all_data_vars,
            reformat_job_name,
            job_fire_time=(job_fire_time or pd.Timestamp.now()) - _BATCH_END_LAG,
        )

    def generate_source_file_coords(
        self,
        processing_region_ds: xr.Dataset,
        data_var_group: Sequence[DataVar[BaseInternalAttrs]],
    ) -> Sequence[GooglePardigNrtSourceFileCoord]:
        if not data_var_group:
            return []
        return [
            GooglePardigNrtSourceFileCoord(time=label)
            for label in processing_region_ds.get_index("time")
        ]

    def discover_available(
        self, pending: list[GooglePardigNrtSourceFileCoord]
    ) -> list[tuple[GooglePardigNrtSourceFileCoord, int]]:
        if not pending:
            return []
        store = gcs_store(SOURCE_URL)
        available = []
        # Bound each listing even when the pending days are far apart.
        for day in group_by(pending, lambda coord: coord.time.date()):
            by_key = {coord.precipitation_key: coord for coord in day}
            required_before = {
                key: (
                    f"{coord.source_path}/latitude/c/0",
                    f"{coord.source_path}/latitude/zarr.json",
                    f"{coord.source_path}/longitude/c/0",
                    f"{coord.source_path}/longitude/zarr.json",
                )
                for key, coord in by_key.items()
            }
            first = min(by_key).partition("/")[0]
            available.extend(
                list_available_chunks(
                    store, by_key, first, required_before=required_before
                )
            )
        if available and not self._grid_checked:
            coord, _ = available[0]
            try:
                validate_nrt_grid(
                    coord, self.template_ds, ObjectStore(store, read_only=True)
                )
            except AssertionError, SourceAccessError:
                raise
            except Exception:
                log.exception(f"Could not read PARDIG-NRT grid for {coord.get_url()}")
                return []
            self._grid_checked = True
        return available

    def file_refs(
        self, coord: GooglePardigNrtSourceFileCoord, file_size: int
    ) -> list[VirtualRef]:
        return [
            VirtualRef(
                data_var=item(self.data_vars),
                out_loc=coord.out_loc(),
                location=coord.get_url(),
                offset=0,
                length=file_size,
            )
        ]
