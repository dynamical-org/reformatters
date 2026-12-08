from collections.abc import Callable, Sequence
from itertools import chain
from pathlib import Path
from typing import ClassVar

import obstore
import pandas as pd
import xarray as xr
import zarr
from zarr.abc.store import Store

from reformatters.common.config_models import BaseInternalAttrs, DataVar
from reformatters.common.download import gcs_store
from reformatters.common.iterating import group_by, item
from reformatters.common.region_job import RegionJob, SourceFileCoord
from reformatters.common.types import AppendDim, DatetimeLike, Timedelta, Timestamp
from reformatters.common.virtual_region_job import VirtualRef, VirtualRegionJob

_BUCKET = "pardig_1"
_SOURCE_PREFIX = "NRT/zarr/2026_to_present"
LOCATION_PREFIX = f"https://storage.googleapis.com/{_BUCKET}/{_SOURCE_PREFIX}/"
# The :47 fire selects the batch ending at :30, before the next batch starts at :45.
_BATCH_END_LAG = pd.Timedelta(minutes=75)


class GooglePardigNrtSourceFileCoord(SourceFileCoord):
    time: Timestamp

    def get_url(self) -> str:
        return f"{LOCATION_PREFIX}{self.time:%Y%m%dT%H%M%S}/predictions.zarr/precipitation/c/0/0"


class GooglePardigNrtAnalysisVirtualRegionJob(
    VirtualRegionJob[DataVar[BaseInternalAttrs], GooglePardigNrtSourceFileCoord]
):
    operational_update_window: ClassVar[Timedelta] = pd.Timedelta(hours=24)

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
        jobs, template = super().operational_update_jobs(
            primary_store,
            tmp_store,
            get_template_fn,
            append_dim,
            all_data_vars,
            reformat_job_name,
            job_fire_time=(job_fire_time or pd.Timestamp.now()) - _BATCH_END_LAG,
        )
        job = item(jobs)
        stored_size = zarr.open_array(primary_store, path=append_dim, mode="r").shape[0]
        # After an outage, start at the stored edge even if it's outside the repair window.
        region = slice(min(job.region.start, max(0, stored_size - 1)), job.region.stop)
        return [job.model_copy(update={"region": region})], template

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
        store = gcs_store(f"gs://{_BUCKET}/{_SOURCE_PREFIX}")
        available = []
        # Bound each listing even when the pending days are far apart.
        for day in group_by(pending, lambda coord: coord.time.date()):
            by_key = {
                coord.get_url().removeprefix(LOCATION_PREFIX): coord for coord in day
            }
            first = min(by_key).partition("/")[0]
            last = max(by_key)
            for meta in chain.from_iterable(
                obstore.list(store, offset=first, chunk_size=1000)
            ):
                key = meta["path"]
                if key > last:
                    break
                if meta["size"] > 0 and (coord := by_key.pop(key, None)) is not None:
                    available.append((coord, meta["size"]))
                    if not by_key:
                        break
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
