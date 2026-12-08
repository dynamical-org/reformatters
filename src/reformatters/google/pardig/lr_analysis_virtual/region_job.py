from collections.abc import Callable, Sequence
from pathlib import Path
from typing import ClassVar

import obstore
import pandas as pd
import xarray as xr
from zarr.abc.store import Store

from reformatters.common.config_models import BaseInternalAttrs, DataVar
from reformatters.common.download import gcs_store
from reformatters.common.iterating import item
from reformatters.common.region_job import RegionJob, SourceFileCoord
from reformatters.common.types import AppendDim, DatetimeLike, Timedelta, Timestamp
from reformatters.common.virtual_region_job import VirtualRef, VirtualRegionJob

from .template_config import (
    ARCHIVE_END,
    ARCHIVE_START,
    SOURCE_CHUNK_PERIOD,
    SOURCE_CHUNKS,
)

_BUCKET = "pardig_1"
_CHUNK_PREFIX = "LR/zarr/1999_to_2023/predictions.zarr/precipitation/c"
LOCATION_PREFIX = f"https://storage.googleapis.com/{_BUCKET}/{_CHUNK_PREFIX}/"


class GooglePardigLrSourceFileCoord(SourceFileCoord):
    time: Timestamp

    @property
    def chunk_index(self) -> int:
        elapsed = self.time.tz_localize("UTC") - ARCHIVE_START
        index, remainder = divmod(elapsed, SOURCE_CHUNK_PERIOD)
        assert remainder == pd.Timedelta(0), (
            f"{self.time} is not a PARDIG-LR chunk start"
        )
        return index

    def get_url(self) -> str:
        return f"{LOCATION_PREFIX}{self.chunk_index}/0/0"


class GooglePardigLrAnalysisVirtualRegionJob(
    VirtualRegionJob[DataVar[BaseInternalAttrs], GooglePardigLrSourceFileCoord]
):
    operational_update_window: ClassVar[Timedelta] = 2 * SOURCE_CHUNK_PERIOD

    @classmethod
    def operational_update_jobs(
        cls,
        primary_store: Store,
        tmp_store: Path,
        get_template_fn: Callable[[DatetimeLike], xr.DataTree],
        append_dim: AppendDim,
        all_data_vars: Sequence[DataVar[BaseInternalAttrs]],
        reformat_job_name: str,
        job_fire_time: Timestamp | None = None,  # noqa: ARG003
    ) -> tuple[
        Sequence[RegionJob[DataVar[BaseInternalAttrs], GooglePardigLrSourceFileCoord]],
        xr.DataTree,
    ]:
        """Provide the final two source chunks for static archive validation."""
        return super().operational_update_jobs(
            primary_store,
            tmp_store,
            get_template_fn,
            append_dim,
            all_data_vars,
            reformat_job_name,
            job_fire_time=ARCHIVE_END.tz_localize(None),
        )

    def generate_source_file_coords(
        self,
        processing_region_ds: xr.Dataset,
        data_var_group: Sequence[DataVar[BaseInternalAttrs]],
    ) -> Sequence[GooglePardigLrSourceFileCoord]:
        if not data_var_group:
            return []
        return [
            GooglePardigLrSourceFileCoord(time=label)
            for label in processing_region_ds.get_index("time")[:: SOURCE_CHUNKS[0]]
        ]

    def discover_available(
        self, pending: list[GooglePardigLrSourceFileCoord]
    ) -> list[tuple[GooglePardigLrSourceFileCoord, int]]:
        if not pending:
            return []
        by_key = {
            coord.get_url().removeprefix(LOCATION_PREFIX): coord for coord in pending
        }
        store = gcs_store(f"gs://{_BUCKET}/{_CHUNK_PREFIX}")
        # GCS lists in lexicographic order. Its exclusive offset must precede the first key.
        offset = min(by_key).removesuffix("/0")
        last_key = max(by_key)
        available = []
        for batch in obstore.list(store, offset=offset, chunk_size=1000):
            for meta in batch:
                key = meta["path"]
                if key > last_key:
                    return available
                if meta["size"] > 0 and (coord := by_key.pop(key, None)) is not None:
                    available.append((coord, meta["size"]))
                    if not by_key:
                        return available
        return available

    def file_refs(
        self, coord: GooglePardigLrSourceFileCoord, file_size: int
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
