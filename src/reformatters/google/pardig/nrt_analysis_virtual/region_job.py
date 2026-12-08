from collections.abc import Callable, Sequence
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
import xarray as xr
import zarr
from zarr.abc.store import Store
from zarr.storage import ObjectStore

from reformatters.common.config_models import BaseInternalAttrs, DataVar
from reformatters.common.download import gcs_store
from reformatters.common.iterating import group_by, item
from reformatters.common.region_job import RegionJob, SourceFileCoord
from reformatters.common.types import AppendDim, DatetimeLike, Timedelta, Timestamp
from reformatters.common.virtual_region_job import VirtualRef, VirtualRegionJob
from reformatters.google.pardig.source_listing import list_available_chunks

_BUCKET = "pardig_1"
_SOURCE_PREFIX = "NRT/zarr/2026_to_present"
_SOURCE_URL = f"gs://{_BUCKET}/{_SOURCE_PREFIX}"
LOCATION_PREFIX = f"https://storage.googleapis.com/{_BUCKET}/{_SOURCE_PREFIX}/"
# The :47 fire selects the batch ending at :30, before the next batch starts at :45.
_BATCH_END_LAG = pd.Timedelta(minutes=75)


class GooglePardigNrtSourceFileCoord(SourceFileCoord):
    time: Timestamp

    @property
    def source_path(self) -> str:
        return f"{self.time:%Y%m%dT%H%M%S}/predictions.zarr"

    def get_url(self) -> str:
        return f"{LOCATION_PREFIX}{self.source_path}/precipitation/c/0/0"


class GooglePardigNrtAnalysisVirtualRegionJob(
    VirtualRegionJob[DataVar[BaseInternalAttrs], GooglePardigNrtSourceFileCoord]
):
    operational_update_window: ClassVar[Timedelta] = pd.Timedelta(hours=24)
    retain_failed_files: ClassVar[bool] = True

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
        store = gcs_store(_SOURCE_URL)
        available = []
        # Bound each listing even when the pending days are far apart.
        for day in group_by(pending, lambda coord: coord.time.date()):
            by_key = {
                coord.get_url().removeprefix(LOCATION_PREFIX): coord for coord in day
            }
            required_before = {
                key: (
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
        return available

    def file_refs(
        self, coord: GooglePardigNrtSourceFileCoord, file_size: int
    ) -> list[VirtualRef]:
        longitude = zarr.open_array(
            ObjectStore(gcs_store(_SOURCE_URL), read_only=True),
            path=f"{coord.source_path}/longitude",
            mode="r",
            zarr_format=3,
            config={"read_missing_chunks": False},
        )
        expected = self.template_ds.coords["longitude"].values
        assert longitude.shape == expected.shape, (
            f"{coord.time}: PARDIG-NRT longitude shape {longitude.shape} != {expected.shape}"
        )
        assert longitude.chunks == expected.shape, (
            f"{coord.time}: PARDIG-NRT longitude must be stored in one chunk"
        )
        assert np.allclose(longitude[:], expected, rtol=0, atol=6e-14), (
            f"{coord.time}: PARDIG-NRT longitudes differ from the output grid"
        )
        return [
            VirtualRef(
                data_var=item(self.data_vars),
                out_loc=coord.out_loc(),
                location=coord.get_url(),
                offset=0,
                length=file_size,
            )
        ]
