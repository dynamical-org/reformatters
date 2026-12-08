from collections.abc import Callable, Iterable, Iterator, Sequence
from itertools import groupby
from pathlib import Path
from typing import ClassVar, TypedDict

import httpx
import pandas as pd
import xarray as xr
from zarr.abc.store import Store

from reformatters.common.config_models import BaseInternalAttrs, DataVar
from reformatters.common.iterating import item
from reformatters.common.region_job import RegionJob, SourceFileCoord
from reformatters.common.retry import retry
from reformatters.common.types import AppendDim, DatetimeLike, Timedelta, Timestamp
from reformatters.common.virtual_region_job import VirtualRef, VirtualRegionJob

from .template_config import (
    ARCHIVE_END,
    ARCHIVE_START,
    SOURCE_CHUNK_PERIOD,
    SOURCE_CHUNKS,
)

_BUCKET = "pardig_1"
_CHUNK_PREFIX = "LR/zarr/1999_to_2023/predictions.zarr/precipitation/c/"
_LIST_URL = f"https://storage.googleapis.com/storage/v1/b/{_BUCKET}/o"
LOCATION_PREFIX = f"https://storage.googleapis.com/{_BUCKET}/{_CHUNK_PREFIX}"


class _ObjectMetadata(TypedDict):
    name: str
    size: str


class _ListingPage(TypedDict, total=False):
    items: list[_ObjectMetadata]
    nextPageToken: str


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
        by_index = {coord.chunk_index: coord for coord in pending}
        available = []
        with httpx.Client(timeout=30) as client:
            for start, end in _listing_ranges(by_index):
                params = {
                    "prefix": _CHUNK_PREFIX,
                    "startOffset": f"{_CHUNK_PREFIX}{start}",
                    "endOffset": f"{_CHUNK_PREFIX}{end}",
                    "matchGlob": f"{_CHUNK_PREFIX}*/0/0",
                    "fields": "nextPageToken,items(name,size)",
                    "maxResults": "1000",
                }
                while True:
                    page = _list_page(client, params)
                    for object_metadata in page.get("items", []):
                        key = object_metadata["name"]
                        index = int(
                            key.removeprefix(_CHUNK_PREFIX).removesuffix("/0/0")
                        )
                        if (coord := by_index.get(index)) is not None:
                            size = int(object_metadata["size"])
                            assert size > 0, f"Empty PARDIG-LR source chunk {key}"
                            available.append((coord, size))
                    if not (token := page.get("nextPageToken")):
                        break
                    params["pageToken"] = token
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


def _listing_ranges(indices: Iterable[int]) -> Iterator[tuple[str, str]]:
    # Decimal indices sort numerically within one width. Merge overlapping GCS
    # key ranges across widths so each worker lists any given prefix at most once.
    ranges = []
    for _, group in groupby(sorted(indices), key=lambda index: len(str(index))):
        batch = list(group)
        ranges.append((f"{batch[0]}/0/0", f"{batch[-1]}/0/1"))

    sorted_ranges = iter(sorted(ranges))
    if (first := next(sorted_ranges, None)) is None:
        return
    start, end = first
    for lower, upper in sorted_ranges:
        if lower > end:
            yield start, end
            start, end = lower, upper
        else:
            end = max(end, upper)
    yield start, end


def _list_page(client: httpx.Client, params: dict[str, str]) -> _ListingPage:
    def get() -> httpx.Response:
        response = client.get(_LIST_URL, params=params)
        if response.status_code in {408, 429} or response.status_code >= 500:
            response.raise_for_status()
        return response

    response = retry(
        get, retryable_exceptions=(httpx.RequestError, httpx.HTTPStatusError)
    )
    response.raise_for_status()
    return response.json()
