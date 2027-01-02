from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import obstore
import pandas as pd
import xarray as xr
from pydantic import PrivateAttr
from zarr.abc.store import Store

from reformatters.common.config_models import DataVar
from reformatters.common.download import s3_store
from reformatters.common.hdf5_chunk_index import Hdf5Array, read_hdf5_arrays
from reformatters.common.logging import get_logger
from reformatters.common.region_job import CoordinateValue, RegionJob, SourceFileCoord
from reformatters.common.types import AppendDim, DatetimeLike, Dim, Timedelta, Timestamp
from reformatters.common.virtual_region_job import VirtualRef, VirtualRegionJob

from .coverage import (
    PRODUCT,
    SOURCE_REGION,
    Coverage,
    Satellite,
    SourceFile,
    bucket,
    choose_file,
    parse_source_file,
    satellites_at,
)
from .template_config import (
    GRID_SIZE,
    SCAN_TIME_NAMES,
    NoaaGoesAbiDataVar,
)

log = get_logger(__name__)

# HDF5 filter ids and the zarr codecs that decode them.
_FILTER_CODECS = {1: "numcodecs.zlib", 2: "numcodecs.shuffle"}
_SHUFFLE = 2


class NoaaGoesAbiFullDiskVirtualSourceFileCoord(SourceFileCoord):
    """The source file for one 10 minute slot. Its name, which holds the scan's start,
    end and creation times, is known once discover_available lists it."""

    time: Timestamp
    satellite: Satellite
    # Discovery sets the key on the pending coord; the write loop tracks coord identity.
    _key: str | None = PrivateAttr(default=None)

    def directory(self) -> str:
        return f"{PRODUCT}/{self.time:%Y/%j/%H}/"

    def set_key(self, key: str) -> None:
        self._key = key

    @property
    def key(self) -> str:
        assert self._key is not None, f"{self.get_url()} has not been discovered"
        return self._key

    def get_url(self) -> str:
        """The source file's URL, or before discovery the pattern its name matches."""
        name = (
            self._key
            or f"{self.directory()}OR_{PRODUCT}-M*_{self.satellite}_s{self.time:%Y%j%H}{self.time.minute // 10}*.nc"
        )
        return f"s3://{bucket(self.satellite)}/{name}"

    def out_loc(self) -> Mapping[Dim, CoordinateValue]:
        return {"time": self.time}


class NoaaGoesAbiFullDiskVirtualRegionJob(
    VirtualRegionJob[NoaaGoesAbiDataVar, NoaaGoesAbiFullDiskVirtualSourceFileCoord]
):
    """Shared region job of the GOES ABI full disk virtual datasets. A subclass sets
    `coverage`."""

    coverage: ClassVar[Coverage]
    operational_update_window: ClassVar[Timedelta] = pd.Timedelta("2h")
    listing_concurrency: ClassVar[int] = 16

    def generate_source_file_coords(
        self,
        processing_region_ds: xr.Dataset,
        data_var_group: Sequence[NoaaGoesAbiDataVar],  # noqa: ARG002 - every file holds every variable
    ) -> Sequence[NoaaGoesAbiFullDiskVirtualSourceFileCoord]:
        times = pd.DatetimeIndex(processing_region_ds["time"].values)
        return [
            NoaaGoesAbiFullDiskVirtualSourceFileCoord(time=time, satellite=sat)
            for time, sat in zip(
                times, satellites_at(self.coverage.slot, times), strict=True
            )
            if self.coverage.expects_scan(time)
        ]

    def discover_available(
        self, pending: list[NoaaGoesAbiFullDiskVirtualSourceFileCoord]
    ) -> list[tuple[NoaaGoesAbiFullDiskVirtualSourceFileCoord, int]]:
        directories = sorted({(c.satellite, c.directory()) for c in pending})
        with ThreadPoolExecutor(self.listing_concurrency) as pool:
            listings = dict(
                zip(directories, pool.map(_list_directory, directories), strict=True)
            )
        available = []
        for coord in pending:
            files = listings[(coord.satellite, coord.directory())]
            chosen = choose_file(files, coord.satellite, coord.time)
            if chosen is not None:
                coord.set_key(chosen.key)
                available.append((coord, chosen.size))
        return available

    @classmethod
    def operational_update_jobs(
        cls,
        primary_store: Store,
        tmp_store: Path,
        get_template_fn: Callable[[DatetimeLike], xr.DataTree],
        append_dim: AppendDim,
        all_data_vars: Sequence[NoaaGoesAbiDataVar],
        reformat_job_name: str,
        job_fire_time: Timestamp | None = None,
    ) -> tuple[
        Sequence[
            RegionJob[NoaaGoesAbiDataVar, NoaaGoesAbiFullDiskVirtualSourceFileCoord]
        ],
        xr.DataTree,
    ]:
        # A dataset whose coverage has ended is validated over its last slots.
        if cls.coverage.end is not None:
            job_fire_time = min(job_fire_time or pd.Timestamp.now(), cls.coverage.end)
        return super().operational_update_jobs(
            primary_store,
            tmp_store,
            get_template_fn,
            append_dim,
            all_data_vars,
            reformat_job_name,
            job_fire_time,
        )

    def representative_var(
        self,
        coord: NoaaGoesAbiFullDiskVirtualSourceFileCoord,  # noqa: ARG002 - every file holds it
    ) -> NoaaGoesAbiDataVar:
        # scan_start_time is in every file, including scans that cover part of the disk.
        return next(
            (var for var in self.data_vars if var.name == "scan_start_time"),
            self.data_vars[0],
        )

    def representative_probe_loc(
        self,
        coord: NoaaGoesAbiFullDiskVirtualSourceFileCoord,
        var: DataVar[Any],
    ) -> Mapping[Dim, CoordinateValue]:
        if var.name in SCAN_TIME_NAMES:
            return coord.out_loc()
        # The chunk at the disk centre, which every complete scan stores. Files before
        # 2026-11-18 20:20 do not store the off-disk corner chunks.
        assert isinstance(var.encoding.chunks, tuple)
        _, rows, columns = var.encoding.chunks
        centre = GRID_SIZE // 2
        spatial = self.template_ds.dataset
        return {
            **coord.out_loc(),
            "y": spatial["y"].values[centre // rows * rows],
            "x": spatial["x"].values[centre // columns * columns],
        }

    def file_refs(
        self, coord: NoaaGoesAbiFullDiskVirtualSourceFileCoord, file_size: int
    ) -> list[VirtualRef]:
        store = s3_store(f"s3://{bucket(coord.satellite)}", region=SOURCE_REGION)
        names = sorted({var.internal_attrs.source_name for var in self.data_vars})
        arrays = read_hdf5_arrays(store, coord.key, file_size, names)
        url = coord.get_url()
        y = self.template_ds.dataset["y"].values
        x = self.template_ds.dataset["x"].values
        refs = []
        for var in self.data_vars:
            array = arrays.get(var.internal_attrs.source_name)
            if array is None:
                log.warning(f"{url} has no {var.internal_attrs.source_name}")
                continue
            _check_source_layout(var, array, url)
            if var.name in SCAN_TIME_NAMES:
                (chunk,) = array.chunks
                offset = chunk.byte_offset + var.internal_attrs.source_byte_offset
                refs.append(VirtualRef(var, coord.out_loc(), url, offset, 8))
                continue
            refs.extend(
                VirtualRef(
                    var,
                    {"time": coord.time, "y": y[row], "x": x[column]},
                    url,
                    chunk.byte_offset,
                    chunk.byte_length,
                )
                for chunk in array.chunks
                for row, column in (chunk.offset,)
            )
        return refs


def _list_directory(directory: tuple[Satellite, str]) -> list[SourceFile]:
    sat, prefix = directory
    store = s3_store(f"s3://{bucket(sat)}", region=SOURCE_REGION)
    return [
        source_file
        for batch in obstore.list(store, prefix=prefix, chunk_size=1000)
        for meta in batch
        if (source_file := parse_source_file(meta["path"], meta["size"])) is not None
    ]


def _check_source_layout(var: NoaaGoesAbiDataVar, array: Hdf5Array, url: str) -> None:
    """Raise ValueError unless `var`'s encoding decodes the source dataset's chunks."""
    if var.name in SCAN_TIME_NAMES:
        expected = ("contiguous", (2,), (2,))
    else:
        assert isinstance(var.encoding.chunks, tuple)
        expected = ("chunked", (GRID_SIZE, GRID_SIZE), var.encoding.chunks[1:])
    expected_codecs = tuple(
        (codec["name"], codec["configuration"].get("elementsize"))
        for codec in var.encoding.compressors or ()
    )
    actual = (array.layout, array.shape, array.chunk_shape)
    codecs = tuple(
        (
            _FILTER_CODECS.get(f.id, f"hdf5 filter {f.id}"),
            f.client_data[0] if f.id == _SHUFFLE else None,
        )
        for f in array.filters
    )
    source_dtype = np.dtype(var.internal_attrs.source_dtype)
    if (actual, codecs, array.dtype) != (expected, expected_codecs, source_dtype):
        raise ValueError(
            f"{url} {var.internal_attrs.source_name}: layout {actual}, codecs "
            f"{codecs}, dtype {array.dtype} do not match {var.name}'s encoding "
            f"{expected}, {expected_codecs}, {source_dtype}"
        )
