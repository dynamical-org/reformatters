from collections.abc import Mapping
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import zarr
from numcodecs import Zstd
from zarr.codecs import BytesCodec, ZstdCodec
from zarr.storage import ObjectStore

from reformatters.common.download import download_to_disk, gcs_store, get_local_path
from reformatters.common.region_job import CoordinateValue, SourceFileCoord
from reformatters.common.types import ArrayFloat32, Dim, Timestamp
from reformatters.google.pardig.template_config import (
    FREQUENCY,
    GRID_SHAPE,
    PRECIPITATION_RATE_DIVISOR,
)

_PLANES_PER_MAP = 4


class HistoricalMapCoord(SourceFileCoord):
    source_url: str
    chunk_index: int
    time: Timestamp
    first_plane: int
    last_plane: int

    @property
    def key(self) -> str:
        return f"precipitation/c/{self.chunk_index}/0/0"

    def get_url(self) -> str:
        return f"https://storage.googleapis.com/{self.source_url.removeprefix('gs://')}/{self.key}"

    def out_loc(self) -> Mapping[Dim, CoordinateValue]:
        return {"time": self.time}

    def write_indexer(self) -> Mapping[Dim, CoordinateValue | slice]:
        start = self.time - (self.last_plane - self.first_plane) * FREQUENCY
        return {"time": slice(start, self.time)}


def historical_map_coords(
    times: pd.DatetimeIndex,
    *,
    source_url: str,
    archive_start: Timestamp,
    archive_end: Timestamp,
) -> list[HistoricalMapCoord]:
    """Select maps overlapping a contiguous UTC region and clip to the exclusive archive end."""
    if times.empty:
        return []
    start = archive_start.tz_convert(None)
    first = max(times[0], start)
    last = min(times[-1], archive_end.tz_convert(None) - FREQUENCY)
    if first > last:
        return []

    first_offset, first_remainder = divmod(first - start, FREQUENCY)
    last_offset, last_remainder = divmod(last - start, FREQUENCY)
    assert first_remainder == last_remainder == pd.Timedelta(0)

    coords = []
    for chunk_index in range(
        first_offset // _PLANES_PER_MAP, last_offset // _PLANES_PER_MAP + 1
    ):
        chunk_start = chunk_index * _PLANES_PER_MAP
        first_plane = max(0, first_offset - chunk_start)
        last_plane = min(_PLANES_PER_MAP - 1, last_offset - chunk_start)
        coords.append(
            HistoricalMapCoord(
                source_url=source_url,
                chunk_index=chunk_index,
                time=start + (chunk_start + last_plane) * FREQUENCY,
                first_plane=first_plane,
                last_plane=last_plane,
            )
        )
    return coords


def validate_precipitation_metadata(
    rate: zarr.Array, expected_chunks: tuple[int, ...], source: str
) -> None:
    assert rate.chunks == expected_chunks, f"{source}: unexpected precipitation chunks"
    assert rate.shards is None, f"{source}: expected unsharded precipitation"
    assert rate.dtype == np.dtype("float32"), (
        f"{source}: expected float32 precipitation"
    )
    assert rate.serializer == BytesCodec(endian="little"), (
        f"{source}: expected little-endian precipitation"
    )
    assert not rate.filters, f"{source}: unexpected precipitation filters"
    compressors = rate.compressors
    assert len(compressors) == 1, f"{source}: expected one precipitation compressor"
    assert isinstance(compressors[0], ZstdCodec), (
        f"{source}: expected Zstd precipitation"
    )
    assert rate.attrs.get("units") == "m h**-1", (
        f"{source}: unexpected precipitation units"
    )
    assert np.isnan(rate.fill_value), f"{source}: expected NaN fill"


@cache
def _historical_grid(source_url: str) -> dict[str, np.ndarray]:
    store = ObjectStore(gcs_store(source_url), read_only=True)
    rate = zarr.open_array(store, path="precipitation", mode="r", zarr_format=3)
    validate_precipitation_metadata(rate, (_PLANES_PER_MAP, *GRID_SHAPE), source_url)
    return {
        axis: np.asarray(
            zarr.open_array(
                store,
                path=axis,
                mode="r",
                zarr_format=3,
                config={"read_missing_chunks": False},
            )[:]
        )
        for axis in ("latitude", "longitude")
    }


def download_historical_map(
    coord: HistoricalMapCoord, template_ds: xr.DataTree, dataset_id: str
) -> Path:
    for axis, grid in _historical_grid(coord.source_url).items():
        expected = template_ds.coords[axis].values
        assert grid.shape == expected.shape, (
            f"{coord.source_url}: PARDIG {axis} shape {grid.shape} != {expected.shape}"
        )
        assert np.allclose(grid, expected, rtol=0, atol=6e-14), (
            f"{coord.source_url}: PARDIG {axis} differs from the output grid"
        )

    path = get_local_path(dataset_id, coord.key)
    download_to_disk(gcs_store(coord.source_url), coord.key, path)
    return path


def read_historical_map(coord: HistoricalMapCoord) -> ArrayFloat32:
    assert coord.downloaded_path is not None
    compressed = coord.downloaded_path.read_bytes()
    rates = np.frombuffer(Zstd().decode(compressed), dtype="<f4").reshape(
        _PLANES_PER_MAP, *GRID_SHAPE
    )
    return rates[coord.first_plane : coord.last_plane + 1] / np.float32(
        PRECIPITATION_RATE_DIVISOR
    )
