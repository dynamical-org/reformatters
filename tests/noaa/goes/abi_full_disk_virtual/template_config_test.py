import asyncio
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr
from zarr.core.buffer import default_buffer_prototype
from zarr.storage import MemoryStore

from reformatters.noaa.goes.abi_full_disk_virtual.template_config import (
    GRID_SIZE,
    NoaaGoesAbiDataVar,
    NoaaGoesAbiFullDiskVirtualTemplateConfig,
    spatial_coordinates,
)
from reformatters.noaa.goes_east.abi_full_disk_2017_2023_virtual.template_config import (
    NoaaGoesEastAbiFullDisk20172023VirtualTemplateConfig,
)
from reformatters.noaa.goes_east.abi_full_disk_virtual.template_config import (
    NoaaGoesEastAbiFullDiskVirtualTemplateConfig,
)
from reformatters.noaa.goes_west.abi_full_disk_2026_jul_nov_virtual.template_config import (
    NoaaGoesWestAbiFullDisk2026JulNovVirtualTemplateConfig,
)
from reformatters.noaa.goes_west.abi_full_disk_virtual.template_config import (
    NoaaGoesWestAbiFullDiskVirtualTemplateConfig,
)


def _var(
    config: NoaaGoesAbiFullDiskVirtualTemplateConfig, name: str
) -> NoaaGoesAbiDataVar:
    return next(var for var in config.data_vars if var.name == name)


def test_projection_coordinates_are_scan_angles_in_metres() -> None:
    y, x = spatial_coordinates()
    assert len(y) == len(x) == GRID_SIZE
    np.testing.assert_allclose([y[0], y[-1]], [5433893.3, -5433893.3], atol=0.1)
    np.testing.assert_allclose(x, -y, atol=1e-6)
    np.testing.assert_allclose(np.diff(y), -2004.017, atol=1e-3)


@pytest.mark.parametrize(
    ("config", "longitude"),
    [
        (NoaaGoesEastAbiFullDiskVirtualTemplateConfig(), -75.0),
        (NoaaGoesWestAbiFullDiskVirtualTemplateConfig(), -137.0),
    ],
)
def test_latitude_longitude_are_nan_off_the_disk(
    config: NoaaGoesAbiFullDiskVirtualTemplateConfig, longitude: float
) -> None:
    derived = config.derive_coordinates(
        xr.Dataset(coords={"time": [np.datetime64("2026-01-01T00:00")]})
    )
    _, latitudes = derived["latitude"]
    _, longitudes = derived["longitude"]
    centre = GRID_SIZE // 2
    np.testing.assert_allclose(latitudes[centre, centre], 0.0, atol=0.01)
    np.testing.assert_allclose(longitudes[centre, centre], longitude, atol=0.01)
    assert np.isnan(latitudes[0, 0])
    assert np.isnan(longitudes[-1, -1])
    # About 21.7 % of the grid views space.
    assert 0.2 < np.isnan(latitudes).mean() < 0.23


def test_platform_changes_at_the_handover() -> None:
    config = NoaaGoesEastAbiFullDiskVirtualTemplateConfig()
    times = pd.date_range("2025-04-07T15:00", periods=2, freq="10min")
    (dims, platforms) = config.derive_coordinates(xr.Dataset(coords={"time": times}))[
        "platform"
    ]
    assert dims == ("time",)
    assert list(platforms) == ["GOES-16", "GOES-19"]


def test_a_static_dataset_ends_at_its_last_slot() -> None:
    config = NoaaGoesEastAbiFullDisk20172023VirtualTemplateConfig()
    times = config.append_dim_coordinates(pd.Timestamp("2030-01-01"))
    assert times[0] == pd.Timestamp("2017-12-14T16:10")
    assert times[-1] == pd.Timestamp("2023-04-19T14:50")
    assert config.dataset_attributes.time_domain == (
        "2017-12-14 16:10:00 UTC to 2023-04-19 14:50:00 UTC"
    )
    operational = NoaaGoesEastAbiFullDiskVirtualTemplateConfig()
    end = pd.Timestamp("2030-01-01")
    assert operational.append_dim_coordinates(end)[-1] == end - pd.Timedelta("10min")


@pytest.mark.parametrize(
    ("config", "cmi_chunks", "dqf_chunks", "shuffled"),
    [
        (NoaaGoesEastAbiFullDisk20172023VirtualTemplateConfig(), 226, 226, False),
        (NoaaGoesEastAbiFullDiskVirtualTemplateConfig(), 226, 226, True),
        (NoaaGoesWestAbiFullDisk2026JulNovVirtualTemplateConfig(), 24, 48, True),
    ],
)
def test_encodings_follow_the_era(
    config: NoaaGoesAbiFullDiskVirtualTemplateConfig,
    cmi_chunks: int,
    dqf_chunks: int,
    shuffled: bool,
) -> None:
    assert len(config.data_vars) == 34
    for var in config.data_vars:
        if var.name.startswith("scan_"):
            assert var.encoding.chunks == (1,)
            continue
        compressors = [c["name"] for c in var.encoding.compressors or ()]
        assert compressors == (
            ["numcodecs.shuffle", "numcodecs.zlib"] if shuffled else ["numcodecs.zlib"]
        )
        rows = dqf_chunks if var.name.startswith("quality_flag") else cmi_chunks
        columns = GRID_SIZE if rows != 226 else 226
        assert var.encoding.chunks == (1, rows, columns)


@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize(
    "name", ["brightness_temperature_band_13", "reflectance_factor_band_2"]
)
def test_imagery_encoding_decodes_source_chunks(
    tmp_path: Path, name: str, shuffle: bool
) -> None:
    config = (
        NoaaGoesEastAbiFullDiskVirtualTemplateConfig()
        if shuffle
        else NoaaGoesEastAbiFullDisk20172023VirtualTemplateConfig()
    )
    var = _var(config, name)
    raw = np.random.default_rng(0).integers(0, 4096, (226, 226)).astype(np.uint16)
    raw[:20, :20] = 65535

    decoded = _decode_source_chunk(tmp_path, var, raw.view(np.int16), shuffle)

    band = var.internal_attrs.source_name
    scale, offset = _SOURCE_SCALES[band]
    expected = np.where(raw == 65535, np.nan, raw * scale + offset)
    np.testing.assert_array_equal(np.isnan(decoded), np.isnan(expected))
    np.testing.assert_allclose(decoded, expected, rtol=0, atol=scale * 1e-3)


@pytest.mark.parametrize("shuffle", [False, True])
def test_quality_flag_encoding_decodes_source_chunks(
    tmp_path: Path, shuffle: bool
) -> None:
    config = (
        NoaaGoesEastAbiFullDiskVirtualTemplateConfig()
        if shuffle
        else NoaaGoesEastAbiFullDisk20172023VirtualTemplateConfig()
    )
    var = _var(config, "quality_flag_band_13")
    raw = np.random.default_rng(0).integers(0, 5, (226, 226)).astype(np.uint8)
    raw[:20, :20] = 255

    decoded = _decode_source_chunk(tmp_path, var, raw.view(np.int8), shuffle)

    np.testing.assert_array_equal(decoded, raw)


# The source attributes of CMI_C13 and CMI_C02 as float32, independent of the config.
_SOURCE_SCALES = {
    "CMI_C13": (float(np.float32(0.06145332)), float(np.float32(89.62))),
    "CMI_C02": (float(np.float32(0.00031746)), 0.0),
}


def _decode_source_chunk(
    tmp_path: Path, var: NoaaGoesAbiDataVar, values: np.ndarray, shuffle: bool
) -> np.ndarray:
    """Write `values` as one HDF5 chunk with the source's filters and decode its raw
    bytes through `var`'s zarr encoding."""
    with h5py.File(tmp_path / "source.nc", "w", libver=("v108", "v108")) as h5:
        ds = h5.create_dataset(
            "data",
            data=values,
            chunks=values.shape,
            shuffle=shuffle,
            compression="gzip",
            compression_opts=1,
        )
        _, chunk = ds.id.read_direct_chunk((0, 0))
    encoding = var.encoding
    store = MemoryStore()
    array = zarr.create_array(
        store=store,
        shape=(1, *values.shape),
        chunks=(1, *values.shape),
        dtype=encoding.dtype,
        fill_value=encoding.fill_value,
        filters=encoding.filters or (),
        serializer=encoding.serializer or "auto",
        compressors=encoding.compressors or (),
    )
    buffer = default_buffer_prototype().buffer.from_bytes(chunk)
    asyncio.run(store.set("c/0/0/0", buffer))
    return np.asarray(array[0])


def test_the_description_notes_mode_3_where_a_dataset_holds_it() -> None:
    early = NoaaGoesEastAbiFullDisk20172023VirtualTemplateConfig().dataset_attributes
    late = NoaaGoesEastAbiFullDiskVirtualTemplateConfig().dataset_attributes
    assert "every 15 minutes" in early.description
    assert "every 15 minutes" not in late.description
