from collections.abc import Sequence
from typing import Any, ClassVar, Literal, NamedTuple

import numpy as np
import pandas as pd
import pyproj
import xarray as xr
from pydantic import computed_field
from zarr.codecs import BytesCodec, CastValue, ScaleOffset, Shuffle, Zlib

from reformatters.common.config_models import (
    ROOT,
    BaseInternalAttrs,
    Coordinate,
    CoordinateAttrs,
    DatasetAttributes,
    DataVar,
    DataVarAttrs,
    Encoding,
    StatisticsApproximate,
)
from reformatters.common.projection import latitude_longitude_grids
from reformatters.common.template_config import SPATIAL_REF_COORDS, TemplateConfig
from reformatters.common.types import (
    AppendDim,
    Array1D,
    Array2D,
    CodecConfig,
    DatetimeLike,
    Dim,
    Dims,
    Timedelta,
)
from reformatters.common.zarr import (
    BLOSC_4BYTE_ZSTD_LEVEL3_SHUFFLE,
    BLOSC_8BYTE_ZSTD_LEVEL3_SHUFFLE,
)

from .coverage import (
    MODE_6_START,
    PROJECTION_LONGITUDES,
    SLOT_FREQUENCY,
    Coverage,
    Slot,
    satellites,
    satellites_at,
)

GRID_SIZE = 5424
TILE_SIZE = 226
_STRIP_ROWS = {"CMI": 24, "DQF": 48}
# Satellite height above the ellipsoid. The source's x and y are scan angles in
# radians; times this height they are projection coordinates in metres.
_PERSPECTIVE_POINT_HEIGHT = 35786023.0
# The source stores scan angles as int16 indexes with these float32 scale factors and
# offsets: x = index * scale - offset, y = offset - index * scale.
_SCAN_ANGLE_SCALE = 5.6000000768108293e-05
_SCAN_ANGLE_OFFSET = 0.15184399485588074
SCAN_TIME_NAMES = ("scan_start_time", "scan_end_time")
_CMI_FILL = 65535
_DQF_FILL = 255


class _Band(NamedTuple):
    number: int
    wavelength_um: float
    scale_factor: float
    add_offset: float

    @property
    def is_reflectance(self) -> bool:
        return self.number <= 6

    @property
    def quantity(self) -> str:
        if self.is_reflectance:
            return "reflectance factor"
        return "brightness temperature at top of atmosphere"

    @property
    def label(self) -> str:
        return f"band {self.number} ({self.wavelength_um:g} µm)"


# Each band's float32 scale_factor and add_offset, identical in every source file
# these datasets reference.
_BANDS = (
    _Band(1, 0.47, 0.00031746001332066953, 0.0),
    _Band(2, 0.64, 0.00031746001332066953, 0.0),
    _Band(3, 0.87, 0.00031746001332066953, 0.0),
    _Band(4, 1.38, 0.00031746001332066953, 0.0),
    _Band(5, 1.61, 0.00031746001332066953, 0.0),
    _Band(6, 2.25, 0.00031746001332066953, 0.0),
    _Band(7, 3.89, 0.013096179813146591, 197.30999755859375),
    _Band(8, 6.17, 0.042249858379364014, 138.0500030517578),
    _Band(9, 6.93, 0.042339108884334564, 137.6999969482422),
    _Band(10, 7.34, 0.04988918825984001, 126.91000366210938),
    _Band(11, 8.44, 0.05216431990265846, 127.69000244140625),
    _Band(12, 9.61, 0.047270338982343674, 117.48999786376953),
    _Band(13, 10.33, 0.06145332008600235, 89.62000274658203),
    _Band(14, 11.19, 0.059850748628377914, 96.19000244140625),
    _Band(15, 12.27, 0.05956082046031952, 97.37999725341797),
    _Band(16, 13.27, 0.055081531405448914, 92.69999694824219),
)
_OFF_DISK_COMMENT = "NaN outside the Earth disk, where the cell views space."


class NoaaGoesAbiInternalAttrs(BaseInternalAttrs):
    # Name of an HDF5 dataset in the root group of each source file.
    source_name: str
    source_dtype: Literal["<i2", "|i1", "<f8"]
    # Position of this variable's value in the source dataset's contiguous data.
    source_byte_offset: int = 0


class NoaaGoesAbiDataVar(DataVar[NoaaGoesAbiInternalAttrs]):
    pass


def grid_proj(slot: Slot) -> str:
    return (
        "+proj=geos +h=35786023 +a=6378137 +rf=298.2572221 "
        f"+lon_0={PROJECTION_LONGITUDES[slot]:g} +sweep=x +units=m +no_defs"
    )


def spatial_coordinates() -> tuple[Array1D[np.float64], Array1D[np.float64]]:
    """Projection y (descending) and x (ascending) of the cell centres, in metres."""
    index = np.arange(GRID_SIZE, dtype=np.float64)
    y = (_SCAN_ANGLE_OFFSET - index * _SCAN_ANGLE_SCALE) * _PERSPECTIVE_POINT_HEIGHT
    x = (index * _SCAN_ANGLE_SCALE - _SCAN_ANGLE_OFFSET) * _PERSPECTIVE_POINT_HEIGHT
    return y, x


def latitude_longitude(slot: Slot) -> tuple[Array2D[np.float32], Array2D[np.float32]]:
    y, x = spatial_coordinates()
    return latitude_longitude_grids(grid_proj(slot), x, y)


class NoaaGoesAbiFullDiskVirtualTemplateConfig(TemplateConfig[NoaaGoesAbiDataVar]):
    """Shared schema of the GOES ABI full disk virtual datasets. A subclass sets
    `coverage` and an `append_dim_start` equal to its start."""

    coverage: ClassVar[Coverage]

    dims: Dims = {ROOT: ("time", "y", "x")}
    append_dim: AppendDim = "time"
    append_dim_frequency: Timedelta = SLOT_FREQUENCY

    def append_dim_coordinates(self, end: DatetimeLike) -> pd.DatetimeIndex:
        if self.coverage.end is not None:
            end = min(pd.Timestamp(end), self.coverage.end)
        return super().append_dim_coordinates(end)

    @computed_field
    @property
    def dataset_attributes(self) -> DatasetAttributes:
        slot_name = f"GOES-{self.coverage.slot.title()}"
        longitude = PROJECTION_LONGITUDES[self.coverage.slot]
        last = (
            "Present"
            if self.coverage.end is None
            else f"{self.coverage.end - SLOT_FREQUENCY} UTC"
        )
        return DatasetAttributes(
            dataset_id=self.coverage.dataset_id,
            dataset_version="0.1.0",
            name=self.coverage.name,
            description=(
                "Cloud and Moisture Imagery from the Advanced Baseline Imager (ABI) on "
                f"NOAA's {slot_name} satellite: all 16 bands on the 2 km full disk "
                "grid every 10 minutes."
                + (
                    " Before 2019-04-02 16:00 the satellite mostly scanned every 15 "
                    "minutes, so most :20 and :50 slots have no scan."
                    if self.coverage.start < MODE_6_START
                    else ""
                )
            ),
            attribution=(
                "NOAA NESDIS GOES-R ABI data processed by dynamical.org from NOAA Open "
                "Data Dissemination archives."
            ),
            license="CC-BY-4.0",
            spatial_domain=f"Earth disk seen from {abs(longitude):g} degrees west",
            spatial_resolution="2 km",
            time_domain=f"{self.append_dim_start} UTC to {last}",
            time_resolution="10 minutes",
        )

    def dimension_coordinates(self) -> dict[str, Any]:
        y, x = spatial_coordinates()
        return {
            "time": self.append_dim_coordinates(
                self.append_dim_start + self.append_dim_frequency
            ),
            "y": y,
            "x": x,
        }

    def derive_coordinates(
        self, ds: xr.Dataset
    ) -> dict[str, xr.DataArray | tuple[tuple[str, ...], np.ndarray[Any, Any]]]:
        slot = self.coverage.slot
        latitude, longitude = latitude_longitude(slot)
        names = {sat: f"GOES-{sat[1:]}" for sat in satellites(slot)}
        platforms = np.array(
            [
                names[sat]
                for sat in satellites_at(slot, pd.DatetimeIndex(ds["time"].values))
            ],
            dtype=object,
        )
        return {
            "latitude": (("y", "x"), latitude),
            "longitude": (("y", "x"), longitude),
            "platform": (("time",), platforms),
            "spatial_ref": SPATIAL_REF_COORDS,
        }

    def data_var_dims(self, var: NoaaGoesAbiDataVar) -> tuple[Dim, ...]:
        return ("time",) if var.name in SCAN_TIME_NAMES else ("time", "y", "x")

    @computed_field
    @property
    def coords(self) -> Sequence[Coordinate]:
        y, x = spatial_coordinates()
        latitude, longitude = latitude_longitude(self.coverage.slot)
        append_dim_chunk = self.append_dim_coordinate_chunk_size()
        coords = [
            Coordinate(
                name="time",
                encoding=Encoding(
                    dtype="int64",
                    fill_value=0,
                    chunks=append_dim_chunk,
                    shards=None,
                    compressors=[BLOSC_8BYTE_ZSTD_LEVEL3_SHUFFLE],
                    calendar="proleptic_gregorian",
                    units="seconds since 1970-01-01 00:00:00",
                ),
                attrs=CoordinateAttrs(
                    long_name="Time",
                    standard_name="time",
                    axis="T",
                    units="seconds since 1970-01-01 00:00:00",
                    comment=(
                        "Start of the 10 minute slot in which the scan started. "
                        "scan_start_time and scan_end_time give the scan's own times."
                    ),
                    statistics_approximate=StatisticsApproximate(
                        min=self.append_dim_start.isoformat(),
                        max="Present"
                        if self.coverage.end is None
                        else (self.coverage.end - SLOT_FREQUENCY).isoformat(),
                    ),
                ),
            ),
        ]
        for name, values, axis in (("y", y, "Y"), ("x", x, "X")):
            coords.append(
                Coordinate(
                    name=name,
                    encoding=Encoding(
                        dtype="float64",
                        fill_value=np.nan,
                        chunks=GRID_SIZE,
                        shards=None,
                        compressors=[BLOSC_8BYTE_ZSTD_LEVEL3_SHUFFLE],
                    ),
                    attrs=CoordinateAttrs(
                        long_name=f"{axis} coordinate of projection",
                        standard_name=f"projection_{name}_coordinate",
                        units="m",
                        axis=axis,
                        statistics_approximate=StatisticsApproximate(
                            min=round(float(values.min()), 3),
                            max=round(float(values.max()), 3),
                        ),
                    ),
                )
            )
        for name, values, units in (
            ("latitude", latitude, "degree_north"),
            ("longitude", longitude, "degree_east"),
        ):
            coords.append(
                Coordinate(
                    name=name,
                    encoding=Encoding(
                        dtype="float32",
                        fill_value=np.nan,
                        chunks=(GRID_SIZE, GRID_SIZE),
                        shards=None,
                        compressors=[BLOSC_4BYTE_ZSTD_LEVEL3_SHUFFLE],
                    ),
                    attrs=CoordinateAttrs(
                        long_name=name.capitalize(),
                        standard_name=name,
                        units=units,
                        comment=_OFF_DISK_COMMENT,
                        statistics_approximate=StatisticsApproximate(
                            min=float(np.nanmin(values)), max=float(np.nanmax(values))
                        ),
                    ),
                )
            )
        coords.append(
            Coordinate(
                name="platform",
                encoding=Encoding(
                    dtype="object", fill_value="", chunks=append_dim_chunk, shards=None
                ),
                attrs=CoordinateAttrs(
                    long_name="Satellite",
                    standard_name="platform_name",
                    units=None,
                    statistics_approximate=None,
                ),
            )
        )
        crs = pyproj.CRS(grid_proj(self.coverage.slot))
        coords.append(
            Coordinate(
                name="spatial_ref",
                encoding=Encoding(dtype="int64", fill_value=0, chunks=(), shards=None),
                attrs=CoordinateAttrs(
                    units=None,
                    statistics_approximate=None,
                    spatial_ref=crs.to_wkt(),
                    **crs.to_cf(),
                ),
            )
        )
        return coords

    @computed_field
    @property
    def data_vars(self) -> Sequence[NoaaGoesAbiDataVar]:
        return [
            *(self._imagery_var(band) for band in _BANDS),
            *(self._quality_flag_var(band) for band in _BANDS),
            *(
                _scan_time_var(name, long_name, byte_offset)
                for name, long_name, byte_offset in (
                    ("scan_start_time", "Scan start time", 0),
                    ("scan_end_time", "Scan end time", 8),
                )
            ),
        ]

    def _chunks(self, kind: Literal["CMI", "DQF"]) -> tuple[int, int, int]:
        if self.coverage.era == "strip":
            return (1, _STRIP_ROWS[kind], GRID_SIZE)
        return (1, TILE_SIZE, TILE_SIZE)

    def _compressors(self, element_size: int) -> list[CodecConfig]:
        zlib = Zlib(level=1).to_dict()
        if self.coverage.era == "pre_shuffle":
            return [zlib]
        return [Shuffle(elementsize=element_size).to_dict(), zlib]

    def _imagery_var(self, band: _Band) -> NoaaGoesAbiDataVar:
        prefix = (
            "reflectance_factor" if band.is_reflectance else "brightness_temperature"
        )
        return NoaaGoesAbiDataVar(
            name=f"{prefix}_band_{band.number}",
            encoding=Encoding(
                dtype="float32",
                fill_value=np.nan,
                chunks=self._chunks("CMI"),
                shards=None,
                # ScaleOffset decodes as value / scale + offset.
                filters=[
                    ScaleOffset(
                        offset=band.add_offset, scale=1 / band.scale_factor
                    ).to_dict(),
                    CastValue(
                        data_type="uint16",
                        scalar_map={
                            "encode": [("NaN", _CMI_FILL)],
                            "decode": [(_CMI_FILL, "NaN")],
                        },
                    ).to_dict(),
                ],
                serializer=BytesCodec(endian="little").to_dict(),
                compressors=self._compressors(2),
            ),
            attrs=DataVarAttrs(
                long_name=f"ABI Cloud and Moisture Imagery {band.quantity}, {band.label}",
                short_name=f"cmi_c{band.number:02d}",
                standard_name=None
                if band.is_reflectance
                else "toa_brightness_temperature",
                units="1" if band.is_reflectance else "K",
                step_type="instant",
                comment=_OFF_DISK_COMMENT,
            ),
            internal_attrs=NoaaGoesAbiInternalAttrs(
                source_name=f"CMI_C{band.number:02d}",
                source_dtype="<i2",
                keep_mantissa_bits="no-rounding",
            ),
        )

    def _quality_flag_var(self, band: _Band) -> NoaaGoesAbiDataVar:
        return NoaaGoesAbiDataVar(
            name=f"quality_flag_band_{band.number}",
            encoding=Encoding(
                dtype="uint8",
                fill_value=_DQF_FILL,
                chunks=self._chunks("DQF"),
                shards=None,
                serializer=BytesCodec(endian=None).to_dict(),
                compressors=self._compressors(1),
            ),
            attrs=DataVarAttrs(
                long_name=(
                    f"ABI Cloud and Moisture Imagery {band.quantity} data quality "
                    f"flags, {band.label}"
                ),
                short_name=f"dqf_c{band.number:02d}",
                standard_name="status_flag",
                units="1",
                step_type="instant",
                comment=_OFF_DISK_COMMENT,
                flag_values=(0, 1, 2, 3, 4),
                flag_meanings=(
                    "good_pixel_qf conditionally_usable_pixel_qf out_of_range_pixel_qf "
                    "no_value_pixel_qf focal_plane_temperature_threshold_exceeded_qf"
                ),
            ),
            internal_attrs=NoaaGoesAbiInternalAttrs(
                source_name=f"DQF_C{band.number:02d}",
                source_dtype="|i1",
                keep_mantissa_bits="no-rounding",
            ),
        )


def _scan_time_var(name: str, long_name: str, byte_offset: int) -> NoaaGoesAbiDataVar:
    return NoaaGoesAbiDataVar(
        name=name,
        encoding=Encoding(
            dtype="float64",
            fill_value=np.nan,
            chunks=(1,),
            shards=None,
            serializer=BytesCodec(endian="little").to_dict(),
            compressors=(),
        ),
        attrs=DataVarAttrs(
            long_name=long_name,
            short_name=name,
            units="seconds since 2000-01-01 12:00:00",
            calendar="proleptic_gregorian",
            step_type="instant",
        ),
        internal_attrs=NoaaGoesAbiInternalAttrs(
            source_name="time_bounds",
            source_dtype="<f8",
            source_byte_offset=byte_offset,
            keep_mantissa_bits="no-rounding",
        ),
    )
