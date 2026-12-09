from collections.abc import Sequence
from typing import Any, ClassVar, Literal

import numpy as np
import pandas as pd
import xarray as xr
from gribberish.zarr import GribberishCodec
from pydantic import computed_field
from zarr.codecs import GzipCodec, ScaleOffset

from reformatters.common.config_models import (
    ROOT,
    BaseInternalAttrs,
    Coordinate,
    CoordinateAttrs,
    DatasetAttributes,
    DataVar,
    DataVarAttrs,
    Encoding,
    SpatialResolution,
    StatisticsApproximate,
)
from reformatters.common.pydantic import replace
from reformatters.common.template_config import SPATIAL_REF_COORDS, TemplateConfig
from reformatters.common.types import AppendDim, Dims, Group, Timedelta, Timestamp
from reformatters.common.zarr import BLOSC_8BYTE_ZSTD_LEVEL3_SHUFFLE
from reformatters.noaa.mrms.conus_analysis_hourly.template_config import (
    NoaaMrmsConusAnalysisHourlyTemplateConfig,
)

TIME_STEP = pd.Timedelta(minutes=2)
_PRECISE_TIME_FILL = int(np.iinfo(np.int64).min)
_PRECISE_TIME_CHUNK = int(pd.Timedelta(days=365) / TIME_STEP)
_TIME_CHUNK = int(pd.Timedelta(days=31) / TIME_STEP)
_HOURLY_COORDS = {
    coord.name: coord for coord in NoaaMrmsConusAnalysisHourlyTemplateConfig().coords
}


class MrmsDatasetAttributes(DatasetAttributes):
    spatial_resolution: SpatialResolution | Literal["0.005 degrees (~500m)"]


class MrmsVirtualInternalAttrs(BaseInternalAttrs):
    product: str


type MrmsVirtualDataVar = DataVar[MrmsVirtualInternalAttrs]
type MrmsGridResolution = Literal["0.01 degrees (~1km)", "0.005 degrees (~500m)"]


class NoaaMrmsConusAnalysis2MinuteVirtualTemplateConfig(
    TemplateConfig[MrmsVirtualDataVar]
):
    grid_spacing: ClassVar[float]
    grid_shape: ClassVar[tuple[int, int]]
    grid_resolution: ClassVar[MrmsGridResolution]

    dims: Dims = {ROOT: ("time", "latitude", "longitude")}
    append_dim: AppendDim = "time"
    append_dim_start: Timestamp = pd.Timestamp("2020-10-15T00:00")
    append_dim_frequency: Timedelta = TIME_STEP

    @computed_field
    @property
    def dataset_attributes(self) -> MrmsDatasetAttributes:
        spacing = str(self.grid_spacing)
        grid_id = spacing.replace(".", "-")
        return MrmsDatasetAttributes(
            dataset_id=f"noaa-mrms-conus-analysis-2-minute-{grid_id}-degree-virtual",
            dataset_version="0.1.0",
            name=f"NOAA MRMS CONUS analysis, 2-minute, {spacing} degree, virtual",
            description="Two-minute radar analyses from the Multi-Radar Multi-Sensor (MRMS) system operated by NOAA NWS NCEP.",
            attribution="NOAA NWS NCEP MRMS data processed by dynamical.org from NOAA Open Data Dissemination.",
            license="CC-BY-4.0",
            spatial_domain="Continental United States",
            spatial_resolution=self.grid_resolution,
            time_domain=f"{self.append_dim_start} UTC to Present",
            time_resolution="2 minutes",
        )

    def dimension_coordinates(self) -> dict[str, Any]:
        ny, nx = self.grid_shape
        return {
            "time": self.append_dim_coordinates(
                self.append_dim_start + self.append_dim_frequency
            ),
            "latitude": 55 - (np.arange(ny) + 0.5) * self.grid_spacing,
            "longitude": -130 + (np.arange(nx) + 0.5) * self.grid_spacing,
        }

    @computed_field
    @property
    def coords(self) -> Sequence[Coordinate]:
        dim_coords = self.dimension_coordinates()
        time = _HOURLY_COORDS["time"]
        coords = [
            Coordinate(
                name="time",
                encoding=replace(time.encoding, chunks=_TIME_CHUNK),
                attrs=replace(
                    time.attrs,
                    statistics_approximate=StatisticsApproximate(
                        min=self.append_dim_start.isoformat(), max="Present"
                    ),
                ),
            )
        ]
        for dim in ("latitude", "longitude"):
            hourly = _HOURLY_COORDS[dim]
            values = dim_coords[dim]
            coords.append(
                Coordinate(
                    name=dim,
                    encoding=replace(hourly.encoding, chunks=len(values)),
                    attrs=replace(
                        hourly.attrs,
                        statistics_approximate=StatisticsApproximate(
                            min=float(values.min()), max=float(values.max())
                        ),
                    ),
                )
            )
        coords.append(_HOURLY_COORDS["spatial_ref"])
        coords.extend(
            Coordinate(
                name=f"{var.name}_precise_time",
                encoding=Encoding(
                    dtype="int64",
                    fill_value=_PRECISE_TIME_FILL,
                    compressors=[BLOSC_8BYTE_ZSTD_LEVEL3_SHUFFLE],
                    calendar=time.encoding.calendar,
                    units=time.encoding.units,
                    chunks=_PRECISE_TIME_CHUNK,
                    shards=None,
                ),
                attrs=CoordinateAttrs(
                    long_name=f"Observation time for {var.attrs.long_name.lower()} ({var.name})",
                    standard_name="time",
                    units=time.attrs.units,
                    statistics_approximate=None,
                ),
            )
            for var in self.data_vars
        )
        return coords

    def derive_coordinates(
        self, ds: xr.Dataset
    ) -> dict[str, xr.DataArray | tuple[tuple[str, ...], np.ndarray[Any, Any]]]:
        return {
            "spatial_ref": SPATIAL_REF_COORDS,
            **{
                f"{var.name}_precise_time": (
                    ("time",),
                    np.full(ds.sizes["time"], np.datetime64("NaT", "s")),
                )
                for var in self.data_vars
            },
        }

    def _build_node_dataset(self, group: Group, coords: dict[str, Any]) -> xr.Dataset:
        ds = super()._build_node_dataset(group, coords)
        for var in self.data_vars:
            precise_time = f"{var.name}_precise_time"
            ds[var.name].encoding["coordinates"] = f"{precise_time} spatial_ref"
            ds[precise_time].encoding["_FillValue"] = _PRECISE_TIME_FILL
        return ds

    def product_var(
        self,
        name: str,
        product: str,
        attrs: DataVarAttrs,
        *,
        scale: float = 1.0,
        source_fill: float = np.nan,
        keep_mantissa_bits: int | Literal["no-rounding"] = 7,
    ) -> MrmsVirtualDataVar:
        return DataVar(
            name=name,
            attrs=attrs,
            encoding=Encoding(
                dtype="float32",
                chunks=(1, *self.grid_shape),
                shards=None,
                fill_value=float(np.float32(source_fill) / np.float32(scale)),
                filters=[ScaleOffset(scale=scale, offset=0.0).to_dict()]
                if scale != 1.0
                else None,
                serializer=GribberishCodec(
                    var=product, north_up=True, adjust_longitude_range=True
                ).to_dict(),
                compressors=[GzipCodec().to_dict()],
            ),
            internal_attrs=MrmsVirtualInternalAttrs(
                product=product, keep_mantissa_bits=keep_mantissa_bits
            ),
        )
