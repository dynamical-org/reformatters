from collections.abc import Sequence
from typing import ClassVar, Literal

import numpy as np
import pandas as pd
from pydantic import computed_field
from zarr.codecs import BytesCodec, ScaleOffset, ZstdCodec

from reformatters.common.config_models import (
    ROOT,
    BaseInternalAttrs,
    CfAxis,
    Coordinate,
    CoordinateAttrs,
    DataVar,
    DataVarAttrs,
    Encoding,
    StatisticsApproximate,
)
from reformatters.common.template_config import TemplateConfig
from reformatters.common.types import AppendDim, Dims, Timedelta, Timestamp
from reformatters.common.zarr import (
    BLOSC_4BYTE_ZSTD_LEVEL3_SHUFFLE,
    BLOSC_8BYTE_ZSTD_LEVEL3_SHUFFLE,
)

FREQUENCY = pd.Timedelta(minutes=15)
GRID_SHAPE = (1801, 3600)
PRECIPITATION_RATE_DIVISOR = 3.6
_ACKNOWLEDGEMENTS = "https://storage.googleapis.com/weathernext-public/pardig-attributions-acknowledgements.pdf"
_PRECIPITATION_RATE_ATTRS = DataVarAttrs(
    long_name="Precipitation rate",
    short_name="prate",
    standard_name="precipitation_flux",
    units="kg m-2 s-1",
    step_type="instant",
    comment="Instantaneous rates are capped at 75 mm/h (about 0.0208 kg m-2 s-1).",
)


def pardig_attribution(variant: Literal["LR", "NRT"]) -> str:
    catalog_url = (
        "https://developers.google.com/earth-engine/datasets/catalog/"
        f"projects_gcp-public-data-weathernext_assets_PARDIG_1_{variant}"
    )
    return (
        f"Google PARDIG-{variant} analysis data processed by dynamical.org from "
        "Google's experimental data. © 2026 Google LLC's machine learning models "
        "used to create the experimental data made available at "
        f"{catalog_url} under CC BY 4.0 licence terms. "
        "This data is intended for experimental modelling only and is not "
        "intended, validated, or approved for real world use. "
        "Source data and products include those of ECMWF and the providers "
        f"listed in the PARDIG acknowledgements ({_ACKNOWLEDGEMENTS}). "
        "Third-party materials may be subject to separate terms."
    )


class PardigTemplateConfig(TemplateConfig[DataVar[BaseInternalAttrs]]):
    dims: Dims = {ROOT: ("time", "latitude", "longitude")}
    append_dim: AppendDim = "time"
    append_dim_frequency: Timedelta = FREQUENCY

    archive_end: ClassVar[Timestamp | None] = None

    def dimension_coordinates(self) -> dict[str, pd.DatetimeIndex | np.ndarray]:
        return {
            "time": self.append_dim_coordinates(
                self.append_dim_start + self.append_dim_frequency
            ),
            "latitude": np.linspace(-90, 90, GRID_SHAPE[0]),
            "longitude": np.linspace(0, 359.9, GRID_SHAPE[1]),
        }

    @computed_field
    @property
    def coords(self) -> Sequence[Coordinate]:
        return [
            Coordinate(
                name="time",
                encoding=Encoding(
                    dtype="int64",
                    chunks=self.append_dim_coordinate_chunk_size(),
                    shards=None,
                    fill_value=0,
                    compressors=[BLOSC_8BYTE_ZSTD_LEVEL3_SHUFFLE],
                    calendar="proleptic_gregorian",
                    units="seconds since 1970-01-01 00:00:00",
                ),
                attrs=CoordinateAttrs(
                    long_name="Time",
                    standard_name="time",
                    axis="T",
                    units="seconds since 1970-01-01 00:00:00",
                    statistics_approximate=StatisticsApproximate(
                        min=self.append_dim_start.tz_localize("UTC").isoformat(),
                        max=(self.archive_end - self.append_dim_frequency).isoformat()
                        if self.archive_end is not None
                        else "Present",
                    ),
                ),
            ),
            _spatial_coordinate(
                "latitude", "Y", "degree_north", -90, 90, GRID_SHAPE[0]
            ),
            _spatial_coordinate(
                "longitude", "X", "degree_east", 0, 359.9, GRID_SHAPE[1]
            ),
            Coordinate(
                name="spatial_ref",
                encoding=Encoding(dtype="int64", fill_value=0, chunks=(), shards=None),
                attrs=CoordinateAttrs(
                    units=None,
                    statistics_approximate=None,
                    grid_mapping_name="latitude_longitude",
                ),
            ),
        ]


class PardigMaterializedTemplateConfig(PardigTemplateConfig):
    @computed_field
    @property
    def data_vars(self) -> Sequence[DataVar[BaseInternalAttrs]]:
        return [
            DataVar(
                name="precipitation_rate_surface",
                attrs=_PRECIPITATION_RATE_ATTRS,
                encoding=Encoding(
                    dtype="float32",
                    chunks=(1440, 100, 100),
                    shards=(1440, 900, 900),
                    fill_value=np.nan,
                    compressors=[BLOSC_4BYTE_ZSTD_LEVEL3_SHUFFLE],
                ),
                internal_attrs=BaseInternalAttrs(keep_mantissa_bits=8),
            )
        ]


class PardigVirtualTemplateConfig(PardigTemplateConfig):
    source_chunks: ClassVar[tuple[int, int, int]]

    @computed_field
    @property
    def data_vars(self) -> Sequence[DataVar[BaseInternalAttrs]]:
        return [
            DataVar(
                name="precipitation_rate_surface",
                attrs=_PRECIPITATION_RATE_ATTRS,
                encoding=Encoding(
                    dtype="float32",
                    chunks=self.source_chunks,
                    shards=None,
                    fill_value=np.nan,
                    filters=[
                        ScaleOffset(
                            scale=PRECIPITATION_RATE_DIVISOR, offset=0.0
                        ).to_dict()
                    ],
                    serializer=BytesCodec(endian="little").to_dict(),
                    compressors=[ZstdCodec(level=0, checksum=False).to_dict()],
                ),
                internal_attrs=BaseInternalAttrs(keep_mantissa_bits="no-rounding"),
            )
        ]


def _spatial_coordinate(
    name: str, axis: CfAxis, units: str, low: float, high: float, size: int
) -> Coordinate:
    return Coordinate(
        name=name,
        encoding=Encoding(
            dtype="float64",
            chunks=size,
            shards=None,
            fill_value=np.nan,
            compressors=[BLOSC_8BYTE_ZSTD_LEVEL3_SHUFFLE],
        ),
        attrs=CoordinateAttrs(
            long_name=name.capitalize(),
            standard_name=name,
            axis=axis,
            units=units,
            statistics_approximate=StatisticsApproximate(min=low, max=high),
        ),
    )
