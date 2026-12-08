from collections.abc import Sequence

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
    DatasetAttributes,
    DataVar,
    DataVarAttrs,
    Encoding,
    StatisticsApproximate,
)
from reformatters.common.template_config import TemplateConfig
from reformatters.common.types import (
    AppendDim,
    DatetimeLike,
    Dims,
    Timedelta,
    Timestamp,
)
from reformatters.common.zarr import BLOSC_8BYTE_ZSTD_LEVEL3_SHUFFLE

ARCHIVE_START = pd.Timestamp("1999-01-01T00:00:00Z")
ARCHIVE_END = pd.Timestamp("2024-01-01T00:00:00Z")
_FREQUENCY = pd.Timedelta(minutes=15)
SOURCE_CHUNKS = (4, 1801, 3600)
SOURCE_CHUNK_PERIOD = _FREQUENCY * SOURCE_CHUNKS[0]

_LR_CATALOG = "https://developers.google.com/earth-engine/datasets/catalog/projects_gcp-public-data-weathernext_assets_PARDIG_1_LR"
_ACKNOWLEDGEMENTS = "https://storage.googleapis.com/weathernext-public/pardig-attributions-acknowledgements.pdf"


class GooglePardigLrAnalysisVirtualTemplateConfig(
    TemplateConfig[DataVar[BaseInternalAttrs]]
):
    dims: Dims = {ROOT: ("time", "latitude", "longitude")}
    append_dim: AppendDim = "time"
    append_dim_start: Timestamp = ARCHIVE_START.tz_localize(None)
    append_dim_frequency: Timedelta = _FREQUENCY

    def append_dim_coordinates(self, end: DatetimeLike) -> pd.DatetimeIndex:
        end_utc = min(pd.to_datetime(end, utc=True), ARCHIVE_END)
        return super().append_dim_coordinates(end_utc.tz_localize(None))

    def dimension_coordinates(self) -> dict[str, pd.DatetimeIndex | np.ndarray]:
        return {
            "time": self.append_dim_coordinates(ARCHIVE_START + _FREQUENCY),
            "latitude": np.linspace(-90, 90, SOURCE_CHUNKS[1]),
            "longitude": np.linspace(0, 359.9, SOURCE_CHUNKS[2]),
        }

    @computed_field
    @property
    def dataset_attributes(self) -> DatasetAttributes:
        return DatasetAttributes(
            dataset_id="google-pardig-lr-analysis-virtual",
            dataset_version="0.1.0",
            name="Google PARDIG-LR analysis, virtual",
            description=(
                "Global 15-minute precipitation estimates from the experimental "
                "PARDIG Long-Record analysis by Google DeepMind and Google Research."
            ),
            attribution=(
                "Google PARDIG-LR analysis data processed by dynamical.org from "
                "Google's experimental data. © 2026 Google LLC's machine learning models "
                "used to create the experimental data made available at "
                f"{_LR_CATALOG} under CC BY 4.0 licence terms. "
                "This data is intended for experimental modelling only and is not "
                "intended, validated, or approved for real world use. "
                "Source data and products include those of ECMWF and the providers "
                f"listed in the PARDIG acknowledgements ({_ACKNOWLEDGEMENTS}). "
                "Third-party materials may be subject to separate terms."
            ),
            license="CC-BY-4.0",
            spatial_domain="Global",
            spatial_resolution="0.1 degrees (~10km)",
            time_domain="1999-01-01 00:00:00 UTC to 2023-12-31 23:45:00 UTC",
            time_resolution="15 minutes",
        )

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
                        min=ARCHIVE_START.isoformat(),
                        max=(ARCHIVE_END - _FREQUENCY).isoformat(),
                    ),
                ),
            ),
            _spatial_coordinate(
                "latitude", "Y", "degree_north", -90, 90, SOURCE_CHUNKS[1]
            ),
            _spatial_coordinate(
                "longitude", "X", "degree_east", 0, 359.9, SOURCE_CHUNKS[2]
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

    @computed_field
    @property
    def data_vars(self) -> Sequence[DataVar[BaseInternalAttrs]]:
        return [
            DataVar(
                name="precipitation_rate_surface",
                attrs=DataVarAttrs(
                    long_name="Precipitation rate",
                    short_name="prate",
                    standard_name="precipitation_flux",
                    units="kg m-2 s-1",
                    step_type="instant",
                    comment="Instantaneous rates are capped at 75 mm/h (about 0.0208 kg m-2 s-1).",
                ),
                encoding=Encoding(
                    dtype="float32",
                    chunks=SOURCE_CHUNKS,
                    shards=None,
                    fill_value=np.nan,
                    filters=[ScaleOffset(scale=3.6, offset=0.0).to_dict()],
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
