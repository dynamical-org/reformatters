from collections.abc import Sequence
from typing import Any

import numpy as np
import xarray as xr
from pydantic import computed_field

from reformatters.common.config_models import (
    ROOT,
    Coordinate,
    CoordinateAttrs,
    DatasetAttributes,
    Encoding,
)
from reformatters.common.ensemble_statistics import STATISTICS, minimum_members
from reformatters.common.pydantic import replace
from reformatters.common.template_config import TemplateConfig
from reformatters.common.types import AppendDim, Dim, Dims, Timedelta, Timestamp
from reformatters.common.zarr import BLOSC_4BYTE_ZSTD_LEVEL3_SHUFFLE
from reformatters.ecmwf.ecmwf_config_models import EcmwfDataVar
from reformatters.ecmwf.ifs_ens.forecast_15_day_0_25_degree.template_config import (
    EcmwfIfsEnsForecast15Day025DegreeTemplateConfig,
)

MEMBER_TEMPLATE_CONFIG = EcmwfIfsEnsForecast15Day025DegreeTemplateConfig()
ELIGIBLE_MEMBERS = MEMBER_TEMPLATE_CONFIG.dimension_coordinates()["ensemble_member"]

# A mean or standard deviation of category codes has no meaning
_EXCLUDED_VARS = frozenset({"categorical_precipitation_type_surface"})


class EcmwfIfsEnsForecast15Day025DegreeStatisticsTemplateConfig(
    TemplateConfig[EcmwfDataVar]
):
    """Statistics across the members of the dataset MEMBER_TEMPLATE_CONFIG describes."""

    dims: Dims = {
        ROOT: ("init_time", "statistic", "lead_time", "latitude", "longitude")
    }
    append_dim: AppendDim = MEMBER_TEMPLATE_CONFIG.append_dim
    append_dim_start: Timestamp = MEMBER_TEMPLATE_CONFIG.append_dim_start
    append_dim_frequency: Timedelta = MEMBER_TEMPLATE_CONFIG.append_dim_frequency

    @computed_field
    @property
    def dataset_attributes(self) -> DatasetAttributes:
        member_attributes = MEMBER_TEMPLATE_CONFIG.dataset_attributes
        return replace(
            member_attributes,
            dataset_id=f"{member_attributes.dataset_id}-statistics",
            dataset_version="0.1.0",
            name=f"{member_attributes.name}, statistics",
            description="Mean and standard deviation across the members of ensemble weather forecasts from the ECMWF Integrated Forecasting System (IFS).",
        )

    def append_dim_coordinate_chunk_size(self) -> int:
        return MEMBER_TEMPLATE_CONFIG.append_dim_coordinate_chunk_size()

    def dimension_coordinates(self) -> dict[str, Any]:
        coords = MEMBER_TEMPLATE_CONFIG.dimension_coordinates()
        del coords["ensemble_member"]
        return {**coords, "statistic": np.asarray(STATISTICS, dtype=object)}

    def derive_coordinates(
        self, ds: xr.Dataset
    ) -> dict[str, xr.DataArray | tuple[tuple[str, ...], np.ndarray[Any, Any]]]:
        coords = MEMBER_TEMPLATE_CONFIG.derive_coordinates(ds)
        # The member dataset never fills this coordinate
        del coords["ingested_forecast_length"]
        return coords

    @computed_field
    @property
    def coords(self) -> Sequence[Coordinate]:
        return [
            *(
                coord
                for coord in MEMBER_TEMPLATE_CONFIG.coords
                if coord.name not in ("ensemble_member", "ingested_forecast_length")
            ),
            Coordinate(
                name="statistic",
                encoding=Encoding(
                    dtype="object", fill_value="", chunks=len(STATISTICS), shards=None
                ),
                attrs=CoordinateAttrs(
                    long_name="Ensemble statistic",
                    units="1",
                    statistics_approximate=None,
                    comment="standard_deviation is the population standard deviation.",
                ),
            ),
        ]

    @computed_field
    @property
    def data_vars(self) -> Sequence[EcmwfDataVar]:
        # ~1.4MB uncompressed, ~0.25MB compressed
        var_chunks: dict[Dim, int] = {
            "init_time": 1,
            "statistic": 1,
            "lead_time": 85,  # All lead times
            "latitude": 64,
            "longitude": 64,
        }
        # One shard holds both statistics over the whole grid, ~710MB uncompressed, ~130MB compressed
        var_shards: dict[Dim, int] = {
            "init_time": 1,
            "statistic": len(STATISTICS),
            "lead_time": 85,
            "latitude": var_chunks["latitude"] * 12,
            "longitude": var_chunks["longitude"] * 23,
        }
        encoding = Encoding(
            dtype="float32",
            fill_value=np.nan,
            chunks=tuple(var_chunks[d] for d in self.dims[ROOT]),
            shards=tuple(var_shards[d] for d in self.dims[ROOT]),
            compressors=[BLOSC_4BYTE_ZSTD_LEVEL3_SHUFFLE],
        )
        statistics_comment = (
            f"Statistics are across the {len(ELIGIBLE_MEMBERS)} ensemble members, control included: "
            "mean = sum(x) / n and standard_deviation = sqrt(sum((x - mean)^2) / n), "
            "where n is the number of members with a value. "
            f"NaN where fewer than {minimum_members(len(ELIGIBLE_MEMBERS))} of the {len(ELIGIBLE_MEMBERS)} members have one."
        )
        return [
            replace(
                var,
                encoding=encoding,
                attrs=replace(
                    var.attrs,
                    comment=" ".join(
                        filter(None, [var.attrs.comment, statistics_comment])
                    ),
                ),
            )
            for var in MEMBER_TEMPLATE_CONFIG.data_vars
            if var.name not in _EXCLUDED_VARS
        ]
