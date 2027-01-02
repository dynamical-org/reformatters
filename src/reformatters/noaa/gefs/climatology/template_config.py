from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import numpy as np
from pydantic import computed_field

from reformatters.common.climatology.template_config import (
    Baseline,
    ClimatologyTemplateConfig,
)
from reformatters.common.config_models import ROOT, DatasetAttributes, Encoding
from reformatters.common.template_config import TemplateConfig
from reformatters.common.types import BaselineGroup, Dim, Dims
from reformatters.common.zarr import BLOSC_4BYTE_ZSTD_LEVEL3_SHUFFLE
from reformatters.noaa.gefs.analysis.template_config import GefsAnalysisTemplateConfig

_DIMS: tuple[Dim, ...] = ("statistic", "day_of_year", "hour", "latitude", "longitude")

_NO_CEILING_ABOVE_M = 19_000


class NoaaGefsClimatologyTemplateConfig(ClimatologyTemplateConfig):
    dims: Dims = {ROOT: _DIMS, BaselineGroup("2000-2019"): _DIMS}

    baselines: Sequence[Baseline] = (
        Baseline(
            start_year=2000,
            end_year=2019,
            source_snapshot_id="XFY386MSST9FGJMG1VYG",
            var_names=(
                "wind_gust_surface",
                "pressure_surface",
                "temperature_2m",
                "maximum_temperature_2m",
                "minimum_temperature_2m",
                "wind_u_10m",
                "wind_v_10m",
                "wind_u_100m",
                "wind_v_100m",
                "precipitation_surface",
                "precipitable_water_atmosphere",
                "total_cloud_cover_atmosphere",
                "geopotential_height_cloud_ceiling",
                "geopotential_height_500hpa",
                "downward_short_wave_radiation_flux_surface",
                "downward_long_wave_radiation_flux_surface",
                "pressure_reduced_to_mean_sea_level",
            ),
        ),
    )
    source_template_config: ClassVar[TemplateConfig[Any]] = GefsAnalysisTemplateConfig()
    encoding: ClassVar[Encoding] = Encoding(
        dtype="float32",
        fill_value=np.nan,
        chunks=(1, 4, 8, 128, 128),
        shards=(9, 368, 8, 128, 128),
        compressors=[BLOSC_4BYTE_ZSTD_LEVEL3_SHUFFLE],
    )

    long_tailed_vars: ClassVar[frozenset[str]] = frozenset(
        {"precipitation_surface", "geopotential_height_cloud_ceiling"}
    )
    not_applicable_above: ClassVar[Mapping[str, float]] = {
        "geopotential_height_cloud_ceiling": _NO_CEILING_ABOVE_M
    }
    conditional_comments: ClassVar[Mapping[str, str]] = {
        "geopotential_height_cloud_ceiling": f"Covers only times with a cloud ceiling: source values above {_NO_CEILING_ABOVE_M:,}m mark no ceiling and are left out."
    }

    @computed_field
    @property
    def dataset_attributes(self) -> DatasetAttributes:
        source = self.source_template_config.dataset_attributes
        return DatasetAttributes(
            dataset_id="noaa-gefs-climatology",
            dataset_version="0.1.0",
            name="NOAA GEFS climatology",
            description="Statistics by day of year and hour of the weather analysis from the Global Ensemble Forecast System (GEFS) operated by NOAA NWS NCEP.",
            attribution=source.attribution,
            license=source.license,
            spatial_domain=source.spatial_domain,
            spatial_resolution=source.spatial_resolution,
            time_domain="Baseline years 2000-2019",
            time_resolution="Day of year and hour, 3 hourly",
        )
