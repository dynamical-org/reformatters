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
from reformatters.noaa.hrrr.analysis.template_config import (
    NoaaHrrrAnalysisTemplateConfig,
)

_DIMS: tuple[Dim, ...] = ("statistic", "day_of_year", "hour", "y", "x")

_SOLAR_CONSTANT_W_M2 = 1361
_AVAILABLE_FROM = "Available from 2016-08-23 {} UTC, so statistics cover only the part of the baseline from then on."


class NoaaHrrrClimatologyTemplateConfig(ClimatologyTemplateConfig):
    dims: Dims = {ROOT: _DIMS, BaselineGroup("2015-2025"): _DIMS}

    baselines: Sequence[Baseline] = (
        Baseline(
            start_year=2015,
            end_year=2025,
            source_snapshot_id="6BFRTWMM5NSF1E7S6R50",
            var_names=(
                "composite_reflectivity",
                "temperature_2m",
                "wind_u_10m",
                "wind_v_10m",
                "precipitation_surface",
                "precipitable_water_atmosphere",
                "total_cloud_cover_atmosphere",
                "downward_short_wave_radiation_flux_surface",
                "visible_beam_downward_solar_flux_surface",
                "downward_long_wave_radiation_flux_surface",
                "pressure_reduced_to_mean_sea_level",
                "percent_frozen_precipitation_surface",
                "pressure_surface",
                "categorical_ice_pellets_surface",
                "categorical_snow_surface",
                "categorical_freezing_rain_surface",
                "categorical_rain_surface",
                "relative_humidity_2m",
                "geopotential_height_cloud_ceiling",
                "wind_u_80m",
                "wind_v_80m",
                "dew_point_temperature_2m",
                "wind_gust_surface",
                "snow_thickness_surface",
                "snow_area_fraction_surface",
                "snow_water_equivalent_surface",
                "snowfall_surface",
            ),
        ),
    )
    source_template_config: ClassVar[TemplateConfig[Any]] = (
        NoaaHrrrAnalysisTemplateConfig()
    )
    encoding: ClassVar[Encoding] = Encoding(
        dtype="float32",
        fill_value=np.nan,
        chunks=(1, 4, 24, 90, 90),
        shards=(9, 368, 24, 90, 90),
        compressors=[BLOSC_4BYTE_ZSTD_LEVEL3_SHUFFLE],
    )

    long_tailed_vars: ClassVar[frozenset[str]] = frozenset(
        {
            "composite_reflectivity",
            "precipitation_surface",
            "percent_frozen_precipitation_surface",
            "categorical_ice_pellets_surface",
            "categorical_snow_surface",
            "categorical_freezing_rain_surface",
            "categorical_rain_surface",
            "geopotential_height_cloud_ceiling",
            "snowfall_surface",
        }
    )
    not_applicable_above: ClassVar[Mapping[str, float]] = {
        "visible_beam_downward_solar_flux_surface": _SOLAR_CONSTANT_W_M2
    }
    conditional_comments: ClassVar[Mapping[str, str]] = {
        "geopotential_height_cloud_ceiling": "Covers only times with a cloud ceiling: times when no cloud ceiling was detected are left out.",
        "percent_frozen_precipitation_surface": "Covers only times with precipitation: times when there is no precipitation are left out.",
        "visible_beam_downward_solar_flux_surface": f"Direct normal irradiance, the flux perpendicular to the solar beam, so it exceeds the horizontal downward shortwave flux when the sun is low. Source values above {_SOLAR_CONSTANT_W_M2} W m-2, the solar constant, are artifacts that occur at sunrise and are left out. {_AVAILABLE_FROM.format('14:00')}",
    }
    additional_comments: ClassVar[Mapping[str, str]] = {
        "downward_long_wave_radiation_flux_surface": _AVAILABLE_FROM.format("14:00"),
        "relative_humidity_2m": _AVAILABLE_FROM.format("15:00"),
        "snowfall_surface": _AVAILABLE_FROM.format("15:00"),
    }

    @computed_field
    @property
    def dataset_attributes(self) -> DatasetAttributes:
        source = self.source_template_config.dataset_attributes
        return DatasetAttributes(
            dataset_id="noaa-hrrr-climatology",
            dataset_version="0.1.0",
            name="NOAA HRRR climatology",
            description="Statistics by day of year and hour of the weather analysis from the High-Resolution Rapid Refresh (HRRR) model operated by NOAA NWS NCEP.",
            attribution=source.attribution,
            license=source.license,
            spatial_domain=source.spatial_domain,
            spatial_resolution=source.spatial_resolution,
            time_domain="Baseline years 2015-2025",
            time_resolution="Day of year and hour, hourly",
        )
