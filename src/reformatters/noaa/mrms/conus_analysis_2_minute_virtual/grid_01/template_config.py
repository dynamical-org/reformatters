from collections.abc import Sequence
from typing import ClassVar

from pydantic import computed_field

from reformatters.common.config_models import DataVarAttrs
from reformatters.noaa.mrms.conus_analysis_2_minute_virtual.template_config import (
    MrmsGridResolution,
    MrmsVirtualDataVar,
    NoaaMrmsConusAnalysis2MinuteVirtualTemplateConfig,
)
from reformatters.noaa.mrms.conus_analysis_hourly.template_config import (
    NoaaMrmsConusAnalysisHourlyTemplateConfig,
)

_HOURLY_ATTRS = {
    var.name: var.attrs for var in NoaaMrmsConusAnalysisHourlyTemplateConfig().data_vars
}


class Grid01TemplateConfig(NoaaMrmsConusAnalysis2MinuteVirtualTemplateConfig):
    grid_spacing: ClassVar[float] = 0.01
    grid_shape: ClassVar[tuple[int, int]] = (3500, 7000)
    grid_resolution: ClassVar[MrmsGridResolution] = "0.01 degrees (~1km)"

    @computed_field
    @property
    def data_vars(self) -> Sequence[MrmsVirtualDataVar]:
        return [
            self.product_var(
                "precipitation_rate_surface",
                "PrecipRate_00.00",
                DataVarAttrs(
                    long_name="Precipitation rate",
                    short_name="prate",
                    standard_name="precipitation_flux",
                    units="kg m-2 s-1",
                    step_type="instant",
                    comment="NaN outside radar coverage.",
                ),
                scale=3600,
                source_fill=-3,
                keep_mantissa_bits=8,
            ),
            self.product_var(
                "categorical_precipitation_type_surface",
                "PrecipFlag_00.00",
                _HOURLY_ATTRS["categorical_precipitation_type_surface"],
                keep_mantissa_bits="no-rounding",
            ),
            self.product_var(
                "precipitation_radar_only_surface",
                "RadarOnly_QPE_01H_00.00",
                DataVarAttrs(
                    short_name="rdpr",
                    long_name="Precipitation rate from radar",
                    standard_name="precipitation_flux",
                    units="kg m-2 s-1",
                    step_type="avg",
                    comment="Average radar-only precipitation rate over the trailing hour. NaN outside radar coverage.",
                ),
                scale=3600,
                source_fill=-3,
            ),
            self.product_var(
                "radar_quality_index",
                "RadarQualityIndex_00.00",
                DataVarAttrs(
                    short_name="rdqi",
                    long_name="Radar data quality index",
                    units="1",
                    step_type="instant",
                    comment="Valid range 0 to 1. Mask values < 0.",
                ),
            ),
            self.product_var(
                "flash_qpe_ffg_max_surface",
                "FLASH_QPE_FFGMAX_00.00",
                _HOURLY_ATTRS["flash_qpe_ffg_max_surface"],
                source_fill=-999,
            ),
            self.product_var(
                "composite_reflectivity",
                "MergedReflectivityQCComposite_00.50",
                DataVarAttrs(
                    short_name="refc",
                    long_name="Maximum/Composite radar reflectivity",
                    units="dBZ",
                    standard_name="equivalent_reflectivity_factor",
                    step_type="instant",
                    comment="-99 dBZ means missing data and -999 dBZ means no radar coverage. Mask values < -90 dBZ.",
                ),
            ),
            self.product_var(
                "maximum_estimated_hail_size",
                "MESH_00.50",
                DataVarAttrs(
                    short_name="MESH",
                    long_name="Maximum estimated hail size",
                    units="m",
                    step_type="instant",
                    comment="-0.001 m means missing data and -0.003 m means no radar coverage. Mask values < 0.",
                ),
                scale=1000,
            ),
        ]
