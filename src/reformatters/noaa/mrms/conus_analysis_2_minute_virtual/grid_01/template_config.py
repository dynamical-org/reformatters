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


_REFLECTIVITY_MISSING = "-99 dBZ means missing data and -999 dBZ means no radar coverage. Mask values < -90 dBZ."
_COMPOSITE_REFLECTIVITY_MISSING = "-99 dBZ means no radar echo or data removed by quality control and -999 dBZ means no radar coverage. Mask values < -90 dBZ."
_HEIGHT_MISSING = (
    "-1 m means missing data and -3 m means no radar coverage. Mask values < 0."
)
_MISSING_AND_NO_COVERAGE = (
    "-1 means missing data and -3 means no radar coverage. Mask values < 0."
)
_ECHO_TOP_MISSING = "Approximately -1000 m means no radar echo or data removed by quality control and -3000 m means no radar coverage. Mask values < 0."
_ISOTHERM_HEIGHT_MISSING = "Approximately -99000 m means no radar echo or data removed by quality control and -999000 m means no radar coverage. Mask values < -90000 m."
_INTEGRATED_WATER_MISSING = "-1 kg m-2 means no radar echo or data removed by quality control and -3 kg m-2 means no radar coverage. Mask values < 0."
_FLASH_MISSING = "NaN outside the area the FLASH system covers."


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
                _HOURLY_ATTRS["precipitation_radar_only_surface"],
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
            self.product_var(
                "reflectivity_at_lowest_altitude",
                "ReflectivityAtLowestAltitude_00.50",
                DataVarAttrs(
                    short_name="ReflectivityAtLowestAltitude",
                    long_name="Reflectivity at lowest altitude",
                    units="dBZ",
                    standard_name="equivalent_reflectivity_factor",
                    step_type="instant",
                    comment=_REFLECTIVITY_MISSING,
                ),
            ),
            self.product_var(
                "echo_top_height_18dbz",
                "EchoTop_18_00.50",
                DataVarAttrs(
                    short_name="EchoTop_18",
                    long_name="18 dBZ echo top height above mean sea level",
                    units="m",
                    step_type="instant",
                    comment=_ECHO_TOP_MISSING,
                ),
                scale=0.001,
            ),
            self.product_var(
                "echo_top_height_30dbz",
                "EchoTop_30_00.50",
                DataVarAttrs(
                    short_name="EchoTop_30",
                    long_name="30 dBZ echo top height above mean sea level",
                    units="m",
                    step_type="instant",
                    comment=_ECHO_TOP_MISSING,
                ),
                scale=0.001,
            ),
            self.product_var(
                "echo_top_height_50dbz",
                "EchoTop_50_00.50",
                DataVarAttrs(
                    short_name="EchoTop_50",
                    long_name="50 dBZ echo top height above mean sea level",
                    units="m",
                    step_type="instant",
                    comment=_ECHO_TOP_MISSING,
                ),
                scale=0.001,
            ),
            self.product_var(
                "echo_top_height_60dbz",
                "EchoTop_60_00.50",
                DataVarAttrs(
                    short_name="EchoTop_60",
                    long_name="60 dBZ echo top height above mean sea level",
                    units="m",
                    step_type="instant",
                    comment=_ECHO_TOP_MISSING,
                ),
                scale=0.001,
            ),
            self.product_var(
                "vertically_integrated_liquid_atmosphere",
                "VIL_00.50",
                DataVarAttrs(
                    short_name="veril",
                    long_name="Vertically-integrated liquid",
                    units="kg m-2",
                    step_type="instant",
                    comment=_INTEGRATED_WATER_MISSING,
                ),
            ),
            self.product_var(
                "vertically_integrated_ice_atmosphere",
                "VII_00.50",
                DataVarAttrs(
                    short_name="VII",
                    long_name="Vertically integrated ice",
                    units="kg m-2",
                    step_type="instant",
                    comment=_INTEGRATED_WATER_MISSING,
                ),
            ),
            self.product_var(
                "probability_of_severe_hail",
                "POSH_00.50",
                DataVarAttrs(
                    short_name="POSH",
                    long_name="Probability of severe hail",
                    units="percent",
                    step_type="instant",
                    comment=_MISSING_AND_NO_COVERAGE,
                ),
            ),
            self.product_var(
                "severe_hail_index",
                "SHI_00.50",
                DataVarAttrs(
                    short_name="SHI",
                    long_name="Severe hail index",
                    units="J m-1 s-1",
                    step_type="instant",
                    comment=_MISSING_AND_NO_COVERAGE,
                ),
            ),
            self.product_var(
                "composite_reflectivity_0_4000m",
                "LowLevelCompositeReflectivity_00.50",
                DataVarAttrs(
                    short_name="LowLevelCompositeReflectivity",
                    long_name="Maximum/Composite radar reflectivity at 0-4000 m",
                    units="dBZ",
                    standard_name="equivalent_reflectivity_factor",
                    step_type="instant",
                    comment=_COMPOSITE_REFLECTIVITY_MISSING,
                ),
            ),
            self.product_var(
                "base_reflectivity",
                "MergedBaseReflectivityQC_00.50",
                DataVarAttrs(
                    short_name="MergedBaseReflectivityQC",
                    long_name="Base radar reflectivity",
                    units="dBZ",
                    standard_name="equivalent_reflectivity_factor",
                    step_type="instant",
                    comment=_REFLECTIVITY_MISSING,
                ),
            ),
            self.product_var(
                "seamless_hybrid_scan_reflectivity",
                "SeamlessHSR_00.00",
                DataVarAttrs(
                    short_name="SeamlessHSR",
                    long_name="Seamless hybrid scan reflectivity",
                    units="dBZ",
                    standard_name="equivalent_reflectivity_factor",
                    step_type="instant",
                    comment=_REFLECTIVITY_MISSING,
                ),
            ),
            self.product_var(
                "seamless_hybrid_scan_reflectivity_height",
                "SeamlessHSRHeight_00.00",
                DataVarAttrs(
                    short_name="SeamlessHSRHeight",
                    long_name="Height of seamless hybrid scan reflectivity above ground",
                    units="m",
                    step_type="instant",
                    comment="NaN outside radar coverage.",
                ),
                scale=0.001,
                source_fill=-3,
            ),
            self.product_var(
                "vertically_integrated_liquid_density",
                "VIL_Density_00.50",
                DataVarAttrs(
                    short_name="VIL_Density",
                    long_name="Vertically integrated liquid density",
                    units="kg m-3",
                    step_type="instant",
                    comment="-0.001 kg m-3 means no radar echo or data removed by quality control and -0.003 kg m-3 means no radar coverage. Mask values < 0.",
                ),
                scale=1000,
            ),
            self.product_var(
                "maximum_estimated_hail_size_30min",
                "MESH_Max_30min_00.50",
                DataVarAttrs(
                    short_name="MESH_Max_30min",
                    long_name="Maximum estimated hail size over 30 minutes",
                    units="m",
                    step_type="instant",
                    comment="Maximum over the trailing 30 minutes. -0.001 m means missing data and -0.003 m means no radar coverage. Mask values < 0.",
                ),
                scale=1000,
            ),
            self.product_var(
                "maximum_estimated_hail_size_60min",
                "MESH_Max_60min_00.50",
                DataVarAttrs(
                    short_name="MESH_Max_60min",
                    long_name="Maximum estimated hail size over 60 minutes",
                    units="m",
                    step_type="instant",
                    comment="Maximum over the trailing 60 minutes. -0.001 m means missing data and -0.003 m means no radar coverage. Mask values < 0.",
                ),
                scale=1000,
            ),
            self.product_var(
                "bright_band_top_height",
                "BrightBandTopHeight_00.00",
                DataVarAttrs(
                    short_name="BrightBandTopHeight",
                    long_name="Bright band top height above ground",
                    units="m",
                    step_type="instant",
                    comment=_HEIGHT_MISSING,
                ),
            ),
            self.product_var(
                "bright_band_bottom_height",
                "BrightBandBottomHeight_00.00",
                DataVarAttrs(
                    short_name="BrightBandBottomHeight",
                    long_name="Bright band bottom height above ground",
                    units="m",
                    step_type="instant",
                    comment=_HEIGHT_MISSING,
                ),
            ),
            self.product_var(
                "composite_reflectivity_height",
                "HeightCompositeReflectivity_00.50",
                DataVarAttrs(
                    short_name="HeightCompositeReflectivity",
                    long_name="Height of composite radar reflectivity above mean sea level",
                    units="m",
                    step_type="instant",
                    comment=_HEIGHT_MISSING,
                ),
            ),
            self.product_var(
                "composite_reflectivity_height_0_4000m",
                "HeightLowLevelCompositeReflectivity_00.50",
                DataVarAttrs(
                    short_name="HeightLowLevelCompositeReflectivity",
                    long_name="Height of 0-4000 m composite radar reflectivity above mean sea level",
                    units="m",
                    step_type="instant",
                    comment=_HEIGHT_MISSING,
                ),
            ),
            self.product_var(
                "composite_reflectivity_0_7315m",
                "LayerCompositeReflectivity_Low_00.50",
                DataVarAttrs(
                    short_name="LayerCompositeReflectivity_Low",
                    long_name="Maximum/Composite radar reflectivity at 0-7315 m",
                    units="dBZ",
                    standard_name="equivalent_reflectivity_factor",
                    step_type="instant",
                    comment=_COMPOSITE_REFLECTIVITY_MISSING,
                ),
            ),
            self.product_var(
                "composite_reflectivity_7315_18288m",
                "LayerCompositeReflectivity_High_00.50",
                DataVarAttrs(
                    short_name="LayerCompositeReflectivity_High",
                    long_name="Maximum/Composite radar reflectivity at 7315-18288 m",
                    units="dBZ",
                    standard_name="equivalent_reflectivity_factor",
                    step_type="instant",
                    comment=_COMPOSITE_REFLECTIVITY_MISSING,
                ),
            ),
            self.product_var(
                "composite_reflectivity_10058_18288m",
                "LayerCompositeReflectivity_Super_00.50",
                DataVarAttrs(
                    short_name="LayerCompositeReflectivity_Super",
                    long_name="Maximum/Composite radar reflectivity at 10058-18288 m",
                    units="dBZ",
                    standard_name="equivalent_reflectivity_factor",
                    step_type="instant",
                    comment=_COMPOSITE_REFLECTIVITY_MISSING,
                ),
            ),
            self.product_var(
                "composite_reflectivity_2000_4500m",
                "LayerCompositeReflectivity_ANC_00.50",
                DataVarAttrs(
                    short_name="LayerCompositeReflectivity_ANC",
                    long_name="Maximum/Composite radar reflectivity at 2000-4500 m",
                    units="dBZ",
                    standard_name="equivalent_reflectivity_factor",
                    step_type="instant",
                    comment=_COMPOSITE_REFLECTIVITY_MISSING,
                ),
            ),
            self.product_var(
                "echo_top_height_50dbz_above_0c_isotherm",
                "H50_Above_0C_00.50",
                DataVarAttrs(
                    short_name="H50_Above_0C",
                    long_name="50 dBZ echo top height above 0 °C isotherm",
                    units="m",
                    step_type="instant",
                    comment=_ISOTHERM_HEIGHT_MISSING,
                ),
                scale=0.001,
            ),
            self.product_var(
                "echo_top_height_50dbz_above_minus_20c_isotherm",
                "H50_Above_-20C_00.50",
                DataVarAttrs(
                    short_name="H50_Above_-20C",
                    long_name="50 dBZ echo top height above -20 °C isotherm",
                    units="m",
                    step_type="instant",
                    comment=_ISOTHERM_HEIGHT_MISSING,
                ),
                scale=0.001,
            ),
            self.product_var(
                "echo_top_height_60dbz_above_0c_isotherm",
                "H60_Above_0C_00.50",
                DataVarAttrs(
                    short_name="H60_Above_0C",
                    long_name="60 dBZ echo top height above 0 °C isotherm",
                    units="m",
                    step_type="instant",
                    comment=_ISOTHERM_HEIGHT_MISSING,
                ),
                scale=0.001,
            ),
            self.product_var(
                "echo_top_height_60dbz_above_minus_20c_isotherm",
                "H60_Above_-20C_00.50",
                DataVarAttrs(
                    short_name="H60_Above_-20C",
                    long_name="60 dBZ echo top height above -20 °C isotherm",
                    units="m",
                    step_type="instant",
                    comment=_ISOTHERM_HEIGHT_MISSING,
                ),
                scale=0.001,
            ),
            self.product_var(
                "reflectivity_at_0c_isotherm",
                "Reflectivity_0C_00.50",
                DataVarAttrs(
                    short_name="Reflectivity_0C",
                    long_name="Radar reflectivity at 0 °C isotherm",
                    units="dBZ",
                    standard_name="equivalent_reflectivity_factor",
                    step_type="instant",
                    comment=_REFLECTIVITY_MISSING,
                ),
            ),
            self.product_var(
                "reflectivity_at_minus_5c_isotherm",
                "Reflectivity_-5C_00.50",
                DataVarAttrs(
                    short_name="Reflectivity_-5C",
                    long_name="Radar reflectivity at -5 °C isotherm",
                    units="dBZ",
                    standard_name="equivalent_reflectivity_factor",
                    step_type="instant",
                    comment=_REFLECTIVITY_MISSING,
                ),
            ),
            self.product_var(
                "reflectivity_at_minus_10c_isotherm",
                "Reflectivity_-10C_00.50",
                DataVarAttrs(
                    short_name="Reflectivity_-10C",
                    long_name="Radar reflectivity at -10 °C isotherm",
                    units="dBZ",
                    standard_name="equivalent_reflectivity_factor",
                    step_type="instant",
                    comment=_REFLECTIVITY_MISSING,
                ),
            ),
            self.product_var(
                "reflectivity_at_minus_15c_isotherm",
                "Reflectivity_-15C_00.50",
                DataVarAttrs(
                    short_name="Reflectivity_-15C",
                    long_name="Radar reflectivity at -15 °C isotherm",
                    units="dBZ",
                    standard_name="equivalent_reflectivity_factor",
                    step_type="instant",
                    comment=_REFLECTIVITY_MISSING,
                ),
            ),
            self.product_var(
                "reflectivity_at_minus_20c_isotherm",
                "Reflectivity_-20C_00.50",
                DataVarAttrs(
                    short_name="Reflectivity_-20C",
                    long_name="Radar reflectivity at -20 °C isotherm",
                    units="dBZ",
                    standard_name="equivalent_reflectivity_factor",
                    step_type="instant",
                    comment=_REFLECTIVITY_MISSING,
                ),
            ),
            self.product_var(
                "flash_qpe_ari_30m_surface",
                "FLASH_QPE_ARI30M_00.00",
                DataVarAttrs(
                    short_name="FLASH_QPE_ARI30M",
                    long_name="FLASH QPE average recurrence interval 30M",
                    units="years",
                    step_type="instant",
                    comment=_FLASH_MISSING,
                ),
                source_fill=-999,
            ),
            self.product_var(
                "flash_qpe_ari_01h_surface",
                "FLASH_QPE_ARI01H_00.00",
                DataVarAttrs(
                    short_name="FLASH_QPE_ARI01H",
                    long_name="FLASH QPE average recurrence interval 01H",
                    units="years",
                    step_type="instant",
                    comment=_FLASH_MISSING,
                ),
                source_fill=-999,
            ),
            self.product_var(
                "flash_qpe_ffg_01h_surface",
                "FLASH_QPE_FFG01H_00.00",
                DataVarAttrs(
                    short_name="FLASH_QPE_FFG01H",
                    long_name="FLASH QPE-to-FFG percentage 1 hour",
                    units="percent",
                    step_type="instant",
                    comment="Values above 100 indicate the 1-hour Quantitative Precipitation Estimate (QPE) exceeds Flash Flood Guidance (FFG). NaN outside the area the FLASH system covers.",
                ),
                source_fill=-999,
            ),
        ]
