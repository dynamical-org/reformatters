import re

import numpy as np
import pandas as pd
import pytest

from reformatters.common.pydantic import replace
from reformatters.common.types import BaselineGroup
from reformatters.noaa.hrrr.analysis.template_config import (
    NoaaHrrrAnalysisTemplateConfig,
)
from reformatters.noaa.hrrr.climatology.template_config import (
    NoaaHrrrClimatologyTemplateConfig,
)

BASELINE = BaselineGroup("2015-2025")


@pytest.fixture
def template_config() -> NoaaHrrrClimatologyTemplateConfig:
    return NoaaHrrrClimatologyTemplateConfig()


def test_every_source_variable_is_included_and_late_ones_state_their_start(
    template_config: NoaaHrrrClimatologyTemplateConfig,
) -> None:
    template = template_config.get_template(pd.Timestamp("2026-01-01"))
    data_vars = template[BASELINE].data_vars
    assert set(data_vars) == {
        var.name for var in NoaaHrrrAnalysisTemplateConfig().data_vars
    }
    stated_times = {
        name: re.findall(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2} UTC", da.attrs["comment"])
        for name, da in data_vars.items()
    }
    assert {name: times for name, times in stated_times.items() if times} == {
        "downward_long_wave_radiation_flux_surface": ["2016-08-23 14:00 UTC"],
        "relative_humidity_2m": ["2016-08-23 15:00 UTC"],
        "snowfall_surface": ["2016-08-23 15:00 UTC"],
        "visible_beam_downward_solar_flux_surface": ["2016-08-23 14:00 UTC"],
    }


def test_root_and_baseline_carry_the_source_projected_grid(
    template_config: NoaaHrrrClimatologyTemplateConfig,
) -> None:
    template = template_config.get_template(pd.Timestamp("2026-01-01"))
    source = (
        NoaaHrrrAnalysisTemplateConfig()
        .get_template(pd.Timestamp("2014-10-02"))
        .to_dataset()
    )
    for ds in (template.to_dataset(), template[BASELINE].to_dataset()):
        for name in ("y", "x", "latitude", "longitude"):
            assert ds[name].dims == source[name].dims
            np.testing.assert_array_equal(ds[name], source[name])
        assert ds["spatial_ref"].attrs == source["spatial_ref"].attrs


def test_forecast_valid_times_select_their_day_and_hour(
    template_config: NoaaHrrrClimatologyTemplateConfig,
) -> None:
    template = template_config.get_template(pd.Timestamp("2026-01-01"))
    mean = template[BASELINE]["temperature_2m"].sel(statistic="mean")
    init_time = pd.date_range("2024-12-31", periods=2, freq="1D")
    lead_time = pd.to_timedelta([0, 1, 47], unit="h")
    valid_time = init_time.to_series().to_xarray().rename(index="init_time") + (
        lead_time.to_series().to_xarray().rename(index="lead_time")
    )

    selected = mean.sel(
        day_of_year=valid_time.dt.dayofyear, hour=valid_time.dt.hour
    ).transpose("init_time", "lead_time", ...)

    assert selected["day_of_year"].values.tolist() == [[366, 366, 1], [1, 1, 2]]
    assert selected["hour"].values.tolist() == [[0, 1, 23], [0, 1, 23]]


def test_long_tailed_variables_pool_a_wider_window(
    template_config: NoaaHrrrClimatologyTemplateConfig,
) -> None:
    assert {
        var.name
        for var in template_config.data_vars
        if var.internal_attrs.window_half_width_days == 14
    } == {
        "categorical_freezing_rain_surface",
        "categorical_ice_pellets_surface",
        "categorical_rain_surface",
        "categorical_snow_surface",
        "composite_reflectivity",
        "geopotential_height_cloud_ceiling",
        "percent_frozen_precipitation_surface",
        "precipitation_surface",
        "snowfall_surface",
    }


def test_only_visible_beam_leaves_out_values_above_the_solar_constant(
    template_config: NoaaHrrrClimatologyTemplateConfig,
) -> None:
    assert {
        var.name: var.internal_attrs.not_applicable_above
        for var in template_config.data_vars
        if var.internal_attrs.not_applicable_above is not None
    } == {"visible_beam_downward_solar_flux_surface": 1361}


def test_statistics_of_flag_variables_are_not_flags(
    template_config: NoaaHrrrClimatologyTemplateConfig,
) -> None:
    template = template_config.get_template(pd.Timestamp("2026-01-01"))
    flag_vars = [
        var.name
        for var in NoaaHrrrAnalysisTemplateConfig().data_vars
        if var.attrs.flag_values is not None
    ]
    assert len(flag_vars) == 4
    for name in flag_vars:
        attrs = template[BASELINE][name].attrs
        assert not {"flag_values", "flag_meanings"} & set(attrs)


def test_flags_other_than_0_and_1_are_rejected(
    template_config: NoaaHrrrClimatologyTemplateConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    three_flags = {"flag_values": (0, 1, 2), "flag_meanings": "none light heavy"}
    source_vars = [
        replace(var, attrs=replace(var.attrs, **three_flags))
        if var.name == "categorical_rain_surface"
        else var
        for var in NoaaHrrrAnalysisTemplateConfig().data_vars
    ]
    monkeypatch.setattr(NoaaHrrrAnalysisTemplateConfig, "data_vars", source_vars)

    with pytest.raises(AssertionError, match="categorical_rain_surface"):
        _ = template_config.data_vars
