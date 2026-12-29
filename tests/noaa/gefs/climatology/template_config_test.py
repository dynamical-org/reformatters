import pandas as pd
import pytest

from reformatters.common.types import BaselineGroup
from reformatters.noaa.gefs.analysis.template_config import GefsAnalysisTemplateConfig
from reformatters.noaa.gefs.climatology.template_config import (
    NoaaGefsClimatologyTemplateConfig,
)

BASELINE = BaselineGroup("2000-2019")


@pytest.fixture
def template_config() -> NoaaGefsClimatologyTemplateConfig:
    return NoaaGefsClimatologyTemplateConfig()


def test_variables_first_published_after_the_baseline_starts_are_left_out(
    template_config: NoaaGefsClimatologyTemplateConfig,
) -> None:
    source_names = {var.name for var in GefsAnalysisTemplateConfig().data_vars}
    assert source_names - {var.name for var in template_config.data_vars} == {
        "categorical_freezing_rain_surface",
        "categorical_ice_pellets_surface",
        "categorical_rain_surface",
        "categorical_snow_surface",
        "percent_frozen_precipitation_surface",
        "pressure_80m",
        "relative_humidity_2m",
        "temperature_80m",
        "wind_u_80m",
        "wind_v_80m",
    }


def test_opening_without_a_baseline_gives_only_shared_coordinates(
    template_config: NoaaGefsClimatologyTemplateConfig,
) -> None:
    template = template_config.get_template(pd.Timestamp("2020-01-01"))
    root = template.to_dataset()
    assert not root.data_vars
    assert set(root.coords) == {*root.dims, "spatial_ref"}
    assert set(template.children) == {BASELINE}
    assert "temperature_2m_count" in template[BASELINE].coords


def test_forecast_valid_times_select_their_day_and_native_hour(
    template_config: NoaaGefsClimatologyTemplateConfig,
) -> None:
    template = template_config.get_template(pd.Timestamp("2020-01-01"))
    mean = template[BASELINE]["temperature_2m"].sel(statistic="mean")
    init_time = pd.date_range("2024-12-31", periods=2, freq="1D")
    lead_time = pd.to_timedelta([0, 3, 24], unit="h")
    valid_time = init_time.to_series().to_xarray().rename(index="init_time") + (
        lead_time.to_series().to_xarray().rename(index="lead_time")
    )

    selected = mean.sel(
        day_of_year=valid_time.dt.dayofyear, hour=valid_time.dt.hour
    ).transpose("init_time", "lead_time", ...)

    assert selected.shape == (2, 3, 721, 1440)
    assert selected["day_of_year"].values.tolist() == [[366, 366, 1], [1, 1, 2]]
    assert selected["hour"].values.tolist() == [[0, 3, 0], [0, 3, 0]]
    with pytest.raises(KeyError):
        mean.sel(day_of_year=1, hour=1)


def test_cloud_ceiling_comment_names_the_masked_range(
    template_config: NoaaGefsClimatologyTemplateConfig,
) -> None:
    [ceiling] = [
        var
        for var in template_config.data_vars
        if var.name == "geopotential_height_cloud_ceiling"
    ]
    assert ceiling.internal_attrs.not_applicable_above == 19_000
    assert ceiling.attrs.comment is not None
    assert "19,000m" in ceiling.attrs.comment


def test_long_tailed_variables_pool_a_wider_window(
    template_config: NoaaGefsClimatologyTemplateConfig,
) -> None:
    assert {
        var.name
        for var in template_config.data_vars
        if var.internal_attrs.window_half_width_days == 14
    } == {"precipitation_surface", "geopotential_height_cloud_ceiling"}
