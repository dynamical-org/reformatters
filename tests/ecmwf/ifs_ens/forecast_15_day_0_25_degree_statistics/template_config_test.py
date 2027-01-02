import pandas as pd
import pytest

from reformatters.common.config_models import ROOT
from reformatters.common.pydantic import replace
from reformatters.ecmwf.ecmwf_config_models import EcmwfDataVar
from reformatters.ecmwf.ifs_ens.forecast_15_day_0_25_degree_statistics.template_config import (
    MEMBER_TEMPLATE_CONFIG,
    EcmwfIfsEnsForecast15Day025DegreeStatisticsTemplateConfig,
)

CONFIG = EcmwfIfsEnsForecast15Day025DegreeStatisticsTemplateConfig()
MEMBER_VARS = {var.name: var for var in MEMBER_TEMPLATE_CONFIG.data_vars}


def test_has_every_member_variable_except_categorical() -> None:
    names = [var.name for var in CONFIG.data_vars]
    assert len(names) == 18
    assert set(MEMBER_VARS) - set(names) == {"categorical_precipitation_type_surface"}
    assert all(var.attrs.flag_values is None for var in CONFIG.data_vars)


@pytest.mark.parametrize("var", CONFIG.data_vars, ids=lambda var: var.name)
def test_variable_differs_from_the_member_variable_only_in_comment_and_layout(
    var: EcmwfDataVar,
) -> None:
    member_var = MEMBER_VARS[var.name]
    comment = var.attrs.comment
    assert comment is not None
    assert (
        replace(
            var,
            encoding=member_var.encoding,
            attrs=replace(var.attrs, comment=member_var.attrs.comment),
        )
        == member_var
    )


def test_published_comments_state_the_formulas_and_missing_member_rule() -> None:
    ds = CONFIG.get_template(pd.Timestamp("2020-10-16")).to_dataset()
    member_ds = MEMBER_TEMPLATE_CONFIG.get_template(
        pd.Timestamp("2020-10-16")
    ).to_dataset()
    for name in map(str, ds.data_vars):
        comment = ds[name].attrs["comment"]
        for statement in (
            member_ds[name].attrs.get("comment", ""),
            "51 ensemble members, control included",
            "mean = sum(x) / n",
            "standard_deviation = sqrt(sum((x - mean)^2) / n)",
            "n is the number of members with a value",
            "NaN where fewer than 34 of the 51 members have one",
        ):
            assert statement in comment, name


def test_one_shard_holds_one_init() -> None:
    sizes = {dim: len(labels) for dim, labels in CONFIG.dimension_coordinates().items()}
    for var in CONFIG.data_vars:
        assert isinstance(var.encoding.shards, tuple)
        shards = dict(zip(CONFIG.dims[ROOT], var.encoding.shards, strict=True))
        assert shards.pop("init_time") == 1
        assert all(shard >= sizes[dim] for dim, shard in shards.items())


def test_template_coordinates() -> None:
    ds = CONFIG.get_template(pd.Timestamp("2020-10-17")).to_dataset()
    assert ds["statistic"].values.tolist() == ["mean", "standard_deviation"]
    assert ds.sel(statistic="mean")["temperature_2m"].dims == (
        "init_time",
        "lead_time",
        "latitude",
        "longitude",
    )
    member_ds = MEMBER_TEMPLATE_CONFIG.get_template(
        pd.Timestamp("2020-10-17")
    ).to_dataset()
    assert set(member_ds.coords) - set(ds.coords) == {
        "ensemble_member",
        "ingested_forecast_length",
    }
    for name in set(ds.coords) - {"statistic"}:
        assert ds[name].variable.identical(member_ds[name].variable), name
