import re

import pandas as pd

from reformatters.common.config_models import ROOT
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


def test_published_attributes_match_the_member_dataset_except_comment() -> None:
    end = pd.Timestamp("2020-10-16")
    ds = CONFIG.get_template(end).to_dataset()
    member_ds = MEMBER_TEMPLATE_CONFIG.get_template(end).to_dataset()
    for name in ds.data_vars:
        attrs = dict(ds[name].attrs)
        member_attrs = dict(member_ds[name].attrs)
        comment = attrs.pop("comment")
        assert member_attrs.pop("comment", "") in comment
        assert attrs == member_attrs

        for number in ("51", "34"):
            assert re.search(rf"\b{number}\b", comment), name
        formulas = comment.replace(" ", "")
        assert "sum(x)/n" in formulas
        assert "sqrt(sum((x-mean)^2)/n)" in formulas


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
