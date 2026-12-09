from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr
from zarr.codecs import BloscCodec

from reformatters.google.pardig.lr_analysis.template_config import (
    GooglePardigLrAnalysisTemplateConfig,
)
from reformatters.google.pardig.nrt_analysis.template_config import (
    GooglePardigNrtAnalysisTemplateConfig,
)


def test_lr_template_excludes_times_at_the_requested_end_and_after_the_record() -> None:
    config = GooglePardigLrAnalysisTemplateConfig()

    first_hour = config.get_template("1999-01-01T01:00:00Z")
    assert (
        first_hour.to_dataset()
        .get_index("time")
        .equals(pd.date_range("1999-01-01", periods=4, freq="15min"))
    )

    full_record = config.get_template("2025-01-01")
    assert (
        full_record.to_dataset()
        .get_index("time")
        .equals(pd.date_range("1999-01-01", periods=876_576, freq="15min"))
    )


@pytest.mark.parametrize(
    "config_class",
    [GooglePardigLrAnalysisTemplateConfig, GooglePardigNrtAnalysisTemplateConfig],
    ids=["lr", "nrt"],
)
def test_materialized_pardig_uses_the_shared_layout_in_the_checked_in_template(
    config_class: type[
        GooglePardigLrAnalysisTemplateConfig | GooglePardigNrtAnalysisTemplateConfig
    ],
) -> None:
    template = zarr.open_group(config_class().template_path(), mode="r")
    rate = template["precipitation_rate_surface"]
    assert isinstance(rate, zarr.Array)
    assert rate.chunks == (2688, 75, 75)
    assert rate.shards == (2688, 975, 900)
    assert rate.compressors == (
        BloscCodec(cname="zstd", clevel=3, shuffle="shuffle", typesize=4),
    )


def test_lr_template_distinguishes_zero_rain_from_missing_cells(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config = GooglePardigLrAnalysisTemplateConfig()
    path = tmp_path / "latest.zarr"
    monkeypatch.setattr(type(config), "template_path", lambda _self: path)
    config.update_template()

    rate = zarr.open_group(path, mode="r+")["precipitation_rate_surface"]
    assert isinstance(rate, zarr.Array)
    rate[0, 0, :2] = np.array([0, 0.015625], dtype=np.float32)

    with xr.open_zarr(path, chunks=None) as ds:
        np.testing.assert_array_equal(
            ds["precipitation_rate_surface"].isel(
                time=0, latitude=0, longitude=slice(3)
            ),
            [0, 0.015625, np.nan],
        )
