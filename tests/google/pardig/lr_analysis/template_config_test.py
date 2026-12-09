from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import zarr

from reformatters.google.pardig.lr_analysis.template_config import (
    GooglePardigLrAnalysisTemplateConfig,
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
