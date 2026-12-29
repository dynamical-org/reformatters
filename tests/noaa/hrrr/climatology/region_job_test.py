import warnings
from pathlib import Path

import icechunk
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from reformatters.common.pydantic import replace
from reformatters.common.types import BaselineGroup, Dim
from reformatters.noaa.hrrr.climatology.region_job import NoaaHrrrClimatologyRegionJob
from reformatters.noaa.hrrr.climatology.template_config import (
    NoaaHrrrClimatologyTemplateConfig,
)

BASELINE = BaselineGroup("2015-2025")


@pytest.fixture
def template_config() -> NoaaHrrrClimatologyTemplateConfig:
    return NoaaHrrrClimatologyTemplateConfig()


def test_each_job_writes_one_shard_and_together_they_cover_the_grid(
    template_config: NoaaHrrrClimatologyTemplateConfig,
) -> None:
    var = template_config.data_vars[0]
    template_ds = template_config.get_template(pd.Timestamp("2026-01-01"))
    jobs = NoaaHrrrClimatologyRegionJob.get_jobs(
        tmp_store=Path("unused.zarr"),
        template_ds=template_ds,
        append_dim=template_config.append_dim,
        all_data_vars=template_config.data_vars,
        reformat_job_name="test",
        filter_variable_names=[var.name],
    )

    shards = var.encoding.shards
    assert isinstance(shards, tuple)
    da = template_ds[var.path]
    times_written = np.zeros((da.sizes["y"], da.sizes["x"]))
    for job in jobs:
        written = {job.append_dim: job.region, **job.split_region}
        shards_written = [
            len(np.unique(np.arange(da.sizes[dim])[written.get(dim, slice(None))] // n))
            for dim, n in zip(da.dims, shards, strict=True)
        ]
        assert shards_written == [1] * da.ndim
        times_written[job.split_region["y"], job.split_region["x"]] += 1
    assert (times_written == 1).all()


def _open_pinned_source(
    template_config: NoaaHrrrClimatologyTemplateConfig,
) -> xr.Dataset:
    [baseline] = template_config.baselines
    storage = NoaaHrrrClimatologyRegionJob.model_construct().source_storage()
    session = icechunk.Repository.open(storage).readonly_session(
        snapshot_id=baseline.source_snapshot_id
    )
    return xr.open_zarr(session.store, chunks=None)


@pytest.mark.slow
def test_pinned_source_snapshot_covers_the_baseline(
    template_config: NoaaHrrrClimatologyTemplateConfig,
) -> None:
    source_ds = _open_pinned_source(template_config)

    source_config = template_config.source_template_config
    assert source_ds.attrs["dataset_id"] == source_config.dataset_id
    times = source_ds.sel(time=slice("2015", "2025")).indexes["time"]
    assert times.equals(
        pd.date_range("2015-01-01", "2025-12-31T23", freq="1h", name="time")
    )
    [baseline] = template_config.baselines
    assert set(baseline.var_names) <= set(source_ds.data_vars)


@pytest.mark.slow
@pytest.mark.parametrize(
    "var_name",
    ["geopotential_height_cloud_ceiling", "percent_frozen_precipitation_surface"],
)
def test_conditional_statistics_at_the_grid_corner_match_the_source(
    var_name: str, template_config: NoaaHrrrClimatologyTemplateConfig
) -> None:
    template_ds = template_config.get_template(pd.Timestamp("2026-01-01"))
    template_ds[BASELINE].attrs.update(baseline_start_year=2019, baseline_end_year=2019)
    [var] = [v for v in template_config.data_vars if v.name == var_name]
    corner: dict[Dim, slice] = {"y": slice(0, 9), "x": slice(1790, 1799)}
    job = NoaaHrrrClimatologyRegionJob(
        tmp_store=Path("unused.zarr"),
        template_ds=template_ds,
        data_vars=[var],
        append_dim=template_config.append_dim,
        region=slice(0, 366),
        split_region=corner,
        reformat_job_name="test",
    )
    [coord] = job.generate_source_file_coords(template_ds.to_dataset(), [var])
    path = job.download_file(coord)
    try:
        statistics = job.read_data(replace(coord, downloaded_path=path), var)
    finally:
        path.unlink()

    source_da = _open_pinned_source(template_config)[var_name].isel(corner)
    # Day 15 pools 1 to 29 January
    samples = source_da.sel(time=slice("2019-01-01", "2019-01-29")).load()
    for hour in (0, 18):
        values = samples[samples["time"].dt.hour == hour].values.astype(np.float64)
        n_applicable = np.count_nonzero(~np.isnan(values), axis=0)
        assert len(np.unique(n_applicable)) > 1
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # Cells with no values
            expected = [
                np.nanmean(values, axis=0),
                np.nanstd(values, axis=0),
                *np.nanpercentile(values, [50, 1, 10, 25, 75, 90, 99], axis=0),
            ]
        np.testing.assert_allclose(statistics[:, 14, hour], expected, rtol=1e-6)
