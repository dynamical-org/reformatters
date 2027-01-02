import icechunk
import pandas as pd
import pytest
import xarray as xr

from reformatters.noaa.gefs.climatology.region_job import NoaaGefsClimatologyRegionJob
from reformatters.noaa.gefs.climatology.template_config import (
    NoaaGefsClimatologyTemplateConfig,
)


@pytest.mark.slow
def test_pinned_source_snapshot_covers_the_baseline() -> None:
    template_config = NoaaGefsClimatologyTemplateConfig()
    [baseline] = template_config.baselines
    storage = NoaaGefsClimatologyRegionJob.model_construct().source_storage()
    session = icechunk.Repository.open(storage).readonly_session(
        snapshot_id=baseline.source_snapshot_id
    )
    source_ds = xr.open_zarr(session.store, chunks=None)

    source_config = template_config.source_template_config
    assert source_ds.attrs["dataset_id"] == source_config.dataset_id
    times = source_ds.sel(time=slice("2000", "2019")).indexes["time"]
    assert times.equals(
        pd.date_range("2000-01-01", "2019-12-31T21", freq="3h", name="time")
    )
    assert set(baseline.var_names) <= set(source_ds.data_vars)
    temperature = source_ds["temperature_2m"].sel(
        latitude=40, longitude=-100, time="2010-07-15T18"
    )
    assert temperature.item() == 29.0
