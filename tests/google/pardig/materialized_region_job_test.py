from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from numcodecs import Zstd

from reformatters.common.pydantic import replace
from reformatters.google.pardig import historical_source
from reformatters.google.pardig.historical_source import HistoricalMapCoord
from reformatters.google.pardig.lr_analysis.region_job import (
    GooglePardigLrAnalysisRegionJob,
)
from reformatters.google.pardig.nrt_analysis import region_job
from reformatters.google.pardig.nrt_analysis.region_job import (
    GooglePardigNrtAnalysisRegionJob,
)
from reformatters.google.pardig.nrt_analysis.template_config import (
    GooglePardigNrtAnalysisTemplateConfig,
)
from reformatters.google.pardig.nrt_source import GooglePardigNrtSourceFileCoord

_GRID_SHAPE = (2, 2)
_LIVE_TIME = pd.Timestamp("2026-01-01T00:00")


@pytest.mark.parametrize(
    ("job_class", "planes"),
    [
        pytest.param(GooglePardigNrtAnalysisRegionJob, 1, id="nrt-live"),
        pytest.param(GooglePardigNrtAnalysisRegionJob, 4, id="nrt-historical"),
        pytest.param(GooglePardigLrAnalysisRegionJob, 4, id="lr-historical"),
    ],
)
def test_read_data_rejects_variables_other_than_precipitation_rate(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    job_class: type[GooglePardigNrtAnalysisRegionJob | GooglePardigLrAnalysisRegionJob],
    planes: int,
) -> None:
    monkeypatch.setattr(region_job, "GRID_SHAPE", _GRID_SHAPE)
    monkeypatch.setattr(historical_source, "GRID_SHAPE", _GRID_SHAPE)
    (rate,) = GooglePardigNrtAnalysisTemplateConfig().data_vars
    other_var = replace(rate, name="temperature_2m")
    path = tmp_path / "precipitation"
    path.write_bytes(Zstd().encode(np.ones((planes, *_GRID_SHAPE), dtype="<f4")))
    job = job_class(
        tmp_store=tmp_path / "work.zarr",
        template_ds=xr.DataTree(),
        data_vars=[other_var],
        append_dim="time",
        region=slice(0, 1),
        reformat_job_name="unsupported-variable",
    )
    if planes == 1:
        assert isinstance(job, GooglePardigNrtAnalysisRegionJob)
        with pytest.raises(AssertionError):
            job.read_data(
                GooglePardigNrtSourceFileCoord(time=_LIVE_TIME, downloaded_path=path),
                other_var,
            )
    else:
        coord = HistoricalMapCoord(
            source_url="gs://test/historical",
            chunk_index=0,
            time=pd.Timestamp("2025-12-31T23:45"),
            first_plane=0,
            last_plane=0,
            downloaded_path=path,
        )
        with pytest.raises(AssertionError):
            job.read_data(coord, other_var)
