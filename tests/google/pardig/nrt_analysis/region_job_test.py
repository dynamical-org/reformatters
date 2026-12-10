from pathlib import Path

import numpy as np
import obstore
import pandas as pd
import pytest
import xarray as xr
import zarr
from zarr.codecs import ZstdCodec
from zarr.storage import ObjectStore

from reformatters.common import download
from reformatters.google.pardig.nrt_analysis import region_job
from reformatters.google.pardig.nrt_analysis.region_job import (
    GooglePardigNrtAnalysisRegionJob,
)
from reformatters.google.pardig.nrt_analysis.template_config import (
    GooglePardigNrtAnalysisTemplateConfig,
)
from reformatters.google.pardig.nrt_source import GooglePardigNrtSourceFileCoord


def test_download_rejects_wrong_precipitation_shape(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config = GooglePardigNrtAnalysisTemplateConfig()
    coord = GooglePardigNrtSourceFileCoord(time=pd.Timestamp("2026-01-01T00:00"))
    job = GooglePardigNrtAnalysisRegionJob(
        tmp_store=tmp_path / "work.zarr",
        template_ds=xr.DataTree(
            xr.Dataset(
                coords={"time": [coord.time]},
                attrs={"dataset_id": config.dataset_attributes.dataset_id},
            )
        ),
        data_vars=config.data_vars,
        append_dim="time",
        region=slice(0, 1),
        reformat_job_name="live-frame",
    )
    grid_shape = (2, 2)
    source = obstore.store.MemoryStore()
    monkeypatch.setattr(region_job, "gcs_store", lambda _url: source)
    monkeypatch.setattr(region_job, "GRID_SHAPE", grid_shape)
    monkeypatch.setattr(download, "DOWNLOAD_DIR", tmp_path / "downloads")
    zarr.create_array(
        ObjectStore(source),
        name=f"{coord.source_path}/precipitation",
        data=np.array([[3.6, 0.0]], dtype="<f4"),
        chunks=grid_shape,
        compressors=[ZstdCodec()],
        fill_value=np.nan,
        attributes={"units": "m h**-1"},
    )

    with pytest.raises(AssertionError):
        job.download_file(coord)
