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
from reformatters.common.config import Config, Env
from reformatters.common.pydantic import replace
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


@pytest.fixture
def prod_frame_without_coordinates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[
    GooglePardigNrtAnalysisRegionJob, GooglePardigNrtSourceFileCoord, zarr.Array
]:
    config = GooglePardigNrtAnalysisTemplateConfig()
    job = GooglePardigNrtAnalysisRegionJob(
        tmp_store=tmp_path / "work.zarr",
        template_ds=xr.DataTree(
            xr.Dataset(
                coords={"latitude": [-90.0, 90.0], "longitude": [0.0, 359.9]},
                attrs={"dataset_id": config.dataset_attributes.dataset_id},
            )
        ),
        data_vars=config.data_vars,
        append_dim="time",
        region=slice(0, 1),
        reformat_job_name="live-frame",
    )
    source = obstore.store.MemoryStore()
    monkeypatch.setattr(region_job, "gcs_store", lambda _url: source)
    monkeypatch.setattr(region_job, "GRID_SHAPE", _GRID_SHAPE)
    monkeypatch.setattr(download, "DOWNLOAD_DIR", tmp_path / "downloads")
    monkeypatch.setattr(Config, "env", Env.prod)
    coord = GooglePardigNrtSourceFileCoord(time=_LIVE_TIME)
    precipitation = zarr.create_array(
        ObjectStore(source),
        name=f"{coord.source_path}/precipitation",
        data=np.array([[3.6, 0.0], [np.nan, 7.2]], dtype="<f4"),
        chunks=_GRID_SHAPE,
        compressors=[ZstdCodec()],
        fill_value=np.nan,
        attributes={"units": "m h**-1"},
    )
    return job, coord, precipitation


def test_prod_download_reads_precipitation_without_coordinate_arrays(
    prod_frame_without_coordinates: tuple[
        GooglePardigNrtAnalysisRegionJob, GooglePardigNrtSourceFileCoord, zarr.Array
    ],
) -> None:
    job, coord, _ = prod_frame_without_coordinates

    downloaded = replace(coord, downloaded_path=job.download_file(coord))

    np.testing.assert_array_equal(
        job.read_data(downloaded, job.data_vars[0]), [[1.0, 0.0], [np.nan, 2.0]]
    )


@pytest.mark.parametrize("invalid_metadata", ["units", "shape"])
def test_prod_download_rejects_incompatible_precipitation_metadata(
    prod_frame_without_coordinates: tuple[
        GooglePardigNrtAnalysisRegionJob, GooglePardigNrtSourceFileCoord, zarr.Array
    ],
    invalid_metadata: str,
) -> None:
    job, coord, precipitation = prod_frame_without_coordinates
    if invalid_metadata == "units":
        precipitation.attrs["units"] = "mm h**-1"
    else:
        precipitation.resize((1, 2))

    with pytest.raises(AssertionError):
        job.download_file(coord)
