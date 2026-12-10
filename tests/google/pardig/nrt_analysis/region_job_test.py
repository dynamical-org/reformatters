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
_LIVE_TIMES = pd.date_range("2026-01-01T00:00", periods=3, freq="15min")


@pytest.fixture
def prod_job_and_store(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[GooglePardigNrtAnalysisRegionJob, ObjectStore]:
    config = GooglePardigNrtAnalysisTemplateConfig()
    job = GooglePardigNrtAnalysisRegionJob(
        tmp_store=tmp_path / "work.zarr",
        template_ds=xr.DataTree(
            xr.Dataset(
                coords={
                    "time": _LIVE_TIMES,
                    "latitude": [-90.0, 90.0],
                    "longitude": [0.0, 359.9],
                },
                attrs={"dataset_id": config.dataset_attributes.dataset_id},
            )
        ),
        data_vars=config.data_vars,
        append_dim="time",
        region=slice(0, 2),
        reformat_job_name="live-frame",
    )
    source = obstore.store.MemoryStore()
    monkeypatch.setattr(region_job, "gcs_store", lambda _url: source)
    monkeypatch.setattr(region_job, "GRID_SHAPE", _GRID_SHAPE)
    monkeypatch.setattr(download, "DOWNLOAD_DIR", tmp_path / "downloads")
    monkeypatch.setattr(Config, "env", Env.prod)
    return job, ObjectStore(source)


def _create_precipitation(
    store: ObjectStore, coord: GooglePardigNrtSourceFileCoord
) -> zarr.Array:
    return zarr.create_array(
        store,
        name=f"{coord.source_path}/precipitation",
        data=np.array([[3.6, 0.0], [np.nan, 7.2]], dtype="<f4"),
        chunks=_GRID_SHAPE,
        compressors=[ZstdCodec()],
        fill_value=np.nan,
        attributes={"units": "m h**-1"},
    )


def test_prod_download_reads_older_frame_without_coordinate_arrays(
    prod_job_and_store: tuple[GooglePardigNrtAnalysisRegionJob, ObjectStore],
) -> None:
    job, store = prod_job_and_store
    coord = GooglePardigNrtSourceFileCoord(time=_LIVE_TIMES[0])
    _create_precipitation(store, coord)

    downloaded = replace(coord, downloaded_path=job.download_file(coord))

    np.testing.assert_array_equal(
        job.read_data(downloaded, job.data_vars[0]), [[1.0, 0.0], [np.nan, 2.0]]
    )


def test_prod_download_rejects_shifted_longitude_in_newest_region_frame(
    prod_job_and_store: tuple[GooglePardigNrtAnalysisRegionJob, ObjectStore],
) -> None:
    job, store = prod_job_and_store
    coord = GooglePardigNrtSourceFileCoord(time=_LIVE_TIMES[1])
    _create_precipitation(store, coord)
    zarr.create_array(
        store, name=f"{coord.source_path}/latitude", data=np.array([-90.0, 90.0])
    )
    zarr.create_array(
        store, name=f"{coord.source_path}/longitude", data=np.array([0.1, 360.0])
    )

    with pytest.raises(AssertionError):
        job.download_file(coord)


def test_prod_download_rejects_wrong_precipitation_shape(
    prod_job_and_store: tuple[GooglePardigNrtAnalysisRegionJob, ObjectStore],
) -> None:
    job, store = prod_job_and_store
    coord = GooglePardigNrtSourceFileCoord(time=_LIVE_TIMES[0])
    precipitation = _create_precipitation(store, coord)
    precipitation.resize((1, 2))

    with pytest.raises(AssertionError):
        job.download_file(coord)
