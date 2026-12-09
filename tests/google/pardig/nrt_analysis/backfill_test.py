from collections.abc import Sequence
from pathlib import Path

import numpy as np
import obstore
import pandas as pd
import pytest
import xarray as xr
import zarr
from pydantic import computed_field
from zarr.codecs import ZstdCodec
from zarr.storage import ObjectStore

from reformatters.common import download
from reformatters.common.config_models import BaseInternalAttrs, DataVar
from reformatters.common.dynamical_dataset import DynamicalDataset
from reformatters.common.pydantic import replace
from reformatters.common.storage import DatasetFormat, StorageConfig
from reformatters.google.pardig.lr_analysis_virtual.template_config import (
    GooglePardigLrAnalysisVirtualTemplateConfig,
)
from reformatters.google.pardig.nrt_analysis import region_job
from reformatters.google.pardig.nrt_analysis.template_config import (
    GooglePardigNrtAnalysisTemplateConfig,
)


def test_backfill_publishes_scaled_frames_on_the_historical_grid(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class BoundedTemplateConfig(GooglePardigNrtAnalysisTemplateConfig):
        def template_path(self) -> Path:
            return tmp_path / "template.zarr"

        @computed_field
        @property
        def data_vars(self) -> Sequence[DataVar[BaseInternalAttrs]]:
            (rate,) = super().data_vars
            return [
                replace(
                    rate,
                    encoding=replace(
                        rate.encoding, chunks=(2, 100, 100), shards=(2, 900, 900)
                    ),
                )
            ]

    source = obstore.store.MemoryStore()
    monkeypatch.setattr(region_job, "gcs_store", lambda _url: source)
    monkeypatch.setattr(download, "DOWNLOAD_DIR", tmp_path / "download")
    monkeypatch.setattr("os.cpu_count", lambda: 2)

    labels = pd.date_range("2026-01-01T00:15", periods=3, freq="15min")
    latitudes = np.linspace(-90, 90, 1801)
    longitudes = np.arange(3600) * 0.1
    for label, wet, shift in zip(
        labels, (0.0067, 0.0423, 0.075), (0, 0, 0.1), strict=True
    ):
        path = f"{label:%Y%m%dT%H%M%S}/predictions.zarr"
        for name, values in (
            ("latitude", latitudes),
            ("longitude", longitudes + shift),
        ):
            zarr.create_array(
                ObjectStore(source),
                name=f"{path}/{name}",
                data=values,
                chunks=values.shape,
            )
        frame = np.zeros((1801, 3600), dtype="<f4")
        frame[800, 1700] = wet
        frame[800, 1701] = np.nan
        zarr.create_array(
            ObjectStore(source),
            name=f"{path}/precipitation",
            data=frame,
            chunks=frame.shape,
            compressors=[ZstdCodec(level=0, checksum=False)],
            fill_value=np.nan,
            attributes={"units": "m h**-1"},
        )

    config = BoundedTemplateConfig()
    config.update_template()
    dataset = DynamicalDataset[
        DataVar[BaseInternalAttrs], region_job.NrtMaterializedSourceFileCoord
    ](
        template_config=config,
        region_job_class=region_job.GooglePardigNrtAnalysisRegionJob,
        primary_storage_config=StorageConfig(
            base_path=str(tmp_path / "output"), format=DatasetFormat.ICECHUNK
        ),
    )
    dataset.backfill_local(
        labels[-1] + pd.Timedelta(minutes=15), filter_start=labels[0]
    )

    lr_grid = GooglePardigLrAnalysisVirtualTemplateConfig().get_template(
        pd.Timestamp("1999-01-01T00:15")
    )
    with xr.open_zarr(dataset.store_factory.primary_store(), chunks=None) as ds:
        np.testing.assert_array_equal(ds.latitude, lr_grid.latitude)
        np.testing.assert_array_equal(ds.longitude, lr_grid.longitude)
        np.testing.assert_array_equal(
            ds.time, pd.date_range("2016-01-01T07:45", labels[-1], freq="15min")
        )
        rate = ds["precipitation_rate_surface"]
        np.testing.assert_array_equal(
            rate.sel(time=labels).isel(latitude=800, longitude=slice(1699, 1702)),
            [
                [0.0, 0.001861572265625, np.nan],
                [0.0, 0.011749267578125, np.nan],
                [np.nan, np.nan, np.nan],
            ],
        )
