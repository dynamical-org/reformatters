from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import icechunk
import numpy as np
import obstore
import pandas as pd
import pytest
import xarray as xr

from reformatters.common.storage import (
    DatasetFormat,
    IcechunkVirtualConfig,
    StorageConfig,
    manifest_append_dim_split,
)
from reformatters.noaa.mrms.conus_analysis_2_minute_virtual import region_job
from reformatters.noaa.mrms.conus_analysis_2_minute_virtual.dynamical_dataset import (
    NoaaMrmsConusAnalysis2Minute005DegreeVirtualDataset,
    NoaaMrmsConusAnalysis2Minute01DegreeVirtualDataset,
)
from reformatters.noaa.mrms.conus_analysis_2_minute_virtual.grid_005.template_config import (
    Grid005TemplateConfig,
)
from reformatters.noaa.mrms.conus_analysis_2_minute_virtual.grid_01.template_config import (
    Grid01TemplateConfig,
)
from reformatters.noaa.mrms.conus_analysis_2_minute_virtual.template_config import (
    NoaaMrmsConusAnalysis2MinuteVirtualTemplateConfig,
)

_FIXTURES = Path(__file__).with_name("fixtures")
_START = pd.Timestamp("2020-10-15T00:00")
# Four repacked pixels from each NOAA S3 product on 2026-12-07.
_GRID_01_PIXELS = {
    "precipitation_rate_surface": (
        "PrecipRate_00.00",
        [np.nan, 0, 0.2 / 3600, 185 / 3600],
    ),
    "precipitation_radar_only_surface": (
        "RadarOnly_QPE_01H_00.00",
        [np.nan, 0, 0.2 / 3600, 61.4 / 3600],
    ),
    "categorical_precipitation_type_surface": ("PrecipFlag_00.00", [-3, 0, 3, 91]),
    "radar_quality_index": ("RadarQualityIndex_00.00", [-3, 0, 0.1, 1]),
    "flash_qpe_ffg_max_surface": ("FLASH_QPE_FFGMAX_00.00", [np.nan, 0, 5, 460]),
    "composite_reflectivity": (
        "MergedReflectivityQCComposite_00.50",
        [-999, -99, -3, 62.5],
    ),
    "maximum_estimated_hail_size": ("MESH_00.50", [-0.003, -0.001, 0.001, 0.0119]),
}
_GRID_005_PIXELS = {
    "azimuthal_shear_0_2000m": (
        "MergedAzShear_0-2kmAGL_00.50",
        [-0.003, -0.001, 0, 0.048],
    ),
    "azimuthal_shear_3000_6000m": (
        "MergedAzShear_3-6kmAGL_00.50",
        [-0.003, -0.001, 0, 0.024],
    ),
    "rotation_track_0_2000m_30min": ("RotationTrack30min_00.50", [0, 0.003, 0.051, 0]),
    "rotation_track_0_2000m_60min": ("RotationTrack60min_00.50", [0, 0.003, 0.066, 0]),
    "rotation_track_3000_6000m_30min": (
        "RotationTrackML30min_00.50",
        [0, 0.030, 0.030, 0],
    ),
    "rotation_track_3000_6000m_60min": (
        "RotationTrackML60min_00.50",
        [0, 0.013, 0.033, 0],
    ),
}


@pytest.mark.parametrize("config", [Grid01TemplateConfig(), Grid005TemplateConfig()])
def test_each_variable_links_only_its_own_unwritten_cf_observation_time(
    config: NoaaMrmsConusAnalysis2MinuteVirtualTemplateConfig,
) -> None:
    with xr.open_zarr(
        config.template_path(), chunks=None, consolidated=False
    ) as template:
        assert template.time.attrs["axis"] == "T"
        for name in template.data_vars:
            precise = f"{name}_precise_time"
            coordinates = template[name].encoding["coordinates"].split()
            assert {
                coord for coord in coordinates if coord.endswith("_precise_time")
            } == {precise}
            assert template[precise].attrs["standard_name"] == "time"
            assert "axis" not in template[precise].attrs
            assert (
                template[precise].encoding["units"] == template.time.encoding["units"]
            )
            assert template[precise].dims == ("time",)
            assert np.isnat(template[precise].values).all()


@pytest.mark.parametrize(
    ("dataset_class", "config_class", "pixels"),
    [
        (
            NoaaMrmsConusAnalysis2Minute01DegreeVirtualDataset,
            Grid01TemplateConfig,
            _GRID_01_PIXELS,
        ),
        (
            NoaaMrmsConusAnalysis2Minute005DegreeVirtualDataset,
            Grid005TemplateConfig,
            _GRID_005_PIXELS,
        ),
    ],
)
def test_backfill_and_update_decode_png_products_and_preserve_valid_zero_and_negative_values(
    dataset_class: type[
        NoaaMrmsConusAnalysis2Minute01DegreeVirtualDataset
        | NoaaMrmsConusAnalysis2Minute005DegreeVirtualDataset
    ],
    config_class: type[NoaaMrmsConusAnalysis2MinuteVirtualTemplateConfig],
    pixels: dict[str, tuple[str, list[float | int]]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    source_prefix = f"{source.as_uri()}/"
    monkeypatch.setattr(region_job, "SOURCE_PREFIX", source_prefix)
    monkeypatch.setattr(
        region_job, "s3_store", lambda *args, **kwargs: obstore.store.LocalStore(source)
    )
    monkeypatch.setattr(config_class, "grid_shape", (2, 2))
    monkeypatch.setattr(
        config_class, "template_path", lambda self: tmp_path / "templates/latest.zarr"
    )
    dataset = dataset_class(
        primary_storage_config=StorageConfig(
            base_path=str(tmp_path), format=DatasetFormat.ICECHUNK
        ),
        icechunk_virtual_config=IcechunkVirtualConfig(
            manifest_split=manifest_append_dim_split(split_size=3, dim="time"),
            containers=(
                icechunk.VirtualChunkContainer(
                    source_prefix, icechunk.local_filesystem_store(str(source))
                ),
            ),
        ),
    )
    dataset.update_template()

    for product, _ in pixels.values():
        day = source / f"CONUS/{product}/20201015"
        day.mkdir(parents=True)
        (day / f"MRMS_{product}_20201015-000000.grib2.gz").write_bytes(
            (_FIXTURES / f"{product}.grib2.gz").read_bytes()
        )
    dataset.backfill_local(append_dim_end=_START + pd.Timedelta(minutes=4))
    store = dataset.store_factory.primary_store()
    with xr.open_zarr(store, chunks=None, consolidated=False) as ds:
        for name, (_, expected) in pixels.items():
            np.testing.assert_allclose(
                ds[name].sel(time=_START).values.flatten(), expected, rtol=2e-7, atol=0
            )
            assert np.isnan(ds[name].isel(time=1).values).all()

    for product, _ in pixels.values():
        day = source / f"CONUS/{product}/20201015"
        for time in ("000200", "000400", "000600", "000800"):
            (day / f"MRMS_{product}_20201015-{time}.grib2.gz").write_bytes(
                (_FIXTURES / f"{product}.grib2.gz").read_bytes()
            )
    now = _START + pd.Timedelta(minutes=5)
    with monkeypatch.context() as clock:
        clock.setattr(pd.Timestamp, "now", classmethod(lambda *args, **kwargs: now))
        clock.setattr(
            "reformatters.common.virtual_region_job.time",
            SimpleNamespace(
                monotonic=monotonic,
                sleep=lambda _: pytest.fail("The update is waiting for a fixture file"),
            ),
        )
        dataset.update("test-update")

    stop = _START + pd.Timedelta(minutes=8)
    with xr.open_zarr(
        dataset.store_factory.primary_store(), chunks=None, consolidated=False
    ) as ds:
        for name, (_, expected) in pixels.items():
            np.testing.assert_allclose(
                ds[name].sel(time=stop).values.flatten(), expected, rtol=2e-7, atol=0
            )
            np.testing.assert_allclose(
                ds[name].isel(time=1).values.flatten(), expected, rtol=2e-7, atol=0
            )
            assert np.isnat(ds[f"{name}_precise_time"].values).all()
    if config_class is Grid01TemplateConfig:
        with xr.open_zarr(
            dataset.store_factory.primary_store(),
            chunks=None,
            consolidated=False,
            mask_and_scale=False,
        ) as raw:
            for name in (
                "precipitation_rate_surface",
                "precipitation_radar_only_surface",
            ):
                fill = raw[name].sel(time=stop).isel(latitude=0, longitude=0).item()
                assert fill == np.float32(-3) / np.float32(3600)
