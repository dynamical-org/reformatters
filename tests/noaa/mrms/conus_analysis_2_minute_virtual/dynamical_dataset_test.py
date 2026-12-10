from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import icechunk
import numpy as np
import obstore
import pandas as pd
import pytest
import xarray as xr
from zarr.storage import MemoryStore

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
from reformatters.noaa.mrms.conus_analysis_2_minute_virtual.region_job import (
    NoaaMrmsConusAnalysis2MinuteVirtualRegionJob,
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


def test_cron_fires_every_twenty_minutes_and_keeps_time_for_validation(
    tmp_path: Path,
) -> None:
    dataset = NoaaMrmsConusAnalysis2Minute01DegreeVirtualDataset(
        primary_storage_config=StorageConfig(
            base_path=str(tmp_path), format=DatasetFormat.ICECHUNK
        )
    )
    (update,) = dataset.operational_kubernetes_resources("test")
    fire = pd.Timestamp("2020-10-16T00:01")
    for next_time in ("00:21", "00:41", "01:01"):
        assert update.previous_fire_time(fire) == fire
        assert update.next_fire_time(fire) == pd.Timestamp(f"2020-10-16T{next_time}")
        assert dataset._virtual_poll_deadline(fire) == fire + pd.Timedelta("21m20s")
        fire = update.next_fire_time(fire)

    spec = update.as_kubernetes_object()["spec"]
    assert spec["suspend"]
    job = spec["jobTemplate"]["spec"]
    assert (
        job["activeDeadlineSeconds"]
        == job["template"]["spec"]["activeDeadlineSeconds"]
        == 1435
    )


def test_consecutive_update_windows_cover_new_steps_and_thirty_minute_late_files(
    tmp_path: Path,
) -> None:
    config = Grid01TemplateConfig()
    windows = {}
    for fire in pd.date_range("2020-10-15T23:41", "2020-10-16T00:41", freq="20min"):
        (job,), _ = (
            NoaaMrmsConusAnalysis2MinuteVirtualRegionJob.operational_update_jobs(
                primary_store=MemoryStore(),
                tmp_store=tmp_path,
                get_template_fn=config.get_template,
                append_dim="time",
                all_data_vars=config.data_vars[:1],
                reformat_job_name="test",
                job_fire_time=fire,
            )
        )
        assert isinstance(job, NoaaMrmsConusAnalysis2MinuteVirtualRegionJob)
        steps = {coord.time for coord in job.source_file_coords()}
        repair_steps = pd.date_range(fire - pd.Timedelta(minutes=29), fire, freq="2min")
        assert steps.issuperset(repair_steps)
        if windows:
            new_steps = pd.date_range(
                fire + pd.Timedelta(minutes=1), periods=10, freq="2min"
            )
            assert steps - windows[next(reversed(windows))] == set(new_steps)
        windows[fire] = steps

    for step in pd.date_range("2020-10-16T00:02", "2020-10-16T00:20", freq="2min"):
        arrives = step + pd.Timedelta(minutes=30)
        assert any(
            step in steps and fire <= arrives < fire + pd.Timedelta("21m20s")
            for fire, steps in windows.items()
        )


@pytest.mark.parametrize("config", [Grid01TemplateConfig(), Grid005TemplateConfig()])
def test_each_variable_links_only_its_own_cf_observation_time(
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
def test_backfill_and_update_publish_selected_observation_times_with_decoded_products(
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
        (day / f"MRMS_{product}_20201015-000003.grib2.gz").write_bytes(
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
            precise_time = ds[f"{name}_precise_time"]
            assert precise_time.isel(time=0) == _START + pd.Timedelta(seconds=3)
            assert precise_time.isel(time=1).isnull()

    for index, (product, _) in enumerate(pixels.values()):
        day = source / f"CONUS/{product}/20201015"
        for time in (
            f"0001{50 + index}",
            "000200",
            "000559",
            "000759",
            "000959",
            "001159",
        ):
            (day / f"MRMS_{product}_20201015-{time}.grib2.gz").write_bytes(
                (_FIXTURES / f"{product}.grib2.gz").read_bytes()
            )
    now = _START + pd.Timedelta(minutes=5)
    poll_deadline = dataset._virtual_poll_deadline(now)

    def advance_past_poll_deadline(_: float) -> None:
        nonlocal now
        now = poll_deadline

    with monkeypatch.context() as clock:
        clock.setattr(pd.Timestamp, "now", classmethod(lambda *args, **kwargs: now))
        clock.setattr(
            "reformatters.common.virtual_region_job.time",
            SimpleNamespace(
                monotonic=monotonic,
                sleep=advance_past_poll_deadline,
            ),
        )
        dataset.update("test-update")

    stop = _START + pd.Timedelta(minutes=12)
    with xr.open_zarr(
        dataset.store_factory.primary_store(),
        chunks=None,
        consolidated=False,
        decode_times=xr.coders.CFDatetimeCoder(time_unit="s"),
    ) as ds:
        for index, (name, (_, expected)) in enumerate(pixels.items()):
            np.testing.assert_allclose(
                ds[name].sel(time=stop).values.flatten(), expected, rtol=2e-7, atol=0
            )
            np.testing.assert_allclose(
                ds[name].isel(time=1).values.flatten(), expected, rtol=2e-7, atol=0
            )
            assert ds[name].isel(time=2).isnull().all()
            precise_time = ds[f"{name}_precise_time"]
            assert precise_time.dtype == np.dtype("datetime64[s]")
            np.testing.assert_array_equal(
                precise_time.values,
                np.array(
                    [
                        "2020-10-15T00:00:03",
                        f"2020-10-15T00:01:{50 + index}",
                        "NaT",
                        "2020-10-15T00:05:59",
                        "2020-10-15T00:07:59",
                        "2020-10-15T00:09:59",
                        "2020-10-15T00:11:59",
                    ],
                    dtype="datetime64[s]",
                ),
            )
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
