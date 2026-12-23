from datetime import timedelta
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import icechunk
import numpy as np
import obstore
import pandas as pd
import pytest
import xarray as xr
from zarr.storage import MemoryStore

from reformatters.common import validation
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
    MrmsVirtualSourceFileCoord,
    NoaaMrmsConusAnalysis2MinuteVirtualRegionJob,
)
from reformatters.noaa.mrms.conus_analysis_2_minute_virtual.template_config import (
    NoaaMrmsConusAnalysis2MinuteVirtualTemplateConfig,
)

_FIXTURES = Path(__file__).with_name("fixtures")
_START = pd.Timestamp("2020-10-15T00:00")
# Four repacked pixels per NOAA S3 product from 2026-06-11, 2026-12-07 or 2026-12-09.
_GRID_01_PIXELS = {
    "precipitation_rate_surface": (
        "PrecipRate_00.00",
        "kg m-2 s-1",
        [np.nan, 0, 0.2 / 3600, 185 / 3600],
    ),
    "precipitation_radar_only_surface": (
        "RadarOnly_QPE_01H_00.00",
        "kg m-2 s-1",
        [np.nan, 0, 0.2 / 3600, 61.4 / 3600],
    ),
    "categorical_precipitation_type_surface": ("PrecipFlag_00.00", "1", [-3, 0, 3, 91]),
    "radar_quality_index": ("RadarQualityIndex_00.00", "1", [-3, 0, 0.1, 1]),
    "flash_qpe_ffg_max_surface": (
        "FLASH_QPE_FFGMAX_00.00",
        "percent",
        [np.nan, 0, 5, 460],
    ),
    "composite_reflectivity": (
        "MergedReflectivityQCComposite_00.50",
        "dBZ",
        [-999, -99, -3, 62.5],
    ),
    "maximum_estimated_hail_size": ("MESH_00.50", "m", [-0.003, -0.001, 0.001, 0.0119]),
    "reflectivity_at_lowest_altitude": (
        "ReflectivityAtLowestAltitude_00.50",
        "dBZ",
        [-999, -99, -25.5, 49],
    ),
    "echo_top_height_18dbz": ("EchoTop_18_00.50", "m", [-3000, -1000, 500, 18000]),
    "echo_top_height_30dbz": ("EchoTop_30_00.50", "m", [-3000, -1000, 500, 16109]),
    "echo_top_height_50dbz": ("EchoTop_50_00.50", "m", [-3000, -1000, 500, 15000]),
    "echo_top_height_60dbz": ("EchoTop_60_00.50", "m", [-3000, -1000, 625, 10000]),
    "vertically_integrated_liquid_atmosphere": (
        "VIL_00.50",
        "kg m-2",
        [-3, -1, 0, 7.5],
    ),
    "vertically_integrated_ice_atmosphere": ("VII_00.50", "kg m-2", [-3, -1, 0.5, 5.8]),
    "probability_of_severe_hail": ("POSH_00.50", "percent", [-3, -1, 0, 99.2]),
    "severe_hail_index": ("SHI_00.50", "J m-1 s-1", [-3, -1, 0.1, 3.8]),
    "composite_reflectivity_0_4000m": (
        "LowLevelCompositeReflectivity_00.50",
        "dBZ",
        [-999, -99, -25.5, 49.5],
    ),
    "base_reflectivity": (
        "MergedBaseReflectivityQC_00.50",
        "dBZ",
        [-999, -99, -29, 49.5],
    ),
    "seamless_hybrid_scan_reflectivity": (
        "SeamlessHSR_00.00",
        "dBZ",
        [-999, -99, -32, 55.5],
    ),
    "seamless_hybrid_scan_reflectivity_height": (
        "SeamlessHSRHeight_00.00",
        "m",
        [np.nan, 0, 4068, 17212],
    ),
    "vertically_integrated_liquid_density": (
        "VIL_Density_00.50",
        "kg m-3",
        [-0.003, -0.001, 0, 0.0009],
    ),
    "maximum_estimated_hail_size_30min": (
        "MESH_Max_30min_00.50",
        "m",
        [-0.003, -0.001, 0.0008, 0.0112],
    ),
    "maximum_estimated_hail_size_60min": (
        "MESH_Max_60min_00.50",
        "m",
        [-0.003, -0.001, 0.0008, 0.0133],
    ),
    "bright_band_top_height": ("BrightBandTopHeight_00.00", "m", [-3, -1, 0, 5390]),
    "bright_band_bottom_height": (
        "BrightBandBottomHeight_00.00",
        "m",
        [-3, -1, 0, 4690],
    ),
    "composite_reflectivity_height": (
        "HeightCompositeReflectivity_00.50",
        "m",
        [-3, -1, 500, 19000],
    ),
    "composite_reflectivity_height_0_4000m": (
        "HeightLowLevelCompositeReflectivity_00.50",
        "m",
        [-3, -1, 500, 4000],
    ),
    "composite_reflectivity_0_7315m": (
        "LayerCompositeReflectivity_Low_00.50",
        "dBZ",
        [-999, -99, -25.5, 49.5],
    ),
    "composite_reflectivity_7315_18288m": (
        "LayerCompositeReflectivity_High_00.50",
        "dBZ",
        [-999, -99, -9.5, 43.5],
    ),
    "composite_reflectivity_10058_18288m": (
        "LayerCompositeReflectivity_Super_00.50",
        "dBZ",
        [-999, -99, -9, 43.5],
    ),
    "composite_reflectivity_2000_4500m": (
        "LayerCompositeReflectivity_ANC_00.50",
        "dBZ",
        [-999, -99, -25.5, 49.5],
    ),
    "echo_top_height_50dbz_above_0c_isotherm": (
        "H50_Above_0C_00.50",
        "m",
        [-999000, -99000, 0, 10070],
    ),
    "echo_top_height_50dbz_above_minus_20c_isotherm": (
        "H50_Above_-20C_00.50",
        "m",
        [-999000, -99000, 0, 6890],
    ),
    "echo_top_height_60dbz_above_0c_isotherm": (
        "H60_Above_0C_00.50",
        "m",
        [-999000, -99000, 450, 5030],
    ),
    "echo_top_height_60dbz_above_minus_20c_isotherm": (
        "H60_Above_-20C_00.50",
        "m",
        [-999000, -99000, 760, 2260],
    ),
    "reflectivity_at_0c_isotherm": (
        "Reflectivity_0C_00.50",
        "dBZ",
        [-999, -99, -23, 47],
    ),
    "reflectivity_at_minus_5c_isotherm": (
        "Reflectivity_-5C_00.50",
        "dBZ",
        [-999, -99, -23, 41.5],
    ),
    "reflectivity_at_minus_10c_isotherm": (
        "Reflectivity_-10C_00.50",
        "dBZ",
        [-999, -99, -25.5, 41],
    ),
    "reflectivity_at_minus_15c_isotherm": (
        "Reflectivity_-15C_00.50",
        "dBZ",
        [-999, -99, -18.5, 40],
    ),
    "reflectivity_at_minus_20c_isotherm": (
        "Reflectivity_-20C_00.50",
        "dBZ",
        [-999, -99, -16, 43],
    ),
    "flash_qpe_ari_30m_surface": (
        "FLASH_QPE_ARI30M_00.00",
        "years",
        [np.nan, 0, 1.42, 1.42],
    ),
    "flash_qpe_ari_01h_surface": (
        "FLASH_QPE_ARI01H_00.00",
        "years",
        [np.nan, 0, 1.15, 21.85],
    ),
    "flash_qpe_ffg_01h_surface": (
        "FLASH_QPE_FFG01H_00.00",
        "percent",
        [np.nan, 0, 10, 125],
    ),
}
_GRID_005_PIXELS = {
    "azimuthal_shear_0_2000m": (
        "MergedAzShear_0-2kmAGL_00.50",
        "s-1",
        [-0.003, -0.001, 0, 0.048],
    ),
    "azimuthal_shear_3000_6000m": (
        "MergedAzShear_3-6kmAGL_00.50",
        "s-1",
        [-0.003, -0.001, 0, 0.024],
    ),
    "rotation_track_0_2000m_30min": (
        "RotationTrack30min_00.50",
        "s-1",
        [0, 0.003, 0.051, 0],
    ),
    "rotation_track_0_2000m_60min": (
        "RotationTrack60min_00.50",
        "s-1",
        [0, 0.003, 0.066, 0],
    ),
    "rotation_track_3000_6000m_30min": (
        "RotationTrackML30min_00.50",
        "s-1",
        [0, 0.030, 0.030, 0],
    ),
    "rotation_track_3000_6000m_60min": (
        "RotationTrackML60min_00.50",
        "s-1",
        [0, 0.013, 0.033, 0],
    ),
}


@pytest.mark.parametrize(
    ("dataset_class", "deadline", "grace", "fractions", "decode_positions"),
    [
        (
            NoaaMrmsConusAnalysis2Minute01DegreeVirtualDataset,
            1560,
            280,
            (1 / 4, 6 / 7, 6 / 7, 9 / 10, 9 / 10, 1.0),
            6,
        ),
        (
            NoaaMrmsConusAnalysis2Minute005DegreeVirtualDataset,
            1435,
            155,
            (1 / 6, 1.0),
            10,
        ),
    ],
)
def test_cron_reserves_each_grids_validation_budget_without_shortening_polling(
    tmp_path: Path,
    dataset_class: type[
        NoaaMrmsConusAnalysis2Minute01DegreeVirtualDataset
        | NoaaMrmsConusAnalysis2Minute005DegreeVirtualDataset
    ],
    deadline: int,
    grace: int,
    fractions: tuple[float, ...],
    decode_positions: int,
) -> None:
    dataset = dataset_class(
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
    assert spec["suspend"] is False
    assert spec["schedule"] == "1-59/20 * * * *"
    assert spec["concurrencyPolicy"] == "Allow"
    assert dataset.virtual_poll_deadline_grace == timedelta(seconds=grace)
    assert dataset.validators() == (
        validation.CheckCurrentData(max_delay=timedelta(minutes=9)),
        validation.CheckVirtualManifestCompleteness(
            min_present_fraction=fractions, source_has_permanent_gaps=True
        ),
        validation.CheckVirtualDecodeHealth(positions=decode_positions, max_workers=2),
        validation.CheckVirtualCellCompleteness(),
    )
    job = spec["jobTemplate"]["spec"]
    assert (
        job["activeDeadlineSeconds"]
        == job["template"]["spec"]["activeDeadlineSeconds"]
        == deadline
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


@pytest.mark.parametrize(
    ("config", "names"),
    [
        (Grid01TemplateConfig(), tuple(_GRID_01_PIXELS)),
        (Grid005TemplateConfig(), tuple(_GRID_005_PIXELS)),
    ],
    ids=("0.01-degree", "0.005-degree"),
)
def test_each_variable_links_only_its_own_cf_observation_time(
    config: NoaaMrmsConusAnalysis2MinuteVirtualTemplateConfig,
    names: tuple[str, ...],
) -> None:
    with xr.open_zarr(
        config.template_path(), chunks=None, consolidated=False
    ) as template:
        assert template.time.attrs["axis"] == "T"
        for name in names:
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


@pytest.mark.parametrize("minutes", [30, 60])
def test_trailing_hail_size_is_published_as_a_maximum(minutes: int) -> None:
    with xr.open_zarr(
        Grid01TemplateConfig().template_path(), chunks=None, consolidated=False
    ) as template:
        assert (
            template[f"maximum_estimated_hail_size_{minutes}min"].attrs["step_type"]
            == "max"
        )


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
    ids=("0.01-degree", "0.005-degree"),
)
def test_backfill_and_update_publish_selected_observation_times_with_decoded_products(
    dataset_class: type[
        NoaaMrmsConusAnalysis2Minute01DegreeVirtualDataset
        | NoaaMrmsConusAnalysis2Minute005DegreeVirtualDataset
    ],
    config_class: type[NoaaMrmsConusAnalysis2MinuteVirtualTemplateConfig],
    pixels: dict[str, tuple[str, str, list[float | int]]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert set(pixels) == {var.name for var in config_class().data_vars}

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

    for index, (product, _, _) in enumerate(pixels.values()):
        day = source / f"CONUS/{product}/20201015"
        day.mkdir(parents=True)
        (day / f"MRMS_{product}_20201015-000003.grib2.gz").write_bytes(
            (_FIXTURES / f"{product}.grib2.gz").read_bytes()
        )
        (day / f"MRMS_{product}_20201015-000200.grib2.gz").write_bytes(
            bytes(78) if index == 0 else b""
        )
    dataset.backfill_local(append_dim_end=_START + pd.Timedelta(minutes=4))
    store = dataset.store_factory.primary_store()
    with xr.open_zarr(store, chunks=None, consolidated=False) as ds:
        for name, (_, units, expected) in pixels.items():
            assert ds[name].attrs["units"] == units
            np.testing.assert_allclose(
                ds[name].sel(time=_START).values.flatten(),
                expected,
                rtol=2e-7,
                atol=0,
                err_msg=name,
            )
            assert np.isnan(ds[name].isel(time=1).values).all()
            precise_time = ds[f"{name}_precise_time"]
            assert precise_time.isel(time=0) == _START + pd.Timedelta(seconds=3)
            assert precise_time.isel(time=1).isnull()

    for index, (product, _, _) in enumerate(pixels.values()):
        day = source / f"CONUS/{product}/20201015"
        for time in (
            f"0001{59 - index:02}",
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
        for index, (name, (_, _, expected)) in enumerate(pixels.items()):
            np.testing.assert_allclose(
                ds[name].sel(time=stop).values.flatten(),
                expected,
                rtol=2e-7,
                atol=0,
                err_msg=name,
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
                        f"2020-10-15T00:01:{59 - index:02}",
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
            for name, expected_fill in {
                "precipitation_rate_surface": np.float32(-3) / np.float32(3600),
                "precipitation_radar_only_surface": np.float32(-3) / np.float32(3600),
                "seamless_hybrid_scan_reflectivity_height": -2999.999755859375,
                "flash_qpe_ari_30m_surface": -999,
                "flash_qpe_ari_01h_surface": -999,
                "flash_qpe_ffg_01h_surface": -999,
            }.items():
                fill = raw[name].sel(time=stop).isel(latitude=0, longitude=0).item()
                assert fill == expected_fill


def test_005_decode_health_detects_unreadable_ninth_older_position(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    dataset = NoaaMrmsConusAnalysis2Minute005DegreeVirtualDataset(
        primary_storage_config=StorageConfig(
            base_path=str(tmp_path), format=DatasetFormat.ICECHUNK
        )
    )
    (checker,) = [
        v
        for v in dataset.validators()
        if isinstance(v, validation.CheckVirtualDecodeHealth)
    ]
    var = dataset.template_config.data_vars[0]
    times = pd.date_range("2025-01-01", periods=12, freq="2min")
    ds = xr.Dataset(
        {var.path: (("time", "latitude", "longitude"), np.ones((12, 1, 1)))},
        coords={"time": times, "latitude": [0], "longitude": [0]},
    )
    job = Mock()
    job.append_dim = "time"
    job.rolling_positions = None
    job.data_vars = (var,)
    job.source_file_coords.return_value = [
        MrmsVirtualSourceFileCoord(time=stamp, data_vars=(var,)) for stamp in times
    ]
    job.filter_already_present.return_value = []
    store = Mock(spec=validation.IcechunkStore)
    context = validation.ValidationContext(
        store=cast("Any", store), ds=ds, append_dim="time", region_job=cast("Any", job)
    )
    real_load = xr.DataArray.load

    def load(array: xr.DataArray) -> xr.DataArray:
        if pd.Timestamp(array.coords["time"].values) == times[-10]:
            raise ValueError("unreadable source")
        return real_load(array)

    monkeypatch.setattr(xr.DataArray, "load", load)
    monkeypatch.setattr(validation.zarr, "open_group", lambda *_args, **_kwargs: Mock())
    assert not checker.check(context).passed
