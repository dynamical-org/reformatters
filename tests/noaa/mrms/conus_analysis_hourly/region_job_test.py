from pathlib import Path
from typing import Self
from unittest.mock import Mock

import numpy as np
import obstore
import obstore.store
import pandas as pd
import pytest
import xarray as xr

from reformatters.common import download, template_utils
from reformatters.common.pydantic import replace
from reformatters.common.region_job import SourceFileResult, SourceFileStatus
from reformatters.common.storage import DatasetFormat, StorageConfig, StoreFactory
from reformatters.noaa.mrms.conus_analysis_hourly.region_job import (
    NoaaMrmsRegionJob,
    NoaaMrmsSourceFileCoord,
)
from reformatters.noaa.mrms.conus_analysis_hourly.template_config import (
    NoaaMrmsConusAnalysisHourlyTemplateConfig,
)
from tests.noaa.mrms.conus_analysis_hourly.dynamical_dataset_test import (
    _set_time_shard_size,
)

PRE_V12_PRECIPITATION_FIXTURE = (
    Path(__file__).parent / "fixtures/GaugeCorr_QPE_01H_00.00_20190615-120000.grib2.gz"
)


@pytest.fixture
def template_config() -> NoaaMrmsConusAnalysisHourlyTemplateConfig:
    return NoaaMrmsConusAnalysisHourlyTemplateConfig()


def test_source_file_coord_out_loc() -> None:
    coord = NoaaMrmsSourceFileCoord(
        time=pd.Timestamp("2024-01-15T12:00"),
        product="MultiSensor_QPE_01H_Pass2",
        level="00.00",
        fallback_products=(),
        data_var_name="precipitation_pass_2_surface",
    )
    assert coord.out_loc() == {"time": pd.Timestamp("2024-01-15T12:00")}


def test_source_file_coord_get_url_s3() -> None:
    coord = NoaaMrmsSourceFileCoord(
        time=pd.Timestamp("2024-01-15T12:00"),
        product="MultiSensor_QPE_01H_Pass2",
        level="00.00",
        fallback_products=(),
        data_var_name="precipitation_pass_2_surface",
    )
    url = coord.get_url(source="s3")
    assert url == (
        "https://noaa-mrms-pds.s3.amazonaws.com/CONUS/"
        "MultiSensor_QPE_01H_Pass2_00.00/20240115/"
        "MRMS_MultiSensor_QPE_01H_Pass2_00.00_20240115-120000.grib2.gz"
    )


def test_source_file_coord_get_url_iowa() -> None:
    coord = NoaaMrmsSourceFileCoord(
        time=pd.Timestamp("2019-06-15T12:00"),
        product="GaugeCorr_QPE_01H",
        level="00.00",
        fallback_products=(),
        data_var_name="precipitation_surface",
    )
    url = coord.get_url(source="iowa")
    assert url == (
        "https://mtarchive.geol.iastate.edu/2019/06/15/mrms/ncep/"
        "GaugeCorr_QPE_01H/"
        "GaugeCorr_QPE_01H_00.00_20190615-120000.grib2.gz"
    )


@pytest.mark.parametrize(
    ("product", "directory"),
    [
        ("MultiSensor_QPE_01H_Pass2", "MultiSensor_QPE_01H_Pass2"),
        ("FLASH_QPE_FFGMAX", "FLASH/QPE_FFGMAX"),
    ],
)
def test_source_file_coord_get_url_ncep(product: str, directory: str) -> None:
    coord = NoaaMrmsSourceFileCoord(
        time=pd.Timestamp("2024-01-15T23:00"),
        product=product,
        level="00.00",
        fallback_products=(),
        data_var_name="precipitation_pass_2_surface",
    )
    url = coord.get_url(source="ncep")
    assert url == (
        "https://mrms.ncep.noaa.gov/2D/"
        f"{directory}/"
        f"MRMS_{product}_00.00_20240115-230000.grib2.gz"
    )


def test_source_groups(
    template_config: NoaaMrmsConusAnalysisHourlyTemplateConfig,
) -> None:
    groups = NoaaMrmsRegionJob.source_file_var_groups(template_config.data_vars)
    # Each MRMS variable is its own group (one file per variable)
    assert len(groups) == len(template_config.data_vars)
    for group in groups:
        assert len(group) == 1


def test_generate_source_file_coords_post_v12(
    template_config: NoaaMrmsConusAnalysisHourlyTemplateConfig,
) -> None:
    template_ds = template_config.get_template(pd.Timestamp("2024-01-15T03:00"))
    test_ds = template_ds.sel(
        time=slice(pd.Timestamp("2024-01-15T00:00"), pd.Timestamp("2024-01-15T02:00"))
    )

    precip_var = next(
        v for v in template_config.data_vars if v.name == "precipitation_surface"
    )
    region_job = NoaaMrmsRegionJob.model_construct(
        tmp_store=Mock(),
        template_ds=test_ds,
        data_vars=[precip_var],
        append_dim=template_config.append_dim,
        region=slice(0, 3),
        reformat_job_name="test",
    )

    processing_region_ds, _ = region_job._get_region_datasets()
    coords = region_job.generate_source_file_coords(processing_region_ds, [precip_var])

    assert len(coords) == 3
    assert all(c.product == "MultiSensor_QPE_01H_Pass2" for c in coords)
    assert all(
        c.fallback_products == ("MultiSensor_QPE_01H_Pass1", "RadarOnly_QPE_01H")
        for c in coords
    )


def test_generate_source_file_coords_pre_v12(
    template_config: NoaaMrmsConusAnalysisHourlyTemplateConfig,
) -> None:
    template_ds = template_config.get_template(pd.Timestamp("2019-06-15T03:00"))
    test_ds = template_ds.sel(
        time=slice(pd.Timestamp("2019-06-15T00:00"), pd.Timestamp("2019-06-15T02:00"))
    )

    precip_var = next(
        v for v in template_config.data_vars if v.name == "precipitation_surface"
    )
    region_job = NoaaMrmsRegionJob.model_construct(
        tmp_store=Mock(),
        template_ds=test_ds,
        data_vars=[precip_var],
        append_dim=template_config.append_dim,
        region=slice(0, 3),
        reformat_job_name="test",
    )

    processing_region_ds, _ = region_job._get_region_datasets()
    coords = region_job.generate_source_file_coords(processing_region_ds, [precip_var])

    assert len(coords) == 3
    # Pre-v12 should use GaugeCorr_QPE_01H
    assert all(c.product == "GaugeCorr_QPE_01H" for c in coords)
    assert all(c.fallback_products == ("RadarOnly_QPE_01H",) for c in coords)


def test_generate_source_file_coords_pass_1_pre_v12_skipped(
    template_config: NoaaMrmsConusAnalysisHourlyTemplateConfig,
) -> None:
    template_ds = template_config.get_template(pd.Timestamp("2019-06-15T03:00"))
    test_ds = template_ds.sel(
        time=slice(pd.Timestamp("2019-06-15T00:00"), pd.Timestamp("2019-06-15T02:00"))
    )

    pass_1_var = next(
        v for v in template_config.data_vars if v.name == "precipitation_pass_1_surface"
    )
    region_job = NoaaMrmsRegionJob.model_construct(
        tmp_store=Mock(),
        template_ds=test_ds,
        data_vars=[pass_1_var],
        append_dim=template_config.append_dim,
        region=slice(0, 3),
        reformat_job_name="test",
    )

    processing_region_ds, _ = region_job._get_region_datasets()
    coords = region_job.generate_source_file_coords(processing_region_ds, [pass_1_var])

    # Pass 1 not available pre-v12, should have no coords
    assert len(coords) == 0


def test_download_file_uses_fallback_products(monkeypatch: pytest.MonkeyPatch) -> None:
    region_job = NoaaMrmsRegionJob.model_construct(
        template_ds=Mock(),
        data_vars=[],
        append_dim="time",
        region=slice(0, 1),
        reformat_job_name="test",
    )

    attempts: list[tuple[str, str]] = []

    def fake_download(coord: NoaaMrmsSourceFileCoord, source: str) -> Path:
        attempts.append((coord.product, source))
        if coord.product == "RadarOnly_QPE_01H" and source == "s3":
            return Path("fake.grib2")
        raise FileNotFoundError(coord.product)

    monkeypatch.setattr(
        pd.Timestamp, "now", classmethod(lambda *args: pd.Timestamp("2024-01-16T12:00"))
    )
    monkeypatch.setitem(region_job.__dict__, "_download_from_source", fake_download)

    path = region_job.download_file(
        NoaaMrmsSourceFileCoord(
            time=pd.Timestamp("2024-01-15T12:00"),
            product="MultiSensor_QPE_01H_Pass2",
            level="00.00",
            fallback_products=("MultiSensor_QPE_01H_Pass1", "RadarOnly_QPE_01H"),
            data_var_name="precipitation_surface",
        )
    )

    assert path == Path("fake.grib2")
    assert attempts == [
        ("MultiSensor_QPE_01H_Pass2", "s3"),
        ("MultiSensor_QPE_01H_Pass1", "s3"),
        ("RadarOnly_QPE_01H", "s3"),
    ]


def test_download_from_source_uses_var_name_suffix(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    mock_ds = Mock()
    mock_ds.attrs = {"dataset_id": "noaa-mrms-conus-analysis-hourly"}
    region_job = NoaaMrmsRegionJob.model_construct(
        tmp_store=tmp_path,
        template_ds=mock_ds,
        data_vars=[],
        append_dim="time",
        region=slice(0, 1),
        reformat_job_name="test",
    )

    captured: dict[str, str] = {}
    fake_gz = tmp_path / "fake.grib2.gz_precipitation_pass_2_surface"
    fake_gz.touch()

    def fake_http_download(
        url: str, dataset_id: str, local_path_suffix: str = ""
    ) -> Path:
        captured["local_path_suffix"] = local_path_suffix
        return fake_gz

    def fake_decompress(gz_path: Path, local_path_suffix: str = "") -> Path:
        return tmp_path / "fake.grib2_precipitation_pass_2_surface"

    monkeypatch.setattr(
        "reformatters.noaa.mrms.conus_analysis_hourly.region_job.http_download_to_disk",
        fake_http_download,
    )
    monkeypatch.setattr(
        "reformatters.noaa.mrms.conus_analysis_hourly.region_job._decompress_gzip",
        fake_decompress,
    )

    coord = NoaaMrmsSourceFileCoord(
        time=pd.Timestamp("2024-01-15T12:00"),
        product="MultiSensor_QPE_01H_Pass2",
        level="00.00",
        fallback_products=(),
        data_var_name="precipitation_pass_2_surface",
    )
    region_job._download_from_source(coord, source="s3")

    assert captured["local_path_suffix"] == "_precipitation_pass_2_surface"


def test_read_data_pre_v12_two_band_selects_discipline_209(
    monkeypatch: pytest.MonkeyPatch,
    template_config: NoaaMrmsConusAnalysisHourlyTemplateConfig,
) -> None:
    region_job = NoaaMrmsRegionJob.model_construct(
        template_ds=Mock(),
        data_vars=[],
        append_dim="time",
        region=slice(0, 1),
        reformat_job_name="test",
    )

    data = np.ones((2, 2), dtype=np.float32)

    class FakeReader:
        count = 2

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def tags(self, band: int) -> dict[str, str]:
            return {
                1: {"GRIB_DISCIPLINE": "0(Meteorological)"},
                2: {"GRIB_DISCIPLINE": "209(Local)"},
            }[band]

        def read(self, band: int, out_dtype: np.dtype[np.float32]) -> np.ndarray:
            assert out_dtype == np.float32
            assert band == 2
            return data

    monkeypatch.setattr("rasterio.open", lambda *_args, **_kwargs: FakeReader())
    monkeypatch.setattr(
        "reformatters.noaa.mrms.conus_analysis_hourly.region_job.grib_decimal_scale_factors",
        lambda _path: [1, 1],
    )

    precipitation_surface = next(
        v for v in template_config.data_vars if v.name == "precipitation_surface"
    )
    result = region_job.read_data(
        NoaaMrmsSourceFileCoord(
            time=pd.Timestamp("2019-06-15T12:00"),
            product="GaugeCorr_QPE_01H",
            level="00.00",
            fallback_products=(),
            data_var_name="precipitation_surface",
            downloaded_path=Path("fake.grib2"),
        ),
        precipitation_surface,
    )

    np.testing.assert_array_equal(result, data)


def test_read_data_quantizes_to_grib_decimal_precision(
    monkeypatch: pytest.MonkeyPatch,
    template_config: NoaaMrmsConusAnalysisHourlyTemplateConfig,
) -> None:
    region_job = NoaaMrmsRegionJob.model_construct(
        template_ds=Mock(),
        data_vars=[],
        append_dim="time",
        region=slice(0, 1),
        reformat_job_name="test",
    )

    # Values as GDAL's float32 unpacking produces them on arm64 (FMA contraction):
    # a packed zero decodes to 4.4703484e-8 and 0.2 mm to 0.2 + ~5e-8.
    data = np.array(
        [[4.4703484e-08, 0.20000004768371582], [-3.0, 12.3]], dtype=np.float32
    )

    class FakeReader:
        count = 1

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self, band: int, out_dtype: np.dtype[np.float32]) -> np.ndarray:
            assert out_dtype == np.float32
            assert band == 1
            return data

    monkeypatch.setattr("rasterio.open", lambda *_args, **_kwargs: FakeReader())
    monkeypatch.setattr(
        "reformatters.noaa.mrms.conus_analysis_hourly.region_job.grib_decimal_scale_factors",
        lambda _path: [1],
    )

    result = region_job.read_data(
        NoaaMrmsSourceFileCoord(
            time=pd.Timestamp("2024-01-15T12:00"),
            product="MultiSensor_QPE_01H_Pass2",
            level="00.00",
            fallback_products=(),
            data_var_name="precipitation_surface",
            downloaded_path=Path("fake.grib2"),
        ),
        next(v for v in template_config.data_vars if v.name == "precipitation_surface"),
    )

    assert result.dtype == np.float32
    expected = np.array([[0.0, 0.2], [-3.0, 12.3]], dtype=np.float32)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    ("region", "expected_processing_region"),
    [
        (slice(0, 100), slice(0, 100)),  # At start: no buffer possible
        (slice(1, 100), slice(0, 100)),  # At index 1: buffer clips to 0
        (slice(2, 100), slice(1, 100)),  # At index 2+: full buffer of 1
        (slice(10, 100), slice(9, 100)),  # Mid-dataset: full buffer of 1
    ],
)
def test_get_processing_region(
    template_config: NoaaMrmsConusAnalysisHourlyTemplateConfig,
    region: slice,
    expected_processing_region: slice,
) -> None:
    region_job = NoaaMrmsRegionJob.model_construct(
        tmp_store=Mock(),
        template_ds=Mock(),
        data_vars=template_config.data_vars[:1],
        append_dim=template_config.append_dim,
        region=region,
        reformat_job_name="test",
    )

    assert region_job.get_processing_region() == expected_processing_region


def test_processing_region_buffered(
    template_config: NoaaMrmsConusAnalysisHourlyTemplateConfig,
) -> None:
    template_ds = template_config.get_template(pd.Timestamp("2024-01-15T05:00"))
    test_ds = template_ds.isel(time=slice(0, 5))

    region_job = NoaaMrmsRegionJob.model_construct(
        tmp_store=Mock(),
        template_ds=test_ds,
        data_vars=template_config.data_vars[:1],
        append_dim=template_config.append_dim,
        region=slice(2, 5),
        reformat_job_name="test",
    )

    processing_region_ds, output_region_ds = region_job._get_region_datasets()
    assert len(processing_region_ds.time) == len(output_region_ds.time) + 1
    assert processing_region_ds.time[0] == output_region_ds.time[0] - pd.Timedelta("1h")


def test_operational_update_jobs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    template_config = NoaaMrmsConusAnalysisHourlyTemplateConfig()
    store_factory = StoreFactory(
        primary_storage_config=StorageConfig(
            base_path="fake-prod-path",
            format=DatasetFormat.ZARR3,
        ),
        dataset_id="test-mrms",
        template_config_version="test-version",
    )

    monkeypatch.setattr(
        pd.Timestamp,
        "now",
        classmethod(lambda *args, **kwargs: pd.Timestamp("2024-01-17T06:34:00")),
    )
    existing_ds = template_config.get_template(pd.Timestamp("2024-01-15T05:01"))
    template_utils.write_metadata(existing_ds, store_factory)

    jobs, template_ds = NoaaMrmsRegionJob.operational_update_jobs(
        primary_store=store_factory.primary_store(),
        tmp_store=tmp_path / "tmp_ds.zarr",
        get_template_fn=lambda end: xr.DataTree(
            _set_time_shard_size(template_config.get_template(end).to_dataset(), 1)
        ),
        append_dim=template_config.append_dim,
        all_data_vars=template_config.data_vars,
        reformat_job_name="test_job",
        job_reference_time=pd.Timestamp("2024-01-15T06:34"),
    )

    assert template_ds.time.max() == pd.Timestamp("2024-01-15T06:00")
    assert len(jobs) >= 1
    assert min(job.template_ds.time.values[job.region.start] for job in jobs) == (
        existing_ds.time.max() - pd.Timedelta("3h")
    )
    for job in jobs:
        assert isinstance(job, NoaaMrmsRegionJob)


def test_update_template_with_results(
    template_config: NoaaMrmsConusAnalysisHourlyTemplateConfig,
) -> None:
    template_ds = template_config.get_template(pd.Timestamp("2024-01-15T05:00"))

    region_job = NoaaMrmsRegionJob.model_construct(
        tmp_store=Mock(),
        template_ds=template_ds,
        data_vars=template_config.data_vars[:1],
        append_dim=template_config.append_dim,
        region=slice(0, 5),
        reformat_job_name="test",
    )

    last_time = template_ds.time.values[-1]
    result = SourceFileResult(
        status=SourceFileStatus.Succeeded,
        out_loc={"time": pd.Timestamp(last_time)},
        url="https://test/",
    )

    process_results = {template_config.data_vars[0].name: [result]}
    result_ds = region_job.update_template_with_results(process_results)

    assert len(result_ds.time) == len(template_ds.time)


def test_download_and_read_precipitation_pre_v12(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    template_config: NoaaMrmsConusAnalysisHourlyTemplateConfig,
) -> None:
    archive_url = "https://mtarchive.geol.iastate.edu"
    archive_path = (
        "/2019/06/15/mrms/ncep/GaugeCorr_QPE_01H/"
        "GaugeCorr_QPE_01H_00.00_20190615-120000.grib2.gz"
    )
    archive = obstore.store.MemoryStore()
    obstore.put(archive, archive_path, PRE_V12_PRECIPITATION_FIXTURE.read_bytes())

    requested_urls: list[str] = []
    real_get = obstore.get

    def get_from_archive(
        store: obstore.store.HTTPStore, path: str
    ) -> obstore.GetResult:
        requested_urls.append(f"{store.url.removesuffix('/')}{path}")
        return real_get(archive, path)

    monkeypatch.setattr(obstore, "get", get_from_archive)
    monkeypatch.setattr(download, "DOWNLOAD_DIR", tmp_path)

    precip_var = next(
        v for v in template_config.data_vars if v.name == "precipitation_surface"
    )
    mock_ds = Mock()
    mock_ds.attrs = {"dataset_id": "noaa-mrms-conus-analysis-hourly"}
    region_job = NoaaMrmsRegionJob.model_construct(
        tmp_store=tmp_path,
        template_ds=mock_ds,
        data_vars=[precip_var],
        append_dim=template_config.append_dim,
        region=slice(0, 1),
        reformat_job_name="test",
    )
    (coord,) = region_job.generate_source_file_coords(
        xr.Dataset(coords={"time": [pd.Timestamp("2019-06-15T12:00")]}), [precip_var]
    )

    downloaded_path = region_job.download_file(coord)
    assert requested_urls == [f"{archive_url}{archive_path}"]

    data = region_job.read_data(
        replace(coord, downloaded_path=downloaded_path), precip_var
    )
    assert data.shape == (3500, 7000)
    np.testing.assert_array_equal(
        data[1813:1816, 3283:3286],
        np.array(
            [[48.0, 51.4, 51.2], [51.4, 53.5, 50.9], [49.7, 49.9, 46.8]],
            dtype=np.float32,
        ),
    )
    assert data.max() == np.float32(53.5)
    # -3 marks cells without radar coverage
    assert np.count_nonzero(data == -3) == 8_751_229
    assert np.count_nonzero(data == 0) == 14_638_029
    assert np.count_nonzero(data > 0) == 1_110_742
    np.testing.assert_allclose(
        data[data > 0].sum(dtype=np.float64), 1_392_914.2, rtol=0, atol=0.05
    )


@pytest.mark.slow
def test_download_and_read_precipitation_post_v12(tmp_path: Path) -> None:
    config = NoaaMrmsConusAnalysisHourlyTemplateConfig()
    precip_var = next(v for v in config.data_vars if v.name == "precipitation_surface")

    mock_ds = Mock()
    mock_ds.attrs = {"dataset_id": "noaa-mrms-conus-analysis-hourly"}
    region_job = NoaaMrmsRegionJob.model_construct(
        tmp_store=tmp_path,
        template_ds=mock_ds,
        data_vars=[precip_var],
        append_dim=config.append_dim,
        region=slice(0, 1),
        reformat_job_name="test",
    )

    coord = NoaaMrmsSourceFileCoord(
        time=pd.Timestamp("2024-01-15T12:00"),
        product=precip_var.internal_attrs.mrms_product,
        level=precip_var.internal_attrs.mrms_level,
        fallback_products=precip_var.internal_attrs.mrms_fallback_products,
        data_var_name=precip_var.name,
    )

    downloaded_path = region_job.download_file(coord)
    updated_coord = replace(coord, downloaded_path=downloaded_path)

    data = region_job.read_data(updated_coord, precip_var)
    assert data.shape == (3500, 7000)
    assert np.all(np.isfinite(data))


@pytest.mark.slow
def test_download_and_read_pass_1(tmp_path: Path) -> None:
    config = NoaaMrmsConusAnalysisHourlyTemplateConfig()
    pass1_var = next(
        v for v in config.data_vars if v.name == "precipitation_pass_1_surface"
    )

    mock_ds = Mock()
    mock_ds.attrs = {"dataset_id": "noaa-mrms-conus-analysis-hourly"}
    region_job = NoaaMrmsRegionJob.model_construct(
        tmp_store=tmp_path,
        template_ds=mock_ds,
        data_vars=[pass1_var],
        append_dim=config.append_dim,
        region=slice(0, 1),
        reformat_job_name="test",
    )

    coord = NoaaMrmsSourceFileCoord(
        time=pd.Timestamp("2024-01-15T12:00"),
        product=pass1_var.internal_attrs.mrms_product,
        level=pass1_var.internal_attrs.mrms_level,
        fallback_products=pass1_var.internal_attrs.mrms_fallback_products,
        data_var_name=pass1_var.name,
    )

    downloaded_path = region_job.download_file(coord)
    updated_coord = replace(coord, downloaded_path=downloaded_path)

    data = region_job.read_data(updated_coord, pass1_var)
    assert data.shape == (3500, 7000)
    assert np.all(np.isfinite(data))


@pytest.mark.slow
def test_download_and_read_pass_2(tmp_path: Path) -> None:
    config = NoaaMrmsConusAnalysisHourlyTemplateConfig()
    pass2_var = next(
        v for v in config.data_vars if v.name == "precipitation_pass_2_surface"
    )

    mock_ds = Mock()
    mock_ds.attrs = {"dataset_id": "noaa-mrms-conus-analysis-hourly"}
    region_job = NoaaMrmsRegionJob.model_construct(
        tmp_store=tmp_path,
        template_ds=mock_ds,
        data_vars=[pass2_var],
        append_dim=config.append_dim,
        region=slice(0, 1),
        reformat_job_name="test",
    )

    coord = NoaaMrmsSourceFileCoord(
        time=pd.Timestamp("2024-01-15T12:00"),
        product=pass2_var.internal_attrs.mrms_product,
        level=pass2_var.internal_attrs.mrms_level,
        fallback_products=pass2_var.internal_attrs.mrms_fallback_products,
        data_var_name=pass2_var.name,
    )

    downloaded_path = region_job.download_file(coord)
    updated_coord = replace(coord, downloaded_path=downloaded_path)

    data = region_job.read_data(updated_coord, pass2_var)
    assert data.shape == (3500, 7000)
    assert np.all(np.isfinite(data))


@pytest.mark.slow
def test_download_and_read_radar_only(tmp_path: Path) -> None:
    config = NoaaMrmsConusAnalysisHourlyTemplateConfig()
    radar_var = next(
        v for v in config.data_vars if v.name == "precipitation_radar_only_surface"
    )

    mock_ds = Mock()
    mock_ds.attrs = {"dataset_id": "noaa-mrms-conus-analysis-hourly"}
    region_job = NoaaMrmsRegionJob.model_construct(
        tmp_store=tmp_path,
        template_ds=mock_ds,
        data_vars=[radar_var],
        append_dim=config.append_dim,
        region=slice(0, 1),
        reformat_job_name="test",
    )

    coord = NoaaMrmsSourceFileCoord(
        time=pd.Timestamp("2024-01-15T12:00"),
        product="RadarOnly_QPE_01H",
        level=radar_var.internal_attrs.mrms_level,
        fallback_products=radar_var.internal_attrs.mrms_fallback_products,
        data_var_name=radar_var.name,
    )

    downloaded_path = region_job.download_file(coord)
    updated_coord = replace(coord, downloaded_path=downloaded_path)

    data = region_job.read_data(updated_coord, radar_var)
    assert data.shape == (3500, 7000)
    assert np.all(np.isfinite(data))


@pytest.mark.slow
def test_download_and_read_precip_flag(tmp_path: Path) -> None:
    config = NoaaMrmsConusAnalysisHourlyTemplateConfig()
    ptype_var = next(
        v
        for v in config.data_vars
        if v.name == "categorical_precipitation_type_surface"
    )

    mock_ds = Mock()
    mock_ds.attrs = {"dataset_id": "noaa-mrms-conus-analysis-hourly"}
    region_job = NoaaMrmsRegionJob.model_construct(
        tmp_store=tmp_path,
        template_ds=mock_ds,
        data_vars=[ptype_var],
        append_dim=config.append_dim,
        region=slice(0, 1),
        reformat_job_name="test",
    )

    coord = NoaaMrmsSourceFileCoord(
        time=pd.Timestamp("2024-01-15T12:00"),
        product="PrecipFlag",
        level=ptype_var.internal_attrs.mrms_level,
        fallback_products=ptype_var.internal_attrs.mrms_fallback_products,
        data_var_name=ptype_var.name,
    )

    downloaded_path = region_job.download_file(coord)
    updated_coord = replace(coord, downloaded_path=downloaded_path)

    data = region_job.read_data(updated_coord, ptype_var)
    assert data.shape == (3500, 7000)
    assert np.all(np.isfinite(data))


@pytest.mark.slow
def test_download_and_read_flash_qpe_ffg_max(tmp_path: Path) -> None:
    config = NoaaMrmsConusAnalysisHourlyTemplateConfig()
    flash_var = next(
        v for v in config.data_vars if v.name == "flash_qpe_ffg_max_surface"
    )

    mock_ds = Mock()
    mock_ds.attrs = {"dataset_id": "noaa-mrms-conus-analysis-hourly"}
    region_job = NoaaMrmsRegionJob.model_construct(
        tmp_store=tmp_path,
        template_ds=mock_ds,
        data_vars=[flash_var],
        append_dim=config.append_dim,
        region=slice(0, 1),
        reformat_job_name="test",
    )

    coord = NoaaMrmsSourceFileCoord(
        time=pd.Timestamp("2024-01-15T12:00"),
        product="FLASH_QPE_FFGMAX",
        level=flash_var.internal_attrs.mrms_level,
        fallback_products=flash_var.internal_attrs.mrms_fallback_products,
        data_var_name=flash_var.name,
    )

    downloaded_path = region_job.download_file(coord)
    updated_coord = replace(coord, downloaded_path=downloaded_path)

    data = region_job.read_data(updated_coord, flash_var)
    assert data.shape == (3500, 7000)
    # Source uses -999 as nodata sentinel, read_data replaces with NaN.
    # ~64% of pixels are outside radar/FFG coverage.
    nan_fraction = np.isnan(data).sum() / data.size
    assert 0.55 < nan_fraction < 0.75
    assert np.all(np.isfinite(data[~np.isnan(data)]))
