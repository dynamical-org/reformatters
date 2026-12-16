from datetime import timedelta
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import s3fs
import xarray as xr
import zarr.storage

from reformatters.common import validation
from reformatters.common.storage import DatasetFormat, StorageConfig
from reformatters.noaa.goes.abi_full_disk_virtual.dynamical_dataset import (
    NoaaGoesAbiFullDiskVirtualDataset,
)
from reformatters.noaa.goes.abi_full_disk_virtual.region_job import (
    NoaaGoesAbiFullDiskVirtualRegionJob,
)
from reformatters.noaa.goes_east.abi_full_disk_2017_2023_virtual import (
    NoaaGoesEastAbiFullDisk20172023VirtualDataset,
)
from reformatters.noaa.goes_east.abi_full_disk_2026_jul_nov_virtual import (
    NoaaGoesEastAbiFullDisk2026JulNovVirtualDataset,
)
from reformatters.noaa.goes_east.abi_full_disk_virtual import (
    NoaaGoesEastAbiFullDiskVirtualDataset,
)
from reformatters.noaa.goes_west.abi_full_disk_2018_2023_virtual import (
    NoaaGoesWestAbiFullDisk20182023VirtualDataset,
)
from reformatters.noaa.goes_west.abi_full_disk_2026_jul_nov_virtual import (
    NoaaGoesWestAbiFullDisk2026JulNovVirtualDataset,
)
from reformatters.noaa.goes_west.abi_full_disk_virtual import (
    NoaaGoesWestAbiFullDiskVirtualDataset,
)
from tests.common.dynamical_dataset_test import assert_configured_validators

_DATASET_CLASSES: dict[type[NoaaGoesAbiFullDiskVirtualDataset], tuple[str, ...]] = {
    NoaaGoesEastAbiFullDiskVirtualDataset: ("noaa-goes16/", "noaa-goes19/"),
    NoaaGoesEastAbiFullDisk20172023VirtualDataset: ("noaa-goes16/", "noaa-goes19/"),
    NoaaGoesEastAbiFullDisk2026JulNovVirtualDataset: ("noaa-goes16/", "noaa-goes19/"),
    NoaaGoesWestAbiFullDiskVirtualDataset: ("noaa-goes17/", "noaa-goes18/"),
    NoaaGoesWestAbiFullDisk20182023VirtualDataset: ("noaa-goes17/", "noaa-goes18/"),
    NoaaGoesWestAbiFullDisk2026JulNovVirtualDataset: ("noaa-goes17/", "noaa-goes18/"),
}


def _dataset(
    dataset_class: type[NoaaGoesAbiFullDiskVirtualDataset],
    tmp_path: Path,
    start: str | None = None,
) -> NoaaGoesAbiFullDiskVirtualDataset:
    config_class = type(dataset_class.model_fields["template_config"].default)
    config = (
        config_class()
        if start is None
        else config_class(append_dim_start=pd.Timestamp(start))
    )
    return dataset_class.model_validate(
        {
            "primary_storage_config": StorageConfig(
                base_path=str(tmp_path), format=DatasetFormat.ICECHUNK
            ),
            "template_config": config,
        }
    )


@pytest.mark.parametrize("dataset_class", _DATASET_CLASSES)
def test_operation_and_source_buckets(
    dataset_class: type[NoaaGoesAbiFullDiskVirtualDataset], tmp_path: Path
) -> None:
    dataset = _dataset(dataset_class, tmp_path)
    static = dataset.template_config.coverage.end is not None
    assert dataset.region_job_class.coverage == dataset.template_config.coverage

    (cron,) = dataset.operational_kubernetes_resources("test-image")

    assert cron.suspend
    assert cron.name == dataset.dataset_id.replace("full-disk", "fd") + "-update"
    assert cron.schedule == "1-59/10 * * * *"
    assert (cron.workers_total, cron.parallelism) == (1, 1)
    assert cron.pod_active_deadline == cron.active_deadline == timedelta(minutes=13.5)
    fire = pd.Timestamp("2026-11-30T12:01")
    assert dataset._virtual_poll_deadline(fire + timedelta(minutes=5)) == fire + (
        timedelta(minutes=11)
    )
    validators = dataset.validators()
    assert [type(v) for v in validators] == [
        *([] if static else [validation.CheckCurrentData]),
        validation.CheckVirtualManifestCompleteness,
        validation.CheckVirtualDecodeHealth,
    ]
    containers = dataset.icechunk_virtual_config.containers
    assert tuple(c.url_prefix for c in containers) == tuple(
        f"s3://{bucket}" for bucket in _DATASET_CLASSES[dataset_class]
    )


@pytest.mark.parametrize(
    ("dataset_class", "first", "last"),
    [
        (
            NoaaGoesEastAbiFullDisk20172023VirtualDataset,
            "2023-04-19T13:00",
            "2023-04-19T14:50",
        ),
        (NoaaGoesEastAbiFullDiskVirtualDataset, "2026-11-30T10:10", "2026-11-30T12:00"),
    ],
)
def test_validation_checks_the_last_two_hours_of_slots(
    dataset_class: type[NoaaGoesAbiFullDiskVirtualDataset],
    first: str,
    last: str,
    tmp_path: Path,
) -> None:
    dataset = _dataset(dataset_class, tmp_path)

    (job,), _ = dataset.region_job_class.operational_update_jobs(
        primary_store=zarr.storage.MemoryStore(),
        tmp_store=tmp_path,
        get_template_fn=dataset.template_config.get_template,
        append_dim="time",
        all_data_vars=dataset.template_config.data_vars,
        reformat_job_name="test",
        job_fire_time=pd.Timestamp("2026-11-30T12:01"),
    )
    assert isinstance(job, NoaaGoesAbiFullDiskVirtualRegionJob)

    times = [coord.out_loc()["time"] for coord in job.source_file_coords()]
    assert times == list(pd.date_range(first, last, freq="10min"))


def _source_values(key: str, names: list[str], points: list[tuple[int, int]]) -> dict:
    """Physical values at `points` read from the source file with h5py."""
    fs = s3fs.S3FileSystem(anon=True)
    values = {}
    with (
        fs.open(key, "rb", block_size=2**20, cache_type="blockcache") as f,
        h5py.File(f, "r") as h5,
    ):
        for name in names:
            ds = h5[name]
            raw = np.array([ds[row, column] for row, column in points])
            unsigned = raw.view(np.uint16 if raw.itemsize == 2 else np.uint8)
            if name.startswith("CMI"):
                scale = float(ds.attrs["scale_factor"][0])
                offset = float(ds.attrs["add_offset"][0])
                values[name] = np.where(
                    unsigned == 65535, np.nan, unsigned * scale + offset
                )
            else:
                values[name] = np.where(unsigned == 255, np.nan, unsigned)
        values["time_bounds"] = h5["time_bounds"][:]
    return values


# (row, column) of a cell near the disk centre, one near its edge and one in space.
_POINTS = [(2712, 2712), (1000, 4800), (5, 5)]


@pytest.mark.slow
@pytest.mark.parametrize(
    ("dataset_class", "time", "key"),
    [
        (
            NoaaGoesEastAbiFullDiskVirtualDataset,
            "2026-11-23T21:00",
            "noaa-goes19/ABI-L2-MCMIPF/2026/327/21/OR_ABI-L2-MCMIPF-M6_G19_s20263272100202_e20263272109522_c20263272109587.nc",
        ),
        (
            NoaaGoesWestAbiFullDisk20182023VirtualDataset,
            "2020-04-09T12:00",
            "noaa-goes17/ABI-L2-MCMIPF/2020/100/12/OR_ABI-L2-MCMIPF-M6_G17_s20201001200321_e20201001209387_c20201001209471.nc",
        ),
        (
            NoaaGoesEastAbiFullDisk2026JulNovVirtualDataset,
            "2026-08-15T12:00",
            "noaa-goes19/ABI-L2-MCMIPF/2026/227/12/OR_ABI-L2-MCMIPF-M6_G19_s20262271200216_e20262271209535_c20262271210013.nc",
        ),
    ],
)
def test_backfill_reads_source_values(
    dataset_class: type[NoaaGoesAbiFullDiskVirtualDataset],
    time: str,
    key: str,
    tmp_path: Path,
) -> None:
    dataset = _dataset(dataset_class, tmp_path, start=time)
    dataset.backfill_local(append_dim_end=pd.Timestamp(time) + timedelta(minutes=10))

    ds = xr.open_zarr(
        dataset.store_factory.primary_store(), consolidated=False, chunks=None
    )
    expected = _source_values(key, ["CMI_C02", "CMI_C13", "DQF_C13"], _POINTS)
    cell = ds.isel(
        time=0,
        y=xr.DataArray([p[0] for p in _POINTS]),
        x=xr.DataArray([p[1] for p in _POINTS]),
    )
    np.testing.assert_allclose(
        cell["reflectance_factor_band_2"].values, expected["CMI_C02"], atol=1e-6
    )
    np.testing.assert_allclose(
        cell["brightness_temperature_band_13"].values, expected["CMI_C13"], atol=1e-3
    )
    np.testing.assert_array_equal(
        cell["quality_flag_band_13"].values, expected["DQF_C13"]
    )
    epoch = pd.Timestamp("2000-01-01T12:00")
    start, end = (epoch + pd.to_timedelta(s, unit="s") for s in expected["time_bounds"])
    assert abs(pd.Timestamp(cell["scan_start_time"].item()) - start) < timedelta(
        milliseconds=1
    )
    assert abs(pd.Timestamp(cell["scan_end_time"].item()) - end) < timedelta(
        milliseconds=1
    )
    assert ds["platform"].values.tolist() == [f"GOES-{key[9:11]}"]


@pytest.mark.slow
def test_validators_run_on_a_backfilled_slot(tmp_path: Path) -> None:
    dataset = _dataset(
        NoaaGoesEastAbiFullDiskVirtualDataset, tmp_path, start="2026-11-23T21:00"
    )
    dataset.backfill_local(append_dim_end=pd.Timestamp("2026-11-23T21:10"))

    assert_configured_validators(dataset)
