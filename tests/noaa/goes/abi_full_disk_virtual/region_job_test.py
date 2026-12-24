from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import pytest
from obstore.store import LocalStore

from reformatters.noaa.goes.abi_full_disk_virtual import region_job as module
from reformatters.noaa.goes.abi_full_disk_virtual.coverage import bucket
from reformatters.noaa.goes.abi_full_disk_virtual.region_job import (
    NoaaGoesAbiFullDiskVirtualRegionJob,
    NoaaGoesAbiFullDiskVirtualSourceFileCoord,
)
from reformatters.noaa.goes.abi_full_disk_virtual.template_config import (
    GRID_SIZE,
    NoaaGoesAbiFullDiskVirtualTemplateConfig,
)
from reformatters.noaa.goes_east.abi_full_disk_2017_2023_virtual.region_job import (
    NoaaGoesEastAbiFullDisk20172023VirtualRegionJob,
)
from reformatters.noaa.goes_east.abi_full_disk_2017_2023_virtual.template_config import (
    NoaaGoesEastAbiFullDisk20172023VirtualTemplateConfig,
)
from reformatters.noaa.goes_east.abi_full_disk_2026_jul_nov_virtual.region_job import (
    NoaaGoesEastAbiFullDisk2026JulNovVirtualRegionJob,
)
from reformatters.noaa.goes_east.abi_full_disk_2026_jul_nov_virtual.template_config import (
    NoaaGoesEastAbiFullDisk2026JulNovVirtualTemplateConfig,
)
from reformatters.noaa.goes_east.abi_full_disk_virtual.region_job import (
    NoaaGoesEastAbiFullDiskVirtualRegionJob,
)
from reformatters.noaa.goes_east.abi_full_disk_virtual.template_config import (
    NoaaGoesEastAbiFullDiskVirtualTemplateConfig,
)

_DIRECTORY = "ABI-L2-MCMIPF/2026/327/21"
_FILE = "OR_ABI-L2-MCMIPF-M6_G19_s20263272100202_e20263272109522_c20263272109587.nc"
# Chunks written in each synthetic CMI and DQF dataset, as (row, column) offsets.
_WRITTEN_CHUNKS = ((0, 226), (2712, 2712))


def _job(
    job_class: type[NoaaGoesAbiFullDiskVirtualRegionJob],
    config: NoaaGoesAbiFullDiskVirtualTemplateConfig,
    start: str,
    end: str,
    tmp_path: Path,
) -> NoaaGoesAbiFullDiskVirtualRegionJob:
    template = config.get_template(pd.Timestamp(end))
    template = template.sel(time=slice(start, None))
    return job_class(
        tmp_store=tmp_path / "tmp",
        template_ds=template,
        data_vars=config.data_vars,
        append_dim="time",
        region=slice(0, template.sizes["time"]),
        reformat_job_name="test",
    )


@pytest.fixture
def buckets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "buckets"
    monkeypatch.setattr(
        module,
        "s3_store",
        lambda url, region: LocalStore(prefix=root / url.removeprefix("s3://")),
    )
    return root


def _write_source(
    path: Path,
    *,
    shuffle: bool = True,
    missing: tuple[str, ...] = (),
    cmi_dtype: str = "<i2",
    time_bounds_chunks: tuple[int] | None = None,
) -> None:
    """A file with the layout of a current MCMIPF file and a few stored chunks."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w", libver=("v108", "v108")) as h5:
        for band in range(1, 17):
            for kind, dtype in (("CMI", cmi_dtype), ("DQF", "|i1")):
                name = f"{kind}_C{band:02d}"
                if name in missing:
                    continue
                ds = h5.create_dataset(
                    name,
                    shape=(GRID_SIZE, GRID_SIZE),
                    dtype=dtype,
                    chunks=(226, 226),
                    shuffle=shuffle,
                    compression="gzip",
                    compression_opts=1,
                )
                for row, column in _WRITTEN_CHUNKS:
                    ds[row : row + 226, column : column + 226] = band
        h5.create_dataset(
            "time_bounds",
            data=np.array([848739620.3, 848740192.25], dtype="<f8"),
            chunks=time_bounds_chunks,
        )


def test_source_file_coords_skip_slots_of_another_encoding(tmp_path: Path) -> None:
    job = _job(
        NoaaGoesEastAbiFullDiskVirtualRegionJob,
        NoaaGoesEastAbiFullDiskVirtualTemplateConfig(),
        "2026-07-09T16:30",
        "2026-07-09T17:20",
        tmp_path,
    )

    coords = job.source_file_coords()

    assert [c.time.strftime("%H:%M") for c in coords] == ["16:30", "16:40", "16:50"]
    assert {c.satellite for c in coords} == {"G19"}


def test_source_file_coords_cover_every_slot_before_mode_6(tmp_path: Path) -> None:
    job = _job(
        NoaaGoesEastAbiFullDisk20172023VirtualRegionJob,
        NoaaGoesEastAbiFullDisk20172023VirtualTemplateConfig(),
        "2019-04-02T15:00",
        "2019-04-02T16:00",
        tmp_path,
    )

    coords = job.source_file_coords()

    assert [c.time.minute for c in coords] == [0, 10, 20, 30, 40, 50]
    assert {c.satellite for c in coords} == {"G16"}


def test_get_url_is_a_pattern_until_discovery() -> None:
    coord = NoaaGoesAbiFullDiskVirtualSourceFileCoord(
        time=pd.Timestamp("2026-11-23T21:00"), satellite="G19"
    )
    assert coord.get_url() == (
        f"s3://noaa-goes19/{_DIRECTORY}/OR_ABI-L2-MCMIPF-M*_G19_s202632721" + "0*.nc"
    )
    coord.set_key(f"{_DIRECTORY}/{_FILE}")
    assert coord.get_url() == f"s3://noaa-goes19/{_DIRECTORY}/{_FILE}"
    assert coord.out_loc() == {"time": pd.Timestamp("2026-11-23T21:00")}


def test_discover_available_chooses_a_listed_file_per_slot(
    tmp_path: Path, buckets: Path
) -> None:
    directory = buckets / "noaa-goes19" / _DIRECTORY
    directory.mkdir(parents=True)
    aborted = (
        "OR_ABI-L2-MCMIPF-M6_G19_s20263272100202_e20263272100202_c20263272100300.nc"
    )
    complete = (
        "OR_ABI-L2-MCMIPF-M6_G19_s20263272110202_e20263272119522_c20263272119587.nc"
    )
    (directory / aborted).write_bytes(b"x")
    (directory / _FILE).write_bytes(b"xyz")
    (directory / complete).write_bytes(b"xy")
    job = _job(
        NoaaGoesEastAbiFullDiskVirtualRegionJob,
        NoaaGoesEastAbiFullDiskVirtualTemplateConfig(),
        "2026-11-23T21:00",
        "2026-11-23T21:30",
        tmp_path,
    )
    pending = list(job.source_file_coords())

    available = job.discover_available(pending)

    assert [(coord, size) for coord, size in available] == [
        (pending[0], 3),
        (pending[1], 2),
    ]
    assert pending[0].key == f"{_DIRECTORY}/{_FILE}"
    assert pending[1].key == f"{_DIRECTORY}/{complete}"


def test_file_refs_point_at_each_stored_chunk(tmp_path: Path, buckets: Path) -> None:
    path = buckets / "noaa-goes19" / _DIRECTORY / _FILE
    _write_source(path)
    job = _job(
        NoaaGoesEastAbiFullDiskVirtualRegionJob,
        NoaaGoesEastAbiFullDiskVirtualTemplateConfig(),
        "2026-11-23T21:00",
        "2026-11-23T21:10",
        tmp_path,
    )
    (coord,) = job.source_file_coords()
    coord.set_key(f"{_DIRECTORY}/{_FILE}")

    refs = job.file_refs(coord, path.stat().st_size)

    assert len(refs) == 32 * len(_WRITTEN_CHUNKS) + 2
    assert {ref.location for ref in refs} == {f"s3://noaa-goes19/{_DIRECTORY}/{_FILE}"}
    band_13 = [
        ref for ref in refs if ref.data_var.name == "brightness_temperature_band_13"
    ]
    assert {job.chunk_key(ref.out_loc, ref.data_var) for ref in band_13} == {
        (0, 0, 1),
        (0, 12, 12),
    }
    with h5py.File(path, "r") as h5:
        info = h5["CMI_C13"].id.get_chunk_info_by_coord((2712, 2712))
        time_bounds_offset = h5["time_bounds"].id.get_offset()
    (ref,) = [
        ref
        for ref in band_13
        if ref.out_loc["y"] == job.template_ds.dataset["y"].values[2712]
    ]
    assert (ref.offset, ref.length) == (info.byte_offset, info.size)
    scan_refs = {
        ref.data_var.name: (ref.offset, ref.length, dict(ref.out_loc))
        for ref in refs
        if ref.data_var.name.startswith("scan_")
    }
    time = {"time": pd.Timestamp("2026-11-23T21:00")}
    assert scan_refs == {
        "scan_start_time": (time_bounds_offset, 8, time),
        "scan_end_time": (time_bounds_offset + 8, 8, time),
    }
    assert job._refs_cover_probe_chunk(coord, refs)


@pytest.mark.parametrize(
    ("job_class", "config", "time", "source_options"),
    [
        # Shuffled chunks for an encoding without shuffle.
        (
            NoaaGoesEastAbiFullDisk20172023VirtualRegionJob,
            NoaaGoesEastAbiFullDisk20172023VirtualTemplateConfig(),
            "2020-04-09T12:00",
            {},
        ),
        # Tiles for an encoding of row strips.
        (
            NoaaGoesEastAbiFullDisk2026JulNovVirtualRegionJob,
            NoaaGoesEastAbiFullDisk2026JulNovVirtualTemplateConfig(),
            "2026-08-15T12:00",
            {},
        ),
        (
            NoaaGoesEastAbiFullDiskVirtualRegionJob,
            NoaaGoesEastAbiFullDiskVirtualTemplateConfig(),
            "2026-11-23T21:00",
            {"cmi_dtype": "<u2"},
        ),
        (
            NoaaGoesEastAbiFullDiskVirtualRegionJob,
            NoaaGoesEastAbiFullDiskVirtualTemplateConfig(),
            "2026-11-23T21:00",
            {"time_bounds_chunks": (2,)},
        ),
    ],
)
def test_file_refs_raise_for_another_layout(
    tmp_path: Path,
    buckets: Path,
    job_class: type[NoaaGoesAbiFullDiskVirtualRegionJob],
    config: NoaaGoesAbiFullDiskVirtualTemplateConfig,
    time: str,
    source_options: dict[str, Any],
) -> None:
    timestamp = pd.Timestamp(time)
    job = _job(
        job_class, config, time, f"{timestamp + pd.Timedelta('10min')}", tmp_path
    )
    (coord,) = job.source_file_coords()
    path = buckets / bucket(coord.satellite) / "source.nc"
    _write_source(path, **source_options)
    coord.set_key("source.nc")

    with pytest.raises(ValueError, match="do not match"):
        job.file_refs(coord, path.stat().st_size)


def test_file_refs_leave_out_variables_the_file_lacks(
    tmp_path: Path, buckets: Path
) -> None:
    path = buckets / "noaa-goes19" / _DIRECTORY / _FILE
    _write_source(path, missing=("DQF_C04",))
    job = _job(
        NoaaGoesEastAbiFullDiskVirtualRegionJob,
        NoaaGoesEastAbiFullDiskVirtualTemplateConfig(),
        "2026-11-23T21:00",
        "2026-11-23T21:10",
        tmp_path,
    )
    (coord,) = job.source_file_coords()
    coord.set_key(f"{_DIRECTORY}/{_FILE}")

    refs = job.file_refs(coord, path.stat().st_size)

    names = {ref.data_var.name for ref in refs}
    assert "quality_flag_band_4" not in names
    assert len(names) == 33


def test_a_job_without_scan_times_probes_the_disk_centre(
    tmp_path: Path, buckets: Path
) -> None:
    path = buckets / "noaa-goes19" / _DIRECTORY / _FILE
    _write_source(path)
    config = NoaaGoesEastAbiFullDiskVirtualTemplateConfig()
    job = _job(
        NoaaGoesEastAbiFullDiskVirtualRegionJob,
        config,
        "2026-11-23T21:00",
        "2026-11-23T21:10",
        tmp_path,
    )
    band_13 = [
        v for v in config.data_vars if v.name == "brightness_temperature_band_13"
    ]
    job = job.model_copy(update={"data_vars": band_13})
    (coord,) = job.source_file_coords()
    coord.set_key(f"{_DIRECTORY}/{_FILE}")

    refs = job.file_refs(coord, path.stat().st_size)

    assert job.representative_var(coord) == band_13[0]
    assert job.chunk_key(
        job.representative_probe_loc(coord, band_13[0]), band_13[0]
    ) == (
        0,
        12,
        12,
    )
    assert job._refs_cover_probe_chunk(coord, refs)
