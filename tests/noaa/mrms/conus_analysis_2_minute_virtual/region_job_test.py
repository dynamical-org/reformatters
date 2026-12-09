from pathlib import Path

import obstore
import pandas as pd
import pytest
from zarr.storage import MemoryStore

from reformatters.noaa.mrms.conus_analysis_2_minute_virtual import region_job
from reformatters.noaa.mrms.conus_analysis_2_minute_virtual.grid_005.template_config import (
    Grid005TemplateConfig,
)
from reformatters.noaa.mrms.conus_analysis_2_minute_virtual.region_job import (
    NoaaMrmsConusAnalysis2MinuteVirtualRegionJob,
)

CONFIG = Grid005TemplateConfig()
AZ_SHEAR = "azimuthal_shear_0_2000m"


def test_backfill_keeps_earliest_stamp_and_leaves_absent_steps_unwritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = obstore.store.MemoryStore()
    monkeypatch.setattr(region_job, "s3_store", lambda *args, **kwargs: source)
    product = "MergedAzShear_0-2kmAGL_00.50"
    listing = {
        "20201014-235859": 601,  # Before the first output step's window.
        "20201014-235900": 602,  # Exactly 60 s before midnight.
        "20201014-235959": 603,
        "20201015-000059": 604,
        "20201015-000100": 605,  # Exactly 60 s after midnight.
        "20201015-000159": 606,
        "20201015-000559": 607,  # 1 s before the 00:06 step.
        "20201015-000700": 608,  # Outside the requested output interval.
    }
    for stamp, size in listing.items():
        key = f"CONUS/{product}/{stamp[:8]}/MRMS_{product}_{stamp}.grib2.gz"
        obstore.put(source, key, bytes(size))

    job = NoaaMrmsConusAnalysis2MinuteVirtualRegionJob(
        tmp_store=tmp_path,
        template_ds=CONFIG.get_template(pd.Timestamp("2020-10-15T00:08")),
        data_vars=[var for var in CONFIG.data_vars if var.name == AZ_SHEAR],
        append_dim="time",
        region=slice(0, 4),
        reformat_job_name="test",
    )
    pending = job.source_file_coords()
    (batch,) = job.process_virtual_refs(pending)
    by_step = {coord.out_loc()["time"]: (coord, refs) for coord, refs in batch}
    assert set(by_step) == {
        pd.Timestamp("2020-10-15T00:00"),
        pd.Timestamp("2020-10-15T00:02"),
        pd.Timestamp("2020-10-15T00:06"),
    }
    for step, stamp, size, chunk in [
        ("00:00", "20201014-235900", 602, 0),
        ("00:02", "20201015-000100", 605, 1),
        ("00:06", "20201015-000559", 607, 3),
    ]:
        coord, (ref,) = by_step[pd.Timestamp(f"2020-10-15T{step}")]
        assert any(coord is candidate for candidate in pending)
        assert coord.observation_time == pd.to_datetime(stamp, format="%Y%m%d-%H%M%S")
        assert ref.location == (
            f"s3://noaa-mrms-pds/CONUS/{product}/{stamp[:8]}/"
            f"MRMS_{product}_{stamp}.grib2.gz"
        )
        assert (ref.offset, ref.length) == (0, size)
        assert job.chunk_key(ref.out_loc, ref.data_var) == (chunk, 0, 0)


def test_backfill_raises_on_a_malformed_product_timestamp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = obstore.store.MemoryStore()
    monkeypatch.setattr(region_job, "s3_store", lambda *args, **kwargs: source)
    product = "MergedAzShear_0-2kmAGL_00.50"
    obstore.put(
        source,
        f"CONUS/{product}/20201015/MRMS_{product}_20201015-000000Z.grib2.gz",
        b"file",
    )

    job = NoaaMrmsConusAnalysis2MinuteVirtualRegionJob(
        tmp_store=tmp_path,
        template_ds=CONFIG.get_template(pd.Timestamp("2020-10-15T00:02")),
        data_vars=[var for var in CONFIG.data_vars if var.name == AZ_SHEAR],
        append_dim="time",
        region=slice(0, 1),
        reformat_job_name="test",
    )
    with pytest.raises(ValueError, match=r"\bZ\b"):
        list(job.process_virtual_refs(job.source_file_coords()))


def test_update_can_ingest_a_file_stamped_one_second_before_the_next_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = obstore.store.MemoryStore()
    monkeypatch.setattr(region_job, "s3_store", lambda *args, **kwargs: source)
    product = "MergedAzShear_0-2kmAGL_00.50"
    obstore.put(
        source,
        f"CONUS/{product}/20201015/MRMS_{product}_20201015-000359.grib2.gz",
        b"file",
    )
    (job,), _ = NoaaMrmsConusAnalysis2MinuteVirtualRegionJob.operational_update_jobs(
        primary_store=MemoryStore(),
        tmp_store=tmp_path,
        get_template_fn=CONFIG.get_template,
        append_dim="time",
        all_data_vars=[var for var in CONFIG.data_vars if var.name == AZ_SHEAR],
        reformat_job_name="test",
        job_fire_time=pd.Timestamp("2020-10-15T00:03"),
    )
    assert isinstance(job, NoaaMrmsConusAnalysis2MinuteVirtualRegionJob)
    ((coord, _),) = job.discover_available(list(job.source_file_coords()))
    assert coord.out_loc()["time"] == pd.Timestamp("2020-10-15T00:04")
