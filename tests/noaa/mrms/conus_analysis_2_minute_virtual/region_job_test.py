from collections.abc import Iterator, Sequence
from pathlib import Path
from threading import Barrier

import obstore
import pandas as pd
import pytest
import xarray as xr
from zarr.storage import MemoryStore

from reformatters.noaa.mrms.conus_analysis_2_minute_virtual import region_job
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
    MrmsVirtualDataVar,
)

CONFIG = Grid005TemplateConfig()
AZ_SHEAR = "azimuthal_shear_0_2000m"
SHEAR_PRODUCT = "MergedAzShear_0-2kmAGL_00.50"
PRECIP_FLAG = "PrecipFlag_00.00"
PRECIP_RATE = "PrecipRate_00.00"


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
        bytes(200),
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
        bytes(200),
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


class FakeSource:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.store = obstore.store.MemoryStore()
        self.prefixes: list[str] = []
        self.concurrent_requests: Barrier | None = None
        self._list = obstore.list
        monkeypatch.setattr(region_job, "s3_store", lambda *args, **kwargs: self.store)
        monkeypatch.setattr(obstore, "list", self.list_objects)

    def list_objects(
        self, store: obstore.store.ObjectStore, *, prefix: str, offset: str
    ) -> Iterator[Sequence[obstore.ObjectMeta]]:
        self.prefixes.append(prefix)
        if self.concurrent_requests is not None:
            self.concurrent_requests.wait()
        yield from self._list(store, prefix=prefix, offset=offset)

    def put(self, product: str, stamp: str, size: int = 200) -> None:
        time = pd.Timestamp(stamp)
        day = f"{time:%Y%m%d}"
        key = f"CONUS/{product}/{day}/MRMS_{product}_{day}-{time:%H%M%S}.grib2.gz"
        obstore.put(self.store, key, bytes(size))

    def take_prefixes(self) -> list[str]:
        prefixes, self.prefixes = self.prefixes, []
        return sorted(prefixes)


@pytest.fixture
def source(monkeypatch: pytest.MonkeyPatch) -> FakeSource:
    return FakeSource(monkeypatch)


def _variables(*products: str) -> list[MrmsVirtualDataVar]:
    return [
        var
        for var in [*Grid01TemplateConfig().data_vars, *CONFIG.data_vars]
        if not products or var.internal_attrs.product in products
    ]


def _update_job(
    tmp_path: Path, *products: str, start: str = "2020-10-15T00:02"
) -> NoaaMrmsConusAnalysis2MinuteVirtualRegionJob:
    times = pd.date_range(start, periods=3, freq="2min")
    return NoaaMrmsConusAnalysis2MinuteVirtualRegionJob(
        tmp_store=tmp_path,
        template_ds=xr.DataTree(xr.Dataset(coords={"time": times})),
        data_vars=_variables(*products),
        append_dim="time",
        region=slice(0, len(times)),
        reformat_job_name="test",
        processing_mode="update",
    )


def _set_now(monkeypatch: pytest.MonkeyPatch, time: str) -> None:
    monkeypatch.setattr(
        pd.Timestamp, "now", classmethod(lambda cls, tz=None: pd.Timestamp(time, tz=tz))
    )


def test_empty_gzip_earliest_stamp_does_not_hide_valid_file_or_neighbours(
    tmp_path: Path, source: FakeSource
) -> None:
    job = _update_job(tmp_path, PRECIP_FLAG).model_copy(
        update={"processing_mode": "backfill"}
    )
    source.put(PRECIP_FLAG, "2020-10-15T00:02", size=100)
    source.put(PRECIP_FLAG, "2020-10-15T00:03:00", size=78)
    source.put(PRECIP_FLAG, "2020-10-15T00:04:03", size=107)
    source.put(PRECIP_FLAG, "2020-10-15T00:06", size=109)

    available = job.discover_available(list(job.source_file_coords()))
    refs = {coord.time: job.file_refs(coord, size)[0] for coord, size in available}
    assert {time: ref.length for time, ref in refs.items()} == {
        pd.Timestamp("2020-10-15T00:02"): 100,
        pd.Timestamp("2020-10-15T00:04"): 107,
        pd.Timestamp("2020-10-15T00:06"): 109,
    }
    ref = refs[pd.Timestamp("2020-10-15T00:04")]
    assert ref.coord_values is not None
    assert ref.coord_values[f"{ref.data_var.name}_precise_time"] == pd.Timestamp(
        "2020-10-15T00:04:03"
    )


def test_empty_gzip_update_stays_pending_until_replaced(
    tmp_path: Path, source: FakeSource, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = _update_job(tmp_path, PRECIP_FLAG)
    pending = list(job.source_file_coords())
    source.put(PRECIP_FLAG, "2020-10-15T00:02", size=78)
    source.put(PRECIP_FLAG, "2020-10-15T00:04", size=0)
    _set_now(monkeypatch, "2020-10-15T00:02:01")
    assert job.discover_available(pending) == []

    source.put(PRECIP_FLAG, "2020-10-15T00:02", size=104)
    ((coord, size),) = job.discover_available(pending)
    assert (coord.time, size) == (pd.Timestamp("2020-10-15T00:02"), 104)


def test_early_arrival_during_skip_is_found_when_product_listing_resumes(
    tmp_path: Path, source: FakeSource, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = _update_job(tmp_path, PRECIP_FLAG, PRECIP_RATE)
    pending = list(job.source_file_coords())
    for product in (PRECIP_FLAG, PRECIP_RATE):
        source.put(product, "2020-10-15T00:02")

    _set_now(monkeypatch, "2020-10-15T00:04:32")
    available = job.discover_available(pending)
    assert {coord.product for coord, _ in available} == {PRECIP_FLAG, PRECIP_RATE}
    for coord, _ in available:
        pending.remove(coord)
    source.take_prefixes()

    source.put(PRECIP_RATE, "2020-10-15T00:04", size=147)
    _set_now(monkeypatch, "2020-10-15T00:06:09")
    assert job.discover_available(pending) == []
    assert source.take_prefixes() == [f"CONUS/{PRECIP_FLAG}/20201015/"]

    _set_now(monkeypatch, "2020-10-15T00:06:10")
    ((coord, size),) = job.discover_available(pending)
    assert (coord.product, coord.time, size) == (
        PRECIP_RATE,
        pd.Timestamp("2020-10-15T00:04"),
        147,
    )


def test_missing_step_keeps_product_listed_each_tick_after_newer_file_appears(
    tmp_path: Path, source: FakeSource, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = _update_job(tmp_path, PRECIP_FLAG)
    pending = list(job.source_file_coords())
    source.put(PRECIP_FLAG, "2020-10-15T00:02")
    _set_now(monkeypatch, "2020-10-15T00:03")
    ((first, _),) = job.discover_available(pending)
    pending.remove(first)
    source.take_prefixes()

    for tick in ("00:04:30", "00:04:32", "00:06:28"):
        _set_now(monkeypatch, f"2020-10-15T{tick}")
        assert job.discover_available(pending) == []
        assert source.take_prefixes() == [f"CONUS/{PRECIP_FLAG}/20201015/"]

    source.put(PRECIP_FLAG, "2020-10-15T00:06")
    _set_now(monkeypatch, "2020-10-15T00:06:30")
    ((newer, _),) = job.discover_available(pending)
    assert newer.time == pd.Timestamp("2020-10-15T00:06")
    pending.remove(newer)
    source.take_prefixes()

    for tick in ("00:06:32", "00:08:28"):
        _set_now(monkeypatch, f"2020-10-15T{tick}")
        assert job.discover_available(pending) == []
        assert source.take_prefixes() == [f"CONUS/{PRECIP_FLAG}/20201015/"]


def test_azimuthal_shear_resumes_at_nominal_step_and_finds_early_stamp(
    tmp_path: Path, source: FakeSource, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = _update_job(tmp_path, SHEAR_PRODUCT)
    pending = list(job.source_file_coords())
    source.put(SHEAR_PRODUCT, "2020-10-15T00:02:59")
    _set_now(monkeypatch, "2020-10-15T00:03:10")
    ((first, _),) = job.discover_available(pending)
    assert first.time == pd.Timestamp("2020-10-15T00:02")
    pending.remove(first)
    source.take_prefixes()

    source.put(SHEAR_PRODUCT, "2020-10-15T00:03:00")
    _set_now(monkeypatch, "2020-10-15T00:04:39")
    assert job.discover_available(pending) == []
    assert source.take_prefixes() == []

    _set_now(monkeypatch, "2020-10-15T00:04:40")
    ((early, _),) = job.discover_available(pending)
    assert early.time == pd.Timestamp("2020-10-15T00:04")
    assert early.observation_time == pd.Timestamp("2020-10-15T00:03")


def test_first_update_sweep_lists_every_pending_product(
    tmp_path: Path, source: FakeSource, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = _update_job(tmp_path)
    _set_now(monkeypatch, "2020-10-15T00:02:01")
    assert job.discover_available(list(job.source_file_coords())) == []
    assert source.take_prefixes() == sorted(
        f"CONUS/{var.internal_attrs.product}/20201015/" for var in job.data_vars
    )


def test_midnight_listing_opens_new_day_and_still_lists_previous_pending_day(
    tmp_path: Path, source: FakeSource, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = _update_job(tmp_path, PRECIP_FLAG, start="2020-10-15T23:56")
    pending = list(job.source_file_coords())
    source.put(PRECIP_FLAG, "2020-10-15T23:58")
    _set_now(monkeypatch, "2020-10-16T00:00:24")
    ((previous, _),) = job.discover_available(pending)
    pending.remove(previous)
    source.take_prefixes()

    source.put(PRECIP_FLAG, "2020-10-16T00:00")
    _set_now(monkeypatch, "2020-10-16T00:00:26")
    ((midnight, _),) = job.discover_available(pending)
    assert midnight.time == pd.Timestamp("2020-10-16T00:00")
    assert source.take_prefixes() == [
        f"CONUS/{PRECIP_FLAG}/20201015/",
        f"CONUS/{PRECIP_FLAG}/20201016/",
    ]


def test_listing_finds_out_of_order_file_in_oldest_pending_window_on_next_tick(
    tmp_path: Path, source: FakeSource, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = _update_job(tmp_path, PRECIP_FLAG)
    pending = list(job.source_file_coords())
    source.put(PRECIP_FLAG, "2020-10-15T00:04")
    _set_now(monkeypatch, "2020-10-15T00:05")
    ((newer, _),) = job.discover_available(pending)
    assert newer.time == pd.Timestamp("2020-10-15T00:04")
    pending.remove(newer)

    source.put(PRECIP_FLAG, "2020-10-15T00:01")
    _set_now(monkeypatch, "2020-10-15T00:05:02")
    ((older, _),) = job.discover_available(pending)
    assert older.time == pd.Timestamp("2020-10-15T00:02")
    assert older.observation_time == pd.Timestamp("2020-10-15T00:01")


def test_concurrent_product_day_lists_keep_sequential_earliest_files_and_sizes(
    tmp_path: Path, source: FakeSource
) -> None:
    job = _update_job(tmp_path, SHEAR_PRODUCT, PRECIP_FLAG, start="2020-10-15T23:58")
    for product, stamp, size in [
        (SHEAR_PRODUCT, "2020-10-15T23:59", 110),
        (SHEAR_PRODUCT, "2020-10-16T00:00", 111),
        (SHEAR_PRODUCT, "2020-10-16T00:01", 112),
        (PRECIP_FLAG, "2020-10-15T23:58", 113),
        (PRECIP_FLAG, "2020-10-16T00:00", 114),
    ]:
        source.put(product, stamp, size)

    source.concurrent_requests = Barrier(4, timeout=5)
    available = job.discover_available(list(job.source_file_coords()))

    assert len(available) == 4
    assert {
        (coord.product, coord.time): (coord.observation_time, size)
        for coord, size in available
    } == {
        (SHEAR_PRODUCT, pd.Timestamp("2020-10-16T00:00")): (
            pd.Timestamp("2020-10-15T23:59"),
            110,
        ),
        (SHEAR_PRODUCT, pd.Timestamp("2020-10-16T00:02")): (
            pd.Timestamp("2020-10-16T00:01"),
            112,
        ),
        (PRECIP_FLAG, pd.Timestamp("2020-10-15T23:58")): (
            pd.Timestamp("2020-10-15T23:58"),
            113,
        ),
        (PRECIP_FLAG, pd.Timestamp("2020-10-16T00:00")): (
            pd.Timestamp("2020-10-16T00:00"),
            114,
        ),
    }


def test_every_carried_product_can_apply_its_publish_floor(
    tmp_path: Path, source: FakeSource, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = _update_job(tmp_path)
    pending = list(job.source_file_coords())
    for var in job.data_vars:
        source.put(var.internal_attrs.product, "2020-10-15T00:02")

    _set_now(monkeypatch, "2020-10-15T00:03")
    available = job.discover_available(pending)
    assert {coord.product for coord, _ in available} == {
        var.internal_attrs.product for var in job.data_vars
    }
    for coord, _ in available:
        pending.remove(coord)
    source.take_prefixes()

    _set_now(monkeypatch, "2020-10-15T00:03:02")
    assert job.discover_available(pending) == []
    assert source.take_prefixes() == []
