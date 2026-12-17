import pandas as pd
import pytest

from reformatters.noaa.goes.abi_full_disk_virtual.coverage import (
    GOES_EAST,
    GOES_EAST_2017_2023,
    GOES_EAST_2026_JUL_NOV,
    GOES_WEST,
    Satellite,
    Slot,
    SourceFile,
    bucket,
    choose_file,
    parse_source_file,
    satellites_at,
)


@pytest.mark.parametrize(
    ("slot", "times", "expected"),
    [
        (
            "east",
            ["2017-12-14T16:10", "2025-04-07T15:00", "2025-04-07T15:10"],
            ["G16", "G16", "G19"],
        ),
        (
            "west",
            ["2018-11-13T11:10", "2023-01-04T18:00", "2023-01-04T18:10"],
            ["G17", "G17", "G18"],
        ),
    ],
)
def test_satellite_hands_over_at_the_chosen_slots(
    slot: Slot, times: list[str], expected: list[Satellite]
) -> None:
    assert list(satellites_at(slot, pd.DatetimeIndex(times))) == expected
    assert all(bucket(sat) == f"noaa-goes{sat[1:]}" for sat in expected)


def test_no_satellite_fills_a_slot_before_the_first_start() -> None:
    with pytest.raises(AssertionError, match="no east satellite"):
        satellites_at("east", pd.DatetimeIndex(["2017-12-14T16:00"]))


def test_every_slot_before_mode_6_is_expected() -> None:
    # Some :20 and :50 slots before Mode 6 hold Mode 4 or Mode 6 scans.
    times = pd.date_range("2019-04-02T15:00", "2019-04-02T16:50", freq="10min")
    assert all(GOES_EAST_2017_2023.expects_scan(t) for t in times)


def test_the_operational_datasets_skip_the_strip_period() -> None:
    strip_slots = [pd.Timestamp("2026-07-09T17:00"), pd.Timestamp("2026-11-18T20:10")]
    for time in strip_slots:
        assert not GOES_EAST.expects_scan(time)
        assert not GOES_WEST.expects_scan(time)
        assert GOES_EAST_2026_JUL_NOV.expects_scan(time)
    for time in (pd.Timestamp("2026-07-09T16:50"), pd.Timestamp("2026-11-18T20:20")):
        assert GOES_EAST.expects_scan(time)


def _file(start: str, end: str, created: str, directory: str = "") -> SourceFile:
    name = f"OR_ABI-L2-MCMIPF-M6_G19_s{start}_e{end}_c{created}.nc"
    source_file = parse_source_file(f"ABI-L2-MCMIPF/2026/327/21/{directory}{name}", 1)
    assert source_file is not None
    return source_file


def test_parse_source_file_reads_the_name_tokens() -> None:
    source_file = _file("20263272100202", "20263272109522", "20263272109587")
    assert source_file.slot == pd.Timestamp("2026-11-23T21:00")
    assert source_file.created == "20263272109587"
    assert parse_source_file("ABI-L2-MCMIPF/2026/327/21/index.html", 1) is None


def test_choose_file_takes_the_first_complete_scan_in_the_slot() -> None:
    aborted = _file("20263272100202", "20263272100202", "20263272100300")
    complete = _file("20263272100402", "20263272104522", "20263272104600")
    later = _file("20263272105202", "20263272109522", "20263272109587")
    next_slot = _file("20263272110202", "20263272119522", "20263272119587")
    files = [next_slot, later, complete, aborted]

    chosen = choose_file(files, "G19", pd.Timestamp("2026-11-23T21:00"))

    assert chosen == complete
    assert choose_file([aborted], "G19", pd.Timestamp("2026-11-23T21:00")) is None


def test_choose_file_takes_the_last_created_copy_of_a_scan() -> None:
    first = _file("20263272100202", "20263272109522", "20263272109587")
    second = _file("20263272100202", "20263272109522", "20263272110001")

    assert choose_file([second, first], "G19", pd.Timestamp("2026-11-23T21:00")) == (
        second
    )


def test_choose_file_takes_the_strip_copy_of_the_2026_07_09_17_00_scan() -> None:
    def copy(end: str, created: str) -> SourceFile:
        name = f"OR_ABI-L2-MCMIPF-M6_G19_s20261901700207_e{end}_c{created}.nc"
        source_file = parse_source_file(f"ABI-L2-MCMIPF/2026/190/17/{name}", 1)
        assert source_file is not None
        return source_file

    tiles = copy("20261901709515", "20261901709594")
    strips = copy("20261901709516", "20261901709591")

    assert choose_file([tiles, strips], "G19", pd.Timestamp("2026-07-09T17:00")) == (
        strips
    )
