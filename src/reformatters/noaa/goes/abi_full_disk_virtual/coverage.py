"""Which slots, satellites and source files make up each GOES ABI full disk dataset."""

import re
from collections.abc import Sequence
from typing import Literal, NamedTuple

import numpy as np
import pandas as pd

from reformatters.common.types import Timestamp

type Slot = Literal["east", "west"]
type Era = Literal["pre_shuffle", "shuffle", "strip"]
type Satellite = Literal["G16", "G17", "G18", "G19"]

SLOT_FREQUENCY = pd.Timedelta("10min")
SOURCE_REGION = "us-east-1"
PRODUCT = "ABI-L2-MCMIPF"
PROJECTION_LONGITUDES: dict[Slot, float] = {"east": -75.0, "west": -137.0}

# Scans in these slots use row strip chunks instead of 226x226 tiles.
STRIP_START = pd.Timestamp("2026-07-09T17:00")
STRIP_END = pd.Timestamp("2026-11-18T20:20")
# Before this slot the satellites mostly scanned every 15 minutes, which leaves most
# :20 and :50 slots without a scan.
MODE_6_START = pd.Timestamp("2019-04-02T16:00")

# Each satellite fills the slots from its start until the next satellite's start.
# G18 starts one slot after NOAA's declared 18:00 handover: G17's 18:00 scan covers
# about 80 % of the disk and G18's about 27 %.
_SATELLITE_STARTS: dict[Slot, tuple[tuple[Timestamp, Satellite], ...]] = {
    "east": (
        (pd.Timestamp("2017-12-14T16:10"), "G16"),
        (pd.Timestamp("2025-04-07T15:10"), "G19"),
    ),
    "west": (
        (pd.Timestamp("2018-11-13T11:10"), "G17"),
        (pd.Timestamp("2023-01-04T18:10"), "G18"),
    ),
}

# The 2026-07-09 17:00 scan was published twice, as tiles and as row strips. These are
# the row strip files.
_FILE_OVERRIDES: dict[tuple[Satellite, Timestamp], str] = {
    (
        "G18",
        pd.Timestamp("2026-07-09T17:00"),
    ): "OR_ABI-L2-MCMIPF-M6_G18_s20261901700212_e20261901709532_c20261901710004.nc",
    (
        "G19",
        pd.Timestamp("2026-07-09T17:00"),
    ): "OR_ABI-L2-MCMIPF-M6_G19_s20261901700207_e20261901709516_c20261901709591.nc",
}

_FILE_NAME = re.compile(
    r"OR_ABI-L2-MCMIPF-M\d_G\d\d_s(?P<start>\d{14})_e(?P<end>\d{14})_c(?P<created>\d{14})\.nc"
)


class Coverage(NamedTuple):
    """The slots one dataset holds and the encoding its source files share."""

    dataset_id: str
    name: str
    slot: Slot
    era: Era
    start: Timestamp
    # The first slot after the dataset, or None for a dataset that grows with new scans.
    end: Timestamp | None

    def expects_scan(self, time: Timestamp) -> bool:
        """Whether a scan in slot `time` is in this dataset's encoding."""
        return not (self.era == "shuffle" and STRIP_START <= time < STRIP_END)


GOES_EAST_2017_2023 = Coverage(
    "noaa-goes-east-abi-full-disk-2017-2023-virtual",
    "NOAA GOES-East ABI full disk 2017-2023, virtual",
    "east",
    "pre_shuffle",
    pd.Timestamp("2017-12-14T16:10"),
    pd.Timestamp("2023-04-19T15:00"),
)
GOES_EAST = Coverage(
    "noaa-goes-east-abi-full-disk-virtual",
    "NOAA GOES-East ABI full disk, virtual",
    "east",
    "shuffle",
    pd.Timestamp("2023-04-19T15:00"),
    None,
)
GOES_EAST_2026_JUL_NOV = Coverage(
    "noaa-goes-east-abi-full-disk-2026-jul-nov-virtual",
    "NOAA GOES-East ABI full disk Jul-Nov 2026, virtual",
    "east",
    "strip",
    STRIP_START,
    STRIP_END,
)
GOES_WEST_2018_2023 = Coverage(
    "noaa-goes-west-abi-full-disk-2018-2023-virtual",
    "NOAA GOES-West ABI full disk 2018-2023, virtual",
    "west",
    "pre_shuffle",
    pd.Timestamp("2018-11-13T11:10"),
    pd.Timestamp("2023-03-27T17:00"),
)
GOES_WEST = Coverage(
    "noaa-goes-west-abi-full-disk-virtual",
    "NOAA GOES-West ABI full disk, virtual",
    "west",
    "shuffle",
    pd.Timestamp("2023-03-27T17:00"),
    None,
)
GOES_WEST_2026_JUL_NOV = Coverage(
    "noaa-goes-west-abi-full-disk-2026-jul-nov-virtual",
    "NOAA GOES-West ABI full disk Jul-Nov 2026, virtual",
    "west",
    "strip",
    STRIP_START,
    STRIP_END,
)


def satellites_at(
    slot: Slot, times: pd.DatetimeIndex
) -> np.ndarray[tuple[int], np.dtype[np.object_]]:
    """The `Satellite` that fills each slot in `times`."""
    starts = pd.DatetimeIndex([start for start, _ in _SATELLITE_STARTS[slot]])
    index = starts.searchsorted(times, side="right") - 1
    assert (index >= 0).all(), f"no {slot} satellite before {starts[0]}"
    return np.array([sat for _, sat in _SATELLITE_STARTS[slot]], dtype=object)[index]


def satellites(slot: Slot) -> tuple[Satellite, ...]:
    return tuple(sat for _, sat in _SATELLITE_STARTS[slot])


def bucket(satellite: Satellite) -> str:
    return f"noaa-goes{satellite[1:]}"


class SourceFile(NamedTuple):
    key: str
    size: int
    # Scan start, scan end and file creation, as yyyydddhhmmsst.
    start: str
    end: str
    created: str

    @property
    def slot(self) -> Timestamp:
        return pd.to_datetime(self.start[:11], format="%Y%j%H%M").floor(SLOT_FREQUENCY)


def parse_source_file(key: str, size: int) -> SourceFile | None:
    """The listed object `key` as a source file, or None if its name is not one."""
    match = _FILE_NAME.fullmatch(key.rsplit("/", 1)[-1])
    if match is None:
        return None
    return SourceFile(key, size, match["start"], match["end"], match["created"])


def choose_file(
    files: Sequence[SourceFile], satellite: Satellite, time: Timestamp
) -> SourceFile | None:
    """The file that fills slot `time`: the complete scan that starts first, and of
    copies of that scan, the one created last. Aborted scans have equal start and end."""
    candidates = [f for f in files if f.slot == time and f.start != f.end]
    override = _FILE_OVERRIDES.get((satellite, time))
    if override is not None:
        candidates = [f for f in candidates if f.key.endswith(f"/{override}")]
    if not candidates:
        return None
    return min(candidates, key=lambda f: (f.start, -int(f.created)))
