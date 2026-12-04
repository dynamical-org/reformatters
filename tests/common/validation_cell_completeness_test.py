import logging
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar, Literal

import dask.array
import icechunk
import numpy as np
import pandas as pd
import pydantic
import pytest
import xarray as xr

from reformatters.common import validation
from reformatters.common.config_models import (
    BaseInternalAttrs,
    DataVar,
    DataVarAttrs,
    Encoding,
)
from reformatters.common.region_job import CoordinateValue, SourceFileCoord
from reformatters.common.types import Dim, Timedelta, Timestamp
from reformatters.common.virtual_region_job import VirtualRegionJob

INIT_TIMES = pd.date_range("2024-01-01", periods=2, freq="6h")
LEAD_TIMES = pd.timedelta_range("0h", periods=2, freq="6h")
MEMBERS = (0, 1)
SHAPE = (2, 3)


class CellTestDataVar(DataVar[BaseInternalAttrs]):
    encoding: Encoding = Encoding(
        dtype="float64",
        fill_value=np.nan,
        chunks=(1, 1, 1, *SHAPE),
        shards=None,
        compressors=(),
        filters=None,
    )
    attrs: DataVarAttrs = DataVarAttrs(
        units="1", long_name="test", short_name="t", step_type="instant"
    )
    internal_attrs: BaseInternalAttrs = BaseInternalAttrs(
        keep_mantissa_bits="no-rounding"
    )


TEMPERATURE = CellTestDataVar(name="temperature_2m")
PRECIPITATION = CellTestDataVar(name="precipitation_surface")


class CellTestSourceFileCoord(SourceFileCoord):
    """One of two product files per step, each carrying one variable for every member."""

    init_time: Timestamp
    lead_time: Timedelta
    product: Literal["a", "b"]
    data_vars: Sequence[CellTestDataVar]

    def get_url(self) -> str:
        return f"file:///source/{self.product}"

    def out_loc(self) -> Mapping[Dim, CoordinateValue]:
        return {"init_time": self.init_time, "lead_time": self.lead_time}

    def variable_out_loc(
        self,
        var: DataVar[Any],  # noqa: ARG002
    ) -> Mapping[Dim, CoordinateValue | tuple[CoordinateValue, ...]]:
        # Product b leaves ensemble_member undeclared: every member is expected.
        if self.product == "b":
            return self.out_loc()
        return {**self.out_loc(), "ensemble_member": MEMBERS}


class CellTestRegionJob(VirtualRegionJob[CellTestDataVar, CellTestSourceFileCoord]):
    operational_update_window: ClassVar[Timedelta] = pd.Timedelta("24h")

    def generate_source_file_coords(
        self,
        processing_region_ds: xr.Dataset,
        data_var_group: Sequence[CellTestDataVar],  # noqa: ARG002
    ) -> Sequence[CellTestSourceFileCoord]:
        return [
            CellTestSourceFileCoord(
                init_time=pd.Timestamp(init_time),
                lead_time=lead_time,
                product=product,
                data_vars=[var],
            )
            for init_time in processing_region_ds["init_time"].values
            for lead_time in LEAD_TIMES
            for product, var in (("a", TEMPERATURE), ("b", PRECIPITATION))
        ]


def _template() -> xr.DataTree:
    dims = ("init_time", "lead_time", "ensemble_member", "latitude", "longitude")
    shape = (len(INIT_TIMES), len(LEAD_TIMES), len(MEMBERS), *SHAPE)
    encoding = {
        "dtype": "float64",
        "chunks": (1, 1, 1, *SHAPE),
        "fill_value": np.nan,
        "compressors": None,
        "filters": None,
    }
    ds = xr.Dataset(
        {
            var.name: xr.Variable(
                dims,
                dask.array.full(shape, np.nan, dtype="float64", chunks=-1),
                encoding=encoding,
            )
            for var in (TEMPERATURE, PRECIPITATION)
        },
        coords={
            "init_time": INIT_TIMES,
            "lead_time": LEAD_TIMES,
            "ensemble_member": list(MEMBERS),
            "latitude": np.arange(SHAPE[0], dtype="float64"),
            "longitude": np.arange(SHAPE[1], dtype="float64"),
        },
    )
    return xr.DataTree.from_dict({"/": ds})


Cell = tuple[str, int, int, int]  # (var, init index, lead index, member index)
ALL_CELLS: tuple[Cell, ...] = tuple(
    (var.name, init_i, lead_i, member_i)
    for var in (TEMPERATURE, PRECIPITATION)
    for init_i in range(len(INIT_TIMES))
    for lead_i in range(len(LEAD_TIMES))
    for member_i in range(len(MEMBERS))
)


def _store_with(
    tmp_path: Path, cells: Iterable[Cell], *, trimmed: bool = False
) -> icechunk.IcechunkStore:
    """A store whose manifest holds a reference for exactly `cells`."""
    prefix = f"file://{tmp_path}/"
    config = icechunk.RepositoryConfig.default()
    config.set_virtual_chunk_container(
        icechunk.VirtualChunkContainer(
            prefix, icechunk.local_filesystem_store(str(tmp_path))
        )
    )
    repo = icechunk.Repository.create(icechunk.in_memory_storage(), config=config)
    session = repo.writable_session("main")
    template = _template()
    if trimmed:
        template = template.isel(init_time=slice(1, None))
    template.to_zarr(session.store, mode="w-", compute=False, consolidated=False)
    for var, init_i, lead_i, member_i in cells:
        session.store.set_virtual_ref(
            f"{var}/c/{init_i}/{lead_i}/{member_i}/0/0",
            f"{prefix}source.bin",
            offset=0,
            length=48,
        )
    session.commit("test refs")
    return repo.readonly_session("main").store


def _check(
    store: icechunk.IcechunkStore,
    allowed_missing: Sequence[validation.AllowedMissingCells] = (),
    *,
    rolling_positions: int | None = None,
) -> validation.ValidationResult:
    job = CellTestRegionJob(
        tmp_store=Path("unused-tmp.zarr"),
        template_ds=_template(),
        data_vars=[TEMPERATURE, PRECIPITATION],
        append_dim="init_time",
        region=slice(0, len(INIT_TIMES)),
        reformat_job_name="test",
        rolling_positions=rolling_positions,
    )
    context = validation.ValidationContext(
        store=store,
        ds=validation.open_flattened_dataset(store, consolidated=False),
        append_dim="init_time",
        region_job=job,
    )
    check = validation.CheckVirtualCellCompleteness(allowed_missing=allowed_missing)
    return check.check(context)


def _without(*cells: Cell) -> tuple[Cell, ...]:
    return tuple(cell for cell in ALL_CELLS if cell not in cells)


def test_complete_store_passes(tmp_path: Path) -> None:
    result = _check(_store_with(tmp_path, ALL_CELLS))
    assert result.passed, result.message
    assert result.checked_count == len(ALL_CELLS)


def _missing_rows(result: validation.ValidationResult) -> list[str]:
    return [line for line in result.message.splitlines() if line.startswith("- ")]


def test_rolling_store_checks_cells_at_the_retained_init_label(tmp_path: Path) -> None:
    retained_cells = [cell for cell in ALL_CELLS if cell[1] == 0]
    complete = _check(
        _store_with(tmp_path, retained_cells, trimmed=True), rolling_positions=1
    )
    assert complete.passed, complete.message
    assert complete.checked_count == len(retained_cells)

    missing_cell = ("temperature_2m", 0, 1, 1)
    incomplete = _check(
        _store_with(
            tmp_path,
            (cell for cell in retained_cells if cell != missing_cell),
            trimmed=True,
        ),
        rolling_positions=1,
    )
    assert not incomplete.passed
    (row,) = _missing_rows(incomplete)
    assert "temperature_2m" in row
    assert "init_time=2024-01-01T06:00" in row
    assert "ensemble_member=[1]" in row


@pytest.mark.parametrize("rolling_positions", [2, None], ids=["rolling", "non-rolling"])
def test_gap_remedy_only_offers_overwrite_backfill_for_non_rolling_stores(
    tmp_path: Path, rolling_positions: int | None
) -> None:
    result = _check(
        _store_with(tmp_path, _without(("temperature_2m", 1, 1, 1))),
        rolling_positions=rolling_positions,
    )
    assert not result.passed
    remedy = result.message.splitlines()[-1]
    assert "check the source" in remedy.lower()
    assert "AllowedMissingCells" in remedy
    if rolling_positions is not None:
        assert "overwrite backfill" not in remedy
        assert "roll" in remedy
        assert "newest" in remedy
        assert str(rolling_positions) in remedy
    else:
        assert "overwrite backfill" in remedy


def test_missing_cell_in_ingested_file_fails_and_is_named(tmp_path: Path) -> None:
    # Member 0 is the file's presence probe, so the file counts as ingested.
    result = _check(_store_with(tmp_path, _without(("temperature_2m", 1, 1, 1))))
    assert not result.passed
    (row,) = _missing_rows(result)
    assert row.startswith("- temperature_2m: 1 missing")
    assert "init_time=2024-01-01T06:00" in row
    assert "lead_time=[6h]" in row
    assert "ensemble_member=[1]" in row


def test_undeclared_multi_chunk_dim_expects_every_label(tmp_path: Path) -> None:
    result = _check(_store_with(tmp_path, _without(("precipitation_surface", 0, 1, 1))))
    assert not result.passed
    (row,) = _missing_rows(result)
    assert row.startswith("- precipitation_surface: 1 missing")
    assert "ensemble_member=[1]" in row


def test_missing_cells_at_two_positions_are_named_per_position(tmp_path: Path) -> None:
    result = _check(
        _store_with(
            tmp_path,
            _without(("temperature_2m", 0, 1, 1), ("temperature_2m", 1, 1, 1)),
        )
    )
    assert not result.passed
    rows = _missing_rows(result)
    assert len(rows) == 2
    assert {row.split("init_time=")[1][:16] for row in rows} == {
        "2024-01-01T00:00",
        "2024-01-01T06:00",
    }


def _failing_chunk_type(
    monkeypatch: pytest.MonkeyPatch, failures_per_lookup: int
) -> None:
    """Make each distinct chunk lookup raise on its first `failures_per_lookup` calls."""
    calls = Counter[tuple[str, tuple[int, ...]]]()
    real = icechunk.Session.chunk_type

    def chunk_type(
        self: icechunk.Session, array_path: str, coords: Sequence[int]
    ) -> icechunk.ChunkType:
        key = (array_path, tuple(coords))
        calls[key] += 1
        if calls[key] <= failures_per_lookup:
            raise icechunk.IcechunkError("simulated manifest fetch failure")
        return real(self, array_path, coords)

    monkeypatch.setattr(icechunk.Session, "chunk_type", chunk_type)
    monkeypatch.setattr("reformatters.common.retry.time.sleep", lambda _: None)


def test_a_probe_that_keeps_failing_raises_rather_than_counting_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _store_with(tmp_path, ALL_CELLS)
    _failing_chunk_type(monkeypatch, failures_per_lookup=10**9)
    with pytest.raises(icechunk.IcechunkError, match="simulated"):
        _check(store)


def test_transient_failures_of_every_lookup_are_retried_per_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Three failures per lookup fit one lookup's retry budget, but not a budget shared
    # across the lookups of a slice.
    store = _store_with(tmp_path, ALL_CELLS)
    _failing_chunk_type(monkeypatch, failures_per_lookup=3)
    result = _check(store)
    assert result.passed, result.message
    assert result.checked_count == len(ALL_CELLS)


def test_group_with_an_absent_file_is_deferred(tmp_path: Path) -> None:
    # At init 1, lead 6h product b has not arrived, so that step's gap in product a waits
    # for the file-level check; init 0's gap is in a complete step and still fails.
    absent_file = [("precipitation_surface", 1, 1, m) for m in range(len(MEMBERS))]
    store = _store_with(
        tmp_path,
        _without(
            *absent_file, ("temperature_2m", 1, 1, 1), ("temperature_2m", 0, 0, 1)
        ),
    )
    result = _check(store)
    assert not result.passed
    assert "1 groups deferred" in result.message
    assert "init_time=2024-01-01T00:00" in result.message
    assert "init_time=2024-01-01T06:00" not in result.message


def test_allowed_missing_excuses_cells_from_since(tmp_path: Path) -> None:
    store = _store_with(tmp_path, _without(("temperature_2m", 1, 1, 1)))
    excused = _check(
        store,
        [
            validation.AllowedMissingCells(
                var="temperature_2m",
                since=INIT_TIMES[1],
                where={"ensemble_member": (1,)},
                reason="the source stopped publishing member 1",
            )
        ],
    )
    assert excused.passed, excused.message
    assert "1 missing cells excused" in excused.message

    other_member = _check(
        store,
        [
            validation.AllowedMissingCells(
                var="temperature_2m",
                since=INIT_TIMES[0],
                where={"ensemble_member": (0,)},
                reason="the source stopped publishing member 0",
            )
        ],
    )
    assert not other_member.passed


def test_allowed_missing_does_not_reach_before_since(tmp_path: Path) -> None:
    store = _store_with(tmp_path, _without(("temperature_2m", 0, 1, 1)))
    result = _check(
        store,
        [
            validation.AllowedMissingCells(
                var="temperature_2m",
                since=INIT_TIMES[1],
                reason="the source stopped publishing temperature",
            )
        ],
    )
    assert not result.passed
    assert "init_time=2024-01-01T00:00" in result.message


def test_stale_allowed_missing_warns_without_failing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    entry = validation.AllowedMissingCells(
        var="precipitation_surface",
        since=INIT_TIMES[0],
        reason="the source stopped publishing precipitation",
    )
    with caplog.at_level(logging.WARNING):
        result = _check(_store_with(tmp_path, ALL_CELLS), [entry])
    assert result.passed, result.message
    assert "1 stale allowed_missing entries" in result.message
    assert "precipitation_surface covers only present cells" in caplog.text


@pytest.mark.parametrize(
    ("entry", "match"),
    [
        (
            {"var": "not_a_var"},
            "unknown variable not_a_var",
        ),
        (
            {"var": "temperature_2m", "where": {"pressure_level": (500.0,)}},
            "narrows pressure_level",
        ),
        (
            {"var": "temperature_2m", "where": {"init_time": (INIT_TIMES[0],)}},
            "narrows init_time",
        ),
        (
            {"var": "temperature_2m", "where": {"ensemble_member": (7,)}},
            r"labels \[7\]",
        ),
        (
            {"var": "latitude"},
            "unknown variable latitude",
        ),
        (
            {"var": "/temperature_2m"},
            "unknown variable /temperature_2m",
        ),
        (
            {"var": "temperature_2m", "where": {"latitude": (1.0,)}},
            "chunks hold several labels",
        ),
    ],
)
def test_allowed_missing_rejects_names_the_template_lacks(
    tmp_path: Path, entry: dict[str, Any], match: str
) -> None:
    allowed = validation.AllowedMissingCells(
        since=INIT_TIMES[0], reason="accepted", **entry
    )
    with pytest.raises(ValueError, match=match):
        _check(_store_with(tmp_path, ALL_CELLS), [allowed])


def test_allowed_missing_since_is_a_naive_utc_timestamp() -> None:
    fields = {"var": "temperature_2m", "reason": "accepted"}
    entry = validation.AllowedMissingCells.model_validate(
        {**fields, "since": pd.Timestamp("2024-01-01T06:00:00Z")}
    )
    assert entry.since == INIT_TIMES[1]
    with pytest.raises(pydantic.ValidationError, match="since"):
        validation.AllowedMissingCells.model_validate({**fields, "since": None})


def test_allowed_missing_requires_a_reason() -> None:
    with pytest.raises(pydantic.ValidationError, match="reason"):
        validation.AllowedMissingCells(
            var="temperature_2m", since=INIT_TIMES[0], reason=" "
        )
