from collections.abc import Sequence
from itertools import product
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from zarr.abc.store import ByteRequest
from zarr.core.buffer import Buffer, BufferPrototype
from zarr.storage import LocalStore

from reformatters.common import materialized_region_job, template_utils
from reformatters.common.config_models import (
    BaseInternalAttrs,
    DataVar,
    DataVarAttrs,
    Encoding,
)
from reformatters.common.deaccumulation import deaccumulate_to_rates_inplace
from reformatters.common.materialized_region_job import MaterializedRegionJob
from reformatters.common.region_job import InitLeadSourceFileCoord, SourceFileStatus
from reformatters.common.types import ArrayFloat32
from reformatters.ecmwf.aifs_ens.forecast.region_job import (
    EcmwfAifsEnsForecastRegionJob,
)

type Field = tuple[int, int]
type TestDataVar = DataVar[BaseInternalAttrs]

_INIT_TIMES = pd.date_range("2026-01-01", periods=2, freq="6h")
_LEAD_TIMES = pd.to_timedelta([0, 3, 9, 12, 18, 24], unit="h")
_DOWNLOAD_FAILURE = (1, 0)
_READ_FAILURE = (3, 1)
_LATE_FIELD = (2, 1)


class ForecastCoord(InitLeadSourceFileCoord):
    ensemble_member: int

    @property
    def field(self) -> Field:
        lead_index = _LEAD_TIMES.get_loc(self.lead_time)
        assert isinstance(lead_index, int)
        return lead_index, self.ensemble_member

    def get_url(self) -> str:
        return f"file://{self.init_time}/{self.lead_time}/{self.ensemble_member}"


class ForecastJob(MaterializedRegionJob[TestDataVar, ForecastCoord]):
    source_values: dict[Field, float]
    download_failures: frozenset[Field] = frozenset()
    read_failures: frozenset[Field] = frozenset()
    pad_processing_region: bool = False

    def generate_source_file_coords(
        self, processing_region_ds: xr.Dataset, data_var_group: Sequence[TestDataVar]
    ) -> Sequence[ForecastCoord]:
        assert len(data_var_group) == 1
        return [
            ForecastCoord(
                init_time=init,
                lead_time=lead,
                ensemble_member=int(member),
            )
            for init, lead, member in product(
                processing_region_ds.indexes["init_time"],
                processing_region_ds.indexes["lead_time"],
                processing_region_ds.indexes["ensemble_member"],
            )
        ]

    def get_processing_region(self) -> slice:
        return slice(0, self.region.stop) if self.pad_processing_region else self.region

    def download_file(self, coord: ForecastCoord) -> Path:
        if (
            self.pad_processing_region and coord.init_time == _INIT_TIMES[0]
        ) or coord.field in self.download_failures:
            raise TimeoutError(coord.get_url())
        return self.tmp_store.parent / "fake-source"

    def read_data(
        self,
        coord: ForecastCoord,
        data_var: TestDataVar,  # noqa: ARG002
    ) -> ArrayFloat32:
        if coord.field in self.read_failures:
            raise OSError(coord.get_url())
        return np.full((5,), self.source_values[coord.field], dtype=np.float32)

    def apply_data_transformations(
        self, data_array: xr.DataArray, data_var: TestDataVar
    ) -> None:
        if data_var.internal_attrs.deaccumulate_to_rate:
            deaccumulate_to_rates_inplace(
                data_array, dim="lead_time", reset_frequency=pd.Timedelta(days=10)
            )


class PreservingForecastJob(ForecastJob):
    preserve_store_values_for_failed_reads: ClassVar[bool] = True


class ObservedStore(LocalStore):
    requested_keys: ClassVar[list[str]]

    async def get(
        self,
        key: str,
        prototype: BufferPrototype | None = None,
        byte_range: ByteRequest | None = None,
    ) -> Buffer | None:
        self.requested_keys.append(key)
        return await super().get(key, prototype, byte_range)


@pytest.fixture
def primary_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ObservedStore:
    monkeypatch.setattr(materialized_region_job.os, "cpu_count", lambda: 1)
    store = ObservedStore(tmp_path / "primary.zarr")
    monkeypatch.setattr(ObservedStore, "requested_keys", [], raising=False)
    return store


def make_forecast_job(
    primary_store: LocalStore,
    *,
    preserve: bool = True,
    deaccumulate: bool = False,
) -> ForecastJob:
    coords = {
        "init_time": _INIT_TIMES,
        "lead_time": _LEAD_TIMES,
        "ensemble_member": [0, 1],
        "longitude": [0, 1, 2, 3, 4],
    }
    attrs = DataVarAttrs(
        long_name="Test weather variable",
        short_name="test",
        units="mm s-1",
        step_type="accum" if deaccumulate else "instant",
    )
    encoding = Encoding(
        dtype="float32", chunks=(1, 1, 1, 2), shards=(1, 3, 2, 4), fill_value=np.nan
    )
    data_var = DataVar(
        name="weather",
        attrs=attrs,
        encoding=encoding,
        internal_attrs=BaseInternalAttrs(
            keep_mantissa_bits="no-rounding", deaccumulate_to_rate=deaccumulate
        ),
    )
    ds = xr.Dataset(
        {"weather": (tuple(coords), np.zeros((2, 6, 2, 5), dtype=np.float32))},
        coords=coords,
    ).chunk()
    for coord in ds.coords.values():
        coord.encoding["fill_value"] = -1
    ds["weather"].attrs = {"units": attrs.units}
    ds["weather"].encoding.update(encoding.model_dump(exclude_none=True))
    template = xr.DataTree(ds)
    tmp_store = primary_store.root.parent / "work.zarr"
    template_utils.write_metadata(template, tmp_store)
    template_utils.write_metadata(
        template, primary_store, mode="w-", consolidated=False
    )

    return (PreservingForecastJob if preserve else ForecastJob)(
        tmp_store=tmp_store,
        template_ds=template,
        data_vars=[data_var],
        append_dim="init_time",
        region=slice(1, 2),
        reformat_job_name="test",
        source_values={
            field: float(1 + 2 * field[0] + field[1])
            for field in product(range(6), range(2))
        },
    )


def read_field(store: LocalStore, field: Field, *, init: int = 1) -> ArrayFloat32:
    with xr.open_zarr(store, chunks=None, consolidated=False) as ds:
        return (
            ds["weather"]
            .isel(init_time=init, lead_time=field[0], ensemble_member=field[1])
            .values
        )


def test_failed_sources_keep_published_fields_while_successful_reads_replace_them(
    primary_store: ObservedStore,
) -> None:
    job = make_forecast_job(primary_store)
    job = job.model_copy(update={"download_failures": frozenset({_LATE_FIELD})})
    job.process(primary_store, [])
    np.testing.assert_array_equal(read_field(primary_store, _LATE_FIELD), np.nan)
    failed_fields = (_DOWNLOAD_FAILURE, _READ_FAILURE)
    previous = [read_field(primary_store, field) for field in failed_fields]

    job = job.model_copy(
        update={
            "download_failures": frozenset({_DOWNLOAD_FAILURE}),
            "read_failures": frozenset({_READ_FAILURE}),
        }
    )
    changed_field = (1, 1)
    missing_field = (3, 0)
    job.source_values.update(
        {_LATE_FIELD: 72.0, changed_field: 42.0, missing_field: np.nan}
    )
    results = job.process(primary_store, [])

    np.testing.assert_array_equal(
        [read_field(primary_store, field) for field in failed_fields], previous
    )
    np.testing.assert_array_equal(read_field(primary_store, _LATE_FIELD), 72.0)
    np.testing.assert_array_equal(read_field(primary_store, changed_field), 42.0)
    np.testing.assert_array_equal(read_field(primary_store, missing_field), np.nan)
    returned_statuses = [
        coord.status for coord in results["weather"] if coord.field == _READ_FAILURE
    ]
    assert returned_statuses == [SourceFileStatus.ReadFailed]


def test_failed_accumulation_preserves_its_rate_and_next_rate_only(
    primary_store: ObservedStore,
) -> None:
    job = make_forecast_job(primary_store, deaccumulate=True)
    job.process(primary_store, [])
    failed_step, next_step, following_step = ((lead, 0) for lead in (1, 2, 3))
    previous_rate = read_field(primary_store, failed_step)
    previous_next_rate = read_field(primary_store, next_step)

    job = job.model_copy(update={"read_failures": frozenset({failed_step, (5, 1)})})
    job.source_values[next_step] = 21_600.0
    job.source_values[following_step] = 32_400.0
    job.source_values[(4, 0)] = 54_000.0
    job.source_values[(5, 0)] = 75_600.0
    job.process(primary_store, [])

    np.testing.assert_array_equal(
        read_field(primary_store, next_step), previous_next_rate
    )
    np.testing.assert_array_equal(read_field(primary_store, failed_step), previous_rate)
    np.testing.assert_array_equal(read_field(primary_store, following_step), 1.0)


def test_first_rate_stays_finite_when_the_reset_step_download_fails(
    primary_store: ObservedStore,
) -> None:
    job = make_forecast_job(primary_store, deaccumulate=True)
    job = job.model_copy(update={"download_failures": frozenset({(0, 0)})})
    job.process(primary_store, [])

    np.testing.assert_allclose(read_field(primary_store, (1, 0)), 3.0 / 10_800)


def test_fresh_first_rate_fills_a_published_gap_when_the_reset_step_download_fails(
    primary_store: ObservedStore,
) -> None:
    job = make_forecast_job(primary_store, deaccumulate=True)
    first_pass = job.model_copy(update={"read_failures": frozenset({(1, 0)})})
    first_pass.process(primary_store, [])
    np.testing.assert_array_equal(read_field(primary_store, (1, 0)), np.nan)

    job = job.model_copy(update={"download_failures": frozenset({(0, 0)})})
    job.process(primary_store, [])

    np.testing.assert_allclose(read_field(primary_store, (1, 0)), 3.0 / 10_800)


def test_first_pass_with_missing_fields_uses_fill_without_reading_other_inits(
    primary_store: ObservedStore,
) -> None:
    job = make_forecast_job(primary_store)
    job.model_copy(update={"region": slice(0, 1)}).process(primary_store, [])
    np.testing.assert_array_equal(
        read_field(primary_store, _DOWNLOAD_FAILURE, init=0),
        job.source_values[_DOWNLOAD_FAILURE],
    )

    job = job.model_copy(
        update={
            "download_failures": frozenset({_DOWNLOAD_FAILURE}),
            "read_failures": frozenset({_READ_FAILURE}),
        }
    )
    primary_store.requested_keys.clear()
    job.process(primary_store, [])

    assert not any(
        key.startswith("weather/c/0/") for key in primary_store.requested_keys
    )
    np.testing.assert_array_equal(read_field(primary_store, _DOWNLOAD_FAILURE), np.nan)
    np.testing.assert_array_equal(read_field(primary_store, _READ_FAILURE), np.nan)


def test_failed_published_read_overwrites_with_fill_by_default(
    primary_store: ObservedStore,
) -> None:
    job = make_forecast_job(primary_store, preserve=False)
    job.process(primary_store, [])
    np.testing.assert_array_equal(
        read_field(primary_store, _READ_FAILURE), job.source_values[_READ_FAILURE]
    )

    job = job.model_copy(update={"read_failures": frozenset({_READ_FAILURE})})
    job.process(primary_store, [])

    np.testing.assert_array_equal(read_field(primary_store, _READ_FAILURE), np.nan)


@pytest.mark.parametrize(
    "pad_processing_region",
    [False, True],
    ids=["no-failures", "failure-outside-output"],
)
def test_pass_without_failures_in_output_does_not_read_primary_store(
    primary_store: ObservedStore, pad_processing_region: bool
) -> None:
    job = make_forecast_job(primary_store)
    job = job.model_copy(update={"pad_processing_region": pad_processing_region})
    primary_store.requested_keys.clear()
    job.process(primary_store, [])

    assert not primary_store.requested_keys


def test_aifs_ens_preserves_published_values_on_failed_source_reads() -> None:
    assert EcmwfAifsEnsForecastRegionJob.preserve_store_values_for_failed_reads
