import logging
from collections.abc import Mapping, Sequence
from itertools import product
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from obstore.exceptions import GenericError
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
from reformatters.common.region_job import (
    CoordinateValue,
    InitLeadSourceFileCoord,
    SourceFileCoord,
    SourceFileStatus,
)
from reformatters.common.types import ArrayFloat32, Dim, Timestamp
from reformatters.ecmwf.ecmwf_utils import (
    EcmwfOpenDataSource,
    ecmwf_download_with_fallback,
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
    fallback_failures: dict[Field, tuple[Exception, Exception]] = {}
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
        if coord.field in self.fallback_failures:
            s3_error, gcs_error = self.fallback_failures[coord.field]

            def download_one(source: EcmwfOpenDataSource) -> Path:
                raise s3_error if source == "s3" else gcs_error

            return ecmwf_download_with_fallback(("s3", "gcs"), download_one)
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


class AnalysisCoord(SourceFileCoord[Timestamp]):
    time: Timestamp

    def get_url(self) -> str:
        return f"file://{self.time}"


class AnalysisJob(MaterializedRegionJob[TestDataVar, AnalysisCoord]):
    preserve_store_values_for_failed_reads = True
    fail_at: Timestamp | None = None
    skip_at: Timestamp | None = None

    def get_processing_region(self) -> slice:
        return slice(max(0, self.region.start - 2), self.region.stop)

    def generate_source_file_coords(
        self,
        processing_region_ds: xr.Dataset,
        data_var_group: Sequence[TestDataVar],  # noqa: ARG002
    ) -> Sequence[AnalysisCoord]:
        return [
            AnalysisCoord(time=time)
            for time in processing_region_ds.indexes["time"]
            if time != self.skip_at
        ]

    def download_file(self, coord: AnalysisCoord) -> Path:
        if coord.time == self.fail_at:
            raise TimeoutError(coord.get_url())
        return self.tmp_store.parent / "fake-source"

    def read_data(
        self,
        coord: AnalysisCoord,
        data_var: TestDataVar,  # noqa: ARG002
    ) -> ArrayFloat32:
        return np.full((5,), coord.time.hour, dtype=np.float32)

    def apply_data_transformations(
        self,
        data_array: xr.DataArray,
        data_var: TestDataVar,  # noqa: ARG002
    ) -> None:
        skip_step = (
            None
            if self.skip_at is None
            else data_array["time"].values == self.skip_at.to_datetime64()
        )
        deaccumulate_to_rates_inplace(
            data_array,
            dim="time",
            reset_frequency=pd.Timedelta(days=10),
            skip_step=skip_step,
        )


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
        published_through=_INIT_TIMES[-1],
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
    first_pass = job.model_copy(
        update={
            "published_through": None,
            "download_failures": frozenset({_LATE_FIELD}),
        }
    )
    first_pass.process(primary_store, [])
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


def test_dependent_field_keeps_fresh_cells_and_restores_only_missing_cells(
    primary_store: ObservedStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = make_forecast_job(primary_store, deaccumulate=True)
    failed_step, dependent_step = (1, 0), (2, 0)
    transform = type(job).apply_data_transformations

    def recover_one_cell(
        self: ForecastJob, data: xr.DataArray, var: TestDataVar
    ) -> None:
        transform(self, data, var)
        loc = {
            "lead_time": _LEAD_TIMES[dependent_step[0]],
            "ensemble_member": dependent_step[1],
            "longitude": slice(2, 2),
        }
        data.loc[loc] = data.loc[loc].fillna(42.0)

    monkeypatch.setattr(type(job), "apply_data_transformations", recover_one_cell)
    job.process(primary_store, [])
    expected = read_field(primary_store, dependent_step).copy()
    assert np.isfinite(expected).all()
    assert expected[2] != 42.0
    expected[2] = 42.0

    job.model_copy(update={"download_failures": frozenset({failed_step})}).process(
        primary_store, []
    )

    np.testing.assert_array_equal(read_field(primary_store, dependent_step), expected)


@pytest.mark.parametrize("skip_step", [False, True], ids=["next-step", "after-skip"])
def test_failed_analysis_buffer_preserves_first_output_rate(
    primary_store: ObservedStore, skip_step: bool
) -> None:
    times = pd.date_range("2026-01-01", periods=8, freq="3h")
    data_var = DataVar(
        name="weather",
        attrs=DataVarAttrs(
            long_name="Test weather variable",
            short_name="test",
            units="mm s-1",
            step_type="accum",
        ),
        encoding=Encoding(
            dtype="float32", chunks=(1, 2), shards=(4, 4), fill_value=np.nan
        ),
        internal_attrs=BaseInternalAttrs(
            keep_mantissa_bits="no-rounding", deaccumulate_to_rate=True
        ),
    )
    ds = xr.Dataset(
        {"weather": (("time", "longitude"), np.zeros((8, 5), dtype=np.float32))},
        coords={"time": times, "longitude": range(5)},
    ).chunk()
    for coord in ds.coords.values():
        coord.encoding["fill_value"] = -1
    ds["weather"].attrs = {"units": data_var.attrs.units}
    ds["weather"].encoding.update(data_var.encoding.model_dump(exclude_none=True))
    template = xr.DataTree(ds)
    tmp_store = primary_store.root.parent / "work.zarr"
    template_utils.write_metadata(template, tmp_store)
    template_utils.write_metadata(template, primary_store, mode="w-")
    job = AnalysisJob(
        tmp_store=tmp_store,
        template_ds=template,
        data_vars=[data_var],
        append_dim="time",
        region=slice(4, 8),
        reformat_job_name="test",
        skip_at=times[3] if skip_step else None,
    )

    job.process(primary_store, [])
    job = job.model_copy(
        update={"fail_at": times[2 if skip_step else 3], "published_through": times[-1]}
    )
    job.process(primary_store, [])

    with xr.open_zarr(primary_store, chunks=None) as stored:
        np.testing.assert_allclose(stored["weather"].isel(time=4), 1.0 / 3600)


def test_fresh_first_rate_fills_a_published_gap_when_the_reset_step_download_fails(
    primary_store: ObservedStore,
) -> None:
    job = make_forecast_job(primary_store, deaccumulate=True)
    first_pass = job.model_copy(
        update={"published_through": None, "read_failures": frozenset({(1, 0)})}
    )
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
            "published_through": _INIT_TIMES[0],
            "download_failures": frozenset({_DOWNLOAD_FAILURE}),
            "read_failures": frozenset({_READ_FAILURE}),
        }
    )
    primary_store.requested_keys.clear()
    job.process(primary_store, [])

    assert not any(key.startswith("weather/c/") for key in primary_store.requested_keys)
    np.testing.assert_array_equal(read_field(primary_store, _DOWNLOAD_FAILURE), np.nan)
    np.testing.assert_array_equal(read_field(primary_store, _READ_FAILURE), np.nan)


@pytest.mark.parametrize("fallback", [False, True], ids=["one-source", "both-mirrors"])
def test_absent_source_writes_fill_without_reading_stored_chunks(
    primary_store: ObservedStore, monkeypatch: pytest.MonkeyPatch, fallback: bool
) -> None:
    job = make_forecast_job(primary_store, deaccumulate=True)
    dependent_field = (_DOWNLOAD_FAILURE[0] + 1, _DOWNLOAD_FAILURE[1])
    job.process(primary_store, [])
    assert np.isfinite(read_field(primary_store, _DOWNLOAD_FAILURE)).all()
    assert np.isfinite(read_field(primary_store, dependent_field)).all()
    if fallback:
        job.fallback_failures[_DOWNLOAD_FAILURE] = (
            FileNotFoundError("S3 missing"),
            FileNotFoundError("GCS missing"),
        )
    else:
        download = type(job).download_file

        def missing_download(self: ForecastJob, coord: ForecastCoord) -> Path:
            if coord.field == _DOWNLOAD_FAILURE:
                raise FileNotFoundError(coord.get_url())
            return download(self, coord)

        monkeypatch.setattr(type(job), "download_file", missing_download)

    primary_store.requested_keys.clear()
    job.process(primary_store, [])

    assert not primary_store.requested_keys
    np.testing.assert_array_equal(read_field(primary_store, _DOWNLOAD_FAILURE), np.nan)
    np.testing.assert_array_equal(read_field(primary_store, dependent_field), np.nan)


def test_recent_mirror_404_after_s3_503_restores_data_and_still_logs_at_info(
    primary_store: ObservedStore,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setitem(
        globals(),
        "_INIT_TIMES",
        pd.date_range(end=pd.Timestamp.now().floor("6h"), periods=2, freq="6h"),
    )
    job = make_forecast_job(primary_store)
    job.process(primary_store, [])
    previous = read_field(primary_store, _DOWNLOAD_FAILURE)
    job.fallback_failures[_DOWNLOAD_FAILURE] = (
        GenericError("Server returned non-2xx status code: 503 Service Unavailable"),
        FileNotFoundError("GCS mirror is missing the file"),
    )

    with caplog.at_level(logging.INFO, logger=materialized_region_job.__name__):
        job.process(primary_store, [])

    np.testing.assert_array_equal(
        read_field(primary_store, _DOWNLOAD_FAILURE), previous
    )
    (failure,) = [
        record
        for record in caplog.records
        if "GCS mirror is missing" in record.getMessage() or record.exc_info is not None
    ]
    assert failure.levelno == logging.INFO
    assert failure.exc_info is None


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


def test_preserving_job_rejects_non_trailing_spatial_dims_on_a_clean_pass(
    primary_store: ObservedStore,
) -> None:
    job = make_forecast_job(primary_store)
    transposed = job.template_ds.to_dataset().transpose(
        "longitude", "init_time", "lead_time", "ensemble_member"
    )
    job = job.model_copy(update={"template_ds": xr.DataTree(transposed)})

    with pytest.raises(AssertionError):
        job.process(primary_store, [])


def test_preserving_job_rejects_spatial_source_labels_on_a_clean_pass(
    primary_store: ObservedStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = make_forecast_job(primary_store)
    original_out_loc = ForecastCoord.out_loc

    def locate_without_a_full_spatial_field(
        coord: ForecastCoord,
    ) -> Mapping[Dim, CoordinateValue]:
        return {**original_out_loc(coord), "longitude": 0}

    monkeypatch.setattr(ForecastCoord, "out_loc", locate_without_a_full_spatial_field)

    with pytest.raises(AssertionError):
        job.process(primary_store, [])
