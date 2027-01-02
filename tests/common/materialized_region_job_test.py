import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from reformatters.common.config_models import (
    BaseInternalAttrs,
    DataVar,
    DataVarAttrs,
    Encoding,
)
from reformatters.common.materialized_region_job import MaterializedRegionJob
from reformatters.common.region_job import SourceFileCoord, SourceFileStatus
from reformatters.common.types import ArrayND, Dim, Timestamp

_TIMES = pd.date_range("2025-01-01", periods=3, freq="h")
_LAT_SIZE = 4
_LON_SIZE = 5
_DATA_VAR = DataVar(
    name="temperature_2m",
    encoding=Encoding(
        dtype="float32",
        fill_value=np.nan,
        chunks=(1, _LAT_SIZE, _LON_SIZE),
        shards=None,
    ),
    attrs=DataVarAttrs(
        units="K",
        long_name="2 metre temperature",
        short_name="2t",
        step_type="instant",
    ),
    internal_attrs=BaseInternalAttrs(keep_mantissa_bits=7),
)


class _ScalarCoord(SourceFileCoord):
    time: Timestamp

    def get_url(self) -> str:
        return f"https://example.com/{self.time:%Y%m%d%H}"


class _SliceCoord(SourceFileCoord[slice]):
    start: Timestamp
    end: Timestamp

    def get_url(self) -> str:
        return f"https://example.com/{self.start:%Y%m%d%H}"

    def out_loc(self) -> Mapping[Dim, slice]:
        return {"time": slice(self.start, self.end)}


class _RegionJob(
    MaterializedRegionJob[DataVar[BaseInternalAttrs], SourceFileCoord[Any]]
):
    pass


def _make_output_array() -> xr.DataArray:
    return xr.DataArray(
        np.full((len(_TIMES), _LAT_SIZE, _LON_SIZE), np.nan, dtype=np.float32),
        dims=("time", "latitude", "longitude"),
        coords={"time": _TIMES},
        name=_DATA_VAR.name,
    )


def _make_job(out: xr.DataArray) -> _RegionJob:
    return _RegionJob(
        tmp_store=Path("unused"),
        template_ds=xr.DataTree(
            out.to_dataset().assign_attrs(dataset_id="test-dataset")
        ),
        data_vars=[_DATA_VAR],
        append_dim="time",
        region=slice(0, len(_TIMES)),
        reformat_job_name="test-job",
    )


def _read_into_data_array(
    monkeypatch: pytest.MonkeyPatch,
    coords: Sequence[SourceFileCoord[Any]],
    reads: Sequence[ArrayND[np.generic] | Exception],
    *,
    raise_source_errors: bool,
) -> tuple[xr.DataArray, list[SourceFileCoord[Any]]]:
    """Read `coords` into an all-NaN array, where reading `coords[i]` gives `reads[i]`."""
    out = _make_output_array()
    job = _make_job(out)

    def read_data(
        _self: _RegionJob, coord: SourceFileCoord[Any], _data_var: object
    ) -> ArrayND[np.generic]:
        result = reads[coords.index(coord)]
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(_RegionJob, "read_data", read_data)
    monkeypatch.setattr(_RegionJob, "raise_source_errors", raise_source_errors)
    return out, job._read_into_data_array(out, _DATA_VAR, coords)


@pytest.mark.parametrize("raise_source_errors", [False, True])
@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((_LAT_SIZE - 1, _LON_SIZE), id="wrong-size"),
        pytest.param((1, _LON_SIZE), id="length-1-dimension"),
        pytest.param((_LON_SIZE,), id="missing-dimension"),
    ],
)
def test_read_data_shape_mismatch_fails_the_job(
    monkeypatch: pytest.MonkeyPatch,
    shape: tuple[int, ...],
    raise_source_errors: bool,
) -> None:
    with pytest.raises(AssertionError) as error:
        _read_into_data_array(
            monkeypatch,
            [_ScalarCoord(time=_TIMES[1], downloaded_path=Path("data/01.grib2"))],
            [np.ones(shape, dtype=np.float32)],
            raise_source_errors=raise_source_errors,
        )

    message = str(error.value)
    assert "test-dataset" in message
    assert "temperature_2m" in message
    assert str(shape) in message
    assert str((_LAT_SIZE, _LON_SIZE)) in message
    assert re.search(r"2025-01-01[T ]01", message)
    assert str(Path("data/01.grib2")) in message


@pytest.mark.parametrize("raise_source_errors", [False, True])
def test_read_data_shape_mismatch_along_a_label_slice_fails_the_job(
    monkeypatch: pytest.MonkeyPatch, raise_source_errors: bool
) -> None:
    with pytest.raises(AssertionError) as error:
        _read_into_data_array(
            monkeypatch,
            [_SliceCoord(start=_TIMES[0], end=_TIMES[1])],
            [np.ones((1, _LAT_SIZE, _LON_SIZE), dtype=np.float32)],
            raise_source_errors=raise_source_errors,
        )

    message = str(error.value)
    assert str((1, _LAT_SIZE, _LON_SIZE)) in message
    assert str((2, _LAT_SIZE, _LON_SIZE)) in message


@pytest.mark.parametrize("raise_source_errors", [False, True])
def test_failed_assignment_of_a_matching_shape_fails_the_job(
    monkeypatch: pytest.MonkeyPatch, raise_source_errors: bool
) -> None:
    with pytest.raises(ValueError):  # noqa: PT011
        _read_into_data_array(
            monkeypatch,
            [_ScalarCoord(time=_TIMES[0])],
            [np.full((_LAT_SIZE, _LON_SIZE), "not a number")],
            raise_source_errors=raise_source_errors,
        )


@pytest.mark.parametrize("raise_source_errors", [False, True])
def test_out_loc_outside_the_region_fails_the_job(
    monkeypatch: pytest.MonkeyPatch, raise_source_errors: bool
) -> None:
    with pytest.raises(KeyError):
        _read_into_data_array(
            monkeypatch,
            [_ScalarCoord(time=pd.Timestamp("2030-01-01"))],
            [np.ones((_LAT_SIZE, _LON_SIZE), dtype=np.float32)],
            raise_source_errors=raise_source_errors,
        )


def test_read_data_exception_leaves_nan_when_source_errors_are_tolerated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out, coords = _read_into_data_array(
        monkeypatch,
        [_ScalarCoord(time=_TIMES[0]), _SliceCoord(start=_TIMES[1], end=_TIMES[2])],
        [
            ValueError("corrupt file"),
            np.ones((2, _LAT_SIZE, _LON_SIZE), dtype=np.float32),
        ],
        raise_source_errors=False,
    )

    assert [c.status for c in coords] == [
        SourceFileStatus.ReadFailed,
        SourceFileStatus.Succeeded,
    ]
    assert np.isnan(out.values[0]).all()
    assert (out.values[1:] == 1).all()


def test_read_data_exception_fails_the_job_when_source_errors_raise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="corrupt file"):
        _read_into_data_array(
            monkeypatch,
            [_ScalarCoord(time=_TIMES[0])],
            [ValueError("corrupt file")],
            raise_source_errors=True,
        )


@pytest.mark.parametrize("returned", [None, "01.grib2"])
def test_download_file_not_returning_a_path_fails_the_job(
    monkeypatch: pytest.MonkeyPatch, returned: str | None
) -> None:
    monkeypatch.setattr(_RegionJob, "raise_source_errors", False)
    monkeypatch.setattr(_RegionJob, "download_file", lambda _self, _coord: returned)

    with pytest.raises(AssertionError, match="download_file"):
        _make_job(_make_output_array())._download_processing_group(
            [_ScalarCoord(time=_TIMES[0])], [_DATA_VAR.name]
        )
