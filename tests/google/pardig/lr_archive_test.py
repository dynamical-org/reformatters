from contextlib import nullcontext

import icechunk
import pandas as pd
import pytest
import xarray as xr

from reformatters.common import validation
from reformatters.google.pardig.lr_archive import (
    CheckLrArchiveCoverage,
    lr_archive_times,
)


def test_lr_time_axis_keeps_an_exclusive_end_and_stops_at_the_last_source_step() -> (
    None
):
    first_hour = lr_archive_times("1998-12-31T19:00:00-06:00")
    assert first_hour.equals(pd.date_range("1999-01-01", periods=4, freq="15min"))
    assert lr_archive_times("1999-01-01T00:00:00Z").empty

    full_archive = lr_archive_times("2025-01-01")
    assert full_archive.equals(
        pd.date_range("1999-01-01", periods=876_576, freq="15min")
    )


@pytest.mark.parametrize(
    ("count", "duplicate", "valid"),
    [
        pytest.param(876_576, False, True, id="full-record"),
        pytest.param(876_575, False, False, id="missing-final-step"),
        pytest.param(876_577, False, False, id="past-record-end"),
        pytest.param(876_576, True, False, id="missing-interior-step-with-same-extent"),
    ],
)
def test_lr_validation_detects_missing_and_out_of_record_times(
    count: int, duplicate: bool, valid: bool
) -> None:
    times = pd.date_range("1999-01-01", periods=count, freq="15min").to_numpy(copy=True)
    if duplicate:
        times[1] = times[0]

    repo = icechunk.Repository.create(icechunk.in_memory_storage())
    session = repo.writable_session("main")
    xr.Dataset(coords={"time": times}).to_zarr(session.store, consolidated=False)
    session.commit("Write archive time coordinate")

    with (
        nullcontext() if valid else pytest.raises(validation.OperationalValidationError)
    ):
        validation.validate_dataset(
            [CheckLrArchiveCoverage()],
            store=repo.readonly_session("main").store,
            append_dim="time",
            dataset_id="google-pardig-lr-analysis",
        )
