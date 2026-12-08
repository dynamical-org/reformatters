import os
from typing import Any

import httpx
import numpy as np
import obstore
import pandas as pd
import pytest
import xarray as xr
from typer.testing import CliRunner
from zarr.storage import ObjectStore

from reformatters.__main__ import DYNAMICAL_DATASETS, app
from reformatters.common import validation
from reformatters.common.dynamical_dataset import DynamicalDataset

_DATASET_ID = "google-pardig-lr-analysis-virtual"
_SOURCE_ROOT = "LR/zarr/1999_to_2023/predictions.zarr"
_LIST_URL = "https://storage.googleapis.com/storage/v1/b/pardig_1/o"
_VARIABLE = "precipitation_rate_surface"


@pytest.fixture
def local_dataset() -> DynamicalDataset[Any, Any]:
    return next(d for d in DYNAMICAL_DATASETS if d.dataset_id == _DATASET_ID)


@pytest.mark.slow
@pytest.mark.skipif(
    os.environ.get("PARDIG_SOURCE_TESTS") != "1",
    reason="Set PARDIG_SOURCE_TESTS=1 to read four public LR map objects",
)
def test_backfill_preserves_the_lr_grid_and_every_step_of_boundary_chunks(
    local_dataset: DynamicalDataset[Any, Any],
) -> None:
    result = CliRunner().invoke(
        app,
        [
            _DATASET_ID,
            "backfill-local",
            "2024-01-02T00:00:00",
            "--filter-contains",
            "1999-01-01T00:45:00",
            "--filter-contains",
            "1999-01-01T01:00:00",
            "--filter-contains",
            "2023-12-31T22:30:00",
            "--filter-contains",
            "2023-12-31T23:45:00",
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output

    source = ObjectStore(
        obstore.store.GCSStore(
            bucket="pardig_1", prefix=_SOURCE_ROOT, skip_signature=True
        )
    )
    with (
        xr.open_zarr(source, chunks=None) as original,
        xr.open_zarr(
            local_dataset.store_factory.primary_store(), chunks=None
        ) as published,
    ):
        np.testing.assert_array_equal(
            published.time.values,
            pd.date_range("1999-01-01", periods=876_576, freq="15min").to_numpy(
                dtype="datetime64[ns]"
            ),
        )
        np.testing.assert_array_equal(
            published.latitude.values, original.latitude.values
        )
        np.testing.assert_array_equal(
            published.longitude.values, original.longitude.values
        )
        rate = published[_VARIABLE]
        assert rate.attrs["units"] == "kg m-2 s-1"
        assert rate.attrs["standard_name"] == "precipitation_flux"
        for start in (0, 4, 876_568, 876_572):
            window = slice(start, start + 4)
            expected = original.precipitation.isel(time=window).values / np.float32(3.6)
            actual = rate.isel(time=window).values
            assert np.any(expected > 0)
            assert np.any(expected == 0)
            np.testing.assert_array_equal(actual, expected)
        assert np.isnan(rate.isel(time=8, latitude=0, longitude=0).item())


def test_backfill_retries_listing_and_resumes_a_missing_chunk(
    local_dataset: DynamicalDataset[Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    first = f"{_SOURCE_ROOT}/precipitation/c/9/0/0"
    second = f"{_SOURCE_ROOT}/precipitation/c/10/0/0"
    requested: list[str] = []
    available = {first: 412}
    fail_once = True

    def get(
        _client: httpx.Client, url: str, *, params: dict[str, str]
    ) -> httpx.Response:
        nonlocal fail_once
        assert url == _LIST_URL
        request = httpx.Request("GET", url, params=params)
        lower = params["startOffset"]
        upper = params["endOffset"]
        requested.append(lower)
        if fail_once:
            fail_once = False
            return httpx.Response(503, request=request)
        if len(requested) == 2:
            return httpx.Response(200, request=request, json={"nextPageToken": "next"})
        if len(requested) == 3:
            assert params["pageToken"] == "next"
        return httpx.Response(
            200,
            request=request,
            json={
                "items": [
                    {"name": key, "size": str(size)}
                    for key, size in available.items()
                    if lower <= key < upper
                ]
            },
        )

    monkeypatch.setattr(httpx.Client, "get", get)
    args = [
        _DATASET_ID,
        "backfill-local",
        "1999-01-01T11:00:00",
        "--filter-contains",
        "1999-01-01T09:45:00",
        "--filter-contains",
        "1999-01-01T10:30:00",
    ]
    result = CliRunner().invoke(app, args, catch_exceptions=False)
    assert result.exit_code == 0, result.output

    repo, _ = local_dataset.store_factory.icechunk_primary_and_replica_repos()
    with xr.open_zarr(repo.readonly_session("main").store, chunks=None) as incomplete:
        assert np.isnan(
            incomplete[_VARIABLE].isel(time=43, latitude=0, longitude=0).item()
        )

    assert requested.count(first) >= 1
    assert requested.count(second) >= 1
    assert len(requested) == 4
    requested.clear()
    available[second] = 510
    result = CliRunner().invoke(app, args, catch_exceptions=False)
    assert result.exit_code == 0, result.output
    assert requested == [second]

    repo, _ = local_dataset.store_factory.icechunk_primary_and_replica_repos()
    locations = list(repo.readonly_session("main").all_virtual_chunk_locations())
    assert sorted(locations) == [
        f"https://storage.googleapis.com/pardig_1/{key}" for key in (second, first)
    ]


@pytest.mark.parametrize(
    ("end", "missing_final_ref", "valid"),
    [
        pytest.param("2024-01-01T00:00:00", False, True, id="complete"),
        pytest.param("2024-01-01T00:00:00", True, False, id="missing-final-ref"),
        pytest.param("2023-12-31T23:45:00", False, False, id="truncated-final-step"),
    ],
)
def test_validate_rejects_an_incomplete_static_archive(
    end: str, missing_final_ref: bool, valid: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    keys = [f"{_SOURCE_ROOT}/precipitation/c/219142/0/0"]
    if not missing_final_ref:
        keys.append(f"{_SOURCE_ROOT}/precipitation/c/219143/0/0")

    def get(
        _client: httpx.Client, url: str, *, params: dict[str, str]
    ) -> httpx.Response:
        assert url == _LIST_URL
        return httpx.Response(
            200,
            request=httpx.Request("GET", url, params=params),
            json={
                "items": [
                    {"name": key, "size": "420"}
                    for key in keys
                    if params["startOffset"] <= key < params["endOffset"]
                ]
            },
        )

    monkeypatch.setattr(httpx.Client, "get", get)
    runner = CliRunner()
    backfill = runner.invoke(
        app,
        [_DATASET_ID, "backfill-local", end, "--filter-start", "2023-12-31T22:00:00"],
        catch_exceptions=False,
    )
    assert backfill.exit_code == 0, backfill.output

    validate = [_DATASET_ID, "validate", "local"]
    if valid:
        result = runner.invoke(app, validate, catch_exceptions=False)
        assert result.exit_code == 0, result.output
    else:
        with pytest.raises(validation.OperationalValidationError):
            runner.invoke(app, validate, catch_exceptions=False)
