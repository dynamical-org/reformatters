import os
import time
from collections.abc import Iterator, Sequence
from datetime import timedelta

import numpy as np
import obstore
import pandas as pd
import pytest
import xarray as xr
from typer.testing import CliRunner
from zarr.storage import ObjectStore

from reformatters.__main__ import DYNAMICAL_DATASETS, app
from reformatters.common import validation
from reformatters.google.pardig.nrt_analysis_virtual import region_job
from reformatters.google.pardig.nrt_analysis_virtual.dynamical_dataset import (
    GooglePardigNrtAnalysisVirtualDataset,
)

_SOURCE_ROOT = "NRT/zarr/2026_to_present"
_LOCATION_PREFIX = f"https://storage.googleapis.com/pardig_1/{_SOURCE_ROOT}/"
_VARIABLE = "precipitation_rate_surface"


def _source_key(label: pd.Timestamp) -> str:
    return f"{label:%Y%m%dT%H%M%S}/predictions.zarr/precipitation/c/0/0"


@pytest.fixture
def local_dataset() -> GooglePardigNrtAnalysisVirtualDataset:
    return next(
        dataset
        for dataset in DYNAMICAL_DATASETS
        if isinstance(dataset, GooglePardigNrtAnalysisVirtualDataset)
    )


@pytest.fixture
def source_objects(monkeypatch: pytest.MonkeyPatch) -> obstore.store.MemoryStore:
    store = obstore.store.MemoryStore()
    monkeypatch.setattr(region_job, "gcs_store", lambda _url: store)
    return store


@pytest.mark.slow
@pytest.mark.skipif(
    os.environ.get("PARDIG_SOURCE_TESTS") != "1",
    reason="Set PARDIG_SOURCE_TESTS=1 to read four public NRT maps",
)
def test_backfill_reopens_first_and_recent_nrt_maps_with_source_labels_and_rates(
    local_dataset: GooglePardigNrtAnalysisVirtualDataset,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    labels = pd.DatetimeIndex(
        ["2026-01-01T00:00", "2026-01-01T00:15", "2026-12-08T16:15", "2026-12-08T16:30"]
    )
    filters = [
        arg for label in labels for arg in ("--filter-contains", label.isoformat())
    ]
    real_list = obstore.list
    listed = 0

    def bounded_list(
        store: obstore.store.ObjectStore,
        prefix: str | None = None,
        *,
        offset: str | None = None,
        chunk_size: int = 50,
    ) -> Iterator[Sequence[obstore.ObjectMeta]]:
        nonlocal listed
        for batch in real_list(store, prefix, offset=offset, chunk_size=chunk_size):
            listed += len(batch)
            assert listed <= 2_000, "Sparse backfill scanned unrequested months"
            yield batch

    with monkeypatch.context() as patch:
        patch.setattr(obstore, "list", bounded_list)
        result = CliRunner().invoke(
            app,
            [local_dataset.dataset_id, "backfill-local", "2026-12-08T16:45", *filters],
            catch_exceptions=False,
        )
    assert result.exit_code == 0, result.output

    with xr.open_zarr(
        local_dataset.store_factory.primary_store(), chunks=None
    ) as published:
        np.testing.assert_array_equal(
            published.time.values, pd.date_range(labels[0], labels[-1], freq="15min")
        )
        rate = published[_VARIABLE]
        assert rate.attrs["units"] == "kg m-2 s-1"
        assert (
            rate.coords["spatial_ref"].attrs["grid_mapping_name"]
            == "latitude_longitude"
        )
        for label in labels:
            store = ObjectStore(
                obstore.store.GCSStore(
                    bucket="pardig_1",
                    prefix=f"{_SOURCE_ROOT}/{label:%Y%m%dT%H%M%S}/predictions.zarr",
                    skip_signature=True,
                )
            )
            with xr.open_zarr(store, chunks=None) as original:
                assert pd.Timestamp(original.time.values) == label
                np.testing.assert_array_equal(published.latitude, original.latitude)
                np.testing.assert_allclose(
                    published.longitude,
                    original.longitude,
                    rtol=0,
                    atol=0 if label.month == 12 else 6e-14,
                )
                expected = original.precipitation.values / np.float32(3.6)
                assert np.any(expected == 0)
                assert np.any(expected > 0)
                np.testing.assert_array_equal(rate.sel(time=label), expected)
        assert np.isnan(rate.isel(time=2, latitude=0, longitude=0).item())


def test_update_keeps_polling_after_out_of_order_arrival_and_repairs_gap_after_next_fire(
    local_dataset: GooglePardigNrtAnalysisVirtualDataset,
    source_objects: obstore.store.MemoryStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    labels = pd.date_range("2026-01-01", "2026-01-01T10:30", freq="15min")
    # The first Jan 1 fire at 05:47 selects time through 04:30. Its successor
    # selects through 10:30. The gap is interior once the next map arrives.
    gap = pd.Timestamp("2026-01-01T04:00")
    for label in labels[labels < gap]:
        obstore.put(source_objects, _source_key(label), b"sample")
    runner = CliRunner()
    result = runner.invoke(
        app,
        [local_dataset.dataset_id, "backfill-local", gap.isoformat()],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output

    clock = pd.Timestamp("2026-01-01T05:47:00Z")
    monkeypatch.setattr(
        pd.Timestamp,
        "now",
        classmethod(lambda _cls, tz=None: clock.tz_convert(tz)),
    )
    repo, _ = local_dataset.store_factory.icechunk_primary_and_replica_repos()

    def locations() -> set[str]:
        return set(repo.readonly_session("main").all_virtual_chunk_locations())

    def ancestry() -> int:
        return len(list(repo.ancestry(branch="main")))

    sleep_count = 0
    recorded_ancestry: list[int] = []
    late_frame = pd.Timestamp("2026-01-01T04:15")
    newest = pd.Timestamp("2026-01-01T04:30")
    obstore.put(source_objects, _source_key(gap), b"")
    obstore.put(source_objects, _source_key(newest), b"sample")

    def next_poll(seconds: float) -> None:
        nonlocal clock, sleep_count
        assert 0 <= seconds <= 1
        sleep_count += 1
        clock = (
            pd.Timestamp("2026-01-01T11:47:58Z")
            if sleep_count == 1
            else clock + timedelta(seconds=1)
        )
        recorded_ancestry.append(ancestry())
        if sleep_count == 2:
            obstore.put(source_objects, _source_key(late_frame), b"sample")

    monkeypatch.setattr(time, "sleep", next_poll)
    result = runner.invoke(app, [local_dataset.dataset_id, "update", "first-fire"])
    assert result.exit_code == 20
    assert isinstance(result.exception, SystemExit)
    first_snapshot_count = recorded_ancestry[0]
    assert recorded_ancestry == [
        first_snapshot_count,
        first_snapshot_count,
        first_snapshot_count + 1,
    ]
    assert {
        f"{_LOCATION_PREFIX}{_source_key(label)}" for label in (late_frame, newest)
    } <= locations()
    assert f"{_LOCATION_PREFIX}{_source_key(gap)}" not in locations()
    with xr.open_zarr(repo.readonly_session("main").store, chunks=None) as partial:
        assert partial.time.values[-1] == np.datetime64("2026-01-01T04:30")
        assert np.isnan(
            partial[_VARIABLE].sel(time=gap).isel(latitude=0, longitude=0).item()
        )

    for label in labels[labels >= gap]:
        obstore.put(source_objects, _source_key(label), b"sample")
    result = runner.invoke(
        app, [local_dataset.dataset_id, "update", "successor"], catch_exceptions=False
    )
    assert result.exit_code == 0, result.output
    assert locations() == {
        f"{_LOCATION_PREFIX}{_source_key(label)}" for label in labels
    }
    completed_ancestry = ancestry()
    result = runner.invoke(
        app,
        [local_dataset.dataset_id, "update", "successor-repeat"],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    assert ancestry() == completed_ancestry

    clock = pd.Timestamp("2026-01-01T18:27:59Z")
    result = runner.invoke(
        app, [local_dataset.dataset_id, "validate", "local"], catch_exceptions=False
    )
    assert result.exit_code == 0, result.output
    clock += timedelta(seconds=1)
    with pytest.raises(validation.OperationalValidationError):
        runner.invoke(
            app, [local_dataset.dataset_id, "validate", "local"], catch_exceptions=False
        )


def test_update_recovers_a_stale_store_and_stops_at_each_batch_boundary(
    local_dataset: GooglePardigNrtAnalysisVirtualDataset,
    source_objects: obstore.store.MemoryStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (cron,) = local_dataset.operational_kubernetes_resources("test")
    spec = cron.as_kubernetes_object()["spec"]
    assert spec["suspend"]
    assert spec["concurrencyPolicy"] == "Allow"
    job = spec["jobTemplate"]["spec"]
    assert job["activeDeadlineSeconds"] == 22_066
    assert job["template"]["spec"]["activeDeadlineSeconds"] == 22_066

    labels = pd.date_range("2026-01-01", "2026-01-02T22:45", freq="15min")
    old_gap = pd.Timestamp("2026-01-01T00:30")
    for label in labels:
        if label != old_gap:
            obstore.put(source_objects, _source_key(label), b"sample")

    runner = CliRunner()
    result = runner.invoke(
        app,
        [local_dataset.dataset_id, "backfill-local", "2026-01-01T00:15"],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    repo, _ = local_dataset.store_factory.icechunk_primary_and_replica_repos()

    clock = pd.Timestamp("2026-01-02T05:47:00Z")

    def reach_first_cutoff(_seconds: float) -> None:
        nonlocal clock
        assert clock == pd.Timestamp("2026-01-02T05:47:00Z")
        clock = pd.Timestamp("2026-01-02T11:48:00Z")

    monkeypatch.setattr(time, "sleep", reach_first_cutoff)
    monkeypatch.setattr(
        pd.Timestamp,
        "now",
        classmethod(lambda _cls, tz=None: clock.tz_convert(tz)),
    )
    for hour in (5, 11, 17, 23):
        clock = max(clock, pd.Timestamp(f"2026-01-02T{hour:02}:47:00Z"))
        result = runner.invoke(
            app,
            [local_dataset.dataset_id, "update", f"fire-{hour}"],
            catch_exceptions=False,
        )
        assert result.exit_code == 0, result.output
        last = clock.tz_convert(None).replace(hour=hour - 1, minute=30)
        session = repo.readonly_session("main")
        assert set(session.all_virtual_chunk_locations()) == {
            f"{_LOCATION_PREFIX}{_source_key(label)}"
            for label in labels[(labels <= last) & (labels != old_gap)]
        }
        if hour == 5:
            # Catch-up has advanced the edge. The late map is outside the next repair window.
            obstore.put(source_objects, _source_key(old_gap), b"sample")
            result = runner.invoke(
                app,
                [local_dataset.dataset_id, "validate", "local"],
                catch_exceptions=False,
            )
            assert result.exit_code == 0, result.output

    result = runner.invoke(
        app,
        [
            local_dataset.dataset_id,
            "backfill-local",
            "2026-01-02T22:45",
            "--filter-contains",
            old_gap.isoformat(),
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    assert set(repo.readonly_session("main").all_virtual_chunk_locations()) == {
        f"{_LOCATION_PREFIX}{_source_key(label)}" for label in labels[:-1]
    }
