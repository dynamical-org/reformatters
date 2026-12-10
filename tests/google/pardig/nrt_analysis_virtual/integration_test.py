import os
import time
from collections.abc import Iterable, Iterator, Sequence
from datetime import timedelta
from pathlib import Path

import icechunk
import numpy as np
import obstore
import pandas as pd
import pytest
import xarray as xr
import zarr
from typer.testing import CliRunner
from zarr.abc.store import ByteRequest
from zarr.core.buffer import Buffer, BufferPrototype
from zarr.storage import ObjectStore

from reformatters.__main__ import DYNAMICAL_DATASETS, app
from reformatters.common import kubernetes, storage
from reformatters.common.config import Config, Env
from reformatters.common.storage import StorageConfig
from reformatters.google.pardig.lr_analysis_virtual.template_config import (
    GooglePardigLrAnalysisVirtualTemplateConfig,
)
from reformatters.google.pardig.nrt_analysis_virtual import region_job
from reformatters.google.pardig.nrt_analysis_virtual.dynamical_dataset import (
    GooglePardigNrtAnalysisVirtualDataset,
)

_SOURCE_ROOT = "NRT/zarr/2026_to_present"
_LOCATION_PREFIX = f"https://storage.googleapis.com/pardig_1/{_SOURCE_ROOT}/"
_VARIABLE = "precipitation_rate_surface"


def _source_key(label: pd.Timestamp) -> str:
    return f"{label:%Y%m%dT%H%M%S}/predictions.zarr/precipitation/c/0/0"


def _put_frame(
    store: obstore.store.MemoryStore,
    label: pd.Timestamp,
    longitudes: np.ndarray | None = None,
    *,
    latitudes: np.ndarray | None = None,
) -> None:
    if latitudes is None:
        latitudes = np.linspace(-90, 90, 1801)
    if longitudes is None:
        longitudes = np.linspace(0, 359.9, 3600)
    obstore.put(store, _source_key(label), b"sample")
    for axis, values in (("latitude", latitudes), ("longitude", longitudes)):
        zarr.create_array(
            ObjectStore(store),
            name=f"{label:%Y%m%dT%H%M%S}/predictions.zarr/{axis}",
            data=values,
            chunks=values.shape,
            zarr_format=3,
            overwrite=True,
        )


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
def test_backfill_reopens_nrt_maps_across_the_longitude_switch_with_source_rates(
    local_dataset: GooglePardigNrtAnalysisVirtualDataset,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    labels = pd.DatetimeIndex(
        ["2026-01-01T00:00", "2026-01-02T00:30", "2026-01-02T00:45", "2026-12-08T16:30"]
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
            assert listed <= 3_000, "Sparse backfill scanned unrequested months"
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
                    atol=0 if label < pd.Timestamp("2026-01-02T00:45") else 6e-14,
                )
                if label >= pd.Timestamp("2026-01-02T00:45"):
                    assert not np.array_equal(published.longitude, original.longitude)
                expected = original.precipitation.values / np.float32(3.6)
                assert np.any(expected == 0)
                assert np.any(expected > 0)
                np.testing.assert_array_equal(rate.sel(time=label), expected)
        assert np.isnan(rate.isel(time=2, latitude=0, longitude=0).item())


def test_backfill_preserves_exact_lr_longitude_alignment_across_both_nrt_eras(
    local_dataset: GooglePardigNrtAnalysisVirtualDataset,
    source_objects: obstore.store.MemoryStore,
) -> None:
    before = pd.Timestamp("2026-01-02T00:30")
    after = pd.Timestamp("2026-01-02T00:45")
    _put_frame(source_objects, before)
    _put_frame(source_objects, after, np.arange(3600) * 0.1)
    result = CliRunner().invoke(
        app,
        [
            local_dataset.dataset_id,
            "backfill-local",
            "2026-01-02T01:00",
            "--filter-start",
            before.isoformat(),
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    repo, _ = local_dataset.store_factory.icechunk_primary_and_replica_repos()
    session = repo.readonly_session("main")
    assert set(session.all_virtual_chunk_locations()) == {
        f"{_LOCATION_PREFIX}{_source_key(label)}" for label in (before, after)
    }
    lr = GooglePardigLrAnalysisVirtualTemplateConfig().get_template(
        pd.Timestamp("1999-01-01T00:15")
    )
    with xr.open_zarr(session.store, chunks=None) as nrt:
        assert xr.align(lr.longitude, nrt.longitude, join="exact")[1].size == 3600


@pytest.mark.parametrize(
    "mismatch", ["longitude-shape", "longitude-order", "latitude-value"]
)
def test_update_rejects_a_changed_grid_on_the_first_available_frame(
    local_dataset: GooglePardigNrtAnalysisVirtualDataset,
    source_objects: obstore.store.MemoryStore,
    monkeypatch: pytest.MonkeyPatch,
    mismatch: str,
) -> None:
    latest = pd.Timestamp("2026-01-01T04:30")
    first = latest - pd.Timedelta(minutes=15)
    for label in pd.date_range("2026-01-01", first, freq="15min")[:-1]:
        _put_frame(source_objects, label)
    runner = CliRunner()
    result = runner.invoke(
        app,
        [local_dataset.dataset_id, "backfill-local", first.isoformat()],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    repo, _ = local_dataset.store_factory.icechunk_primary_and_replica_repos()
    before = repo.readonly_session("main").snapshot_id

    latitudes = np.linspace(-90, 90, 1801)
    longitudes = np.linspace(0, 359.9, 3600)
    if mismatch == "longitude-shape":
        longitudes = longitudes[:-1]
    elif mismatch == "longitude-order":
        longitudes = longitudes[::-1]
    else:
        latitudes[900] += 1e-10
    _put_frame(source_objects, first, longitudes, latitudes=latitudes)
    _put_frame(source_objects, latest)
    clock = pd.Timestamp("2026-01-01T05:47:00Z")

    def reach_cutoff(_seconds: float) -> None:
        nonlocal clock
        clock = pd.Timestamp("2026-01-01T11:48:00Z")

    monkeypatch.setattr(time, "sleep", reach_cutoff)
    monkeypatch.setattr(
        pd.Timestamp, "now", classmethod(lambda _cls, tz=None: clock.tz_convert(tz))
    )

    with pytest.raises(AssertionError):
        runner.invoke(
            app,
            [local_dataset.dataset_id, "update", "changed-grid"],
            catch_exceptions=False,
        )
    assert repo.readonly_session("main").snapshot_id == before


def test_update_publishes_a_later_frame_with_shifted_longitude_in_the_same_run(
    local_dataset: GooglePardigNrtAnalysisVirtualDataset,
    source_objects: obstore.store.MemoryStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = pd.Timestamp("2026-01-01T04:15")
    later = pd.Timestamp("2026-01-01T04:30")
    for label in pd.date_range("2026-01-01", first, freq="15min")[:-1]:
        _put_frame(source_objects, label)
    runner = CliRunner()
    result = runner.invoke(
        app,
        [local_dataset.dataset_id, "backfill-local", first.isoformat()],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    repo, _ = local_dataset.store_factory.icechunk_primary_and_replica_repos()
    _put_frame(source_objects, first)
    clock = pd.Timestamp("2026-01-01T05:47:00Z")
    arrived = False

    def next_poll(_seconds: float) -> None:
        nonlocal clock, arrived
        assert not arrived
        assert f"{_LOCATION_PREFIX}{_source_key(first)}" in (
            repo.readonly_session("main").all_virtual_chunk_locations()
        )
        _put_frame(source_objects, later, np.linspace(0, 359.9, 3600) + 0.05)
        arrived = True
        clock += pd.Timedelta(seconds=1)

    monkeypatch.setattr(time, "sleep", next_poll)
    monkeypatch.setattr(
        pd.Timestamp, "now", classmethod(lambda _cls, tz=None: clock.tz_convert(tz))
    )
    result = runner.invoke(
        app, [local_dataset.dataset_id, "update", "later-frame"], catch_exceptions=False
    )
    assert result.exit_code == 0, result.output
    assert f"{_LOCATION_PREFIX}{_source_key(later)}" in (
        repo.readonly_session("main").all_virtual_chunk_locations()
    )


@pytest.mark.parametrize("axis", ["latitude", "longitude"])
@pytest.mark.parametrize(
    ("object_name", "first_poll"),
    [
        ("c/0", "absent"),
        ("zarr.json", "absent"),
        ("c/0", "empty"),
        ("zarr.json", "empty"),
        ("c/0", "missing-on-read"),
        ("c/0", "unreadable"),
    ],
)
def test_update_publishes_frame_in_same_fire_after_coordinates_become_readable(
    local_dataset: GooglePardigNrtAnalysisVirtualDataset,
    source_objects: obstore.store.MemoryStore,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    axis: str,
    object_name: str,
    first_poll: str,
) -> None:
    latest = pd.Timestamp("2026-01-01T04:30")
    for label in pd.date_range("2026-01-01", latest, freq="15min")[:-1]:
        _put_frame(source_objects, label)
    runner = CliRunner()
    result = runner.invoke(
        app,
        [local_dataset.dataset_id, "backfill-local", latest.isoformat()],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    repo, _ = local_dataset.store_factory.icechunk_primary_and_replica_repos()
    before = repo.readonly_session("main").snapshot_id

    _put_frame(source_objects, latest)
    coordinate_path = f"{latest:%Y%m%dT%H%M%S}/predictions.zarr/{axis}"
    key = f"{coordinate_path}/{object_name}"
    payload = bytes(obstore.get(source_objects, key).bytes())
    if first_poll == "absent":
        obstore.delete(source_objects, key)
    elif first_poll == "empty":
        obstore.put(source_objects, key, b"")
    elif first_poll == "unreadable":
        obstore.put(source_objects, key, b"truncated")

    clock = pd.Timestamp("2026-01-01T05:47:00Z")
    recovered = False
    coordinate_reads: list[str] = []
    original_get = ObjectStore.get

    async def get(
        store: ObjectStore[obstore.store.ObjectStore],
        path: str,
        prototype: BufferPrototype,
        byte_range: ByteRequest | None = None,
    ) -> Buffer | None:
        if path.startswith(f"{coordinate_path}/"):
            coordinate_reads.append(path)
        if path == key and first_poll == "missing-on-read" and not recovered:
            return None
        return await original_get(store, path, prototype, byte_range)

    def next_poll(_seconds: float) -> None:
        nonlocal clock, recovered
        assert not recovered
        assert repo.readonly_session("main").snapshot_id == before
        if first_poll in {"absent", "empty"}:
            assert not coordinate_reads
        obstore.put(source_objects, key, payload)
        recovered = True
        clock += pd.Timedelta(seconds=1)

    monkeypatch.setattr(ObjectStore, "get", get)
    monkeypatch.setattr(time, "sleep", next_poll)
    monkeypatch.setattr(
        pd.Timestamp, "now", classmethod(lambda _cls, tz=None: clock.tz_convert(tz))
    )
    result = runner.invoke(
        app,
        [local_dataset.dataset_id, "update", "late-coordinate"],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    assert recovered
    assert not any(
        record.exc_info and isinstance(record.exc_info[1], AssertionError)
        for record in caplog.records
    )
    assert (
        f"{_LOCATION_PREFIX}{_source_key(latest)}"
        in repo.readonly_session("main").all_virtual_chunk_locations()
    )


def test_sparse_backfill_bounds_each_days_listing_even_with_an_interior_gap(
    local_dataset: GooglePardigNrtAnalysisVirtualDataset,
    source_objects: obstore.store.MemoryStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first, missing, last, later = map(
        pd.Timestamp,
        [
            "2026-01-01T10:00",
            "2026-01-01T10:15",
            "2026-01-01T10:30",
            "2026-01-03T11:15",
        ],
    )
    for label in (first, last, later):
        _put_frame(source_objects, label)
    cutoff_key = f"{last:%Y%m%dT%H%M%S}/predictions.zarr/success"
    later_decoy = last + pd.Timedelta(minutes=15)
    for label in (missing, last, later_decoy, later):
        obstore.put(
            source_objects, f"{label:%Y%m%dT%H%M%S}/predictions.zarr/success", b""
        )

    real_list = obstore.list
    offsets: list[str | None] = []
    pages: list[int] = []
    last_seen: list[str | None] = []

    def visit(page: Sequence[obstore.ObjectMeta]) -> Iterator[obstore.ObjectMeta]:
        for entry in page:
            last_seen[-1] = entry["path"]
            yield entry

    def paged_list(
        store: obstore.store.ObjectStore,
        prefix: str | None = None,
        *,
        offset: str | None = None,
        chunk_size: int = 1000,
    ) -> Iterator[Iterable[obstore.ObjectMeta]]:
        offsets.append(offset)
        pages.append(0)
        last_seen.append(None)
        for page in real_list(
            store, prefix, offset=offset, chunk_size=min(6, chunk_size)
        ):
            pages[-1] += 1
            yield visit(page)

    filters = [
        arg
        for label in (first, missing, last, later)
        for arg in ("--filter-contains", label.isoformat())
    ]
    with monkeypatch.context() as patch:
        patch.setattr(obstore, "list", paged_list)
        result = CliRunner().invoke(
            app,
            [local_dataset.dataset_id, "backfill-local", "2026-01-03T11:30", *filters],
            catch_exceptions=False,
        )
    assert result.exit_code == 0, result.output
    assert offsets == ["20260101T100000", "20260103T111500"]
    assert pages == [3, 1]
    assert last_seen == [cutoff_key, _source_key(later)]
    repo, _ = local_dataset.store_factory.icechunk_primary_and_replica_repos()
    assert set(repo.readonly_session("main").all_virtual_chunk_locations()) == {
        f"{_LOCATION_PREFIX}{_source_key(label)}" for label in (first, last, later)
    }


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
        _put_frame(source_objects, label)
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
    _put_frame(source_objects, newest)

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
            _put_frame(source_objects, late_frame)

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
        _put_frame(source_objects, label)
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


def test_update_stops_at_each_batch_boundary_and_old_gaps_require_backfill(
    local_dataset: GooglePardigNrtAnalysisVirtualDataset,
    source_objects: obstore.store.MemoryStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (cron,) = local_dataset.operational_kubernetes_resources("test")
    spec = cron.as_kubernetes_object()["spec"]
    assert spec["suspend"]
    assert spec["concurrencyPolicy"] == "Allow"
    labels = pd.date_range("2026-01-01", "2026-01-02T22:45", freq="15min")
    old_gap = pd.Timestamp("2026-01-01T04:30")
    for label in labels:
        _put_frame(source_objects, label)

    runner = CliRunner()
    result = runner.invoke(
        app,
        [local_dataset.dataset_id, "backfill-local", old_gap.isoformat()],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    repo, _ = local_dataset.store_factory.icechunk_primary_and_replica_repos()

    def unexpected_wait(_seconds: float) -> None:
        pytest.fail("All in-window frames are available")

    monkeypatch.setattr(time, "sleep", unexpected_wait)
    monkeypatch.setattr(
        pd.Timestamp,
        "now",
        classmethod(lambda _cls, tz=None: clock.tz_convert(tz)),
    )
    for hour in (5, 11, 17, 23):
        clock = pd.Timestamp(f"2026-01-02T{hour:02}:47:00Z")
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


def test_complete_window_requests_one_materialized_update_after_its_last_reference(
    local_dataset: GooglePardigNrtAnalysisVirtualDataset,
    source_objects: obstore.store.MemoryStore,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    producer = local_dataset
    consumer = next(
        dataset
        for dataset in DYNAMICAL_DATASETS
        if dataset.dataset_id == "google-pardig-nrt-analysis"
    )
    (source_cron,) = producer.operational_kubernetes_resources("test")
    (target_cron,) = consumer.operational_kubernetes_resources("test")
    assert source_cron.as_kubernetes_object()["spec"]["suspend"]
    assert target_cron.as_kubernetes_object()["spec"]["suspend"]

    last = pd.Timestamp("2026-01-01T10:30")
    first = pd.Timestamp("2026-01-01T04:45")
    for label in pd.date_range("2026-01-01", first, freq="15min", inclusive="left"):
        _put_frame(source_objects, label)
    producer.backfill_local(first)
    for label in pd.date_range(first, last, freq="15min", inclusive="left"):
        _put_frame(source_objects, label)
    repo, _ = producer.store_factory.icechunk_primary_and_replica_repos()
    clock = pd.Timestamp("2026-01-01T12:46:00Z")
    submissions: list[tuple[str, str, str]] = []

    def submit(cronjob_name: str, job_name: str, *, kind: str) -> bool:
        assert f"{_LOCATION_PREFIX}{_source_key(last)}" in (
            repo.readonly_session("main").all_virtual_chunk_locations()
        )
        submissions.append((cronjob_name, job_name, kind))
        return True

    def next_poll(_seconds: float) -> None:
        nonlocal clock
        if clock.second != 0:
            pytest.fail("The completed batch should end polling")
        assert not submissions
        assert f"{_LOCATION_PREFIX}{_source_key(last)}" not in (
            repo.readonly_session("main").all_virtual_chunk_locations()
        )
        _put_frame(source_objects, last)
        clock += timedelta(seconds=1)

    def local_storage(path: str, _config: StorageConfig) -> icechunk.Storage:
        return icechunk.local_filesystem_storage(
            str(tmp_path / path.removeprefix("s3://dynamical-google-pardig/"))
        )

    monkeypatch.setattr(storage, "_get_icechunk_storage", local_storage)
    monkeypatch.setattr(Config, "env", Env.prod)
    monkeypatch.setenv("CRON_JOB_NAME", source_cron.name)
    monkeypatch.setattr(kubernetes, "create_job_from_cronjob", submit)
    monkeypatch.setattr(time, "sleep", next_poll)
    monkeypatch.setattr(
        pd.Timestamp, "now", classmethod(lambda _cls, tz=None: clock.tz_convert(tz))
    )
    runner = CliRunner()
    for job_name in ("complete-window", "already-complete-window"):
        result = runner.invoke(
            app, [producer.dataset_id, "update", job_name], catch_exceptions=False
        )
        assert result.exit_code == 0, result.output
    assert submissions == [
        (
            "google-pardig-nrt-analysis-update",
            "google-pardig-nrt-analysis-t202601011030z",
            "trigger",
        )
    ]
