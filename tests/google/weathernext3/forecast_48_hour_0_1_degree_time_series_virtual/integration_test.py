import json
from base64 import b64encode
from collections import Counter
from functools import partial
from hashlib import md5
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import product
from pathlib import Path
from threading import Thread
from typing import NamedTuple

import httpx
import icechunk
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr
from zarr.codecs import BloscCodec, BytesCodec, Crc32cCodec, ShardingCodec
from zarr.core.metadata.v3 import ArrayV3Metadata
from zarr.core.sync import sync
from zarr.storage import MemoryStore

from reformatters.common import staging, template_utils, validation
from reformatters.common.kubernetes import ReformatCronJob
from reformatters.common.storage import DatasetFormat, StorageConfig
from reformatters.common.virtual_region_job import VirtualRef
from reformatters.deployments.aws_us_west_2 import CLUSTER_DYNAMICAL_DATASETS
from reformatters.google.weathernext3.forecast_48_hour_0_1_degree_time_series_virtual import (
    GoogleWeathernext3Forecast48Hour01DegreeTimeSeriesVirtualDataset,
)
from reformatters.google.weathernext3.forecast_48_hour_0_1_degree_time_series_virtual.region_job import (
    GoogleWeathernext3TimeSeriesRegionJob,
    GoogleWeathernext3TimeSeriesSourceFileCoord,
)
from reformatters.google.weathernext3.forecast_48_hour_0_1_degree_virtual.template_config import (
    GoogleWeathernext3Forecast48Hour01DegreeVirtualTemplateConfig,
)
from reformatters.google.weathernext_virtual import listing

DATASET_ID = "google-weathernext3-forecast-48-hour-0-1-degree"
GRID = "zarr/predictions.zarr/res_0p1"
STATS = ("mean", "p10", "p25", "p50", "p75", "p90")
CHUNKS = "https://wn.dynamical.org/chunks/"
SOURCES = (
    "temperature_2m",
    "mean_sea_level_pressure",
    "sea_surface_temperature",
    "u_component_of_wind_10m",
    "v_component_of_wind_10m",
    "u_component_of_wind_100m",
    "v_component_of_wind_100m",
    "dewpoint_temperature_2m",
    "wind_speed_10m",
    "wind_speed_100m",
    "total_cloud_cover",
    "low_cloud_cover",
    "medium_cloud_cover",
    "high_cloud_cover",
    "total_precipitation_1hr",
    "imerg_tp_1hr",
    "experimental_tp_1hr",
    "surface_solar_radiation_downwards_1hr",
    "total_sky_direct_solar_radiation_at_surface_1hr",
)


@pytest.fixture
def dataset(
    tmp_path: Path,
) -> GoogleWeathernext3Forecast48Hour01DegreeTimeSeriesVirtualDataset:
    return GoogleWeathernext3Forecast48Hour01DegreeTimeSeriesVirtualDataset(
        primary_storage_config=StorageConfig(
            base_path=str(tmp_path), format=DatasetFormat.ICECHUNK
        )
    )


class Inventory(NamedTuple):
    marker_status: list[int]
    marker_failures: dict[int, list[int | httpx.RequestError]]
    markers: Counter[int]
    listings: Counter[tuple[int, str, str | None]]
    missing: set[tuple[int, str, str | None]]


@pytest.fixture
def inventory(monkeypatch: pytest.MonkeyPatch) -> Inventory:
    marker_status = [200, 200, 404]
    marker_failures: dict[int, list[int | httpx.RequestError]] = {}
    listings: Counter[tuple[int, str, str | None]] = Counter()
    markers: Counter[int] = Counter()
    missing = {(17544, "temperature_2m_p90", "next")}
    checksum = b64encode(bytes(range(16))).decode()
    expected_arrays = {f"{source}_{stat}" for source, stat in product(SOURCES, STATS)}
    tiles = [f"0/{row}/{col}" for row, col in product(range(5), range(10))]

    def proxy(request: httpx.Request) -> httpx.Response:
        if request.method == "HEAD":
            hour = int(request.url.path.split("T")[-1][:2])
            assert str(request.url) == (
                f"{CHUNKS}zarr/sentinels/2026-01-01T{hour:02}/res_0p1/success"
            )
            markers[hour] += 1
            if failures := marker_failures.get(hour):
                failure = failures.pop(0)
                if isinstance(failure, httpx.RequestError):
                    raise failure
                return httpx.Response(failure)
            return httpx.Response(marker_status[hour])
        assert request.method == "GET"
        assert str(request.url.copy_with(query=None)) == listing.OBJECTS_LOCATION
        prefix = request.url.params["prefix"]
        _, array, _, slot, trailing = prefix.removeprefix(GRID).split("/")
        index = int(slot)
        assert not trailing
        assert array in expected_arrays
        assert marker_status[index - 17544] == 200
        page = request.url.params.get("pageToken")
        listings[index, array, page] += 1
        keys = tiles[:25] if page is None else tiles[25:]
        if (index, array, page) in missing:
            keys = keys[:-1]
        if index == 17544 and page is None:
            keys = [*keys, "1/0/0"]
        items = [
            {"name": prefix + key, "size": "123", "md5Hash": checksum} for key in keys
        ]
        return httpx.Response(
            200,
            json={"items": items} | ({"nextPageToken": "next"} if page is None else {}),
        )

    monkeypatch.setattr(
        httpx, "Client", partial(httpx.Client, transport=httpx.MockTransport(proxy))
    )
    return Inventory(marker_status, marker_failures, markers, listings, missing)


@pytest.fixture
def archive(
    dataset: GoogleWeathernext3Forecast48Hour01DegreeTimeSeriesVirtualDataset,
    tmp_path: Path,
) -> tuple[GoogleWeathernext3TimeSeriesRegionJob, icechunk.Repository]:
    config = dataset.template_config
    start = pd.Timestamp("2026-01-01")
    template = config.get_template(start + pd.Timedelta("3h"))
    job = dataset.region_job_class(
        tmp_store=tmp_path,
        template_ds=template,
        data_vars=config.data_vars,
        append_dim="init_time",
        region=slice(0, 3),
        reformat_job_name="synthetic",
    )
    repo = icechunk.Repository.create(
        icechunk.in_memory_storage(),
        config=icechunk.RepositoryConfig(
            virtual_chunk_containers={
                CHUNKS: listing.weathernext_virtual_chunk_containers()[0]
            },
        ),
    )
    template_utils.write_metadata(
        config.get_template(start),
        repo.writable_session("main").store,
        "w-",
        consolidated=False,
    )
    return job, repo


def expected_locations(*indices: int) -> set[str]:
    return {
        f"{CHUNKS}{GRID}/{source}_{stat}/c/{index}/0/{row}/{col}"
        for index, source, stat, row, col in product(
            indices, SOURCES, STATS, range(5), range(10)
        )
    }


def test_hourly_update_reserves_validation_for_the_versioned_store() -> None:
    dataset = staging.find_dataset(CLUSTER_DYNAMICAL_DATASETS, DATASET_ID)
    assert dataset.store_factory.primary_url() == (
        f"s3://dynamical-google-weathernext3/{DATASET_ID}/v0.1.0.icechunk"
    )
    (cron,) = dataset.operational_kubernetes_resources("test")
    assert isinstance(cron, ReformatCronJob)
    assert cron.as_kubernetes_object()["spec"]["suspend"] is False
    fire = cron.previous_fire_time(pd.Timestamp("2026-12-22T15:20:23"))
    assert fire == pd.Timestamp("2026-12-22T15:17")
    successor = cron.next_fire_time(fire)
    assert successor == fire + pd.Timedelta("1h")
    cutoff = dataset._virtual_poll_deadline(successor - pd.Timedelta("1s"))
    assert cutoff == successor + pd.Timedelta("76s")
    assert fire + cron.pod_active_deadline == cutoff + pd.Timedelta("5m30s")


@pytest.mark.parametrize("hour", [6, 7, 8])
def test_repair_window_keeps_overtaken_synoptic_and_excludes_future_inits(
    dataset: GoogleWeathernext3Forecast48Hour01DegreeTimeSeriesVirtualDataset,
    hour: int,
    tmp_path: Path,
) -> None:
    config = dataset.template_config
    synoptic = pd.Timestamp("2026-12-22")
    fire = synoptic + pd.Timedelta(hours=hour, minutes=17)
    (job,), template = dataset.region_job_class.operational_update_jobs(
        MemoryStore(),
        tmp_path,
        config.get_template,
        config.append_dim,
        config.data_vars,
        "repair",
        job_fire_time=fire,
    )
    newest = synoptic + pd.Timedelta(hours=hour - 6)
    assert template.to_dataset().get_index("init_time")[-1] == newest
    assert isinstance(job, GoogleWeathernext3TimeSeriesRegionJob)
    assert {coord.init_time for coord in job.source_file_coords()} == set(
        pd.date_range(end=newest, periods=24, freq="h")
    )


def test_late_synoptic_is_required_after_two_newer_inits_and_repairs_alone(
    dataset: GoogleWeathernext3Forecast48Hour01DegreeTimeSeriesVirtualDataset,
    archive: tuple[GoogleWeathernext3TimeSeriesRegionJob, icechunk.Repository],
    inventory: Inventory,
    tmp_path: Path,
) -> None:
    _, repo = archive
    config = dataset.template_config
    inventory.missing.clear()
    inventory.marker_status[:] = [200] * 6 + [404, 200, 200] + [404] * 6
    (manifest,) = [
        check
        for check in dataset.validators()
        if isinstance(check, validation.CheckVirtualManifestCompleteness)
    ]

    def window(hour: int) -> GoogleWeathernext3TimeSeriesRegionJob:
        (job,), _ = dataset.region_job_class.operational_update_jobs(
            repo.readonly_session("main").store,
            tmp_path,
            config.get_template,
            config.append_dim,
            config.data_vars[:1],
            "repair",
            job_fire_time=config.append_dim_start
            + pd.Timedelta(hours=hour, minutes=17),
        )
        assert isinstance(job, GoogleWeathernext3TimeSeriesRegionJob)
        return job.model_copy(update={"poll_deadline": pd.Timestamp.min})

    def update(job: GoogleWeathernext3TimeSeriesRegionJob) -> None:
        pending = job.filter_already_present(
            job.source_file_coords(), repo.readonly_session("main").store
        )
        job.process_virtual(repo, [], "main", pending)

    def complete(job: GoogleWeathernext3TimeSeriesRegionJob) -> bool:
        store = repo.readonly_session("main").store
        return manifest.check(
            validation.ValidationContext(
                store=store,
                ds=xr.open_zarr(store, chunks=None, consolidated=False),
                append_dim="init_time",
                region_job=job,
            )
        ).passed

    predecessor, successor, later = window(12), window(13), window(14)
    update(successor)
    assert inventory.markers == dict.fromkeys(range(8), 1)
    assert complete(predecessor)
    assert complete(successor)
    update(later)
    assert not complete(later)

    inventory.markers.clear()
    inventory.marker_status[6] = 200
    update(later)
    assert complete(later)
    update(later)
    assert inventory.markers == {6: 1}


def test_incomplete_initializations_stay_unpublished_and_resume_independently(
    archive: tuple[GoogleWeathernext3TimeSeriesRegionJob, icechunk.Repository],
    inventory: Inventory,
    caplog: pytest.LogCaptureFixture,
) -> None:
    job, repo = archive
    caplog.set_level("INFO", logger=type(job).__module__)
    job.process_virtual(repo, [], "main", job.source_file_coords())
    first_sweep = caplog.records.copy()

    snapshot = repo.readonly_session("main")
    assert inventory.markers == {0: 1, 1: 1, 2: 1}
    assert len(inventory.listings) == inventory.listings.total() == 456
    assert set(snapshot.all_virtual_chunk_locations()) == expected_locations(17545)
    assert len(snapshot.all_virtual_chunk_locations()) == 5700
    assert sync(snapshot.store.exists("temperature_2m/c/1/5/0/4/9"))
    assert not sync(snapshot.store.exists("temperature_2m/c/0/0/0/0/0"))
    pending = job.filter_already_present(job.source_file_coords(), snapshot.store)

    inventory.listings.clear()
    inventory.missing.clear()
    caplog.clear()
    job.process_virtual(repo, [], "main", pending)
    assert inventory.markers == {0: 2, 1: 1, 2: 2}
    assert len(inventory.listings) == inventory.listings.total() == 228
    assert {index for index, _, _ in inventory.listings} == {17544}
    snapshot = repo.readonly_session("main")
    assert set(snapshot.all_virtual_chunk_locations()) == expected_locations(
        17544, 17545
    )
    assert job.filter_already_present(job.source_file_coords(), snapshot.store) == [
        coord for coord in job.source_file_coords() if coord.init_time.hour == 2
    ]

    for records, inventories in (
        (first_sweep, {0: "113/114", 1: "114/114"}),
        (caplog.records, {0: "114/114"}),
    ):
        messages = [
            record.getMessage()
            for record in records
            if record.name == type(job).__module__ and record.levelname == "INFO"
        ]
        assert not any("2026-01-01T02Z" in message for message in messages)
        for hour, counts in inventories.items():
            init = f"2026-01-01T{hour:02}Z"
            observed = [message for message in messages if init in message]
            assert any("200" in message for message in observed), init
            assert any(counts in message for message in observed), init


@pytest.mark.parametrize(
    "failure",
    [408, 429, 503, httpx.ReadTimeout("synthetic timeout")],
    ids=["http-408", "http-429", "http-503", "timeout"],
)
def test_transient_marker_failure_does_not_block_a_ready_initialization(
    archive: tuple[GoogleWeathernext3TimeSeriesRegionJob, icechunk.Repository],
    inventory: Inventory,
    monkeypatch: pytest.MonkeyPatch,
    failure: int | httpx.RequestError,
) -> None:
    monkeypatch.setattr(
        "reformatters.common.retry.exponential_backoff_time", lambda _: 0
    )
    job, repo = archive
    inventory.marker_failures[1] = [failure]
    coords = [coord for coord in job.source_file_coords() if coord.init_time.hour == 1]

    job.process_virtual(repo, [], "main", coords)

    assert inventory.markers == {1: 2}
    assert set(repo.readonly_session("main").all_virtual_chunk_locations()) == (
        expected_locations(17545)
    )


def test_permanent_marker_error_fails_immediately_without_listing(
    archive: tuple[GoogleWeathernext3TimeSeriesRegionJob, icechunk.Repository],
    inventory: Inventory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "reformatters.common.retry.exponential_backoff_time", lambda _: 0
    )
    job, repo = archive
    inventory.marker_status[2] = 403
    before = repo.readonly_session("main").snapshot_id

    with pytest.raises(httpx.HTTPStatusError) as exc_info:
        job.process_virtual(repo, [], "main", job.source_file_coords())

    assert exc_info.value.response.status_code == 403
    assert inventory.markers == {0: 1, 1: 1, 2: 1}
    assert not inventory.listings
    assert repo.readonly_session("main").snapshot_id == before


def test_reference_build_failure_leaves_the_initialization_unpublished(
    archive: tuple[GoogleWeathernext3TimeSeriesRegionJob, icechunk.Repository],
    inventory: Inventory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job, repo = archive
    build_refs = type(job).file_refs

    def fail_one_array(
        job: GoogleWeathernext3TimeSeriesRegionJob,
        coord: GoogleWeathernext3TimeSeriesSourceFileCoord,
        file_size: int,
    ) -> list[VirtualRef]:
        if coord.data_vars[0].name == "temperature_2m" and coord.statistic == "p90":
            raise ValueError("synthetic reference build failure")
        return build_refs(job, coord, file_size)

    monkeypatch.setattr(type(job), "file_refs", fail_one_array)
    coords = [coord for coord in job.source_file_coords() if coord.init_time.hour == 1]
    before = repo.readonly_session("main").snapshot_id

    with pytest.raises(AssertionError):
        job.process_virtual(repo, [], "main", coords)

    assert inventory.listings[17545, "temperature_2m_p90", "next"] == 1
    snapshot = repo.readonly_session("main")
    assert snapshot.snapshot_id == before
    assert not snapshot.all_virtual_chunk_locations()


def test_cell_completeness_detects_a_missing_nonrepresentative_shard(
    archive: tuple[GoogleWeathernext3TimeSeriesRegionJob, icechunk.Repository],
    inventory: Inventory,
) -> None:
    job, repo = archive
    inventory.missing.clear()
    coords = [coord for coord in job.source_file_coords() if coord.init_time.hour == 0]
    job.process_virtual(repo, [], "main", coords)
    store = repo.readonly_session("main").store
    context = validation.ValidationContext(
        store=store,
        ds=xr.open_zarr(store, chunks=None, consolidated=False),
        append_dim="init_time",
        region_job=job,
    )
    assert validation.CheckVirtualManifestCompleteness().check(context).passed
    result = validation.CheckVirtualCellCompleteness().check(context)
    assert result.passed
    assert result.checked_count == 5700

    broken = repo.writable_session("main")
    sync(broken.store.delete("temperature_2m/c/0/5/0/4/9"))
    broken.commit("Remove one nonrepresentative shard")
    snapshot = repo.readonly_session("main")
    result = validation.CheckVirtualCellCompleteness().check(
        validation.ValidationContext(
            store=snapshot.store, ds=context.ds, append_dim="init_time", region_job=job
        )
    )
    assert not result.passed
    assert result.checked_count == 5700


@pytest.fixture
def source_objects(tmp_path: Path) -> dict[str, tuple[bytes, bytes]]:
    source_objects = {}
    leads = np.arange(1, 49, dtype="float32")
    for stat_index, stat in enumerate(STATS):
        for source_name, values in (
            ("temperature_2m", 273.15 + stat_index + leads),
            ("total_precipitation_1hr", 3.6 * (stat_index + leads)),
        ):
            array_name = f"{source_name}_{stat}"
            path = tmp_path / array_name
            # The source arrays have no statistic dimension.
            array = zarr.create_array(
                path,
                shape=(1, 48, 405, 360),
                chunks=(1, 48, 45, 45),
                shards=(1, 48, 405, 360),
                dtype="float32",
                fill_value=np.nan,
                serializer=BytesCodec(endian="little"),
                compressors=[BloscCodec(typesize=4, cname="zstd", shuffle="shuffle")],
            )
            for y, x in ((0, 0), (90, 315), (180, 315)):
                rows = 1 if y == 180 else 45
                array[:, :, y : y + rows, x : x + 45] = np.broadcast_to(
                    values[None, :, None, None], (1, 48, rows, 45)
                )
            payload = (path / "c/0/0/0/0").read_bytes()
            source_objects[array_name] = (
                payload,
                md5(payload, usedforsecurity=False).digest(),
            )

    return source_objects


def test_point_reads_preserve_statistics_and_transforms_with_partial_ranges(
    dataset: GoogleWeathernext3Forecast48Hour01DegreeTimeSeriesVirtualDataset,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source_objects: dict[str, tuple[bytes, bytes]],
) -> None:
    config = dataset.template_config
    start = config.append_dim_start
    data_vars = tuple(
        var
        for var in config.data_vars
        if var.name in ("temperature_2m", "precipitation_surface")
    )
    job = dataset.region_job_class(
        tmp_store=tmp_path,
        template_ds=config.get_template(start + pd.Timedelta("1h")),
        data_vars=data_vars,
        append_dim="init_time",
        region=slice(0, 1),
        reformat_job_name="synthetic",
    )
    template = job.template_ds
    leads = np.arange(1, 49, dtype="float32")
    reads: list[tuple[str, int, int, int]] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass

        def do_GET(self) -> None:
            array_name = self.path.split("/")[-6]
            body, checksum = source_objects[array_name]
            etag = f'"{checksum.hex()}"'
            if self.headers.get("If-Match", "").strip('"') != checksum.hex():
                self.send_error(412)
                return
            header = self.headers.get("Range")
            if not header:
                self.send_error(400)
                return
            first, last = header.removeprefix("bytes=").split("-")
            start, end = (
                (int(first), int(last) + 1 if last else len(body))
                if first
                else (len(body) - int(last), len(body))
            )
            reads.append((self.path, start, end, len(body)))
            self.send_response(206)
            self.send_header("ETag", etag)
            self.send_header("Content-Range", f"bytes {start}-{end - 1}/{len(body)}")
            self.send_header("Content-Length", str(end - start))
            self.end_headers()
            self.wfile.write(body[start:end])

    def proxy(request: httpx.Request) -> httpx.Response:
        if request.method == "HEAD":
            assert (
                request.url.path
                == "/chunks/zarr/sentinels/2026-01-01T00/res_0p1/success"
            )
            return httpx.Response(200)
        assert request.method == "GET"
        prefix = request.url.params["prefix"]
        array_name = prefix.split("/")[-4]
        assert prefix == f"{GRID}/{array_name}/c/17544/"
        body, checksum = source_objects[array_name]
        return httpx.Response(
            200,
            json={
                "items": [
                    {
                        "name": f"{prefix}0/{row}/{col}",
                        "size": str(len(body)),
                        "md5Hash": b64encode(checksum).decode(),
                    }
                    for row, col in product(range(5), range(10))
                ]
            },
        )

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            prefix = f"http://127.0.0.1:{server.server_port}/chunks/"
            monkeypatch.setattr(listing, "PROXY_LOCATION_PREFIX", prefix)
            monkeypatch.setattr(
                httpx,
                "Client",
                partial(httpx.Client, transport=httpx.MockTransport(proxy)),
            )
            container = icechunk.VirtualChunkContainer(
                prefix, icechunk.http_store(opts={"allow_http": "true"})
            )
            repo_config = icechunk.RepositoryConfig(
                virtual_chunk_containers={prefix: container},
                storage=icechunk.StorageSettings(
                    concurrency=icechunk.StorageConcurrencySettings(
                        max_concurrent_requests_for_object=1
                    )
                ),
            )
            repo = icechunk.Repository.create(
                icechunk.local_filesystem_storage(str(tmp_path / "repo")),
                config=repo_config,
                authorize_virtual_chunk_access=icechunk.containers_credentials(
                    {prefix: icechunk.Credentials.HttpAccess()}
                ),
            )
            template_utils.write_metadata(
                template, repo.writable_session("main").store, "w-", consolidated=False
            )
            job.process_virtual(repo, [], "main", job.source_file_coords())
            assert reads == []
            store = repo.readonly_session("main").store
            ds = xr.open_zarr(store, chunks=None, consolidated=False)
            point = ds.sel(init_time=start, y=90.0, x=359.9, method="nearest")
            np.testing.assert_allclose(
                point.temperature_2m.sel(statistic="mean"), leads, atol=3e-5
            )
            np.testing.assert_allclose(
                point.temperature_2m.sel(statistic="p50"), leads + 3, atol=3e-5
            )
            np.testing.assert_allclose(
                point.precipitation_surface.sel(statistic="mean"), leads, rtol=1e-6
            )
            assert len(reads) == 6
            assert all(path.endswith("/0/4/9") for path, _, _, _ in reads)
            assert all(0 < end - start < length for _, start, end, length in reads)

            reads.clear()
            validator = next(
                checker
                for checker in dataset.validators()
                if isinstance(checker, validation.CheckVirtualDecodeHealth)
            )
            result = validator.check(
                validation.ValidationContext(
                    store=store, ds=ds, append_dim="init_time", region_job=job
                )
            )
            assert result.passed, result.message
            assert result.checked_count == 12
            assert len(reads) == 72
            assert all(0 < end - start < length for _, start, end, length in reads)
        finally:
            server.shutdown()
            thread.join()


def test_decode_health_rejects_entirely_nan_sea_surface_temperature(
    dataset: GoogleWeathernext3Forecast48Hour01DegreeTimeSeriesVirtualDataset,
    tmp_path: Path,
) -> None:
    config = dataset.template_config
    var = next(var for var in config.data_vars if var.name == "sea_surface_temperature")
    template = config.get_template(config.append_dim_start + pd.Timedelta("1h"))
    job = dataset.region_job_class(
        tmp_store=tmp_path,
        template_ds=template,
        data_vars=(var,),
        append_dim="init_time",
        region=slice(0, 1),
        reformat_job_name="synthetic",
    )
    repo = icechunk.Repository.create(icechunk.in_memory_storage())
    template_utils.write_metadata(
        template, repo.writable_session("main").store, "w-", consolidated=False
    )
    store = repo.writable_session("main").store
    sst = zarr.open_array(
        store, path=var.name, mode="r+", config={"write_empty_chunks": True}
    )
    # Populate the shards sampled at the two poles and in the equatorial Pacific.
    for y, x in ((0, 0), (900, 1755), (1800, 3555)):
        sst[0, 0, 0, y, x] = np.nan

    checker = next(
        checker
        for checker in dataset.validators()
        if isinstance(checker, validation.CheckVirtualDecodeHealth)
    )
    result = checker.check(
        validation.ValidationContext(
            store=store,
            ds=xr.open_zarr(store, chunks=None, consolidated=False),
            append_dim="init_time",
            region_job=job,
        )
    )
    assert result.checked_count == 1
    assert not result.passed


def test_template_regeneration_matches_packaged_metadata_and_coordinates(
    dataset: GoogleWeathernext3Forecast48Hour01DegreeTimeSeriesVirtualDataset,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = dataset.template_config
    packaged = config.template_path()
    regenerated = tmp_path / "latest.zarr"
    monkeypatch.setattr(type(config), "template_path", lambda self: regenerated)
    config.update_template()

    def metadata(store: Path) -> dict[Path, object]:
        return {
            path.relative_to(store): json.loads(path.read_text())
            for path in store.rglob("zarr.json")
        }

    assert metadata(regenerated) == metadata(packaged)
    with (
        xr.open_zarr(regenerated, chunks=None, decode_timedelta=True) as generated,
        xr.open_zarr(packaged, chunks=None, decode_timedelta=True) as checked_in,
    ):
        xr.testing.assert_identical(
            generated.coords.to_dataset(), checked_in.coords.to_dataset()
        )


def test_time_series_template_preserves_map_labels_and_variable_meanings(
    dataset: GoogleWeathernext3Forecast48Hour01DegreeTimeSeriesVirtualDataset,
    tmp_path: Path,
) -> None:
    config = dataset.template_config
    map_config = GoogleWeathernext3Forecast48Hour01DegreeVirtualTemplateConfig()
    end = map_config.append_dim_start + 2 * map_config.append_dim_frequency
    series = config.get_template(end).to_dataset()
    maps = map_config.get_template(end).to_dataset()
    assert maps.attrs["dataset_id"] == f"{series.attrs['dataset_id']}-virtual"
    for name in maps.coords:
        xr.testing.assert_identical(series.coords[name], maps.coords[name])
    assert series.y.dtype == series.x.dtype == np.dtype("float64")
    assert set(series.data_vars) == set(maps.data_vars)
    for name in maps.data_vars:
        assert series[name].attrs == maps[name].attrs
        assert series[name].encoding["filters"] == maps[name].encoding["filters"]
    for key in ("attribution", "license", "time_domain", "forecast_domain"):
        assert series.attrs[key] == maps.attrs[key]

    target = tmp_path / "template"
    template_utils.write_metadata(
        config.get_template(end), target, "w-", consolidated=False
    )
    array = zarr.open_group(target, mode="r")["temperature_2m"]
    assert isinstance(array, zarr.Array)
    assert array.shards == (1, 1, 48, 405, 360)
    assert array.chunks == (1, 1, 48, 45, 45)
    assert isinstance(array.metadata, ArrayV3Metadata)
    (sharding,) = array.metadata.codecs
    assert isinstance(sharding, ShardingCodec)
    assert sharding.index_location == "end"
    assert sharding.index_codecs == (BytesCodec(endian="little"), Crc32cCodec())
