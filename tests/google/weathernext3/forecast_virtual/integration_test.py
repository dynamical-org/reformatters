from base64 import b64encode
from collections import Counter
from functools import partial

import httpx
import icechunk
import pandas as pd
import pytest
from zarr.core.sync import sync

from reformatters.common import template_utils
from reformatters.google.weathernext3.forecast_virtual.dynamical_dataset import (
    GoogleWeathernext3ForecastVirtualDataset,
)
from reformatters.google.weathernext3.forecast_virtual.region_job import (
    GoogleWeathernext3ForecastVirtualSourceFileCoord,
)
from reformatters.google.weathernext3.forecast_virtual.template_config import STATISTICS
from reformatters.google.weathernext_virtual import listing
from tests.google.weathernext3.forecast_virtual.datasets_test import DATASETS, job_for

ANNUAL_DATASETS = [ds for ds in DATASETS if ds.template_config.horizon_hours == 360]
ZARR_ROOT = "weathernext_3_0_0_statistics/zarr/"
CHUNK_ROOT = "https://wn.dynamical.org/chunks/" + ZARR_ROOT
LIVE_STORE = "2026_to_present/20260101_00hr_01_preds/predictions.zarr"


def test_exact_source_paths() -> None:
    job = job_for(DATASETS[0])
    coord = job.source_file_coords()[0]
    assert (
        coord.get_url()
        == "gs://weathernext3_statistics_spatial/weathernext_3_0_0_statistics/zarr/2026_to_present/20260101_00hr_01_preds/predictions.zarr"
    )
    assert (
        coord.chunk_location(job.data_vars[0], "mean")
        == "https://wn.dynamical.org/chunks/weathernext_3_0_0_statistics/zarr/2026_to_present/20260101_00hr_01_preds/predictions.zarr/temperature_2m_mean/c/0/0/0"
    )
    (query,) = job._listing_queries(coord)
    assert (
        query.prefix
        == "weathernext_3_0_0_statistics/zarr/2026_to_present/20260101_00hr_01_preds/predictions.zarr/temperature_2m_"
    )


@pytest.mark.parametrize("dataset", ANNUAL_DATASETS, ids=lambda ds: ds.dataset_id)
@pytest.mark.parametrize(
    ("init", "year", "annual_index"),
    [
        ("2024-01-01T00", 2024, 0),
        ("2024-02-29T00", 2024, 236),
        ("2024-12-31T18", 2024, 1463),
        ("2025-01-01T00", 2025, 0),
        ("2025-12-31T18", 2025, 1459),
    ],
)
def test_annual_keys_follow_the_leap_day_and_reset_each_year(
    dataset: GoogleWeathernext3ForecastVirtualDataset,
    init: str,
    year: int,
    annual_index: int,
) -> None:
    (var, *_) = dataset.template_config.data_vars
    source = (
        "station_head_temperature_2m"
        if dataset.template_config.grid_degrees == 0.05
        else "temperature_2m"
    )
    store = f"{year}/6hr_inits.zarr"
    for hour in (1, 360):
        coord = GoogleWeathernext3ForecastVirtualSourceFileCoord(
            init_time=pd.Timestamp(init),
            lead_time=pd.Timedelta(hours=hour),
            data_vars=(var,),
        )
        assert (
            coord.get_url()
            == f"gs://weathernext3_statistics_spatial/{ZARR_ROOT}{store}"
        )
        assert coord.chunk_location(var, "mean") == (
            f"{CHUNK_ROOT}{store}/{source}_mean/c/{annual_index}/{hour - 1}/0/0"
        )


@pytest.mark.parametrize("dataset", ANNUAL_DATASETS, ids=lambda ds: ds.dataset_id)
def test_annual_backfill_retries_partial_statistics_and_keeps_live_refs_at_shifted_index(
    dataset: GoogleWeathernext3ForecastVirtualDataset,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job = job_for(dataset)
    (var,) = job.data_vars
    source = (
        "station_head_temperature_2m"
        if dataset.template_config.grid_degrees == 0.05
        else "temperature_2m"
    )
    live_init = pd.Timestamp("2026-01-01")
    annual_init = pd.Timestamp("2025-12-31T18")
    template = job.template_ds.to_dataset()
    assert template.attrs["dataset_version"] == "0.2.0"
    assert template.get_index("init_time")[0] == pd.Timestamp("2024-01-01")
    pd.testing.assert_index_equal(
        template.sel(init_time=slice(live_init, None)).get_index("init_time"),
        pd.date_range(live_init, periods=4, freq="6h", name="init_time").as_unit("us"),
    )
    job = job.model_copy(update={"region": slice(2923, 2925)})
    first, last, live = [
        coord
        for coord in job.source_file_coords()
        if coord.lead_time == pd.Timedelta("1h")
        or (coord.init_time == annual_init and coord.lead_time == pd.Timedelta("360h"))
    ]
    assert (first.init_time, last.init_time, live.init_time) == (
        annual_init,
        annual_init,
        live_init,
    )
    for coord in (first, last, live):
        valid_time = template.valid_time.sel(
            init_time=coord.init_time, lead_time=coord.lead_time
        ).values[()]
        assert pd.Timestamp(valid_time) == coord.init_time + coord.lead_time

    annual_prefixes = [
        f"{ZARR_ROOT}2025/6hr_inits.zarr/{source}_{statistic}/c/1459/"
        for statistic in STATISTICS
    ]
    live_prefix = f"{ZARR_ROOT}{LIVE_STORE}/{source}_"
    live_objects = [f"{live_prefix}{statistic}/c/0/0/0" for statistic in STATISTICS]
    first_objects = [f"{prefix}0/0/0" for prefix in annual_prefixes]
    last_objects = [f"{prefix}359/0/0" for prefix in annual_prefixes]
    md5 = bytes(range(16))
    pages: dict[tuple[str, str | None], tuple[list[str], str | None]] = {
        (live_prefix, None): (live_objects, None)
    }
    for prefix, first_key, last_key in zip(
        annual_prefixes, first_objects, last_objects, strict=True
    ):
        pages[prefix, None] = ([], "first")
        pages[prefix, "first"] = ([first_key, prefix + "0/"], "last")
        pages[prefix, "last"] = ([last_key], None)
    absent = (annual_prefixes[-1], "last")
    pages[absent] = ([], None)

    calls = mock_listing_pages(monkeypatch, pages, md5)

    repo = icechunk.Repository.create(
        icechunk.in_memory_storage(),
        config=icechunk.RepositoryConfig(
            virtual_chunk_containers={
                listing.PROXY_LOCATION_PREFIX: listing.weathernext_virtual_chunk_containers()[
                    0
                ]
            }
        ),
    )
    template_utils.write_metadata(
        job.template_ds, repo.writable_session("main").store, "w-", consolidated=False
    )

    job.process_virtual(repo, [], "main", [first, last, live])
    annual_calls = Counter(
        (prefix, page) for prefix in annual_prefixes for page in (None, "first", "last")
    )
    assert calls == annual_calls + Counter({(live_prefix, None): 1})
    for coord in (first, live):
        refs = job.file_refs(coord, 0)
        assert [(ref.offset, ref.length, ref.etag_checksum) for ref in refs] == [
            (0, 123, f'"{md5.hex()}"')
        ] * len(STATISTICS)

    reopened = icechunk.Repository.open(repo.storage)
    snapshot = reopened.readonly_session("main")
    assert set(snapshot.all_virtual_chunk_locations()) == {
        listing.PROXY_LOCATION_PREFIX + key for key in first_objects + live_objects
    }
    assert all(
        sync(snapshot.store.exists(f"{var.path}/c/{init}/{stat}/0/0/0"))
        for init in (2923, 2924)
        for stat in range(len(STATISTICS))
    )
    retries = [
        coord.model_copy(update={"chunk_metadata": {}}) for coord in (first, last, live)
    ]
    pending = job.filter_already_present(retries, snapshot.store)
    assert pending == [retries[1]]

    pages[absent] = ([last_objects[-1]], None)
    calls.clear()
    job.process_virtual(reopened, [], "main", pending)
    assert calls == annual_calls
    snapshot = reopened.readonly_session("main")
    assert set(snapshot.all_virtual_chunk_locations()) == {
        listing.PROXY_LOCATION_PREFIX + key
        for key in first_objects + last_objects + live_objects
    }
    assert all(
        sync(snapshot.store.exists(f"{var.path}/c/2923/{stat}/359/0/0"))
        for stat in range(len(STATISTICS))
    )
    assert job.filter_already_present(retries, snapshot.store) == []


def mock_listing_pages(
    monkeypatch: pytest.MonkeyPatch,
    pages: dict[tuple[str, str | None], tuple[list[str], str | None]],
    md5: bytes,
) -> Counter[tuple[str, str | None]]:
    calls: Counter[tuple[str, str | None]] = Counter()
    checksum = b64encode(md5).decode()

    def get(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert (
            str(request.url.copy_with(query=None)) == "https://wn.dynamical.org/objects"
        )
        params = request.url.params
        prefix, page = params["prefix"], params.get("pageToken")
        expected = {"prefix": prefix, "maxResults": "1000"}
        if page is not None:
            expected["pageToken"] = page
        assert params == httpx.QueryParams(expected)
        calls[prefix, page] += 1
        keys, next_page = pages[prefix, page]
        payload: dict[str, object] = {
            "items": [
                {"name": key, "size": "0"}
                if key.endswith("/")
                else {"name": key, "size": "123", "md5Hash": checksum}
                for key in keys
            ]
        }
        if next_page is not None:
            payload["nextPageToken"] = next_page
        return httpx.Response(200, json=payload)

    client = partial(httpx.Client, transport=httpx.MockTransport(get))
    monkeypatch.setattr(listing.httpx, "Client", client)
    return calls
