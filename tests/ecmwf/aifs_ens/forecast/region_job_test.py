import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
from pathlib import Path
from threading import Thread
from time import monotonic
from typing import TYPE_CHECKING
from unittest.mock import Mock

import numpy as np
import obstore.store
import pandas as pd
import pytest
import xarray as xr
from icechunk import IcechunkStore
from obstore.exceptions import GenericError, PermissionDeniedError
from zarr.abc.store import ByteRequest
from zarr.core.buffer import Buffer, BufferPrototype

from reformatters.common import download, template_utils
from reformatters.common.download import SourceAccessError
from reformatters.common.iterating import item
from reformatters.common.pydantic import replace
from reformatters.common.region_job import SourceFileResult, SourceFileStatus
from reformatters.common.storage import DatasetFormat, StorageConfig, StoreFactory
from reformatters.common.types import ArrayFloat32
from reformatters.ecmwf.aifs_ens.forecast import region_job as region_job_module
from reformatters.ecmwf.aifs_ens.forecast.region_job import (
    EcmwfAifsEnsForecastRegionJob,
    EcmwfAifsEnsForecastSourceFileCoord,
)
from reformatters.ecmwf.aifs_ens.forecast.template_config import (
    EcmwfAifsEnsForecastTemplateConfig,
)
from reformatters.ecmwf.ecmwf_config_models import EcmwfDataVar
from reformatters.ecmwf.ecmwf_utils import EcmwfOpenDataSource

if TYPE_CHECKING:
    from obstore._store import ClientConfig, RetryConfig


def test_source_file_coord_url_cf() -> None:
    config = EcmwfAifsEnsForecastTemplateConfig()
    coord = EcmwfAifsEnsForecastSourceFileCoord(
        init_time=pd.Timestamp("2025-07-02T12:00"),
        lead_time=pd.Timedelta("6h"),
        ensemble_member=0,
        data_var_group=list(config.data_vars[:1]),
    )
    assert coord.file_type == "cf"
    assert coord.get_url("s3") == (
        "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com"
        "/20250702/12z/aifs-ens/0p25/enfo/20250702120000-6h-enfo-cf.grib2"
    )
    assert coord.get_index_url("s3") == (
        "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com"
        "/20250702/12z/aifs-ens/0p25/enfo/20250702120000-6h-enfo-cf.index"
    )
    assert coord.get_url("gcs") == (
        "https://storage.googleapis.com/ecmwf-open-data"
        "/20250702/12z/aifs-ens/0p25/enfo/20250702120000-6h-enfo-cf.grib2"
    )
    assert coord.get_index_url("gcs") == (
        "https://storage.googleapis.com/ecmwf-open-data"
        "/20250702/12z/aifs-ens/0p25/enfo/20250702120000-6h-enfo-cf.index"
    )


def test_source_file_coord_url_pf() -> None:
    config = EcmwfAifsEnsForecastTemplateConfig()
    coord = EcmwfAifsEnsForecastSourceFileCoord(
        init_time=pd.Timestamp("2025-07-02T00:00"),
        lead_time=pd.Timedelta("12h"),
        ensemble_member=23,
        data_var_group=list(config.data_vars[:1]),
    )
    assert coord.file_type == "pf"
    assert coord.get_url("s3") == (
        "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com"
        "/20250702/00z/aifs-ens/0p25/enfo/20250702000000-12h-enfo-pf.grib2"
    )
    assert coord.get_index_url("s3") == (
        "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com"
        "/20250702/00z/aifs-ens/0p25/enfo/20250702000000-12h-enfo-pf.index"
    )
    assert coord.get_url("gcs") == (
        "https://storage.googleapis.com/ecmwf-open-data"
        "/20250702/00z/aifs-ens/0p25/enfo/20250702000000-12h-enfo-pf.grib2"
    )
    assert coord.get_index_url("gcs") == (
        "https://storage.googleapis.com/ecmwf-open-data"
        "/20250702/00z/aifs-ens/0p25/enfo/20250702000000-12h-enfo-pf.index"
    )


def test_source_file_coord_out_loc() -> None:
    config = EcmwfAifsEnsForecastTemplateConfig()
    init_time = pd.Timestamp("2025-07-02T00:00")
    lead_time = pd.Timedelta("6h")
    coord = EcmwfAifsEnsForecastSourceFileCoord(
        init_time=init_time,
        lead_time=lead_time,
        ensemble_member=5,
        data_var_group=list(config.data_vars[:1]),
    )
    out = coord.out_loc()
    assert out["init_time"] == init_time
    assert out["lead_time"] == lead_time
    assert out["ensemble_member"] == 5


def test_source_groups() -> None:
    config = EcmwfAifsEnsForecastTemplateConfig()
    groups = EcmwfAifsEnsForecastRegionJob.source_file_var_groups(config.data_vars)
    # All vars are available from append_dim_start, so they all share date_available=None.
    assert len(groups) == 1
    assert len(groups[0]) == len(config.data_vars)


def test_generate_source_file_coords() -> None:
    config = EcmwfAifsEnsForecastTemplateConfig()
    template_ds = config.get_template(pd.Timestamp("2025-07-02T18:00"))

    region_job = EcmwfAifsEnsForecastRegionJob.model_construct(
        tmp_store=Mock(),
        template_ds=template_ds.isel(
            init_time=slice(0, 2),
            lead_time=slice(0, 3),
            ensemble_member=slice(0, 4),
        ),
        data_vars=config.data_vars,
        append_dim=config.append_dim,
        region=slice(0, 2),
        reformat_job_name="test",
    )
    processing_region_ds, _ = region_job._get_region_datasets()

    groups = EcmwfAifsEnsForecastRegionJob.source_file_var_groups(config.data_vars)
    coords = region_job.generate_source_file_coords(processing_region_ds, groups[0])
    # 2 init_times x 3 lead_times x 4 ensemble_members = 24
    assert len(coords) == 2 * 3 * 4

    cf_coords = [c for c in coords if c.file_type == "cf"]
    pf_coords = [c for c in coords if c.file_type == "pf"]
    # 1 cf member (0) x 2 inits x 3 leads = 6
    assert len(cf_coords) == 2 * 3
    # 3 pf members (1-3) x 2 inits x 3 leads = 18
    assert len(pf_coords) == 2 * 3 * 3

    for coord in coords:
        assert isinstance(coord, EcmwfAifsEnsForecastSourceFileCoord)


_CF_INDEX = """
{"domain": "g", "date": "20250702", "time": "0000", "expver": "0001", "class": "ai", "type": "cf", "stream": "enfo", "step": "6", "levtype": "sfc", "param": "2t", "model": "aifs-ens", "_offset": 0, "_length": 665525}
{"domain": "g", "date": "20250702", "time": "0000", "expver": "0001", "class": "ai", "type": "cf", "stream": "enfo", "step": "6", "levtype": "sfc", "param": "10u", "_offset": 665525, "_length": 700000}
"""

_PF_INDEX = """
{"domain": "g", "date": "20250702", "time": "0000", "expver": "0001", "class": "ai", "type": "pf", "stream": "enfo", "step": "6", "levtype": "sfc", "number": "1", "param": "2t", "model": "aifs-ens", "_offset": 0, "_length": 665525}
{"domain": "g", "date": "20250702", "time": "0000", "expver": "0001", "class": "ai", "type": "pf", "stream": "enfo", "step": "6", "levtype": "sfc", "number": "2", "param": "2t", "model": "aifs-ens", "_offset": 665525, "_length": 670000}
{"domain": "g", "date": "20250702", "time": "0000", "expver": "0001", "class": "ai", "type": "pf", "stream": "enfo", "step": "6", "levtype": "sfc", "number": "3", "param": "2t", "model": "aifs-ens", "_offset": 1335525, "_length": 660000}
"""


def _make_region_job() -> EcmwfAifsEnsForecastRegionJob:
    config = EcmwfAifsEnsForecastTemplateConfig()
    template_ds = config.get_template(pd.Timestamp("2025-07-02T06:00"))
    return EcmwfAifsEnsForecastRegionJob.model_construct(
        tmp_store=Mock(),
        template_ds=template_ds,
        data_vars=config.data_vars,
        append_dim=config.append_dim,
        region=slice(0, 1),
        reformat_job_name="test",
    )


def _patch_pd_now(monkeypatch: pytest.MonkeyPatch, now: pd.Timestamp) -> None:
    monkeypatch.setattr(pd.Timestamp, "now", classmethod(lambda *args, **kwargs: now))


def _patch_index(monkeypatch: pytest.MonkeyPatch, index_text: str) -> None:
    mock_index_df = pd.read_json(StringIO(index_text), lines=True)
    monkeypatch.setattr("pandas.read_json", lambda path, **kwargs: mock_index_df)


def test_download_file_cf_waits_longer_to_retry_both_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    region_job = _make_region_job()
    config = EcmwfAifsEnsForecastTemplateConfig()
    t2m_var = item(v for v in config.data_vars if v.name == "temperature_2m")
    coord = EcmwfAifsEnsForecastSourceFileCoord(
        init_time=pd.Timestamp("2025-07-02T00:00"),
        lead_time=pd.Timedelta("6h"),
        ensemble_member=0,
        data_var_group=[t2m_var],
    )
    # Recent: 12h after init_time, S3 should be tried first.
    _patch_pd_now(monkeypatch, pd.Timestamp("2025-07-02T12:00"))
    index_path = "/s3/forecast.index"
    data_path = "/s3/forecast.grib2"
    first_attempt: dict[str, float] = {}
    retry_delays: dict[str, float] = {}
    data = b"x" * 665525

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path not in (index_path, data_path):
                self.send_response(HTTPStatus.NOT_FOUND)
                self.end_headers()
                return
            if self.path not in first_attempt:
                first_attempt[self.path] = monotonic()
                self.send_response(HTTPStatus.SERVICE_UNAVAILABLE)
                self.end_headers()
                return

            retry_delays[self.path] = monotonic() - first_attempt[self.path]
            if self.path != data_path:
                body = _CF_INDEX.encode()
                self.send_response(HTTPStatus.OK)
            else:
                if self.headers.get("Range") != "bytes=0-665524":
                    self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    return
                body = data
                self.send_response(HTTPStatus.PARTIAL_CONTENT)
                self.send_header("Content-Range", "bytes 0-665524/1365525")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass

    from_url = obstore.store.HTTPStore.from_url

    def faster_store(
        url: str, *, client_options: ClientConfig, retry_config: RetryConfig
    ) -> obstore.store.HTTPStore:
        backoff = retry_config["backoff"]
        return from_url(
            url,
            client_options={**client_options, "allow_http": True},
            retry_config={
                **retry_config,
                "backoff": {
                    **backoff,
                    "init_backoff": backoff["init_backoff"] / 5,
                    "max_backoff": backoff["max_backoff"] / 5,
                },
            },
        )

    monkeypatch.setattr(download, "DOWNLOAD_DIR", tmp_path)
    monkeypatch.setattr(obstore.store.HTTPStore, "from_url", staticmethod(faster_store))
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        base_url = f"http://127.0.0.1:{server.server_port}"
        monkeypatch.setattr(
            EcmwfAifsEnsForecastSourceFileCoord,
            "_get_base_url",
            lambda self, source: f"{base_url}/{source}/forecast",
        )
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            result = region_job.download_file(coord)
        finally:
            server.shutdown()
            thread.join()
            download.http_store.cache_clear()

    assert result.read_bytes() == data
    for path in (index_path, data_path):
        assert retry_delays[path] >= 0.3, path


def test_download_file_pf(monkeypatch: pytest.MonkeyPatch) -> None:
    region_job = _make_region_job()
    config = EcmwfAifsEnsForecastTemplateConfig()
    t2m_var = item(v for v in config.data_vars if v.name == "temperature_2m")
    coord = EcmwfAifsEnsForecastSourceFileCoord(
        init_time=pd.Timestamp("2025-07-02T00:00"),
        lead_time=pd.Timedelta("6h"),
        ensemble_member=2,
        data_var_group=[t2m_var],
    )
    # Recent: 12h after init_time, S3 should be tried first.
    _patch_pd_now(monkeypatch, pd.Timestamp("2025-07-02T12:00"))
    _patch_index(monkeypatch, _PF_INDEX)

    download_to_disk_mock = Mock()
    monkeypatch.setattr(
        "reformatters.ecmwf.aifs_ens.forecast.region_job.http_download_to_disk",
        download_to_disk_mock,
    )

    region_job.download_file(coord)

    assert download_to_disk_mock.call_count == 2
    data_url, _dataset_id = download_to_disk_mock.call_args_list[1][0]
    kwargs = download_to_disk_mock.call_args_list[1][1]

    assert "ecmwf-forecasts.s3" in data_url
    assert "20250702000000-6h-enfo-pf.grib2" in data_url
    # member=2 selects offsets 665525..1335525
    assert kwargs["byte_ranges"] == ([665525], [665525 + 670000])


def test_download_file_old_init_prefers_gcs(monkeypatch: pytest.MonkeyPatch) -> None:
    region_job = _make_region_job()
    config = EcmwfAifsEnsForecastTemplateConfig()
    t2m_var = item(v for v in config.data_vars if v.name == "temperature_2m")
    coord = EcmwfAifsEnsForecastSourceFileCoord(
        init_time=pd.Timestamp("2025-07-02T00:00"),
        lead_time=pd.Timedelta("6h"),
        ensemble_member=0,
        data_var_group=[t2m_var],
    )
    # Old: more than 24h after init_time, GCS should be tried first.
    _patch_pd_now(monkeypatch, pd.Timestamp("2025-07-04T00:00"))
    _patch_index(monkeypatch, _CF_INDEX)

    download_to_disk_mock = Mock()
    monkeypatch.setattr(
        "reformatters.ecmwf.aifs_ens.forecast.region_job.http_download_to_disk",
        download_to_disk_mock,
    )

    region_job.download_file(coord)

    assert download_to_disk_mock.call_count == 2
    idx_url = download_to_disk_mock.call_args_list[0][0][0]
    data_url = download_to_disk_mock.call_args_list[1][0][0]
    assert "storage.googleapis.com/ecmwf-open-data" in idx_url
    assert "storage.googleapis.com/ecmwf-open-data" in data_url


def test_download_file_falls_back_to_gcs_on_s3_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    region_job = _make_region_job()
    config = EcmwfAifsEnsForecastTemplateConfig()
    t2m_var = item(v for v in config.data_vars if v.name == "temperature_2m")
    coord = EcmwfAifsEnsForecastSourceFileCoord(
        init_time=pd.Timestamp("2025-07-02T00:00"),
        lead_time=pd.Timedelta("6h"),
        ensemble_member=0,
        data_var_group=[t2m_var],
    )
    # Recent: S3 is primary, GCS is fallback.
    _patch_pd_now(monkeypatch, pd.Timestamp("2025-07-02T12:00"))
    _patch_index(monkeypatch, _CF_INDEX)

    download_to_disk_mock = Mock()

    def fake_download(url: str, *_args: object, **_kwargs: object) -> Mock:
        if "ecmwf-forecasts.s3" in url:
            raise FileNotFoundError(url)
        return Mock()

    download_to_disk_mock.side_effect = fake_download
    monkeypatch.setattr(
        "reformatters.ecmwf.aifs_ens.forecast.region_job.http_download_to_disk",
        download_to_disk_mock,
    )

    region_job.download_file(coord)

    # First attempt: S3 index (fails). Second attempt: GCS index + GCS data.
    urls = [call[0][0] for call in download_to_disk_mock.call_args_list]
    assert "ecmwf-forecasts.s3" in urls[0]
    assert all("storage.googleapis.com" in u for u in urls[1:])
    assert any("20250702000000-6h-enfo-cf.grib2" in u for u in urls)


def test_download_file_raises_when_all_sources_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    region_job = _make_region_job()
    config = EcmwfAifsEnsForecastTemplateConfig()
    t2m_var = item(v for v in config.data_vars if v.name == "temperature_2m")
    coord = EcmwfAifsEnsForecastSourceFileCoord(
        init_time=pd.Timestamp("2025-07-02T00:00"),
        lead_time=pd.Timedelta("6h"),
        ensemble_member=0,
        data_var_group=[t2m_var],
    )
    _patch_pd_now(monkeypatch, pd.Timestamp("2025-07-02T12:00"))
    _patch_index(monkeypatch, _CF_INDEX)

    def always_404(url: str, *_args: object, **_kwargs: object) -> None:
        raise FileNotFoundError(url)

    monkeypatch.setattr(
        "reformatters.ecmwf.aifs_ens.forecast.region_job.http_download_to_disk",
        Mock(side_effect=always_404),
    )

    with pytest.raises(FileNotFoundError):
        region_job.download_file(coord)


def _http_status_error(
    status: int, body: str = "<Error><Code>X</Code></Error>"
) -> GenericError:
    return GenericError(
        "Generic HTTP error: Error performing GET https://example.com/a.grib2 in 49.2s, "
        "after 16 retries, max_retries: 16, retry_timeout: 300s  - "
        f"Server returned non-2xx status code: {status}: {body}"
    )


class _SmallStore:
    """Runs the region job over a small grid into a local Icechunk store."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        *,
        var_names: tuple[str, ...] = (
            "temperature_2m",
            "geopotential_height_500hpa",
            "downward_short_wave_radiation_flux_surface",
            "pressure_reduced_to_mean_sea_level",
        ),
        init_times: int = 2,
    ) -> None:
        monkeypatch.setattr("os.cpu_count", lambda: 1)
        # Treat the fixed init time as recent so S3 is tried first.
        monkeypatch.setattr(
            region_job_module, "_RECENT_CUTOFF", pd.Timedelta(days=36500)
        )
        monkeypatch.setattr(
            region_job_module,
            "grib_message_byte_ranges_from_index",
            self._byte_ranges,
        )
        monkeypatch.setattr(region_job_module, "http_download_to_disk", self._download)
        monkeypatch.setattr(EcmwfAifsEnsForecastRegionJob, "read_data", self._read)
        self.tmp_path = tmp_path
        self.var_names = var_names
        self.seed = 0
        self.download_errors: dict[EcmwfOpenDataSource, Exception] = {}
        self.second_pass_errors: dict[int, dict[EcmwfOpenDataSource, Exception]] = {}
        self.failing_var_names: tuple[str, ...] = self.var_names
        # Counts data requests by source, file name, ensemble member and first variable.
        self.requests: Counter[tuple[EcmwfOpenDataSource, str, int, str]] = Counter()

        config = EcmwfAifsEnsForecastTemplateConfig()
        self.data_vars = [
            item(v for v in config.data_vars if v.name == name)
            for name in self.var_names
        ]
        ds = (
            config.get_template(pd.Timestamp("2025-07-02T06:01"))
            .to_dataset()[list(self.var_names)]
            .isel(
                init_time=slice(init_times),
                lead_time=slice(4),
                ensemble_member=slice(3),
                latitude=slice(5),
                longitude=slice(4),
            )
        )
        for var in ds.data_vars.values():
            var.encoding.update(chunks=(1, 4, 3, 2, 2), shards=(1, 4, 3, 4, 4))
        self.template = xr.DataTree(ds)
        self.store_factory = StoreFactory(
            primary_storage_config=StorageConfig(
                base_path="unused", format=DatasetFormat.ICECHUNK
            ),
            dataset_id=config.dataset_id,
            template_config_version="test",
        )
        template_utils.write_metadata(self.template, self.store_factory)

    def _byte_ranges(
        self,
        _index_path: Path,
        data_vars: list[EcmwfDataVar],
        *,
        ensemble_member: int | None,
    ) -> tuple[list[int], list[int]]:
        member_start = (ensemble_member or 0) * len(self.var_names)
        starts = [member_start + self.var_names.index(v.name) for v in data_vars]
        return starts, [start + 1 for start in starts]

    def _download(
        self,
        url: str,
        *_args: object,
        byte_ranges: tuple[list[int], list[int]] | None = None,
        **_kwargs: object,
    ) -> Path:
        name = Path(url).name
        path = self.tmp_path / f"{name}-{uuid.uuid4().hex}"
        if byte_ranges is None:
            path.touch()
            return path

        member, var_index = divmod(byte_ranges[0][0], len(self.var_names))
        source: EcmwfOpenDataSource = "s3" if "ecmwf-forecasts.s3" in url else "gcs"
        request = (source, name, member, self.var_names[var_index])
        self.requests[request] += 1
        errors = self.download_errors
        if self.requests["s3", *request[1:]] > 1:
            errors = self.second_pass_errors.get(member, errors)
        if (
            name.endswith("-6h-enfo-pf.grib2")
            and self.var_names[var_index] in self.failing_var_names
            and source in errors
        ):
            raise errors[source]
        path.write_text(f"{name} {member}")
        return path

    def _read(
        self, coord: EcmwfAifsEnsForecastSourceFileCoord, data_var: EcmwfDataVar
    ) -> ArrayFloat32:
        assert coord.downloaded_path is not None
        assert coord.downloaded_path.read_text() == (
            f"{Path(coord.get_url()).name} {coord.ensemble_member}"
        )
        step = int(coord.lead_time / pd.Timedelta("6h"))
        rng = np.random.default_rng(
            [
                self.seed,
                coord.init_time.hour,
                self.var_names.index(data_var.name),
                step,
                coord.ensemble_member,
            ]
        )
        # Increases with lead time by plausible amounts for the accumulated variable.
        return (rng.uniform(1e5, 2e5, (5, 4)) + step * 1e6).astype(np.float32)

    def run(
        self,
        *,
        seed: int,
        download_errors: dict[EcmwfOpenDataSource, Exception] | None = None,
        second_pass_errors: dict[int, dict[EcmwfOpenDataSource, Exception]]
        | None = None,
    ) -> dict[str, list[SourceFileResult]]:
        """Second pass errors are keyed by member, and default to the first pass errors."""
        self.seed = seed
        self.download_errors = download_errors or {}
        self.second_pass_errors = second_pass_errors or {}
        self.requests.clear()
        jobs = EcmwfAifsEnsForecastRegionJob.get_jobs(
            self.tmp_path / f"{uuid.uuid4().hex}-tmp.zarr",
            self.template,
            "init_time",
            self.data_vars,
            "test",
        )
        return EcmwfAifsEnsForecastRegionJob.process_worker_jobs(
            jobs, self.store_factory, "main", 0, overwrite_chunks=True
        )

    def read(self) -> xr.Dataset:
        return xr.open_zarr(
            self.store_factory.primary_store(), decode_timedelta=True, chunks=None
        ).load()


@pytest.fixture
def small_store(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _SmallStore:
    return _SmallStore(monkeypatch, tmp_path)


@pytest.fixture
def temperature_store(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _SmallStore:
    return _SmallStore(
        monkeypatch, tmp_path, var_names=("temperature_2m",), init_times=1
    )


_FAILED = {"lead_time": pd.Timedelta("6h"), "ensemble_member": slice(1, None)}
_STEP_AFTER_FAILED = {**_FAILED, "lead_time": pd.Timedelta("12h")}
_ACCUMULATED = "downward_short_wave_radiation_flux_surface"


@pytest.mark.parametrize(
    ("s3_error", "gcs_error", "keep_stored"),
    [
        *[
            pytest.param(
                _http_status_error(s), FileNotFoundError("gcs"), True, id=str(s)
            )
            for s in (500, 504)
        ],
        pytest.param(_http_status_error(503), None, False, id="503-gcs-succeeds"),
        pytest.param(
            FileNotFoundError("s3"), _http_status_error(503), False, id="404-gcs-503"
        ),
        pytest.param(
            _http_status_error(429), FileNotFoundError("gcs"), False, id="throttled-429"
        ),
        pytest.param(
            _http_status_error(429, "upstream status code: 503"),
            FileNotFoundError("gcs"),
            False,
            id="429-with-503-in-body",
        ),
        pytest.param(
            PermissionDeniedError("s3"), FileNotFoundError("gcs"), False, id="403"
        ),
        pytest.param(
            GenericError("HTTP error: request or response body error"),
            FileNotFoundError("gcs"),
            False,
            id="interrupted-body",
        ),
    ],
)
def test_rerun_keeps_stored_fields_only_after_unrecovered_s3_server_error(
    temperature_store: _SmallStore,
    s3_error: Exception,
    gcs_error: Exception | None,
    keep_stored: bool,
) -> None:
    temperature_store.run(seed=1)
    stored = temperature_store.read()["temperature_2m"].sel(_FAILED)
    assert np.isfinite(stored).all()
    errors: dict[EcmwfOpenDataSource, Exception] = {"s3": s3_error}
    if gcs_error is not None:
        errors["gcs"] = gcs_error
    temperature_store.run(seed=2, download_errors=errors)
    rerun = temperature_store.read()["temperature_2m"].sel(_FAILED)

    if keep_stored:
        xr.testing.assert_identical(rerun, stored)
    elif gcs_error is not None:
        assert rerun.isnull().all()
    else:
        temperature_store.run(seed=2)
        updated = temperature_store.read()["temperature_2m"].sel(_FAILED)
        assert (updated != stored).any(("latitude", "longitude")).all()
        xr.testing.assert_identical(rerun, updated)


def test_rerun_keeps_stored_fields_for_a_real_downloader_503(
    temperature_store: _SmallStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(503)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass

    monkeypatch.setattr(
        download, "_CLIENT_OPTIONS", {**download._CLIENT_OPTIONS, "allow_http": True}
    )
    monkeypatch.setattr(
        download, "_RETRY_CONFIG", {**download._RETRY_CONFIG, "max_retries": 0}
    )
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            with pytest.raises(GenericError) as s3_error:
                download.http_download_to_disk(
                    f"http://127.0.0.1:{server.server_port}/{uuid.uuid4().hex}.grib2",
                    temperature_store.store_factory.dataset_id,
                    byte_ranges=([0], [1]),
                )
        finally:
            server.shutdown()
            thread.join()

    temperature_store.run(seed=1)
    stored = temperature_store.read()["temperature_2m"].sel(_FAILED)
    assert np.isfinite(stored).all()
    temperature_store.run(
        seed=2, download_errors={"s3": s3_error.value, "gcs": FileNotFoundError("gcs")}
    )

    xr.testing.assert_identical(
        temperature_store.read()["temperature_2m"].sel(_FAILED), stored
    )


def test_rerun_with_s3_server_error_keeps_stored_values(
    small_store: _SmallStore,
) -> None:
    small_store.run(seed=1)
    expected = small_store.read()
    small_store.run(seed=2)
    stored = small_store.read()
    small_store.run(
        seed=1,
        download_errors={
            "s3": _http_status_error(503),
            "gcs": FileNotFoundError("gcs"),
        },
    )

    for name in small_store.var_names:
        if name == _ACCUMULATED:
            assert np.isfinite(stored[name].sel(_STEP_AFTER_FAILED)).all()
            expected[name].loc[_FAILED] = np.nan
            expected[name].loc[_STEP_AFTER_FAILED] = np.nan
        else:
            assert np.isfinite(stored[name]).all()
            assert (stored[name] != expected[name]).any(("latitude", "longitude")).all()
            expected[name].loc[_FAILED] = stored[name].sel(_FAILED)
    xr.testing.assert_identical(small_store.read(), expected)


def test_rerun_keeps_stored_values_only_for_variables_in_the_failed_download(
    small_store: _SmallStore,
) -> None:
    small_store.run(seed=1)
    expected = small_store.read()
    small_store.run(seed=2)
    stored = small_store.read()
    small_store.failing_var_names = ("temperature_2m", "geopotential_height_500hpa")
    small_store.run(
        seed=1,
        download_errors={
            "s3": _http_status_error(503),
            "gcs": FileNotFoundError("gcs"),
        },
    )

    for name in small_store.failing_var_names:
        assert np.isfinite(stored[name]).all()
        expected[name].loc[_FAILED] = stored[name].sel(_FAILED)
    xr.testing.assert_identical(small_store.read(), expected)


def test_second_pass_recovers_only_failed_downloads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    var_names = ("temperature_2m", "geopotential_height_500hpa")
    store = _SmallStore(monkeypatch, tmp_path, var_names=var_names, init_times=1)
    store.run(seed=1)
    stored = store.read()
    clean_results = store.run(seed=2)
    expected = store.read()
    store.run(seed=1)

    results = store.run(
        seed=2,
        download_errors={
            "s3": _http_status_error(503),
            "gcs": FileNotFoundError("gcs"),
        },
        second_pass_errors={1: {}},
    )

    failed_file = "20250702000000-6h-enfo-pf.grib2"
    assert {request: n for request, n in store.requests.items() if n > 1} == {
        ("s3", failed_file, 1, "temperature_2m"): 2,
        ("s3", failed_file, 2, "temperature_2m"): 2,
        ("gcs", failed_file, 2, "temperature_2m"): 2,
    }

    unresolved = {"lead_time": pd.Timedelta("6h"), "ensemble_member": 2}
    for name in var_names:
        assert (stored[name] != expected[name]).any(("latitude", "longitude")).all()
        expected[name].loc[unresolved] = stored[name].sel(unresolved)
        assert results[name] == [
            result
            for result in clean_results[name]
            if not unresolved.items() <= dict(result.out_loc).items()
        ]
        assert {r.status for r in results[name]} == {SourceFileStatus.Succeeded}
    xr.testing.assert_identical(store.read(), expected)


@pytest.mark.parametrize("s3_server_error_pass", [1, 2])
def test_s3_server_error_in_either_pass_keeps_stored_fields(
    temperature_store: _SmallStore, s3_server_error_pass: int
) -> None:
    temperature_store.run(seed=1)
    stored = temperature_store.read()["temperature_2m"].sel(_FAILED)
    not_found: dict[EcmwfOpenDataSource, Exception] = {
        "s3": FileNotFoundError("s3"),
        "gcs": FileNotFoundError("gcs"),
    }
    server_error: dict[EcmwfOpenDataSource, Exception] = {
        **not_found,
        "s3": _http_status_error(503),
    }
    first, second = (
        (server_error, not_found)
        if s3_server_error_pass == 1
        else (not_found, server_error)
    )

    temperature_store.run(
        seed=2, download_errors=first, second_pass_errors={1: second, 2: second}
    )

    xr.testing.assert_identical(
        temperature_store.read()["temperature_2m"].sel(_FAILED), stored
    )


def test_clean_group_is_downloaded_once(small_store: _SmallStore) -> None:
    small_store.run(seed=1)

    # 2 init times x 4 lead times x 3 members x 2 download groups
    assert len(small_store.requests) == 2 * 4 * 3 * 2
    assert set(small_store.requests.values()) == {1}


@pytest.mark.parametrize("denied_pass", [1, 2])
def test_source_access_error_propagates_from_either_pass(
    temperature_store: _SmallStore, denied_pass: int
) -> None:
    denied: dict[EcmwfOpenDataSource, Exception] = {"s3": SourceAccessError("denied")}
    not_found: dict[EcmwfOpenDataSource, Exception] = {
        "s3": FileNotFoundError("s3"),
        "gcs": FileNotFoundError("gcs"),
    }

    with pytest.raises(SourceAccessError):
        temperature_store.run(
            seed=1,
            download_errors=denied if denied_pass == 1 else not_found,
            second_pass_errors={1: denied, 2: denied},
        )

    assert max(temperature_store.requests.values()) == denied_pass


def test_keeping_stored_values_does_not_list_the_store(
    small_store: _SmallStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Listing an Icechunk store blocks the event loop a concurrent upload is waiting on."""
    list_dir = Mock(side_effect=AssertionError("listed the store"))
    monkeypatch.setattr(IcechunkStore, "list_dir", list_dir)

    small_store.run(
        seed=1,
        download_errors={
            "s3": _http_status_error(503),
            "gcs": FileNotFoundError("gcs"),
        },
    )

    assert list_dir.call_count == 0


def test_first_run_with_s3_server_error_writes_nan(small_store: _SmallStore) -> None:
    small_store.run(
        seed=1,
        download_errors={
            "s3": _http_status_error(503),
            "gcs": FileNotFoundError("gcs"),
        },
    )

    first = small_store.read()
    for name in small_store.var_names:
        assert first[name].sel(_FAILED).isnull().all()
    assert np.isfinite(first["temperature_2m"].sel(ensemble_member=0)).all()


def test_rerun_does_not_read_stored_chunks_without_s3_server_error(
    temperature_store: _SmallStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    temperature_store.run(seed=1)
    get = IcechunkStore.get
    chunk_reads: list[str] = []

    async def track_get(
        store: IcechunkStore,
        key: str,
        prototype: BufferPrototype,
        byte_range: ByteRequest | None = None,
    ) -> Buffer | None:
        if "/c/" in key:
            chunk_reads.append(key)
        return await get(store, key, prototype, byte_range)

    with monkeypatch.context() as patch:
        patch.setattr(IcechunkStore, "get", track_get)
        temperature_store.run(seed=2)
        assert not chunk_reads

        temperature_store.run(
            seed=3,
            download_errors={
                "s3": _http_status_error(503),
                "gcs": FileNotFoundError("gcs"),
            },
        )
        assert chunk_reads
        chunk_reads.clear()

        temperature_store.run(
            seed=4,
            download_errors={
                "s3": FileNotFoundError("s3"),
                "gcs": FileNotFoundError("gcs"),
            },
        )
        assert not chunk_reads

    assert temperature_store.read()["temperature_2m"].sel(_FAILED).isnull().all()


def test_read_data(monkeypatch: pytest.MonkeyPatch) -> None:
    config = EcmwfAifsEnsForecastTemplateConfig()
    region_job = EcmwfAifsEnsForecastRegionJob.model_construct(
        tmp_store=Mock(),
        template_ds=Mock(),
        data_vars=config.data_vars,
        append_dim=config.append_dim,
        region=slice(0, 1),
        reformat_job_name="test",
    )
    t2m_var = item(v for v in config.data_vars if v.name == "temperature_2m")
    coord = EcmwfAifsEnsForecastSourceFileCoord(
        init_time=pd.Timestamp("2025-07-02T00:00"),
        lead_time=pd.Timedelta("6h"),
        ensemble_member=1,
        data_var_group=[t2m_var],
        downloaded_path=Path("fake/path.grib2"),
    )

    rasterio_reader = Mock()
    rasterio_reader.__enter__ = Mock(return_value=rasterio_reader)
    rasterio_reader.__exit__ = Mock(return_value=False)
    rasterio_reader.count = 1
    rasterio_reader.descriptions = ['2[m] HTGL="Specified height level above ground"']
    rasterio_reader.tags = Mock(return_value={"GRIB_COMMENT": "Temperature [C]"})
    test_data = np.ones((721, 1440), dtype=np.float32)
    rasterio_reader.read = Mock(return_value=test_data)
    monkeypatch.setattr(
        "reformatters.ecmwf.aifs_ens.forecast.region_job.rasterio.open",
        Mock(return_value=rasterio_reader),
    )

    result = region_job.read_data(coord, t2m_var)

    assert np.array_equal(result, test_data)
    assert result.dtype == np.float32
    rasterio_reader.read.assert_called_once_with(1, out_dtype=np.float32)


def test_read_data_alt_precip_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    """tp variable can be read using alt GRIB metadata (table v34+)."""
    config = EcmwfAifsEnsForecastTemplateConfig()
    region_job = EcmwfAifsEnsForecastRegionJob.model_construct(
        tmp_store=Mock(),
        template_ds=Mock(),
        data_vars=config.data_vars,
        append_dim=config.append_dim,
        region=slice(0, 1),
        reformat_job_name="test",
    )

    precip_var = item(v for v in config.data_vars if v.name == "precipitation_surface")
    coord = EcmwfAifsEnsForecastSourceFileCoord(
        init_time=pd.Timestamp("2025-07-02T00:00"),
        lead_time=pd.Timedelta("6h"),
        ensemble_member=0,
        data_var_group=[precip_var],
        downloaded_path=Path("fake/path.grib2"),
    )

    rasterio_reader = Mock()
    rasterio_reader.__enter__ = Mock(return_value=rasterio_reader)
    rasterio_reader.__exit__ = Mock(return_value=False)
    rasterio_reader.count = 1
    rasterio_reader.descriptions = ['0[-] SFC="Ground or water surface"']
    rasterio_reader.tags = Mock(
        return_value={"GRIB_COMMENT": "Total precipitation rate [kg/(m^2*s)]"}
    )
    test_data = np.ones((721, 1440), dtype=np.float32) * 0.001
    rasterio_reader.read = Mock(return_value=test_data)
    monkeypatch.setattr(
        "reformatters.ecmwf.aifs_ens.forecast.region_job.rasterio.open",
        Mock(return_value=rasterio_reader),
    )

    result = region_job.read_data(coord, precip_var)
    assert np.array_equal(result, test_data)
    rasterio_reader.read.assert_called_once_with(1, out_dtype=np.float32)


def test_apply_data_transformations_scale_factor() -> None:
    config = EcmwfAifsEnsForecastTemplateConfig()
    region_job = EcmwfAifsEnsForecastRegionJob.model_construct(
        tmp_store=Mock(),
        template_ds=Mock(),
        data_vars=config.data_vars,
        append_dim=config.append_dim,
        region=slice(0, 1),
        reformat_job_name="test",
    )

    gh500_var = item(
        v for v in config.data_vars if v.name == "geopotential_height_500hpa"
    )
    assert gh500_var.internal_attrs.scale_factor is not None

    raw_z = 49000.0
    data = np.full((1, 2, 1, 721, 1440), raw_z, dtype=np.float32)
    data_array = xr.DataArray(
        data,
        dims=("init_time", "lead_time", "ensemble_member", "latitude", "longitude"),
    )

    region_job.apply_data_transformations(data_array, gh500_var)

    expected_gh = raw_z * gh500_var.internal_attrs.scale_factor
    np.testing.assert_allclose(data_array.values, expected_gh, atol=1.0)


def test_operational_update_jobs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config = EcmwfAifsEnsForecastTemplateConfig()
    store_factory = StoreFactory(
        primary_storage_config=StorageConfig(
            base_path="fake-prod-path",
            format=DatasetFormat.ZARR3,
        ),
        dataset_id="test-dataset-ecmwf-aifs-ens",
        template_config_version="test-version",
    )

    monkeypatch.setattr(
        pd.Timestamp,
        "now",
        classmethod(lambda *args, **kwargs: pd.Timestamp("2025-07-04T18:00:00")),
    )
    existing_ds = config.get_template(pd.Timestamp("2025-07-02T06:01"))
    template_utils.write_metadata(existing_ds, store_factory)

    jobs, template_ds = EcmwfAifsEnsForecastRegionJob.operational_update_jobs(
        primary_store=store_factory.primary_store(),
        tmp_store=tmp_path / "tmp_ds.zarr",
        get_template_fn=config.get_template,
        append_dim=config.append_dim,
        all_data_vars=config.data_vars,
        reformat_job_name="test_job",
        job_reference_time=pd.Timestamp("2025-07-02T18:00"),
    )

    assert template_ds.init_time.max() == pd.Timestamp("2025-07-02T12:00")
    # 2 regions (06z reprocess + new 12z) x ceil(17 vars / max_vars_per_job=4) = 10
    n_regions = 2
    n_jobs_per_region = -(-len(config.data_vars) // 4)
    assert len(jobs) == n_regions * n_jobs_per_region
    for job in jobs:
        assert isinstance(job, EcmwfAifsEnsForecastRegionJob)
    all_job_vars = {v.name for job in jobs for v in job.data_vars}
    expected_vars = {v.name for v in config.data_vars}
    assert all_job_vars == expected_vars


@pytest.mark.slow
def test_download_file_from_ecmwf_open_data() -> None:
    """Download a single recent ECMWF AIFS-ENS pf file and read all template variables.

    Scoped to a single (init_time, lead_time, ensemble_member) so only one grib file
    is fetched. The cf and pf URL/index paths are covered separately by the
    test_download_file_cf_waits_longer_to_retry_both_requests and
    test_download_file_pf tests.
    """
    template_config = EcmwfAifsEnsForecastTemplateConfig()
    init_time = (pd.Timestamp.now() - pd.Timedelta(days=5)).floor("D")

    full_template = template_config.get_template(init_time + pd.Timedelta(days=1))
    region_job = EcmwfAifsEnsForecastRegionJob.model_construct(
        tmp_store=Mock(),
        template_ds=full_template,
        data_vars=template_config.data_vars,
        append_dim=template_config.append_dim,
        region=slice(0, 1),
        reformat_job_name="test",
    )

    test_ds = full_template.sel(
        init_time=[init_time],
        lead_time=[pd.Timedelta("6h")],
        ensemble_member=[1],  # first pf (perturbed) member
    ).to_dataset()

    def check_data_var(data_var: EcmwfDataVar) -> None:
        for source_coord in region_job.generate_source_file_coords(test_ds, [data_var]):
            downloaded_coord = replace(
                source_coord, downloaded_path=region_job.download_file(source_coord)
            )
            data = region_job.read_data(downloaded_coord, data_var)
            assert data.shape == (721, 1440), (
                f"{data_var.name}: expected shape (721, 1440), got {data.shape}"
            )
            assert np.all(np.isfinite(data)), (
                f"Non-finite values for {data_var.name} at "
                f"lead_time={source_coord.lead_time}, "
                f"ensemble_member={source_coord.ensemble_member}"
            )

    all_data_vars = [
        data_var
        for group in EcmwfAifsEnsForecastRegionJob.source_file_var_groups(
            template_config.data_vars
        )
        for data_var in group
    ]
    with ThreadPoolExecutor() as executor:
        list(executor.map(check_data_var, all_data_vars))
