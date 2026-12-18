from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import pytest
import rasterio
import requests
import urllib3
import xarray as xr
from urllib3.connection import HTTPSConnection

from reformatters.common.download import is_not_found
from reformatters.common.pydantic import replace
from reformatters.common.region_job import SourceFileStatus
from reformatters.nasa.imerg.analysis_early.region_job import (
    NasaImergAnalysisEarlyRegionJob,
)
from reformatters.nasa.imerg.analysis_early.template_config import (
    NasaImergAnalysisEarlyTemplateConfig,
)
from reformatters.nasa.imerg.analysis_late.region_job import (
    NasaImergAnalysisLateRegionJob,
)
from reformatters.nasa.imerg.region_job import (
    _HDF5_MAGIC,
    _JSIMPSON_MAX_AGE,
    NasaImergAnalysisSourceFileCoord,
)
from reformatters.nasa.imerg.template_config import (
    GRID_LAT_SIZE,
    GRID_LON_SIZE,
    MM_PER_HR_TO_KG_M2_S,
    SOURCE_FILL_VALUE,
)
from reformatters.nasa.nasa_auth import _session_with_retries


def test_variant_region_jobs_carry_run() -> None:
    assert NasaImergAnalysisEarlyRegionJob.model_fields["run"].default == "early"
    assert NasaImergAnalysisLateRegionJob.model_fields["run"].default == "late"


def test_version_computed_from_time() -> None:
    # The V07B->V07C switchover time differs per run.
    early_before = NasaImergAnalysisSourceFileCoord(
        run="early", time=pd.Timestamp("2026-03-03T23:30")
    )
    early_on = NasaImergAnalysisSourceFileCoord(
        run="early", time=pd.Timestamp("2026-03-04T00:00")
    )
    assert early_before.version == "V07B"
    assert early_on.version == "V07C"

    late_before = NasaImergAnalysisSourceFileCoord(
        run="late", time=pd.Timestamp("2026-03-03T13:30")
    )
    late_on = NasaImergAnalysisSourceFileCoord(
        run="late", time=pd.Timestamp("2026-03-03T14:00")
    )
    assert late_before.version == "V07B"
    assert late_on.version == "V07C"


def test_gesdisc_url_early_v07c() -> None:
    coord = NasaImergAnalysisSourceFileCoord(
        run="early", time=pd.Timestamp("2026-05-26T00:00")
    )
    assert coord.get_url("gesdisc") == (
        "https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHHE.07/2026/146/"
        "3B-HHR-E.MS.MRG.3IMERG.20260526-S000000-E002959.0000.V07C.HDF5"
    )


def test_gesdisc_url_late_v07b_day_of_year() -> None:
    coord = NasaImergAnalysisSourceFileCoord(
        run="late", time=pd.Timestamp("2024-01-15T00:00")
    )
    assert coord.get_url("gesdisc") == (
        "https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHHL.07/2024/015/"
        "3B-HHR-L.MS.MRG.3IMERG.20240115-S000000-E002959.0000.V07B.HDF5"
    )


@pytest.mark.parametrize(
    ("time", "directory"),
    [
        ("2024-01-01", "2024/001"),
        ("2024-02-29", "2024/060"),
        ("2024-03-01", "2024/061"),
        ("2024-12-31", "2024/366"),
        ("2025-12-31", "2025/365"),
    ],
)
def test_gesdisc_url_calendar_boundaries(time: str, directory: str) -> None:
    coord = NasaImergAnalysisSourceFileCoord(run="late", time=pd.Timestamp(time))
    assert f"/GPM_3IMERGHHL.07/{directory}/" in coord.get_url("gesdisc")


def test_jsimpson_url_and_half_hour_fields() -> None:
    coord = NasaImergAnalysisSourceFileCoord(
        run="early", time=pd.Timestamp("2026-05-26T12:30")
    )
    # 12:30 -> S123000-E125959, minutes-into-day 12*60+30 = 750
    assert coord.get_url("jsimpson") == (
        "https://jsimpsonhttps.pps.eosdis.nasa.gov/imerg/early/202605/"
        "3B-HHR-E.MS.MRG.3IMERG.20260526-S123000-E125959.0750.V07C.RT-H5"
    )


def test_get_url_version_override() -> None:
    coord = NasaImergAnalysisSourceFileCoord(
        run="early", time=pd.Timestamp("2026-05-26T00:00")
    )
    assert ".V07B.HDF5" in coord.get_url("gesdisc", version="V07B")


def test_candidate_urls_recent_prefers_jsimpson() -> None:
    time = pd.Timestamp.now().floor("30min") - pd.Timedelta(hours=6)
    candidates = NasaImergAnalysisSourceFileCoord(
        run="early", time=time
    ).candidate_urls()
    sources = [source for source, _ in candidates]
    # Recent granule: jsimpson first, GES DISC fallback; each with both versions.
    assert sources == ["jsimpson", "jsimpson", "gesdisc", "gesdisc"]


def test_candidate_urls_old_prefers_gesdisc() -> None:
    time = pd.Timestamp("2001-06-15T00:00")
    assert time < pd.Timestamp.now() - _JSIMPSON_MAX_AGE
    candidates = NasaImergAnalysisSourceFileCoord(
        run="late", time=time
    ).candidate_urls()
    sources = [source for source, _ in candidates]
    # Old granule: GES DISC only (both versions); jsimpson's rolling window can't hold
    # data this old, so it is never tried.
    assert sources == ["gesdisc", "gesdisc"]


def _job() -> NasaImergAnalysisEarlyRegionJob:
    return NasaImergAnalysisEarlyRegionJob(
        tmp_store=Path("unused.zarr"),
        template_ds=xr.DataTree(
            xr.Dataset(attrs={"dataset_id": "nasa-imerg-analysis-early"})
        ),
        data_vars=list(NasaImergAnalysisEarlyTemplateConfig().data_vars),
        append_dim="time",
        region=slice(0, 1),
        reformat_job_name="test",
    )


def _fake_response(body: bytes) -> MagicMock:
    response = MagicMock()
    response.status_code = 200
    response.raise_for_status.return_value = None
    response.iter_content.return_value = [body]
    return response


def _recent_coord() -> NasaImergAnalysisSourceFileCoord:
    return NasaImergAnalysisSourceFileCoord(
        run="early", time=pd.Timestamp.now().floor("30min") - pd.Timedelta(hours=6)
    )


def _patch_sessions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    pps: MagicMock,
    earthdata: MagicMock,
) -> None:
    monkeypatch.setattr("reformatters.common.retry.time.sleep", lambda _seconds: None)
    monkeypatch.setattr("rasterio.open", MagicMock())
    monkeypatch.setattr("reformatters.common.download.DOWNLOAD_DIR", tmp_path)
    monkeypatch.setattr(
        "reformatters.nasa.imerg.region_job.get_pps_session", lambda: pps
    )
    monkeypatch.setattr(
        "reformatters.nasa.imerg.region_job.get_earthdata_session", lambda: earthdata
    )


@pytest.mark.parametrize(
    "failure", ["502", "connection-reset", "read-timeout", "truncated-body"]
)
def test_download_switches_gesdisc_to_single_attempts_and_recovers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    failure: str,
) -> None:
    first = NasaImergAnalysisSourceFileCoord(
        run="early", time=pd.Timestamp("2001-06-15")
    )
    later = replace(first, time=first.time + pd.Timedelta(minutes=30))
    body = _HDF5_MAGIC + b"granule"
    requests_sent: list[str] = []
    recovered = False
    full_attempts = 2 if failure == "truncated-body" else 12

    class TruncatedBody(BytesIO):
        def read(self, _size: int | None = -1, /) -> bytes:
            raise OSError("Connection dropped while reading the body")

    def assert_full_retries(job: NasaImergAnalysisEarlyRegionJob) -> None:
        requests_sent.clear()
        (failed,) = job._download_processing_group([first], [])
        assert failed.status == SourceFileStatus.DownloadFailed
        assert requests_sent == [urlparse(first.get_url()).path] * full_attempts

    def request(
        pool: urllib3.HTTPSConnectionPool,
        conn: HTTPSConnection,
        _method: str,
        url: str,
        **_kwargs: object,
    ) -> urllib3.HTTPResponse:
        requests_sent.append(url)
        if recovered:
            return urllib3.HTTPResponse(
                status=200, body=BytesIO(body), preload_content=False
            )
        if failure == "connection-reset":
            raise urllib3.exceptions.NewConnectionError(conn, "Connection reset")
        if failure == "read-timeout":
            raise urllib3.exceptions.ReadTimeoutError(pool, url, "Read timed out")
        if failure == "truncated-body":
            return urllib3.HTTPResponse(
                status=200, body=TruncatedBody(body), preload_content=False
            )
        return urllib3.HTTPResponse(status=502)

    monkeypatch.setattr(urllib3.HTTPSConnectionPool, "_make_request", request)
    pps = MagicMock()
    pps.get.return_value = _fake_response(body)
    with _session_with_retries() as session:
        session.trust_env = False
        _patch_sessions(
            monkeypatch, tmp_path, pps=pps, earthdata=MagicMock(wraps=session)
        )
        sleep = MagicMock()
        monkeypatch.setattr("reformatters.common.retry.time.sleep", sleep)
        job = _job()
        assert_full_retries(job)

        sleep.reset_mock()
        requests_sent.clear()
        (failed,) = job._download_processing_group([later], [])
        assert failed.status == SourceFileStatus.DownloadFailed
        assert job.download_file(_recent_coord()).read_bytes() == body
        pps.get.assert_called_once()
        assert requests_sent == [urlparse(later.get_url()).path]
        sleep.assert_not_called()

        requests_sent.clear()
        recovered = True
        assert job.download_file(later).read_bytes() == body
        assert requests_sent == [urlparse(later.get_url()).path]

        recovered = False
        assert_full_retries(job)
        assert_full_retries(_job())
    first_drop, restore, second_drop, fresh_drop = [
        record
        for record in caplog.records
        if record.levelname == "WARNING"
        and record.name == "reformatters.nasa.imerg.region_job"
    ]
    cause = {
        "502": "502",
        "connection-reset": "Connection reset",
        "read-timeout": "Read timed out",
        "truncated-body": "Connection dropped",
    }[failure]
    for warning in (first_drop, second_drop, fresh_drop):
        assert "single GES DISC attempts" in warning.message
        assert cause in warning.message
    assert "Restored full GES DISC retries" in restore.message


@pytest.mark.parametrize(
    "transient_502s", [0, 1, 6], ids=["healthy", "transient-502", "outer-retry"]
)
def test_download_keeps_using_gesdisc_when_adapter_returns_a_granule(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, transient_502s: int
) -> None:
    first = NasaImergAnalysisSourceFileCoord(
        run="early", time=pd.Timestamp("2001-06-15")
    )
    later = replace(first, time=first.time + pd.Timedelta(minutes=30))
    body = _HDF5_MAGIC + b"granule"
    requests_sent: list[str] = []
    elapsed = 0.0

    def advance(seconds: float) -> None:
        nonlocal elapsed
        elapsed += seconds

    def request(
        _pool: urllib3.HTTPSConnectionPool,
        _conn: HTTPSConnection,
        _method: str,
        url: str,
        **_kwargs: object,
    ) -> urllib3.HTTPResponse:
        requests_sent.append(url)
        if (
            url == urlparse(later.get_url()).path and requests_sent.count(url) == 1
        ) or len(requests_sent) <= transient_502s:
            advance(15)
            return urllib3.HTTPResponse(status=502)
        return urllib3.HTTPResponse(
            status=200, body=BytesIO(body), preload_content=False
        )

    monkeypatch.setattr(urllib3.HTTPSConnectionPool, "_make_request", request)
    monkeypatch.setattr(
        "reformatters.nasa.imerg.region_job.monotonic", lambda: elapsed, raising=False
    )
    with _session_with_retries() as session:
        session.trust_env = False
        pps = MagicMock()
        _patch_sessions(
            monkeypatch, tmp_path, pps=pps, earthdata=MagicMock(wraps=session)
        )
        monkeypatch.setattr("reformatters.common.retry.time.sleep", advance)
        job = _job()
        assert job.download_file(first).read_bytes() == body
        assert job.download_file(later).read_bytes() == body
        pps.get.assert_not_called()

    assert requests_sent == [
        *[urlparse(first.get_url()).path] * (transient_502s + 1),
        urlparse(later.get_url()).path,
        urlparse(later.get_url()).path,
    ]


def test_gesdisc_retry_limit_stops_outage_and_bounds_each_redirect_hop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    coord = NasaImergAnalysisSourceFileCoord(
        run="early", time=pd.Timestamp("2001-06-15")
    )
    later = replace(coord, time=coord.time + pd.Timedelta(minutes=30))
    archive = "data.gesdisc.earthdata.nasa.gov"
    login = "urs.earthdata.nasa.gov"
    hops: list[str] = []
    elapsed = 0.0
    redirected_probe = False

    def advance(seconds: float) -> None:
        nonlocal elapsed
        elapsed += seconds

    def request(
        pool: urllib3.HTTPSConnectionPool,
        _conn: HTTPSConnection,
        _method: str,
        url: str,
        *,
        timeout: urllib3.Timeout,
        **_kwargs: object,
    ) -> urllib3.HTTPResponse:
        hops.append(pool.host)
        if not redirected_probe:
            advance(15)
            return urllib3.HTTPResponse(status=502)
        assert timeout.connect_timeout == 3
        assert timeout.read_timeout == 10
        advance(13)
        if len(hops) <= 2:
            location = (
                f"https://{login}/oauth/authorize"
                if len(hops) == 1
                else f"https://{archive}/authorized"
            )
            return urllib3.HTTPResponse(
                status=302, headers={"Location": location}, body=BytesIO(b"")
            )
        raise urllib3.exceptions.ReadTimeoutError(pool, url, "Read timed out")

    monkeypatch.setattr(urllib3.HTTPSConnectionPool, "_make_request", request)
    with _session_with_retries() as session:
        session.trust_env = False
        _patch_sessions(
            monkeypatch, tmp_path, pps=MagicMock(), earthdata=MagicMock(wraps=session)
        )
        monkeypatch.setattr("reformatters.common.retry.time.sleep", advance)
        job = _job()
        (failed,) = job._download_processing_group([coord], [])
        assert failed.status == SourceFileStatus.DownloadFailed
        assert len(hops) == 12
        assert 240 <= elapsed < 245

        hops.clear()
        elapsed = 0
        redirected_probe = True
        (failed,) = job._download_processing_group([later], [])
        assert failed.status == SourceFileStatus.DownloadFailed
        assert hops == [archive, login, archive]
        assert elapsed == 39


def test_gesdisc_rate_limit_exhaustion_does_not_reduce_retries(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    first = NasaImergAnalysisSourceFileCoord(
        run="early", time=pd.Timestamp("2001-06-15")
    )
    later = replace(first, time=first.time + pd.Timedelta(minutes=30))
    body = _HDF5_MAGIC + b"granule"
    requests_sent: list[str] = []

    def request(
        _pool: urllib3.HTTPSConnectionPool,
        _conn: HTTPSConnection,
        _method: str,
        url: str,
        **_kwargs: object,
    ) -> urllib3.HTTPResponse:
        requests_sent.append(url)
        if url == urlparse(first.get_url()).path:
            return urllib3.HTTPResponse(status=429)
        if requests_sent.count(url) == 1:
            return urllib3.HTTPResponse(status=502)
        return urllib3.HTTPResponse(
            status=200, body=BytesIO(body), preload_content=False
        )

    monkeypatch.setattr(urllib3.HTTPSConnectionPool, "_make_request", request)
    with _session_with_retries() as session:
        session.trust_env = False
        _patch_sessions(
            monkeypatch, tmp_path, pps=MagicMock(), earthdata=MagicMock(wraps=session)
        )
        job = _job()
        with pytest.raises(requests.exceptions.RetryError, match="429"):
            job.download_file(first)
        assert requests_sent == [urlparse(first.get_url()).path] * 36
        assert job.download_file(later).read_bytes() == body
        assert requests_sent[-2:] == [urlparse(later.get_url()).path] * 2
    assert not [record for record in caplog.records if record.levelname == "WARNING"]


def test_download_file_falls_through_connection_error_to_archive(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # jsimpson resets the connection for a not-yet-published granule; the GES DISC
    # archive candidate must still be tried rather than the whole attempt aborting.
    jsimpson = MagicMock()
    jsimpson.get.side_effect = requests.ConnectionError("Connection reset by peer")
    gesdisc = MagicMock()
    gesdisc.get.return_value = _fake_response(_HDF5_MAGIC + b"granule-bytes")
    _patch_sessions(monkeypatch, tmp_path, pps=jsimpson, earthdata=gesdisc)

    path = _job().download_file(_recent_coord())

    assert path.read_bytes().startswith(_HDF5_MAGIC)
    assert jsimpson.get.called
    assert gesdisc.get.called
    assert not caplog.records


@pytest.mark.parametrize("status", [200, 404])
def test_download_file_rejects_non_hdf5_body(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, status: int
) -> None:
    # GES DISC returns an HTML/JSON error body (not a 404) for a not-yet-published
    # granule; a non-HDF5 body must never be handed to the reader as a granule.
    session = MagicMock()
    session.get.return_value = _fake_response(b"<html>not found</html>")
    session.get.return_value.status_code = status
    _patch_sessions(monkeypatch, tmp_path, pps=session, earthdata=session)

    coord = NasaImergAnalysisSourceFileCoord(
        run="early", time=pd.Timestamp("2001-06-15")
    )
    job = _job()
    with pytest.raises(FileNotFoundError) as caught:
        job.download_file(coord)
    assert coord.candidate_urls()[-1][1] in str(caught.value)
    assert ("404 Not Found" if status == 404 else "Non-HDF5 body") in str(caught.value)
    session.get.return_value = _fake_response(_HDF5_MAGIC + b"next-granule")
    later = replace(coord, time=coord.time + pd.Timedelta(minutes=30))
    assert job.download_file(later).read_bytes() == _HDF5_MAGIC + b"next-granule"


def test_download_file_reports_archive_connection_failure_after_pps_resets(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    session = MagicMock()
    session.get.side_effect = requests.ConnectionError("Connection reset by peer")
    _patch_sessions(monkeypatch, tmp_path, pps=session, earthdata=session)

    coord = _recent_coord()
    with pytest.raises(requests.ConnectionError) as caught:
        _job().download_file(coord)
    assert "Connection reset by peer" in str(caught.value)
    assert session.get.call_count == 6


def test_download_file_falls_through_unreadable_hdf5_to_archive(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    session = MagicMock()
    session.get.return_value = _fake_response(_HDF5_MAGIC + b"granule-bytes")
    _patch_sessions(monkeypatch, tmp_path, pps=session, earthdata=session)
    reader = MagicMock()
    reader.side_effect = [
        MagicMock(),
        rasterio.errors.RasterioIOError("bad object header version number"),
        MagicMock(),
        rasterio.errors.RasterioIOError("bad object header version number"),
        MagicMock(),
        MagicMock(),
    ]
    monkeypatch.setattr("rasterio.open", reader)

    coord = _recent_coord()
    path = _job().download_file(coord)

    assert path.suffix == ".HDF5"
    assert session.get.call_args.args[0] == coord.get_url("gesdisc")
    assert reader.call_count == 6


@pytest.mark.parametrize("fallback_status", [200, 404])
def test_download_file_rejects_magic_valid_unreadable_hdf5(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fallback_status: int
) -> None:
    open_raster = rasterio.open
    session = MagicMock()
    unreadable = _fake_response(_HDF5_MAGIC + b"invalid-hdf5")
    fallback = _fake_response(_HDF5_MAGIC + b"invalid-hdf5")
    fallback.status_code = fallback_status
    session.get.side_effect = [unreadable, fallback, fallback, fallback] * 6
    _patch_sessions(monkeypatch, tmp_path, pps=session, earthdata=session)
    monkeypatch.setattr("rasterio.open", open_raster)

    with pytest.raises(ValueError, match="Unreadable HDF5 body") as caught:
        _job().download_file(_recent_coord())
    assert not is_not_found(caught.value)


def test_read_data_masks_exact_sentinel_and_scales(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Source band is (lon, lat). One cell is the fill sentinel, the rest is 36 mm/hr.
    raw = np.full((GRID_LON_SIZE, GRID_LAT_SIZE), 36.0, dtype=np.float32)
    raw[0, 0] = np.float32(SOURCE_FILL_VALUE)

    reader = MagicMock()
    reader.read.return_value = raw
    reader.__enter__ = lambda self: self
    reader.__exit__ = lambda self, *args: None
    monkeypatch.setattr("rasterio.open", lambda _path: reader)

    job = _job()
    precip = next(v for v in job.data_vars if v.name == "precipitation_surface")
    coord = replace(
        NasaImergAnalysisSourceFileCoord(run="early", time=pd.Timestamp("2001-06-15")),
        downloaded_path=Path("granule.HDF5"),
    )
    data = job.read_data(coord, precip)

    assert data.shape == (GRID_LAT_SIZE, GRID_LON_SIZE)
    # The sentinel cell (source lon=0, lat=0 -> south pole after flip) becomes NaN.
    assert np.isnan(data[-1, 0])
    # A valid cell is scaled mm/hr -> kg m-2 s-1 and never spuriously masked.
    np.testing.assert_allclose(data[0, 0], 36.0 * MM_PER_HR_TO_KG_M2_S, rtol=1e-6)
    assert np.isfinite(data).mean() > 0.999
