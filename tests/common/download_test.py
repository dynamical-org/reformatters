from collections.abc import Iterator, Sequence
from datetime import timedelta
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import count
from pathlib import Path
from threading import Thread
from unittest.mock import MagicMock, Mock, patch

import httpx
import obstore.store
import pytest
import requests
from obstore.exceptions import GenericError, PermissionDeniedError

from reformatters.common import download as download_module
from reformatters.common.download import (
    DOWNLOAD_DIR,
    _parse_multipart_byteranges,
    byte_ranges_digest,
    download_to_disk,
    gcs_download_to_disk,
    gcs_store,
    get_local_path,
    http_download_to_disk,
    http_status_code,
    http_store,
    httpx_download_to_disk,
    httpx_get,
    is_not_found,
    s3_download_to_disk,
    s3_read_bytes,
    s3_store,
)


def _httpx_error(status_code: int) -> httpx.HTTPStatusError:
    return httpx.HTTPStatusError(
        message=f"Client error '{status_code}'",
        request=httpx.Request("GET", "https://example.com/file"),
        response=httpx.Response(status_code),
    )


def _requests_error(status_code: int) -> requests.exceptions.HTTPError:
    response = requests.Response()
    response.status_code = status_code
    return requests.exceptions.HTTPError(
        f"{status_code} Client Error", response=response
    )


def test_http_status_code_httpx() -> None:
    assert http_status_code(_httpx_error(404)) == 404


def test_http_status_code_requests() -> None:
    assert http_status_code(_requests_error(403)) == 403


def test_http_status_code_requests_without_response() -> None:
    assert http_status_code(requests.exceptions.HTTPError("no response")) is None


def test_http_status_code_other_exception() -> None:
    assert http_status_code(FileNotFoundError("missing")) is None


def _obstore_invalid_range_error(actual_object_size: int) -> GenericError:
    return GenericError(
        "Generic HTTP error: Error performing GET https://example.com/file in 67.980838ms"
        " - Server returned non-2xx status code: 416 Range Not Satisfiable:"
        '<?xml version="1.0" encoding="UTF-8"?>'
        "<Error><Code>InvalidRange</Code>"
        "<Message>The requested range is not satisfiable</Message>"
        "<RangeRequested>bytes=6990081-7165729</RangeRequested>"
        f"<ActualObjectSize>{actual_object_size}</ActualObjectSize></Error>"
    )


@pytest.mark.parametrize(
    "exception",
    [
        FileNotFoundError("missing"),
        PermissionDeniedError("denied"),
        _obstore_invalid_range_error(actual_object_size=0),
        _httpx_error(404),
        _httpx_error(403),
        _requests_error(404),
        _requests_error(403),
    ],
)
def test_is_not_found_true(exception: Exception) -> None:
    assert is_not_found(exception)


@pytest.mark.parametrize(
    "exception",
    [
        ValueError("bad value"),
        _httpx_error(500),
        _requests_error(500),
        requests.exceptions.HTTPError("no response"),
        # A byte range past the end of a non-empty object is our bug, not missing data
        _obstore_invalid_range_error(actual_object_size=7165728),
        GenericError("Server returned non-2xx status code: 503 Slow Down"),
    ],
)
def test_is_not_found_false(exception: Exception) -> None:
    assert not is_not_found(exception)


def test_get_local_path_basic() -> None:
    result = get_local_path("my-dataset", "/some/data/file.grib2")
    assert result == DOWNLOAD_DIR / "my-dataset" / "some/data/file.grib2"


def test_get_local_path_strips_leading_slash() -> None:
    with_slash = get_local_path("ds", "/a/b.txt")
    without_slash = get_local_path("ds", "a/b.txt")
    assert with_slash == without_slash


def test_get_local_path_with_suffix() -> None:
    result = get_local_path("ds", "/data/file.grib2", local_path_suffix="-abc123")
    assert result.name == "file.grib2-abc123"
    base = get_local_path("ds", "/data/file.grib2")
    assert result.parent == base.parent


def test_get_local_path_no_suffix_returns_base() -> None:
    result = get_local_path("ds", "/data/file.grib2", local_path_suffix="")
    assert result == DOWNLOAD_DIR / "ds" / "data/file.grib2"


def test_http_store_returns_http_store() -> None:
    store = http_store("https://example.com")
    assert isinstance(store, obstore.store.HTTPStore)


def test_http_store_is_cached() -> None:
    store1 = http_store("https://example.com/path")
    store2 = http_store("https://example.com/path")
    assert store1 is store2


def test_requests_made_under_the_test_suite_identify_as_tests() -> None:
    expected = "dynamical.org reformatters tests"
    store = http_store("https://example.com/user-agent")
    assert store.client_options["user_agent"] == expected
    request = download_module._httpx_client().build_request(
        "GET", "https://example.com/file"
    )
    assert request.headers["User-Agent"] == expected


def test_s3_store_returns_s3_store() -> None:
    store = s3_store("s3://noaa-gefs-pds", region="us-east-1", skip_signature=True)
    assert isinstance(store, obstore.store.S3Store)


def test_gcs_store_returns_gcs_store() -> None:
    store = gcs_store("gs://ecmwf-open-data")
    assert isinstance(store, obstore.store.GCSStore)


def test_gcs_download_to_disk_calls_download(tmp_path: Path) -> None:
    captured: list[dict] = []

    def fake_download_to_disk(store: object, path: str, local_path: Path) -> None:
        captured.append({"store": store, "path": path})
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_bytes(b"data")

    with patch.object(download_module, "download_to_disk", fake_download_to_disk):
        result = gcs_download_to_disk("gs://test-bucket/data/file.index", "my-dataset")

    assert len(captured) == 1
    assert isinstance(captured[0]["store"], obstore.store.GCSStore)
    # Leading slash stripped: GCS object names are bucket-relative.
    assert captured[0]["path"] == "data/file.index"
    assert result == get_local_path("my-dataset", "/data/file.index")


def test_gcs_download_to_disk_rejects_non_gcs_url() -> None:
    with pytest.raises(AssertionError):
        gcs_download_to_disk("s3://test-bucket/file.index", "my-dataset")


def test_s3_store_with_credentials_is_signed_for_an_s3_compatible_endpoint() -> None:
    store = s3_store(
        "s3://bucket",
        region="auto",
        skip_signature=False,
        endpoint="https://account.r2.cloudflarestorage.com",
        access_key_id="key-id",
        secret_access_key="secret",  # noqa: S106
        virtual_hosted_style_request=False,
    )
    assert isinstance(store, obstore.store.S3Store)
    assert store.config["endpoint"] == "https://account.r2.cloudflarestorage.com"
    assert store.config["access_key_id"] == "key-id"
    assert store.config["secret_access_key"] == "secret"  # noqa: S105
    assert store.config["region"] == "auto"
    assert store.config["virtual_hosted_style_request"] == "false"
    assert store.config["skip_signature"] == "false"


def test_download_to_disk_skips_if_exists_and_disk_cache(tmp_path: Path) -> None:
    local_path = tmp_path / "existing_file.bin"
    local_path.write_bytes(b"existing content")

    mock_store = MagicMock()
    download_to_disk(mock_store, "some/path", local_path, disk_cache=True)

    mock_store.get.assert_not_called()
    mock_store.get_ranges.assert_not_called()


def test_download_to_disk_writes_file(tmp_path: Path) -> None:
    local_path = tmp_path / "subdir" / "file.bin"
    file_content = b"hello world"

    mock_get_result = MagicMock()
    mock_get_result.stream.return_value = iter([file_content])
    mock_store = MagicMock()

    with (
        patch("obstore.get", return_value=mock_get_result),
        patch.object(mock_get_result, "stream", return_value=iter([file_content])),
    ):
        download_to_disk(mock_store, "some/path", local_path)

    assert local_path.exists()
    assert local_path.read_bytes() == file_content


def test_download_to_disk_preserves_cache_written_during_failed_download(
    tmp_path: Path,
) -> None:
    store = obstore.store.MemoryStore()
    local_path = tmp_path / "forecast.index"
    cached_content = b"complete index"

    def failing_body() -> Iterator[bytes]:
        yield b"partial index"
        download_to_disk(store, "forecast.index", local_path, disk_cache=True)
        raise GenericError("interrupted download")

    failing_response = Mock(stream=Mock(return_value=failing_body()))
    successful_response = Mock(stream=Mock(return_value=iter([cached_content])))
    with (
        patch("obstore.get", side_effect=[failing_response, successful_response]),
        pytest.raises(GenericError),
    ):
        download_to_disk(store, "forecast.index", local_path, disk_cache=True)

    assert local_path.read_bytes() == cached_content
    assert set(tmp_path.iterdir()) == {local_path}


def test_http_download_to_disk_calls_download(tmp_path: Path) -> None:
    captured: list[dict] = []

    def fake_download_to_disk(
        store: object,
        path: str,
        local_path: Path,
        *,
        byte_ranges: tuple[Sequence[int], Sequence[int]] | None,
        disk_cache: bool,
    ) -> None:
        captured.append(
            {
                "path": path,
                "local_path": local_path,
                "byte_ranges": byte_ranges,
                "disk_cache": disk_cache,
            }
        )
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_bytes(b"data")

    with patch.object(download_module, "download_to_disk", fake_download_to_disk):
        result = http_download_to_disk(
            "https://example.com/data/file.grib2", "my-dataset"
        )

    assert len(captured) == 1
    assert captured[0]["path"] == "/data/file.grib2"
    assert captured[0]["disk_cache"] is False
    assert result == get_local_path("my-dataset", "/data/file.grib2")


def test_http_download_to_disk_recovers_after_twenty_service_unavailable_responses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts = count(1)
    content = b"forecast data"

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if next(attempts) <= 20:
                self.send_response(HTTPStatus.SERVICE_UNAVAILABLE)
                self.end_headers()
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass

    monkeypatch.setattr(download_module, "DOWNLOAD_DIR", tmp_path)
    monkeypatch.setattr(
        download_module,
        "_CLIENT_OPTIONS",
        {**download_module._CLIENT_OPTIONS, "allow_http": True},
    )
    monkeypatch.setattr(
        download_module,
        "_RETRY_CONFIG",
        {
            **download_module._RETRY_CONFIG,
            "backoff": {
                **download_module._RETRY_CONFIG["backoff"],
                "init_backoff": timedelta(milliseconds=20),
                "max_backoff": timedelta(milliseconds=20),
            },
        },
    )
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            result = http_download_to_disk(
                f"http://127.0.0.1:{server.server_port}/forecast.grib2", "my-dataset"
            )
        finally:
            server.shutdown()
            thread.join()
            http_store.cache_clear()

    assert result.read_bytes() == content


def test_s3_download_to_disk_calls_download(tmp_path: Path) -> None:
    captured: list[dict] = []

    def fake_download_to_disk(
        store: object,
        path: str,
        local_path: Path,
        *,
        byte_ranges: tuple[Sequence[int], Sequence[int]] | None,
        disk_cache: bool,
    ) -> None:
        captured.append({"store": store, "path": path, "local_path": local_path})
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_bytes(b"data")

    with patch.object(download_module, "download_to_disk", fake_download_to_disk):
        result = s3_download_to_disk(
            "s3://test-bucket/data/file.idx", "my-dataset", region="us-east-1"
        )

    assert len(captured) == 1
    assert isinstance(captured[0]["store"], obstore.store.S3Store)
    # Leading slash stripped: S3 keys are bucket-relative.
    assert captured[0]["path"] == "data/file.idx"
    assert result == get_local_path("my-dataset", "/data/file.idx")


def test_s3_read_bytes_requests_the_key_and_range() -> None:
    captured: list[dict] = []

    def fake_get_range(store: object, path: str, *, start: int, end: int) -> bytes:
        captured.append({"store": store, "path": path, "start": start, "end": end})
        return b"GRIB" + bytes(12)

    with patch.object(obstore, "get_range", fake_get_range):
        result = s3_read_bytes(
            "s3://test-bucket/data/file.grib2", region="us-east-1", start=0, end=16
        )

    assert len(captured) == 1
    assert isinstance(captured[0]["store"], obstore.store.S3Store)
    # Leading slash stripped: S3 keys are bucket-relative.
    assert captured[0]["path"] == "data/file.grib2"
    assert (captured[0]["start"], captured[0]["end"]) == (0, 16)
    assert result == b"GRIB" + bytes(12)


def test_s3_read_bytes_rejects_non_s3_url() -> None:
    with pytest.raises(AssertionError):
        s3_read_bytes(
            "https://example.com/file.grib2", region="us-east-1", start=0, end=16
        )


def test_s3_download_to_disk_rejects_non_s3_url() -> None:
    with pytest.raises(AssertionError):
        s3_download_to_disk(
            "https://example.com/file.idx", "my-dataset", region="us-east-1"
        )


def test_http_download_to_disk_disk_cache_passes_through(
    tmp_path: Path,
) -> None:
    captured: list[dict] = []

    def fake_download_to_disk(
        store: object,
        path: str,
        local_path: Path,
        *,
        byte_ranges: tuple[Sequence[int], Sequence[int]] | None,
        disk_cache: bool,
    ) -> None:
        captured.append({"disk_cache": disk_cache})
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_bytes(b"data")

    with patch.object(download_module, "download_to_disk", fake_download_to_disk):
        http_download_to_disk(
            "https://example.com/data/file.idx", "my-dataset", disk_cache=True
        )

    assert captured[0]["disk_cache"] is True


def test_http_download_to_disk_with_byte_ranges(tmp_path: Path) -> None:
    captured_ranges: list = []

    def fake_download_to_disk(
        store: object,
        path: str,
        local_path: Path,
        *,
        byte_ranges: tuple[Sequence[int], Sequence[int]] | None,
        disk_cache: bool,
    ) -> None:
        captured_ranges.append(byte_ranges)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_bytes(b"data")

    byte_ranges = ([0, 100], [50, 200])
    with patch.object(download_module, "download_to_disk", fake_download_to_disk):
        http_download_to_disk(
            "https://example.com/data/file.grib2",
            "my-dataset",
            byte_ranges=byte_ranges,
        )

    assert captured_ranges[0] == byte_ranges


# --- _parse_multipart_byteranges tests ---


def test_parse_multipart_byteranges_two_parts() -> None:
    boundary = "ABCD1234"
    body = (
        b"--ABCD1234\r\n"
        b"Content-Range: bytes 0-4/100\r\n"
        b"\r\n"
        b"hello"
        b"\r\n"
        b"--ABCD1234\r\n"
        b"Content-Range: bytes 10-14/100\r\n"
        b"\r\n"
        b"world"
        b"\r\n"
        b"--ABCD1234--\r\n"
    )
    content_type = f"multipart/byteranges; boundary={boundary}"
    result = _parse_multipart_byteranges(body, content_type)
    assert result == b"helloworld"


def test_parse_multipart_byteranges_single_part() -> None:
    body = (
        b"--boundary99\r\nContent-Range: bytes 0-2/10\r\n\r\nabc\r\n--boundary99--\r\n"
    )
    result = _parse_multipart_byteranges(
        body, "multipart/byteranges; boundary=boundary99"
    )
    assert result == b"abc"


def test_parse_multipart_byteranges_binary_data() -> None:
    binary_data = bytes(range(256))
    body = (
        b"--B\r\n"
        b"Content-Range: bytes 0-255/256\r\n"
        b"\r\n" + binary_data + b"\r\n"
        b"--B--\r\n"
    )
    result = _parse_multipart_byteranges(body, "multipart/byteranges; boundary=B")
    assert result == binary_data


def test_parse_multipart_byteranges_no_boundary_raises() -> None:
    with pytest.raises(AssertionError, match="No boundary"):
        _parse_multipart_byteranges(b"data", "application/octet-stream")


# --- httpx_download_to_disk tests ---


def _make_httpx_response(
    status_code: int = 200,
    content: bytes = b"",
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    response = httpx.Response(
        status_code=status_code,
        content=content,
        headers=headers or {},
        request=httpx.Request("GET", "https://example.com/test"),
    )
    return response


def test_httpx_download_to_disk_no_byte_ranges(tmp_path: Path) -> None:
    file_content = b"full file content here"
    response = _make_httpx_response(status_code=200, content=file_content)

    with (
        patch.object(download_module, "httpx_get", return_value=response),
        patch.object(download_module, "DOWNLOAD_DIR", tmp_path),
    ):
        result = httpx_download_to_disk(
            "https://example.com/data/file.grib2", "my-dataset"
        )

    assert result.exists()
    assert result.read_bytes() == file_content


def test_httpx_download_to_disk_with_byte_ranges_multipart(tmp_path: Path) -> None:
    multipart_body = (
        b"--BOUNDARY\r\n"
        b"Content-Range: bytes 0-4/100\r\n"
        b"\r\n"
        b"AAAAA"
        b"\r\n"
        b"--BOUNDARY\r\n"
        b"Content-Range: bytes 50-54/100\r\n"
        b"\r\n"
        b"BBBBB"
        b"\r\n"
        b"--BOUNDARY--\r\n"
    )
    response = _make_httpx_response(
        status_code=206,
        content=multipart_body,
        headers={"content-type": "multipart/byteranges; boundary=BOUNDARY"},
    )

    with (
        patch.object(download_module, "httpx_get", return_value=response),
        patch.object(download_module, "DOWNLOAD_DIR", tmp_path),
    ):
        result = httpx_download_to_disk(
            "https://example.com/data/file.grib2",
            "my-dataset",
            byte_ranges=([0, 50], [5, 55]),
        )

    assert result.exists()
    assert result.read_bytes() == b"AAAAABBBBB"


def test_httpx_download_to_disk_with_byte_ranges_single_range(tmp_path: Path) -> None:
    response = _make_httpx_response(
        status_code=206,
        content=b"single range data",
        headers={"content-type": "application/octet-stream"},
    )

    with (
        patch.object(download_module, "httpx_get", return_value=response),
        patch.object(download_module, "DOWNLOAD_DIR", tmp_path),
    ):
        result = httpx_download_to_disk(
            "https://example.com/data/file.grib2",
            "my-dataset",
            byte_ranges=([100], [200]),
        )

    assert result.exists()
    assert result.read_bytes() == b"single range data"


def test_httpx_download_to_disk_builds_correct_range_header(tmp_path: Path) -> None:
    """Verify the Range header uses inclusive end (end - 1 from exclusive grib index ends)."""
    captured_headers: list[dict[str, str] | None] = []

    def fake_get_with_retry(
        url: str, headers: dict[str, str] | None = None, **kwargs: object
    ) -> httpx.Response:
        captured_headers.append(headers)
        return _make_httpx_response(
            status_code=206,
            content=b"data",
            headers={"content-type": "application/octet-stream"},
        )

    with (
        patch.object(download_module, "httpx_get", fake_get_with_retry),
        patch.object(download_module, "DOWNLOAD_DIR", tmp_path),
    ):
        httpx_download_to_disk(
            "https://example.com/data/file.grib2",
            "my-dataset",
            byte_ranges=([0, 100, 500], [50, 200, 600]),
        )

    assert captured_headers[0] is not None
    # Ends are exclusive from grib index, so HTTP Range should be end-1 (inclusive)
    assert captured_headers[0]["Range"] == "bytes=0-49, 100-199, 500-599"


def test_httpx_download_to_disk_cleans_up_on_error(tmp_path: Path) -> None:
    with (
        patch.object(
            download_module,
            "httpx_get",
            side_effect=httpx.ConnectError("failed"),
        ),
        patch.object(download_module, "DOWNLOAD_DIR", tmp_path),
        pytest.raises(httpx.ConnectError),
    ):
        httpx_download_to_disk(
            "https://example.com/data/file.grib2",
            "my-dataset",
            byte_ranges=([0], [100]),
        )

    # No temp or final files should remain
    all_files = list(tmp_path.rglob("*"))
    data_files = [f for f in all_files if f.is_file()]
    assert len(data_files) == 0


def test_httpx_download_to_disk_preserves_cache_written_during_failed_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    failing_url = "https://first.example.com/file.index"
    successful_url = "https://second.example.com/file.index"
    cached_content = b"complete index"

    def get(url: str, **kwargs: object) -> httpx.Response:
        if url == failing_url:
            httpx_download_to_disk(successful_url, "dataset", disk_cache=True)
            monkeypatch.setattr(Path, "rename", Mock(side_effect=PermissionError))
            return _make_httpx_response(content=b"uncached index")
        assert url == successful_url
        return _make_httpx_response(content=cached_content)

    monkeypatch.setattr(download_module, "DOWNLOAD_DIR", tmp_path)
    monkeypatch.setattr(download_module, "httpx_get", get)
    with pytest.raises(PermissionError):
        httpx_download_to_disk(failing_url, "dataset", disk_cache=True)

    local_path = tmp_path / "dataset" / "file.index"
    assert local_path.read_bytes() == cached_content
    assert set(local_path.parent.iterdir()) == {local_path}


def test_httpx_download_to_disk_disk_cache_skips_when_file_exists(
    tmp_path: Path,
) -> None:
    # Pre-create the cached file
    local_path = tmp_path / "my-dataset" / "data" / "file.idx"
    local_path.parent.mkdir(parents=True, exist_ok=True)
    cached_content = b"cached content"
    local_path.write_bytes(cached_content)

    call_count = 0

    def fake_get_with_retry(*args: object, **kwargs: object) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return _make_httpx_response(status_code=200, content=b"fresh content")

    with (
        patch.object(download_module, "httpx_get", fake_get_with_retry),
        patch.object(download_module, "DOWNLOAD_DIR", tmp_path),
    ):
        result = httpx_download_to_disk(
            "https://example.com/data/file.idx",
            "my-dataset",
            disk_cache=True,
        )

    # Should not have made any HTTP request and should return the existing file
    assert call_count == 0
    assert result == local_path
    assert result.read_bytes() == cached_content


def test_httpx_download_to_disk_disk_cache_downloads_when_missing(
    tmp_path: Path,
) -> None:
    response = _make_httpx_response(status_code=200, content=b"fresh content")
    call_count = 0

    def fake_get_with_retry(*args: object, **kwargs: object) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return response

    with (
        patch.object(download_module, "httpx_get", fake_get_with_retry),
        patch.object(download_module, "DOWNLOAD_DIR", tmp_path),
    ):
        result = httpx_download_to_disk(
            "https://example.com/data/file.idx",
            "my-dataset",
            disk_cache=True,
        )

    assert call_count == 1
    assert result.read_bytes() == b"fresh content"


def test_httpx_download_to_disk_with_suffix(tmp_path: Path) -> None:
    response = _make_httpx_response(
        status_code=206,
        content=b"data",
        headers={"content-type": "application/octet-stream"},
    )

    with (
        patch.object(download_module, "httpx_get", return_value=response),
        patch.object(download_module, "DOWNLOAD_DIR", tmp_path),
    ):
        result = httpx_download_to_disk(
            "https://example.com/data/file.grib2",
            "my-dataset",
            byte_ranges=([0], [100]),
            local_path_suffix="-abc123",
        )

    assert result.name == "file.grib2-abc123"


# --- httpx_get tests ---


def testhttpx_get_retries_on_5xx() -> None:
    call_count = 0

    def mock_get(url: str, **kwargs: object) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if call_count < 3:
            return _make_httpx_response(status_code=503, content=b"unavailable")
        return _make_httpx_response(status_code=200, content=b"ok")

    mock_client = Mock()
    mock_client.get = mock_get

    with (
        patch.object(download_module, "_httpx_client", return_value=mock_client),
        patch.object(download_module.time, "sleep"),
    ):
        response = httpx_get("https://example.com/test")

    assert call_count == 3
    assert response.status_code == 200


def testhttpx_get_retries_on_transport_error() -> None:
    call_count = 0

    def mock_get(url: str, **kwargs: object) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if call_count < 2:
            raise httpx.ConnectError("connection refused")
        return _make_httpx_response(status_code=200, content=b"ok")

    mock_client = Mock()
    mock_client.get = mock_get

    with (
        patch.object(download_module, "_httpx_client", return_value=mock_client),
        patch.object(download_module.time, "sleep"),
    ):
        response = httpx_get("https://example.com/test")

    assert call_count == 2
    assert response.status_code == 200


def testhttpx_get_raises_on_4xx() -> None:
    mock_client = Mock()
    mock_client.get = Mock(
        return_value=_make_httpx_response(status_code=404, content=b"not found")
    )

    with (
        patch.object(download_module, "_httpx_client", return_value=mock_client),
        pytest.raises(httpx.HTTPStatusError),
    ):
        httpx_get("https://example.com/test")


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"access_key_id": "key"},
        {"access_key_id": "", "secret_access_key": "value"},
        {"access_key_id": 1, "secret_access_key": "value"},
        {"access_key_id": "key", "secret_access_key": "value", "session_token": None},
        {"access_key_id": "key", "secret_access_key": "value", "session_token": ""},
        [],
    ],
)
def test_load_s3_credentials_rejects_invalid_documents(
    monkeypatch: pytest.MonkeyPatch, options: object
) -> None:
    loader = Mock(return_value=options)
    monkeypatch.setattr(download_module.kubernetes, "load_secret", loader)
    with pytest.raises(
        download_module.SourceAccessError, match=r"^Invalid static S3 credentials$"
    ):
        download_module.load_s3_credentials("source-ref")
    loader.assert_called_once_with("source-ref")


def test_load_s3_credentials_selects_only_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    credentials = {
        "access_key_id": "key",
        "secret_access_key": "value",
        "session_token": "token",
    }
    monkeypatch.setattr(
        download_module.kubernetes,
        "load_secret",
        Mock(return_value={**credentials, "endpoint_url": "https://ignored.example"}),
    )
    assert download_module.load_s3_credentials("source-ref") == credentials


@pytest.mark.parametrize(
    "endpoint", [None, "https://source.example", "http://localhost:9000"]
)
def test_s3_store_from_secret_caches_signed_token_client(
    monkeypatch: pytest.MonkeyPatch, endpoint: str | None
) -> None:
    download_module.s3_store_from_secret.cache_clear()
    loader = Mock(
        return_value={
            "access_key_id": "key",
            "secret_access_key": "value",
            "session_token": "token",
        }
    )
    monkeypatch.setattr(download_module.kubernetes, "load_secret", loader)
    store = download_module.s3_store_from_secret(
        "s3://bucket/source",
        region="us-east-1",
        k8s_secret_name="source-ref",  # noqa: S106
        endpoint=endpoint,
    )
    assert (
        download_module.s3_store_from_secret(
            "s3://bucket/source",
            region="us-east-1",
            k8s_secret_name="source-ref",  # noqa: S106
            endpoint=endpoint,
        )
        is store
    )
    loader.assert_called_once_with("source-ref")
    assert store.prefix == "source"
    assert store.config["skip_signature"] == "false"
    assert store.config["session_token"] == "token"  # noqa: S105
    if endpoint is not None:
        assert store.config["endpoint"] == endpoint
        assert store.config["virtual_hosted_style_request"] == "false"
    assert (store.client_options.get("allow_http") == "true") == bool(
        endpoint and endpoint.startswith("http://")
    )
    assert store.client_options["connect_timeout"] == "4 seconds"
    assert store.client_options["timeout"] == "120 seconds"
    assert "read_timeout" not in store.client_options
    options = {
        "connect_timeout": "3 seconds",
        "read_timeout": "3 seconds",
        "timeout": "60 seconds",
    }
    tuned = download_module.s3_store_from_secret(
        "s3://bucket/source",
        region="us-east-1",
        k8s_secret_name="source-ref",  # noqa: S106
        endpoint=endpoint,
        **options,
    )
    assert tuned is not store
    assert options.items() <= tuned.client_options.items()
    assert (
        download_module.s3_store_from_secret(
            "s3://bucket/source",
            region="us-east-1",
            k8s_secret_name="source-ref",  # noqa: S106
            endpoint=endpoint,
            **options,
        )
        is tuned
    )
    download_module.s3_store_from_secret.cache_clear()
    s3_store.cache_clear()


@pytest.mark.parametrize(
    "error_type", [PermissionDeniedError, download_module.UnauthenticatedError]
)
def test_source_access_translates_authentication_errors(
    error_type: type[Exception],
) -> None:
    original = error_type("denied")
    with (
        pytest.raises(
            download_module.SourceAccessError,
            match=r"^Private source authentication failed$",
        ) as caught,
        download_module.source_access(),
    ):
        raise original
    assert caught.value.__cause__ is original


def test_source_access_preserves_transient_errors() -> None:
    original = GenericError("transient")
    with pytest.raises(GenericError) as caught, download_module.source_access():
        raise original
    assert caught.value is original


def test_byte_ranges_digest_separates_concatenation_aliases() -> None:
    first = byte_ranges_digest([1, 56], [234, 789])
    second = byte_ranges_digest([1, 456], [23, 789])

    assert first == "a9662326545754e7c13dc060bdee621ce2435d08a2585613cc790116bcb78194"
    assert second == "0c2991ff21377dd494957c5133bd2e6ef964d5ed6c8c610cc91155ef0c4df153"
    assert first != second


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (([1], [234]), ([1], [235])),
        (([1, 56], [23, 789]), ([56, 1], [789, 23])),
        (([26428880434], [26430957076]), ([59075545422], [59077622064])),
    ],
)
def test_distinct_byte_ranges_get_distinct_names(
    first: tuple[list[int], list[int]], second: tuple[list[int], list[int]]
) -> None:
    first_path = get_local_path(
        "dataset", "/source.grib2", f"-{byte_ranges_digest(*first)}"
    )
    second_path = get_local_path(
        "dataset", "/source.grib2", f"-{byte_ranges_digest(*second)}"
    )

    assert first_path != second_path
