import logging
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Thread
from unittest.mock import Mock, call, patch

import obstore
import pytest
from obstore.exceptions import GenericError, PermissionDeniedError
from obstore.store import HTTPStore

from reformatters.common.download import download_to_disk
from reformatters.ecmwf.ecmwf_utils import (
    EcmwfOpenDataSource,
    ecmwf_download_with_fallback,
)


@pytest.fixture
def missing_object_server() -> Iterator[str]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b"<Error><Code>NoSuchKey</Code></Error>")

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


def _http_error_detail(url: str, status: str = "404 Not Found") -> str:
    return (
        f"Object at location forecast.index not found: Error performing GET {url}"
        f" in 612.648µs - Server returned non-2xx status code: {status}:"
        " <Error><Code>NoSuchKey</Code></Error>\n\nDebug source:\n"
        'NotFound { path: "forecast.index", source: RetryError(...) }'
    )


def test_failed_concurrent_download_does_not_force_cached_reader_to_fallback(
    tmp_path: Path,
) -> None:
    store = obstore.store.MemoryStore()
    local_path = tmp_path / "forecast.index"
    alternate_path = tmp_path / "alternate.index"
    cached_content = b"complete index"
    writing_partial_body = Event()
    fail_body = Event()

    def failing_body() -> Iterator[bytes]:
        yield b"partial index"
        writing_partial_body.set()
        assert fail_body.wait(timeout=10)
        raise GenericError("interrupted download")

    def download_index() -> None:
        download_to_disk(store, "forecast.index", local_path, disk_cache=True)

    failing_response = Mock(stream=Mock(return_value=failing_body()))
    successful_response = Mock(stream=Mock(return_value=iter([cached_content])))
    with (
        patch.object(
            obstore, "get", side_effect=[failing_response, successful_response]
        ),
        ThreadPoolExecutor(max_workers=1) as executor,
    ):
        pending = executor.submit(download_index)

        def download_one(source: EcmwfOpenDataSource) -> Path:
            if source == "gcs":
                return alternate_path
            download_index()
            fail_body.set()
            with pytest.raises(GenericError):
                pending.result(timeout=10)
            local_path.read_bytes()
            return local_path

        try:
            assert writing_partial_body.wait(timeout=10)
            download_index()
            result = ecmwf_download_with_fallback(("s3", "gcs"), download_one)
        finally:
            fail_body.set()

    assert (result, local_path.read_bytes()) == (local_path, cached_content)
    assert set(tmp_path.iterdir()) == {local_path}


@pytest.mark.parametrize("source", ["gcs", "s3"])
@pytest.mark.parametrize("suffix", ["index", "grib2"])
def test_404_fallback_does_not_warn(
    source: EcmwfOpenDataSource,
    suffix: str,
    missing_object_server: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    path = f"20261007000000-360h-enfo-ef.{suffix}"
    store = HTTPStore(missing_object_server, client_options={"allow_http": True})
    alternate: EcmwfOpenDataSource = "s3" if source == "gcs" else "gcs"

    def download_one(current: EcmwfOpenDataSource) -> Path:
        if current == source:
            if suffix == "index":
                obstore.get(store, path)
            else:
                obstore.get_ranges(store, path, starts=[0], ends=[10])
        return Path("downloaded.grib2")

    download = Mock(side_effect=download_one)

    result = ecmwf_download_with_fallback((source, alternate), download)

    assert result == Path("downloaded.grib2")
    assert download.call_args_list == [call(source), call(alternate)]
    assert all(record.levelno < logging.WARNING for record in caplog.records)


@pytest.mark.parametrize(
    "error",
    [
        PermissionDeniedError(
            _http_error_detail("https://example.com", "403 Forbidden")
        ),
        GenericError(
            _http_error_detail("https://example.com", "503 Service Unavailable")
        ),
        GenericError(
            _http_error_detail("https://example.com", "416 Range Not Satisfiable")
        ),
        FileNotFoundError("local file missing\nfull detail"),
        FileNotFoundError(_http_error_detail("https://example.com", "403 Forbidden")),
    ],
)
def test_other_fallbacks_do_not_warn(
    error: Exception, caplog: pytest.LogCaptureFixture
) -> None:
    download = Mock(side_effect=[error, Path("downloaded.grib2")])

    assert ecmwf_download_with_fallback(("gcs", "s3"), download) == Path(
        "downloaded.grib2"
    )

    assert all(record.levelno < logging.WARNING for record in caplog.records)


def test_exhausted_sources_raise_original_final_exception() -> None:
    errors = [
        FileNotFoundError(
            _http_error_detail(f"https://{source}.example.com/forecast.index")
        )
        for source in ("gcs", "s3")
    ]
    original_details = [str(error) for error in errors]
    download = Mock(side_effect=errors)

    with pytest.raises(FileNotFoundError) as caught:
        ecmwf_download_with_fallback(("gcs", "s3"), download)

    assert caught.value is errors[-1]
    assert [str(error) for error in errors] == original_details
    assert download.call_args_list == [call("gcs"), call("s3")]


def test_fallback_logs_non_final_error_with_source_and_short_detail(
    caplog: pytest.LogCaptureFixture,
) -> None:
    error = GenericError("read failed\nconnection closed\n\nDebug source:\nfull detail")
    download = Mock(side_effect=[error, FileNotFoundError("final error")])

    with caplog.at_level(logging.INFO), pytest.raises(FileNotFoundError):
        ecmwf_download_with_fallback(("gcs", "s3"), download)

    assert len(caplog.records) == 1
    (record,) = caplog.records
    assert record.levelno == logging.INFO
    message = record.getMessage()
    assert "gcs" in message
    assert "read failed connection closed" in message
    assert "full detail" not in message


def test_success_does_not_warn_or_try_another_source(
    caplog: pytest.LogCaptureFixture,
) -> None:
    download = Mock(return_value=Path("downloaded.grib2"))

    assert ecmwf_download_with_fallback(("gcs", "s3"), download) == Path(
        "downloaded.grib2"
    )

    download.assert_called_once_with("gcs")
    assert not caplog.records
