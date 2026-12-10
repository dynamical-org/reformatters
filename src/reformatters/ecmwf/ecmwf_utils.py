from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

from reformatters.common.download import FALLBACK_EXCEPTIONS
from reformatters.common.logging import get_logger

log = get_logger(__name__)

type EcmwfOpenDataSource = Literal["s3", "gcs"]


def ecmwf_download_with_fallback(
    sources: Sequence[EcmwfOpenDataSource],
    download_one: Callable[[EcmwfOpenDataSource], Path],
) -> Path:
    """Try each source in order, falling back on missing-file / transient errors."""
    assert len(sources) > 0
    last_exc: Exception | None = None
    for index, source in enumerate(sources):
        try:
            return download_one(source)
        except FALLBACK_EXCEPTIONS as e:
            if index < len(sources) - 1:
                detail = " ".join(str(e).split("\n")[:2])
                log.info(f"Download from {source} failed: {detail}")
            last_exc = e
    assert last_exc is not None
    raise last_exc
