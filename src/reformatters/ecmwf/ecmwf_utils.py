from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

from reformatters.common.download import FALLBACK_EXCEPTIONS, is_not_found

type EcmwfOpenDataSource = Literal["s3", "gcs"]


def ecmwf_download_with_fallback(
    sources: Sequence[EcmwfOpenDataSource],
    download_one: Callable[[EcmwfOpenDataSource], Path],
) -> Path:
    """Try each source in order, falling back on missing-file / transient errors."""
    assert len(sources) > 0
    failures: list[tuple[EcmwfOpenDataSource, Exception]] = []
    for source in sources:
        try:
            return download_one(source)
        except FALLBACK_EXCEPTIONS as e:
            failures.append((source, e))

    _, final_error = failures[-1]
    final_error.__dict__["all_sources_not_found"] = all(
        is_not_found(error) for _, error in failures
    )
    for source, error in failures[:-1]:
        detail = " ".join(str(error).split("\n")[:2]).strip()
        final_error.add_note(f"Download from {source} failed: {detail}")
    raise final_error
