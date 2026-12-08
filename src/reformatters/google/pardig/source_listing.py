from collections.abc import Mapping

import obstore

from reformatters.common.region_job import SourceFileCoord


def list_available_chunks[Coord: SourceFileCoord](
    store: obstore.store.ObjectStore,
    by_key: dict[str, Coord],
    offset: str,
    *,
    required_before: Mapping[str, tuple[str, ...]] | None = None,
) -> list[tuple[Coord, int]]:
    """Find nonempty chunks whose prerequisites, if any, precede them in the listing."""
    last_key = max(by_key)
    available = []
    missing = {path for paths in (required_before or {}).values() for path in paths}
    for batch in obstore.list(store, offset=offset, chunk_size=1000):
        for meta in batch:
            key = meta["path"]
            if key > last_key:
                return available
            if meta["size"] == 0:
                continue
            if required_before is not None:
                missing.discard(key)
            if (coord := by_key.pop(key, None)) is not None:
                if required_before is None or missing.isdisjoint(required_before[key]):
                    available.append((coord, meta["size"]))
                if not by_key:
                    return available
    return available
