import obstore

from reformatters.common.region_job import SourceFileCoord


def list_available_chunks[Coord: SourceFileCoord](
    store: obstore.store.ObjectStore,
    by_key: dict[str, Coord],
    offset: str,
) -> list[tuple[Coord, int]]:
    """Find nonempty chunks of by_key, listing from offset through the largest key."""
    last_key = max(by_key)
    available = []
    for batch in obstore.list(store, offset=offset, chunk_size=1000):
        for meta in batch:
            key = meta["path"]
            if key > last_key:
                return available
            if meta["size"] == 0:
                continue
            if (coord := by_key.pop(key, None)) is not None:
                available.append((coord, meta["size"]))
                if not by_key:
                    return available
    return available
