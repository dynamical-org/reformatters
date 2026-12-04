from collections.abc import MutableMapping
from typing import TYPE_CHECKING

import obstore

from reformatters.common.region_job import SOURCE_FILE_COORD

if TYPE_CHECKING:
    from obstore import ObjectMeta


def discover_available_by_obstore_listing(
    pending: list[SOURCE_FILE_COORD],
    *,
    store: obstore.store.ObjectStore,
    location_prefix: str,
    require_index: bool,
    listed_etags: MutableMapping[str, str | None] | None = None,
) -> list[tuple[SOURCE_FILE_COORD, int]]:
    """The ready subset of `pending`, each paired with its data file's size in bytes.

    A file is ready once `store` lists its data object (`coord.get_url()`), plus, when
    `require_index`, its index (`coord.get_index_url()`) — the index lands alongside
    the data, so a source whose files have no sidecar index passes require_index=False.
    `location_prefix` is the url:// prefix `store` is rooted at, stripped from coord
    URLs to form store-relative keys. Returns the same coord objects from `pending`.
    When given, `listed_etags` receives each ready data object's listed ETag, keyed by
    its URL (see VirtualRegionJob.pin_source_etag_prefixes).
    """
    by_key = {coord.get_url().removeprefix(location_prefix): coord for coord in pending}
    prefixes = sorted({key.rsplit("/", 1)[0] + "/" for key in by_key})
    listed = _list_objects(store, prefixes)
    ready = [
        (coord, listed[key])
        for key, coord in by_key.items()
        if key in listed
        and (
            not require_index
            or coord.get_index_url().removeprefix(location_prefix) in listed
        )
    ]
    if listed_etags is not None:
        for coord, meta in ready:
            listed_etags[coord.get_url()] = meta["e_tag"]
    return [(coord, meta["size"]) for coord, meta in ready]


def _list_objects(
    store: obstore.store.ObjectStore, prefixes: list[str]
) -> dict[str, ObjectMeta]:
    """Every object under each prefix in `store`, keyed by its path."""
    return {
        meta["path"]: meta
        for prefix in prefixes
        for batch in obstore.list(store, prefix=prefix, chunk_size=10_000)
        for meta in batch
    }
