import obstore
from obstore.exceptions import GenericError

from reformatters.common.region_job import SOURCE_FILE_COORD
from reformatters.common.retry import retry


def discover_available_by_obstore_listing(
    pending: list[SOURCE_FILE_COORD],
    *,
    store: obstore.store.ObjectStore,
    location_prefix: str,
    require_index: bool,
) -> list[tuple[SOURCE_FILE_COORD, int]]:
    """The ready subset of `pending`, each paired with its data file's size in bytes.

    A file is ready once `store` lists its data object (`coord.get_url()`), plus, when
    `require_index`, its index (`coord.get_index_url()`) — the index lands alongside
    the data, so a source whose files have no sidecar index passes require_index=False.
    `location_prefix` is the url:// prefix `store` is rooted at, stripped from coord
    URLs to form store-relative keys. Returns the same coord objects from `pending`.
    """
    by_key = {coord.get_url().removeprefix(location_prefix): coord for coord in pending}
    prefixes = sorted({key.rsplit("/", 1)[0] + "/" for key in by_key})
    listed = _list_objects(store, prefixes)
    return [
        (coord, listed[key])
        for key, coord in by_key.items()
        if key in listed
        and (
            not require_index
            or coord.get_index_url().removeprefix(location_prefix) in listed
        )
    ]


def _list_objects(
    store: obstore.store.ObjectStore, prefixes: list[str]
) -> dict[str, int]:
    """All object keys under each prefix in `store`, mapped to size in bytes."""
    return {
        meta["path"]: meta["size"]
        for prefix in prefixes
        for batch in retry(
            lambda prefix=prefix: list(
                obstore.list(store, prefix=prefix, chunk_size=10_000)
            ),
            max_attempts=2,
            retryable_exceptions=(GenericError,),
        )
        for meta in batch
    }
