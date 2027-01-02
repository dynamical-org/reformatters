import math
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from itertools import product
from pathlib import Path
from typing import Any

import xarray as xr
import zarr
import zarr.buffer
import zarr.core.sync
from icechunk.store import IcechunkStore
from zarr.abc.store import Store
from zarr.codecs import BloscCodec

from reformatters.common.iterating import is_static_group, node_path_prefix
from reformatters.common.logging import get_logger
from reformatters.common.retry import retry

log = get_logger(__name__)

_LOCAL_ZARR_STORE_BASE_PATH = "data/output"


def virtual_reference_shape(encoding: Mapping[str, Any]) -> tuple[int, ...]:
    shards = encoding.get("shards")
    return tuple(shards if shards is not None else encoding["chunks"])


def _store_repr(store: Store) -> str:
    return str(store).replace("\n", " ")


BLOSC_2BYTE_ZSTD_LEVEL3_SHUFFLE = BloscCodec(
    typesize=2,
    cname="zstd",
    clevel=3,
    shuffle="shuffle",  # byte shuffle to improve compression
).to_dict()


BLOSC_4BYTE_ZSTD_LEVEL3_SHUFFLE = BloscCodec(
    typesize=4,
    cname="zstd",
    clevel=3,
    shuffle="shuffle",  # byte shuffle to improve compression
).to_dict()

BLOSC_8BYTE_ZSTD_LEVEL3_SHUFFLE = BloscCodec(
    typesize=8,
    cname="zstd",
    clevel=3,
    shuffle="shuffle",
).to_dict()

BLOSC_4BYTE_ZSTD_LEVEL3_BITSHUFFLE = BloscCodec(
    typesize=4,
    cname="zstd",
    clevel=3,
    shuffle="bitshuffle",
).to_dict()


def copy_data_var(
    data_var_path: str,
    region: Mapping[str, slice],
    template_ds: xr.Dataset,
    tmp_store: Path,
    primary_store: Store,
    replica_stores: Iterable[Store] = (),
) -> None:
    """Copy the shard files of one region from `tmp_store` to the output stores.

    `data_var_path` is the variable's zarr path (`group/name`, or `name` at root),
    which is both its store-relative directory and its key in `template_ds`.
    `region` locates `template_ds` within the full array; dims it omits are whole.
    Raises before copying anything if any of the region's shards is not in `tmp_store`.
    """
    var = template_ds[data_var_path]
    tmp_array = zarr.open_array(tmp_store, path=data_var_path, mode="r")
    assert tmp_array.shards == tuple(var.encoding["shards"]), (
        f"{data_var_path} shards differ between the temporary store and the template"
    )
    shard_ranges = []
    for dim, size, shard_size in zip(
        var.dims, var.shape, tmp_array.shards, strict=True
    ):
        start = region.get(str(dim), slice(0, None)).start
        assert start % shard_size == 0, f"{dim} region must start on a shard boundary"
        first = start // shard_size
        shard_ranges.append(range(first, first + math.ceil(size / shard_size)))
    shard_keys = [
        f"{data_var_path}/{tmp_array.metadata.encode_chunk_key(index)}"
        for index in product(*shard_ranges)
    ]
    missing_keys = [key for key in shard_keys if not (tmp_store / key).is_file()]
    assert not missing_keys, (
        f"{len(missing_keys)} of {len(shard_keys)} shards were not written to the "
        f"temporary store, including {missing_keys[0]}"
    )
    summary = f"{shard_keys[0]} to {shard_keys[-1]}"

    for replica_store in replica_stores:
        log.info(
            f"Copying data var chunks to replica store ({_store_repr(replica_store)}) for {summary}."
        )
        _copy_data_var_chunks(tmp_store, shard_keys, replica_store)
        log.info(
            f"Done copying data var chunks to replica store ({_store_repr(replica_store)}) for {summary}."
        )

    log.info(
        f"Copying data var chunks to primary store ({_store_repr(primary_store)}) for {summary}."
    )
    _copy_data_var_chunks(tmp_store, shard_keys, primary_store)
    log.info(
        f"Done copying data var chunks to primary store ({_store_repr(primary_store)}) for {summary}."
    )

    try:
        # Delete data to free disk space.
        for key in shard_keys:
            (tmp_store / key).unlink()
    except Exception as e:  # noqa: BLE001
        log.warning(f"Failed to delete chunk after upload: {e}")


def _copy_data_var_chunks(
    tmp_store: Path,
    shard_keys: Sequence[str],
    store: Store,
) -> None:
    for key in shard_keys:
        sync_to_store(store, key, (tmp_store / key).read_bytes())


def chunk_key_encoder(array: zarr.Array) -> Callable[[tuple[int, ...]], str]:
    """Map a chunk index of `array` (a shard index if it is sharded) to its store key."""
    prefix = f"{array.path}/" if array.path else ""
    return lambda index: f"{prefix}{array.metadata.encode_chunk_key(index)}"


def _assert_array_metadata_written(template_ds: xr.DataTree, tmp_store: Path) -> None:
    missing_files = [
        file
        for node in template_ds.subtree
        for name in node.to_dataset(inherit=not is_static_group(node)).variables
        if not (
            file := tmp_store / f"{node_path_prefix(node)}{name}" / "zarr.json"
        ).is_file()
    ]
    assert not missing_files, (
        f"Metadata of {len(missing_files)} arrays was not written to the temporary "
        f"store, including {missing_files[0]}"
    )


def _coord_chunk_files(
    template_ds: xr.DataTree, tmp_store: Path, exclude_coords: Collection[str] = ()
) -> list[Path]:
    """Chunk files of the coordinates and static arrays in `tmp_store`, all of which
    must exist.

    `exclude_coords` protects store-written coordinates in data groups from a template
    metadata refresh; static-array value chunks are always included."""
    files: list[Path] = []
    for node in template_ds.subtree:
        prefix = node_path_prefix(node)
        ds = (
            node.to_dataset(inherit=False)
            if is_static_group(node)
            else node.to_dataset()
        )
        names = ds.variables if is_static_group(node) else ds.coords
        for coord in names:
            if not is_static_group(node) and coord in exclude_coords:
                continue
            array = zarr.open_array(tmp_store, path=f"{prefix}{coord}", mode="r")
            encode_key = chunk_key_encoder(array)
            chunk_ranges = [
                range(math.ceil(size / chunk_size))
                for size, chunk_size in zip(
                    array.shape, array.shards or array.chunks, strict=True
                )
            ]
            files.extend(
                tmp_store / encode_key(index) for index in product(*chunk_ranges)
            )
    missing_files = [file for file in files if not file.is_file()]
    assert not missing_files, (
        f"{len(missing_files)} of {len(files)} coordinate and static array chunks were "
        f"not written to the temporary store, including {missing_files[0]}"
    )
    return files


def copy_zarr_metadata(
    template_ds: xr.DataTree,
    tmp_store: Path,
    primary_store: Store,
    replica_stores: Iterable[Store] = (),
    icechunk_only: bool = False,
    zarr3_only: bool = False,
    skip_unchanged: bool = False,
    exclude_coord_value_chunks: Collection[str] = (),
) -> None:
    """
    Copy metadata, coordinate labels and static arrays to the primary and replica stores.

    In the zarr3 case, the updated metadata will become available to readers, which is why we update the metadata
    after we have already written the actual data chunks.

    In the Icechunk case, we need to update the metadata before writing data chunks, as Icechunk will throw an error
    if we try to write data that does not match the shape specified in the metadata. This is safe to do so, however,
    because in the Icechunk case, data is not available to readers until we commit the Icechunk writable session.
    """
    assert not (icechunk_only and zarr3_only)

    _assert_array_metadata_written(template_ds, tmp_store)
    coord_chunk_files = _coord_chunk_files(
        template_ds, tmp_store, exclude_coord_value_chunks
    )
    # Shallowest first so a parent group's metadata is written before its children's
    # (icechunk rejects a child array whose parent group does not yet exist).
    zarr_json_files = sorted(
        tmp_store.rglob("zarr.json"),
        key=lambda p: len(p.relative_to(tmp_store).parts),
    )

    def _ordered_files(store: Store) -> list[Path]:
        # Zarr v3: coordinate label chunks before metadata, so readers never see
        # metadata referencing coordinate values that aren't written yet.
        # Icechunk: metadata first — a fresh store rejects a chunk whose array
        # doesn't exist yet — and the session commit is atomic for readers.
        if isinstance(store, IcechunkStore):
            return [*zarr_json_files, *coord_chunk_files]
        return [*coord_chunk_files, *zarr_json_files]

    def _should_skip(store: Store) -> bool:
        is_icechunk = isinstance(store, IcechunkStore)
        return (icechunk_only and not is_icechunk) or (zarr3_only and is_icechunk)

    # It is important that we copy metadata to replica stores first
    # Since the primary store is our reference store (to determine what data we have and what needs to be written)
    # we only want to update its metadata once we are sure the replicas are up to date.
    for replica_store in replica_stores:
        if _should_skip(replica_store):
            continue

        log.info(
            f"Copying metadata to replica store ({_store_repr(replica_store)}) from {tmp_store}"
        )
        _copy_metadata_files(
            _ordered_files(replica_store), tmp_store, replica_store, skip_unchanged
        )

    if _should_skip(primary_store):
        return

    log.info(
        f"Copying metadata to primary store ({_store_repr(primary_store)}) from {tmp_store}"
    )
    _copy_metadata_files(
        _ordered_files(primary_store), tmp_store, primary_store, skip_unchanged
    )


def _copy_metadata_files(
    metadata_files: list[Path],
    tmp_store: Path,
    store: Store,
    skip_unchanged: bool = False,
) -> None:
    for file in metadata_files:
        relative_path = str(file.relative_to(tmp_store))
        data = file.read_bytes()
        # skip_unchanged keeps a metadata refresh from dirtying the session (and so
        # committing) when the store already matches the template byte-for-byte.
        if skip_unchanged and _store_bytes_equal(store, relative_path, data):
            continue
        sync_to_store(store, relative_path, data)


def _store_bytes_equal(store: Store, key: str, data: bytes) -> bool:
    existing = zarr.core.sync.sync(
        store.get(key, prototype=zarr.buffer.default_buffer_prototype())
    )
    return existing is not None and existing.to_bytes() == data


def sync_to_store(store: Store, key: str, data: bytes) -> None:
    retry(
        lambda: zarr.core.sync.sync(
            store.set(
                key,
                zarr.buffer.default_buffer_prototype().buffer.from_bytes(data),
            ),
            timeout=90,  # In seconds. Timeout needs to be long enough to upload a large shard.
        ),
        max_attempts=10,
    )


def assert_fill_values_set(
    xr_obj: xr.Dataset | xr.DataArray | xr.DataTree,
) -> None:
    if isinstance(xr_obj, xr.DataTree):
        for node in xr_obj.subtree:
            assert_fill_values_set(node.to_dataset())
        return

    if isinstance(xr_obj, xr.DataArray):
        assert "fill_value" in xr_obj.encoding, (
            f"Fill value not set for DataArray {xr_obj.name}"
        )

    elif isinstance(xr_obj, xr.Dataset):
        for coord_name, coord in xr_obj.coords.items():
            assert "fill_value" in coord.encoding, (
                f"Fill value not set for coordinate {coord_name}"
            )
        for var_name, var in xr_obj.data_vars.items():
            assert "fill_value" in var.encoding, (
                f"Fill value not set for variable {var_name}"
            )
    else:
        raise ValueError(f"Expected xr.Dataset or xr.DataArray, got {type(xr_obj)}")
