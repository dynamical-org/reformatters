"""Byte ranges of the stored chunks of datasets in an HDF5 file, read with concurrent
range requests.

Reads files with a version 2 or 3 superblock, version 2 object headers, and contiguous
or chunked datasets indexed by a version 1 B-tree (layout message version 3).
"""

import asyncio
import io
import struct
from collections.abc import Mapping, Sequence
from typing import Literal, NamedTuple

import h5py
import numpy as np
import obstore
from obstore.store import ObjectStore

# Metadata reads within this prefix or suffix of the file need no further request.
# h5py's link lookup in some files reads index blocks within the suffix.
PREFIX_BYTES = 2**20
_SUFFIX_BYTES = 2**18
_BLOCK_BYTES = 2**16
_CONCURRENT_REQUESTS = 64
_SIGNATURE = b"\x89HDF\r\n\x1a\n"
_UNDEFINED_ADDRESS = 2**64 - 1
# HDF5's default K for chunk B-trees. HDF5 allocates every node at its full size, so
# reading a whole node never passes the end of the file.
_CHUNK_BTREE_K = 32

_DATASPACE = 0x0001
_DATATYPE = 0x0003
_LAYOUT = 0x0008
_FILTER_PIPELINE = 0x000B
_CONTINUATION = 0x0010


class Hdf5Chunk(NamedTuple):
    # Index of the chunk's first element along each dimension.
    offset: tuple[int, ...]
    byte_offset: int
    byte_length: int


class Hdf5Filter(NamedTuple):
    id: int
    client_data: tuple[int, ...]


class Hdf5Array(NamedTuple):
    shape: tuple[int, ...]
    dtype: np.dtype
    layout: Literal["contiguous", "chunked"]
    # Equal to shape for a contiguous array.
    chunk_shape: tuple[int, ...]
    # In the order HDF5 applies them when writing.
    filters: tuple[Hdf5Filter, ...]
    chunks: tuple[Hdf5Chunk, ...]


def read_hdf5_arrays(
    store: ObjectStore, path: str, file_size: int, names: Sequence[str]
) -> dict[str, Hdf5Array]:
    """Layout and stored chunks of each dataset in `names`, datasets in the root group of
    the HDF5 file at `path`. Names the file lacks are left out of the result.

    Raises ValueError for a file structure this module does not read.
    """
    ranges = [(0, PREFIX_BYTES)]
    suffix_start = max(PREFIX_BYTES, file_size - _SUFFIX_BYTES)
    if suffix_start < file_size:
        ranges.append((suffix_start, file_size - suffix_start))
    file = _RangeFile(store, path, file_size)
    file.load(ranges)
    superblock = file.read_at(0, 11)
    if (
        superblock[:8] != _SIGNATURE
        or superblock[8] not in (2, 3)
        or superblock[9:11] != b"\x08\x08"
    ):
        raise ValueError(
            f"{path} has no version 2 or 3 HDF5 superblock with 8 byte addresses"
        )
    with h5py.File(file, "r") as h5:
        links = h5.id.links
        addresses = {
            name: links.get_info(name.encode()).u
            for name in names
            if links.exists(name.encode())
        }
    headers = {
        name: _read_array_header(file, address) for name, address in addresses.items()
    }
    btree_chunks = _read_chunk_btrees(
        file,
        {
            name: (btree_address, len(array.chunk_shape) + 1)
            for name, (array, btree_address) in headers.items()
            if btree_address is not None
        },
    )
    return {
        name: array._replace(chunks=tuple(btree_chunks[name]))
        if name in btree_chunks
        else array
        for name, (array, _) in headers.items()
    }


class _RangeFile:
    """A read-only file object over one stored object, serving reads from blocks
    fetched once and kept."""

    def __init__(self, store: ObjectStore, path: str, size: int) -> None:
        self._store = store
        self._path = path
        self._size = size
        self._blocks: dict[int, bytes] = {}
        self._position = 0

    def load(self, ranges: Sequence[tuple[int, int]]) -> None:
        """Fetch and keep the blocks covering each (start, length) range, with one
        request per range."""
        spans = [self._block_span(start, length) for start, length in ranges]
        fetched = self._fetch(
            [
                (
                    first * _BLOCK_BYTES,
                    min((last + 1) * _BLOCK_BYTES, self._size) - first * _BLOCK_BYTES,
                )
                for first, last in spans
            ]
        )
        for (first, last), data in zip(spans, fetched, strict=True):
            for i in range(first, last + 1):
                offset = (i - first) * _BLOCK_BYTES
                self._blocks[i] = data[offset : offset + _BLOCK_BYTES]

    def read_at(self, start: int, length: int) -> bytes:
        """The range, fetching and keeping the blocks it covers that are not held."""
        first, last = self._block_span(start, length)
        self.load(
            [
                (i * _BLOCK_BYTES, _BLOCK_BYTES)
                for i in range(first, last + 1)
                if i not in self._blocks
            ]
        )
        return self._held(start, length)

    def read_ranges(self, ranges: Sequence[tuple[int, int]]) -> list[bytes]:
        """Each (start, length) range, from held blocks where they cover it and
        otherwise with one request per range, without keeping the result."""
        held = [
            self._held(start, length) if self._is_held(start, length) else None
            for start, length in ranges
        ]
        missing = [i for i, data in enumerate(held) if data is None]
        fetched = self._fetch([ranges[i] for i in missing])
        for i, data in zip(missing, fetched, strict=True):
            held[i] = data
        return [data for data in held if data is not None]

    def _block_span(self, start: int, length: int) -> tuple[int, int]:
        end = min(start + length, self._size)
        return start // _BLOCK_BYTES, (end - 1) // _BLOCK_BYTES

    def _is_held(self, start: int, length: int) -> bool:
        first, last = self._block_span(start, length)
        return all(i in self._blocks for i in range(first, last + 1))

    def _held(self, start: int, length: int) -> bytes:
        first, last = self._block_span(start, length)
        data = b"".join(self._blocks[i] for i in range(first, last + 1))
        offset = start - first * _BLOCK_BYTES
        return data[offset : offset + min(length, self._size - start)]

    def _fetch(self, ranges: Sequence[tuple[int, int]]) -> list[bytes]:
        if not ranges:
            return []
        return asyncio.run(_get_ranges(self._store, self._path, ranges))

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        origin = {io.SEEK_SET: 0, io.SEEK_CUR: self._position, io.SEEK_END: self._size}
        self._position = origin[whence] + offset
        return self._position

    def tell(self) -> int:
        return self._position

    def read(self, size: int = -1) -> bytes:
        data = self.read_at(self._position, self._size if size < 0 else size)
        self._position += len(data)
        return data

    def readinto(self, buffer: bytearray | memoryview) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def _read_array_header(file: _RangeFile, address: int) -> tuple[Hdf5Array, int | None]:
    """The dataset whose object header is at `address`, with no chunks if it is chunked,
    and the address of its chunk B-tree (None for a contiguous dataset)."""
    messages = _header_messages(file, address)
    missing = {_DATASPACE, _DATATYPE, _LAYOUT} - set(messages)
    if missing:
        raise ValueError(f"object header at {address} lacks messages {missing}")
    shape = _dataspace_shape(messages[_DATASPACE])
    dtype = _datatype(messages[_DATATYPE])
    layout = messages[_LAYOUT]
    filters = (
        _filters(messages[_FILTER_PIPELINE]) if _FILTER_PIPELINE in messages else ()
    )
    if layout[0] != 3:
        raise ValueError(f"unsupported layout message version {layout[0]}")
    if layout[1] == 1:
        data_address, size = struct.unpack_from("<QQ", layout, 2)
        chunks = (
            ()
            if data_address == _UNDEFINED_ADDRESS
            else (Hdf5Chunk((0,) * len(shape), data_address, size),)
        )
        return Hdf5Array(shape, dtype, "contiguous", shape, filters, chunks), None
    if layout[1] == 2:
        # The last chunk dimension is the size of one element.
        dimensionality = layout[2]
        (btree_address,) = struct.unpack_from("<Q", layout, 3)
        chunk_shape = struct.unpack_from(f"<{dimensionality}I", layout, 11)[:-1]
        array = Hdf5Array(shape, dtype, "chunked", chunk_shape, filters, ())
        return array, btree_address
    raise ValueError(f"unsupported layout class {layout[1]}")


def _header_messages(file: _RangeFile, address: int) -> dict[int, bytes]:
    """The first message of each type in the version 2 object header at `address`,
    including messages in its continuation blocks."""
    start = file.read_at(address, 34)
    if start[:5] != b"OHDR\x02":
        raise ValueError(f"no version 2 object header at {address}")
    flags = start[5]
    position = 6 + (16 if flags & 0x20 else 0) + (4 if flags & 0x10 else 0)
    size_bytes = 1 << (flags & 0x03)
    first_block_size = int.from_bytes(start[position : position + size_bytes], "little")
    message_header_bytes = 6 if flags & 0x04 else 4
    pending = [(address + position + size_bytes, first_block_size, False)]
    messages: dict[int, bytes] = {}
    while pending:
        block_address, block_size, is_continuation = pending.pop()
        block = file.read_at(block_address, block_size)
        if is_continuation:
            if block[:4] != b"OCHK":
                raise ValueError(f"no object header continuation at {block_address}")
            # A continuation block is its signature, messages and a 4 byte checksum.
            block = block[4:-4]
        position = 0
        while position + message_header_bytes <= len(block):
            message_type = block[position]
            (size,) = struct.unpack_from("<H", block, position + 1)
            shared = block[position + 3] & 0x02
            body_start = position + message_header_bytes
            position = body_start + size
            body = block[body_start:position]
            if message_type == _CONTINUATION:
                continuation_address, length = struct.unpack_from("<QQ", body)
                pending.append((continuation_address, length, True))
                continue
            if shared and message_type in (_DATASPACE, _DATATYPE, _LAYOUT):
                raise ValueError(f"shared message type {message_type} at {address}")
            messages.setdefault(message_type, body)
    return messages


def _dataspace_shape(body: bytes) -> tuple[int, ...]:
    if body[0] != 2:
        raise ValueError(f"unsupported dataspace message version {body[0]}")
    return struct.unpack_from(f"<{body[1]}Q", body, 4)


def _datatype(body: bytes) -> np.dtype:
    type_class, bit_field = body[0] & 0x0F, body[1]
    (size,) = struct.unpack_from("<I", body, 4)
    byte_order = ">" if bit_field & 0x01 else "<"
    if type_class == 0:
        kind = "i" if bit_field & 0x08 else "u"
    elif type_class == 1:
        kind = "f"
    else:
        raise ValueError(f"unsupported datatype class {type_class}")
    return np.dtype(f"{byte_order}{kind}{size}")


def _filters(body: bytes) -> tuple[Hdf5Filter, ...]:
    if body[0] != 2:
        raise ValueError(f"unsupported filter pipeline message version {body[0]}")
    filters = []
    position = 2
    for _ in range(body[1]):
        (filter_id,) = struct.unpack_from("<H", body, position)
        # Only filters with ids from 256 store a name.
        named = filter_id >= 256
        name_bytes = struct.unpack_from("<H", body, position + 2)[0] if named else 0
        position += 4 if named else 2
        (value_count,) = struct.unpack_from("<H", body, position + 2)
        position += 4 + name_bytes
        values = struct.unpack_from(f"<{value_count}I", body, position)
        position += 4 * value_count
        filters.append(Hdf5Filter(filter_id, values))
    return tuple(filters)


async def _get_ranges(
    store: ObjectStore, path: str, ranges: Sequence[tuple[int, int]]
) -> list[bytes]:
    """One request per (start, length) range, at most _CONCURRENT_REQUESTS at a time.

    obstore.get_ranges merges ranges up to 1 MiB apart into one request, which for the
    scattered nodes of a chunk B-tree downloads several times the bytes needed.
    """
    semaphore = asyncio.Semaphore(_CONCURRENT_REQUESTS)

    async def get(start: int, length: int) -> bytes:
        async with semaphore:
            data = await obstore.get_range_async(
                store, path, start=start, length=length
            )
            return bytes(data)

    return await asyncio.gather(*(get(start, length) for start, length in ranges))


def _read_chunk_btrees(
    file: _RangeFile, roots: Mapping[str, tuple[int, int]]
) -> dict[str, list[Hdf5Chunk]]:
    """Stored chunks of each array from its (B-tree address, layout dimensionality),
    reading each level of every tree at once."""
    chunks: dict[str, list[Hdf5Chunk]] = {name: [] for name in roots}
    pending = [
        (name, address)
        for name, (address, _) in roots.items()
        if address != _UNDEFINED_ADDRESS
    ]
    while pending:
        nodes = file.read_ranges(
            [(address, _node_bytes(roots[name][1])) for name, address in pending]
        )
        children = []
        for (name, address), node in zip(pending, nodes, strict=True):
            level, entries = _parse_node(node, roots[name][1], address)
            if level > 0:
                children.extend((name, child) for child, _, _ in entries)
                continue
            for chunk_address, size, offset in entries:
                chunks[name].append(Hdf5Chunk(offset[:-1], chunk_address, size))
        pending = children
    return chunks


def _key_bytes(dimensionality: int) -> int:
    return 8 + 8 * dimensionality


def _node_bytes(dimensionality: int) -> int:
    return (
        24
        + (2 * _CHUNK_BTREE_K + 1) * _key_bytes(dimensionality)
        + (2 * _CHUNK_BTREE_K * 8)
    )


def _parse_node(
    node: bytes, dimensionality: int, address: int
) -> tuple[int, list[tuple[int, int, tuple[int, ...]]]]:
    """A chunk B-tree node's level and its (child address, chunk bytes, chunk offset)
    entries. At level 0 each child is a chunk."""
    if node[:5] != b"TREE\x01":
        raise ValueError(f"no chunk B-tree node at {address}")
    level = node[5]
    (used,) = struct.unpack_from("<H", node, 6)
    key_bytes = _key_bytes(dimensionality)
    if used > 2 * _CHUNK_BTREE_K:
        raise ValueError(f"B-tree node at {address} has {used} entries")
    entries = []
    position = 24
    for _ in range(used):
        size, filter_mask = struct.unpack_from("<II", node, position)
        offset = struct.unpack_from(f"<{dimensionality}Q", node, position + 8)
        if filter_mask:
            raise ValueError(f"chunk at {offset} skips filters (mask {filter_mask})")
        (child,) = struct.unpack_from("<Q", node, position + key_bytes)
        entries.append((child, size, offset))
        position += key_bytes + 8
    return level, entries
