import io
import struct
from pathlib import Path

import h5py
import numpy as np
import obstore
import pytest
from obstore.store import LocalStore

from reformatters.common.hdf5_chunk_index import (
    PREFIX_BYTES,
    Hdf5Array,
    Hdf5Chunk,
    Hdf5Filter,
    _node_bytes,
    _parse_node,
    _RangeFile,
    _read_array_header,
    read_hdf5_arrays,
)

# The format HDF5 1.8 writes for new features: superblock version 2, version 2 object
# headers and version 1 chunk B-trees.
_V108 = ("v108", "v108")


def _read(path: Path, names: list[str]) -> dict[str, Hdf5Array]:
    store = LocalStore(prefix=path.parent)
    return read_hdf5_arrays(store, path.name, path.stat().st_size, names)


def _h5py_chunks(ds: h5py.Dataset) -> list[Hdf5Chunk]:
    infos = [ds.id.get_chunk_info(i) for i in range(ds.id.get_num_chunks())]
    return sorted(
        Hdf5Chunk(tuple(info.chunk_offset), info.byte_offset, info.size)
        for info in infos
    )


def test_chunked_arrays_match_h5py_chunk_info(tmp_path: Path) -> None:
    path = tmp_path / "chunked.nc"
    rng = np.random.default_rng(0)
    with h5py.File(path, "w", libver=_V108) as h5:
        # 300 chunks need more than one B-tree leaf (at most 64 entries each); only the
        # first 200 rows are written, so 100 chunks are never stored.
        shuffled = h5.create_dataset(
            "shuffled",
            shape=(300, 500),
            dtype="<i2",
            chunks=(20, 25),
            shuffle=True,
            compression="gzip",
            compression_opts=4,
            fillvalue=-1,
            track_order=True,
            track_times=True,
        )
        shuffled[:200] = rng.integers(0, 4096, (200, 500))
        flags = h5.create_dataset(
            "flags", shape=(48, 60), dtype="<i1", chunks=(48, 60), compression="gzip"
        )
        flags[:] = 3
        h5.create_dataset("unwritten", shape=(10, 10), dtype="<f4", chunks=(5, 5))

    arrays = _read(path, ["shuffled", "flags", "unwritten"])

    with h5py.File(path, "r") as h5:
        header_address = h5.id.links.get_info(b"shuffled").u
        assert sorted(arrays["shuffled"].chunks) == _h5py_chunks(h5["shuffled"])
        assert sorted(arrays["flags"].chunks) == _h5py_chunks(h5["flags"])
    # Object header flags: attribute creation order tracked (0x04), times stored (0x20).
    assert path.read_bytes()[header_address + 5] & 0x24 == 0x24
    assert len(arrays["shuffled"].chunks) == 200
    assert arrays["shuffled"].shape == (300, 500)
    assert arrays["shuffled"].dtype == np.dtype("<i2")
    assert arrays["shuffled"].layout == "chunked"
    assert arrays["shuffled"].chunk_shape == (20, 25)
    assert arrays["shuffled"].filters == (Hdf5Filter(2, (2,)), Hdf5Filter(1, (4,)))
    assert arrays["flags"].dtype == np.dtype("i1")
    assert arrays["flags"].filters == (Hdf5Filter(1, (4,)),)
    assert arrays["unwritten"].chunks == ()
    assert arrays["unwritten"].dtype == np.dtype("<f4")


def test_contiguous_array_is_one_chunk_at_its_data(tmp_path: Path) -> None:
    path = tmp_path / "contiguous.nc"
    with h5py.File(path, "w", libver=_V108) as h5:
        h5.create_dataset("time_bounds", data=np.array([1.5, 2.5], dtype="<f8"))

    (array,) = _read(path, ["time_bounds"]).values()

    assert array.layout == "contiguous"
    assert array.shape == array.chunk_shape == (2,)
    (chunk,) = array.chunks
    assert chunk.offset == (0,)
    data = path.read_bytes()[chunk.byte_offset : chunk.byte_offset + chunk.byte_length]
    np.testing.assert_array_equal(np.frombuffer(data, "<f8"), [1.5, 2.5])


def test_names_the_file_lacks_are_left_out(tmp_path: Path) -> None:
    path = tmp_path / "one.nc"
    with h5py.File(path, "w", libver=_V108) as h5:
        h5.create_dataset("present", data=np.arange(4, dtype="<i4"))

    assert set(_read(path, ["present", "absent"])) == {"present"}


def _message(message_type: int, body: bytes) -> bytes:
    return struct.pack("<BHB", message_type, len(body), 0) + body


def test_a_layout_message_in_a_continuation_block_is_read(tmp_path: Path) -> None:
    # Files written by HDF5 1.8 can hold a dataset's layout message in a continuation
    # block, which HDF5 1.14 does not write, so the header is built byte by byte.
    data_address = 4096
    continuation_address = 256
    dataspace = _message(0x01, bytes([2, 1, 0, 1]) + struct.pack("<Q", 2))
    float64 = bytes([0x11, 0x20, 0x3F, 0x00]) + struct.pack("<I", 8) + bytes(12)
    continuation = _message(0x10, struct.pack("<QQ", continuation_address, 4 + 22 + 4))
    first_block = _message(0x03, float64) + dataspace + continuation
    header = b"OHDR\x02\x00" + bytes([len(first_block)]) + first_block + bytes(4)
    layout = _message(0x08, bytes([3, 1]) + struct.pack("<QQ", data_address, 16))
    contents = bytearray(data_address + 16)
    contents[: len(header)] = header
    block = b"OCHK" + layout + bytes(4)
    contents[continuation_address : continuation_address + len(block)] = block
    path = tmp_path / "header.bin"
    path.write_bytes(contents)
    file = _RangeFile(LocalStore(prefix=tmp_path), path.name, len(contents))

    array, btree_address = _read_array_header(file, 0)

    assert btree_address is None
    assert array.layout == "contiguous"
    assert array.shape == (2,)
    assert array.dtype == np.dtype("<f8")
    assert array.chunks == (Hdf5Chunk((0,), data_address, 16),)


def test_a_committed_datatype_raises(tmp_path: Path) -> None:
    path = tmp_path / "committed.nc"
    with h5py.File(path, "w", libver=_V108) as h5:
        h5["shared_type"] = np.dtype("<i2")
        h5.create_dataset("data", shape=(4,), dtype=h5["shared_type"])

    with pytest.raises(ValueError, match="shared message type 3"):
        _read(path, ["data"])


def test_metadata_beyond_the_prefix_is_read(tmp_path: Path) -> None:
    path = tmp_path / "large.nc"
    with h5py.File(path, "w", libver=_V108) as h5:
        h5.create_dataset("padding", data=np.zeros(PREFIX_BYTES, dtype="u1"))
        late = h5.create_dataset("late", shape=(30, 30), dtype="<i2", chunks=(10, 10))
        late[:] = 1

    (array,) = _read(path, ["late"]).values()

    with h5py.File(path, "r") as h5:
        assert h5["late"].id.get_offset() is None
        assert min(chunk.byte_offset for chunk in array.chunks) > PREFIX_BYTES
        assert sorted(array.chunks) == _h5py_chunks(h5["late"])


@pytest.mark.parametrize(
    ("libver", "message"),
    [
        (("earliest", "v108"), "superblock"),
        (("latest", "latest"), "layout message version 4"),
    ],
)
def test_other_hdf5_formats_raise(
    tmp_path: Path, libver: tuple[str, str], message: str
) -> None:
    path = tmp_path / "other.nc"
    with h5py.File(path, "w", libver=libver) as h5:
        ds = h5.create_dataset("data", shape=(4, 4), dtype="<i2", chunks=(2, 2))
        ds[:] = 1

    with pytest.raises(ValueError, match=message):
        _read(path, ["data"])


def test_a_file_that_is_not_hdf5_raises(tmp_path: Path) -> None:
    path = tmp_path / "text.nc"
    path.write_bytes(b"CDF\x01" + bytes(100))

    with pytest.raises(ValueError, match="superblock"):
        _read(path, ["data"])


def test_metadata_in_the_file_suffix_needs_no_further_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "suffix.nc"
    names = [f"v{i}" for i in range(12)]
    with h5py.File(path, "w", libver=_V108) as h5:
        h5.create_dataset("padding", data=np.zeros(2 * PREFIX_BYTES, dtype="u1"))
        # More than 8 links, so the root group keeps them in a fractal heap. The data
        # between them spreads their headers over more than one 64 KiB block.
        for i, name in enumerate(names):
            h5.create_dataset(name, data=np.full(4096, i, dtype="<i4"))
    with h5py.File(path, "r") as h5:
        assert max(h5.id.links.get_info(n.encode()).u for n in names) > PREFIX_BYTES
    requests = []
    get_range_async = obstore.get_range_async

    async def counted(
        store: LocalStore, path: str, *, start: int, length: int
    ) -> obstore.Bytes:
        requests.append((start, length))
        return await get_range_async(store, path, start=start, length=length)

    monkeypatch.setattr(obstore, "get_range_async", counted)

    arrays = _read(path, names)

    assert len(arrays) == len(names)
    assert len(requests) == 2


def test_range_file_serves_loaded_blocks_and_fetches_others(tmp_path: Path) -> None:
    contents = np.random.default_rng(0).bytes(300_000)
    path = tmp_path / "data.bin"
    path.write_bytes(contents)
    file = _RangeFile(LocalStore(prefix=tmp_path), path.name, len(contents))
    file.load([(0, 2**16), (290_000, 10_000)])

    assert file.read_at(200_000, 100) == contents[200_000:200_100]
    assert file.read_ranges([(10, 5), (250_000, 7), (299_990, 50)]) == [
        contents[10:15],
        contents[250_000:250_007],
        contents[299_990:],
    ]
    file.seek(-4, io.SEEK_END)
    assert file.read() == contents[-4:]


def test_a_chunk_stored_without_its_filters_raises(tmp_path: Path) -> None:
    path = tmp_path / "unfiltered.nc"
    with h5py.File(path, "w", libver=_V108) as h5:
        ds = h5.create_dataset(
            "data", shape=(4, 4), dtype="<i2", chunks=(4, 4), compression="gzip"
        )
        ds.id.write_direct_chunk((0, 0), np.ones((4, 4), "<i2").tobytes(), 1)

    with pytest.raises(ValueError, match="skips filters"):
        _read(path, ["data"])


def test_a_node_with_more_entries_than_k_allows_raises() -> None:
    node = b"TREE\x01\x00" + struct.pack("<H", 65) + bytes(_node_bytes(3))

    with pytest.raises(ValueError, match="65 entries"):
        _parse_node(node, 3, 0)
