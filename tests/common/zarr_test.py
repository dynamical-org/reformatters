from collections.abc import Sequence
from pathlib import Path
from typing import Literal
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr.storage
from icechunk.store import IcechunkStore
from zarr.abc.store import Store
from zarr.core.chunk_key_encodings import ChunkKeyEncodingParams

from reformatters.common import zarr as zarr_module
from reformatters.common.template_utils import write_metadata
from reformatters.common.zarr import (
    assert_fill_values_set,
    chunk_key_encoder,
    copy_data_var,
    copy_zarr_metadata,
    sync_to_store,
)


@pytest.fixture
def template_ds() -> xr.DataTree:
    return xr.DataTree.from_dict(
        {
            "/": xr.Dataset(
                coords={
                    "time": [1, 2],
                    "lat": [10, 20, 30],
                    "lon": [100, 110, 120],
                }
            )
        }
    )


@pytest.fixture
def tmp_store_and_metadata_files(
    tmp_path: Path, template_ds: xr.DataTree
) -> tuple[Path, list[Path]]:
    store_path = tmp_path / "tmp_store"
    template_ds.to_zarr(store_path, consolidated=False)
    metadata_files = [
        store_path / file
        for file in (
            "time/c/0",
            "lat/c/0",
            "lon/c/0",
            "zarr.json",
            "time/zarr.json",
            "lat/zarr.json",
            "lon/zarr.json",
        )
    ]
    return store_path, metadata_files


def test_copy_zarr_metadata_calls_copy_metadata_files_for_all_stores(
    monkeypatch: pytest.MonkeyPatch,
    template_ds: xr.DataTree,
    tmp_store_and_metadata_files: tuple[Path, list[Path]],
) -> None:
    tmp_store, expected_metadata_files = tmp_store_and_metadata_files

    mock_copy_metadata_files = Mock()
    monkeypatch.setattr(zarr_module, "_copy_metadata_files", mock_copy_metadata_files)

    mock_primary_store = Mock(spec=Store)
    mock_replica_store_zarr = Mock(spec=Store)
    mock_replica_store_icechunk = Mock(spec=IcechunkStore)
    replica_stores = [mock_replica_store_zarr, mock_replica_store_icechunk]

    copy_zarr_metadata(template_ds, tmp_store, mock_primary_store, replica_stores)

    # Should be called once for each replica store, then once for primary store
    assert mock_copy_metadata_files.call_count == 3
    calls = mock_copy_metadata_files.call_args_list

    # Instead of exact call matching, check the calls contain the right elements
    assert len(calls) == 3
    for call_args in calls:
        files, _store_path, store, _skip = call_args[0]
        # Verify the files list contains the expected files (order-independent)
        assert set(files) == set(expected_metadata_files)
        _assert_format_specific_order(files, store)


def _assert_format_specific_order(files: list[Path], store: Store) -> None:
    """Zarr v3 readers need coordinate chunks written before metadata; a fresh
    icechunk store rejects a chunk whose array metadata doesn't exist yet."""
    last_json = max(i for i, f in enumerate(files) if f.name == "zarr.json")
    first_chunk = min(i for i, f in enumerate(files) if f.name != "zarr.json")
    if isinstance(store, IcechunkStore):
        assert last_json < first_chunk
    else:
        assert first_chunk < last_json


def test_copy_zarr_metadata_skips_non_icechunk_stores_when_icechunk_only(
    monkeypatch: pytest.MonkeyPatch,
    template_ds: xr.DataTree,
    tmp_store_and_metadata_files: tuple[Path, list[Path]],
) -> None:
    tmp_store, expected_metadata_files = tmp_store_and_metadata_files

    mock_copy_metadata_files = Mock()
    monkeypatch.setattr(zarr_module, "_copy_metadata_files", mock_copy_metadata_files)

    mock_primary_icechunk = Mock(spec=IcechunkStore)
    mock_replica_store_icechunk = Mock(spec=IcechunkStore)
    mock_replica_store_zarr = Mock(spec=Store)
    replica_stores = [mock_replica_store_icechunk, mock_replica_store_zarr]

    copy_zarr_metadata(
        template_ds,
        tmp_store,
        mock_primary_icechunk,
        replica_stores=replica_stores,
        icechunk_only=True,
    )

    # Should be called for both replica and primary icechunk stores
    assert mock_copy_metadata_files.call_count == 2
    calls = mock_copy_metadata_files.call_args_list

    for call_args, expected_store in zip(
        calls, [mock_replica_store_icechunk, mock_primary_icechunk], strict=True
    ):
        files, store_path, store, _skip = call_args[0]
        assert set(files) == set(expected_metadata_files)
        _assert_format_specific_order(files, store)
        assert store_path == tmp_store
        assert store is expected_store


def test_copy_zarr_metadata_noops_when_icechunk_only_and_no_icechunk_store(
    monkeypatch: pytest.MonkeyPatch,
    template_ds: xr.DataTree,
    tmp_store_and_metadata_files: tuple[Path, list[Path]],
) -> None:
    tmp_store, _expected_metadata_files = tmp_store_and_metadata_files

    mock_copy_metadata_files = Mock()
    monkeypatch.setattr(zarr_module, "_copy_metadata_files", mock_copy_metadata_files)

    mock_primary_store = Mock(spec=Store)

    copy_zarr_metadata(
        template_ds,
        tmp_store,
        mock_primary_store,
        icechunk_only=True,
    )

    assert mock_copy_metadata_files.call_count == 0


@pytest.fixture
def multi_group_template_ds() -> xr.DataTree:
    root = xr.Dataset(coords={"time": [1, 2], "lat": [10, 20, 30]})
    pressure = xr.Dataset(
        {"temperature": ("time", [1.0, 2.0])},
        coords={
            "time": [1, 2],
            "lat": [10, 20, 30],
            "pressure_level": [1000.0, 850.0],
        },
    )
    return xr.DataTree.from_dict({"/": root, "/pressure_level": pressure})


@pytest.fixture
def multi_group_store(tmp_path: Path, multi_group_template_ds: xr.DataTree) -> Path:
    """A tmp store with a root node and a pressure_level child group, each carrying
    coord chunks and a zarr.json."""
    store_path = tmp_path / "tmp_store"
    multi_group_template_ds.to_zarr(
        store_path, write_inherited_coords=True, consolidated=False
    )
    return store_path


def test_copy_zarr_metadata_copies_group_nested_coord_chunk(
    monkeypatch: pytest.MonkeyPatch,
    multi_group_template_ds: xr.DataTree,
    multi_group_store: Path,
) -> None:
    captured: dict[str, list[Path]] = {}

    def fake_copy_metadata_files(
        files: list[Path], _store_path: Path, _store: Store, _skip: bool = False
    ) -> None:
        captured["files"] = files

    monkeypatch.setattr(zarr_module, "_copy_metadata_files", fake_copy_metadata_files)

    copy_zarr_metadata(multi_group_template_ds, multi_group_store, Mock(spec=Store))

    relative = {f.relative_to(multi_group_store).as_posix() for f in captured["files"]}
    # The group's own vertical coord chunk lives under the group prefix and must be collected.
    assert "pressure_level/pressure_level/c/0" in relative


@pytest.mark.parametrize(
    ("chunk_key_encoding", "expected_chunks"),
    [
        (
            {"name": "default", "separator": "/"},
            ["latitude/c/0/0", "latitude/c/0/1", "spatial_ref/c"],
        ),
        (
            {"name": "v2", "separator": "."},
            ["latitude/0.0", "latitude/0.1", "spatial_ref/0"],
        ),
    ],
)
def test_copy_zarr_metadata_copies_chunks_named_by_the_array_key_encoding(
    chunk_key_encoding: ChunkKeyEncodingParams,
    expected_chunks: list[str],
    tmp_path: Path,
) -> None:
    coords = xr.Dataset(
        coords={
            "latitude": (("y", "x"), np.ones((2, 4))),
            "spatial_ref": ((), np.array(1)),
        }
    )
    tmp_store = tmp_path / "tmp.zarr"
    zarr.create_group(tmp_store)
    for name, chunks in {"latitude": (2, 2), "spatial_ref": ()}.items():
        zarr.create_array(
            tmp_store,
            name=name,
            data=coords[name].values,
            chunks=chunks,
            chunk_key_encoding=chunk_key_encoding,
        )
    primary = tmp_path / "primary.zarr"

    copy_zarr_metadata(
        xr.DataTree(coords),
        tmp_store,
        zarr.storage.LocalStore(primary, read_only=False),
    )

    assert {file for file in _files(primary) if not file.endswith("zarr.json")} == set(
        expected_chunks
    )


def _files(store: Path) -> set[str]:
    return {p.relative_to(store).as_posix() for p in store.rglob("*") if p.is_file()}


def test_copy_zarr_metadata_copies_scalar_and_all_fill_coords(tmp_path: Path) -> None:
    template = xr.DataTree(
        xr.Dataset(
            coords={
                "time": pd.date_range("2000-01-01", periods=3),
                "ingested_forecast_length": (
                    "time",
                    np.full(3, np.timedelta64("NaT", "ns")),
                ),
                "spatial_ref": ((), np.array(0)),
            }
        )
    )
    for coord in template.coords.values():
        coord.encoding["fill_value"] = 0
    template["ingested_forecast_length"].encoding.update(
        {"dtype": "float64", "units": "seconds", "fill_value": np.nan}
    )
    tmp_store = tmp_path / "tmp.zarr"
    write_metadata(template, tmp_store)
    primary = tmp_path / "primary.zarr"

    copy_zarr_metadata(
        template, tmp_store, zarr.storage.LocalStore(primary, read_only=False)
    )

    assert _files(primary) == _files(tmp_store)
    assert {"time/c/0", "ingested_forecast_length/c/0", "spatial_ref/c"} <= _files(
        primary
    )


@pytest.mark.parametrize(
    ("missing", "exclude"),
    [
        ("pressure_level/lat/c/0", set()),
        ("pressure_level/lat/zarr.json", set()),
        ("pressure_level/lat/zarr.json", {"lat"}),
        ("pressure_level/temperature/zarr.json", set()),
    ],
)
def test_copy_zarr_metadata_copies_nothing_when_a_file_is_missing(
    missing: str,
    exclude: set[str],
    multi_group_template_ds: xr.DataTree,
    multi_group_store: Path,
    tmp_path: Path,
) -> None:
    (multi_group_store / missing).unlink()
    stores = [tmp_path / "primary.zarr", tmp_path / "replica.zarr"]
    primary, replica = (
        zarr.storage.LocalStore(store, read_only=False) for store in stores
    )

    with pytest.raises(AssertionError, match=missing):
        copy_zarr_metadata(
            multi_group_template_ds,
            multi_group_store,
            primary,
            [replica],
            exclude_coord_value_chunks=exclude,
        )

    assert not any(_files(store) for store in stores)


def test_copy_zarr_metadata_does_not_need_the_chunks_of_an_excluded_coord(
    multi_group_template_ds: xr.DataTree, multi_group_store: Path, tmp_path: Path
) -> None:
    (multi_group_store / "pressure_level/lat/c/0").unlink()
    primary = tmp_path / "primary.zarr"

    copy_zarr_metadata(
        multi_group_template_ds,
        multi_group_store,
        zarr.storage.LocalStore(primary, read_only=False),
        exclude_coord_value_chunks={"lat"},
    )

    assert _files(multi_group_store) - _files(primary) == {
        "lat/c/0",
        "pressure_level/temperature/c/0",
    }


def test_copy_zarr_metadata_ignores_chunks_outside_the_array_shape(
    template_ds: xr.DataTree,
    tmp_store_and_metadata_files: tuple[Path, list[Path]],
    tmp_path: Path,
) -> None:
    tmp_store, _ = tmp_store_and_metadata_files
    (tmp_store / "lat/c/1").write_bytes(b"leftover")
    primary = tmp_path / "primary.zarr"

    copy_zarr_metadata(
        template_ds, tmp_store, zarr.storage.LocalStore(primary, read_only=False)
    )

    assert _files(tmp_store) - _files(primary) == {"lat/c/1"}


def test_chunk_key_encoder_for_an_array_at_the_store_root() -> None:
    array = zarr.create_array(
        zarr.storage.MemoryStore(), shape=(2, 3), chunks=(1, 1), dtype="f4"
    )
    assert chunk_key_encoder(array)((1, 2)) == "c/1/2"


def test_copy_zarr_metadata_icechunk_writes_root_zarr_json_before_group(
    monkeypatch: pytest.MonkeyPatch,
    multi_group_template_ds: xr.DataTree,
    multi_group_store: Path,
) -> None:
    captured: dict[str, list[Path]] = {}

    def fake_copy_metadata_files(
        files: list[Path], _store_path: Path, _store: Store, _skip: bool = False
    ) -> None:
        captured["files"] = files

    monkeypatch.setattr(zarr_module, "_copy_metadata_files", fake_copy_metadata_files)

    copy_zarr_metadata(
        multi_group_template_ds, multi_group_store, Mock(spec=IcechunkStore)
    )

    order = [f.relative_to(multi_group_store).as_posix() for f in captured["files"]]
    # Shallowest-first: a parent group's metadata is written before its child's, so
    # icechunk never rejects a child array whose parent group does not yet exist.
    assert order.index("zarr.json") < order.index("pressure_level/zarr.json")


# --- sync_to_store tests ---


def test_sync_to_store_writes_bytes_to_store(tmp_path: Path) -> None:
    store_dir = tmp_path / "test.zarr"
    store = zarr.storage.LocalStore(store_dir, read_only=False)
    data = b"test-bytes"
    sync_to_store(store, "test/key", data)

    # For a LocalStore, data is stored as files on disk
    assert (store_dir / "test" / "key").read_bytes() == data


def test_sync_to_store_overwrites_existing(tmp_path: Path) -> None:
    store_dir = tmp_path / "test.zarr"
    store = zarr.storage.LocalStore(store_dir, read_only=False)
    sync_to_store(store, "key", b"original")
    sync_to_store(store, "key", b"updated")

    assert (store_dir / "key").read_bytes() == b"updated"


# --- copy_data_var tests ---


def _create_tmp_array(
    tmp_store: Path, path: str, var: xr.Variable, separator: Literal[".", "/"] = "/"
) -> None:
    zarr.create_array(
        tmp_store,
        name=path,
        shape=var.shape,
        dtype=var.dtype,
        chunks=var.encoding["chunks"],
        shards=var.encoding["shards"],
        chunk_key_encoding={"name": "default", "separator": separator},
    )


def test_copy_data_var_copies_chunks_to_primary(tmp_path: Path) -> None:
    # Build a minimal tmp store directory with chunk files
    tmp_store = tmp_path / "tmp.zarr"
    data_var_name = "temperature_2m"
    chunk_dir = tmp_store / data_var_name / "c" / "0"
    chunk_dir.mkdir(parents=True)
    chunk_file = chunk_dir / "0"
    chunk_file.write_bytes(b"chunk-data")

    primary_store = zarr.storage.LocalStore(tmp_path / "primary.zarr", read_only=False)

    # Minimal template_ds with encoding that matches our directory structure
    template_ds = xr.Dataset(
        {
            data_var_name: xr.Variable(
                ("time", "lat"),
                np.zeros((1, 1), dtype=np.float32),
                encoding={"shards": (1, 1), "chunks": (1, 1)},
            )
        }
    )
    _create_tmp_array(tmp_store, data_var_name, template_ds[data_var_name].variable)

    copy_data_var(
        data_var_name,
        {"time": slice(0, 1)},
        template_ds,
        tmp_store,
        primary_store,
    )

    # For a LocalStore, copied chunks are stored as files on disk
    primary_store_dir = tmp_path / "primary.zarr"
    assert (primary_store_dir / data_var_name / "c" / "0" / "0").exists()


def test_copy_data_var_copies_to_replicas_before_primary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    call_order: list[str] = []

    def fake_copy_chunks(
        tmp_store: Path, shard_keys: Sequence[str], store: Store
    ) -> None:
        if store is mock_replica:
            call_order.append("replica")
        else:
            call_order.append("primary")

    monkeypatch.setattr(zarr_module, "_copy_data_var_chunks", fake_copy_chunks)

    tmp_store = tmp_path / "tmp.zarr"
    tmp_store.mkdir()

    mock_primary = Mock(spec=Store)
    mock_replica = Mock(spec=Store)

    template_ds = xr.Dataset(
        {
            "temperature_2m": xr.Variable(
                ("time", "lat"),
                np.zeros((2, 2), dtype=np.float32),
                encoding={"shards": (2, 2), "chunks": (2, 2)},
            )
        }
    )
    _create_tmp_array(
        tmp_store, "temperature_2m", template_ds["temperature_2m"].variable
    )
    (tmp_store / "temperature_2m/c/0").mkdir(parents=True)
    (tmp_store / "temperature_2m/c/0/0").write_bytes(b"shard")

    copy_data_var(
        "temperature_2m",
        {"time": slice(0, 2)},
        template_ds,
        tmp_store,
        mock_primary,
        replica_stores=[mock_replica],
    )

    assert call_order == ["replica", "primary"]


@pytest.mark.parametrize("separator", ["/", "."])
def test_copy_data_var_copies_only_its_region_when_append_dim_is_not_first(
    separator: Literal[".", "/"], tmp_path: Path
) -> None:
    def key(*shard_index: int) -> str:
        return f"group/var/{separator.join(['c', *map(str, shard_index)])}"

    tmp_store = tmp_path / "tmp.zarr"
    all_keys = {
        key(statistic, t, lat, lon)
        for statistic in range(3)
        for t in range(2)
        for lat in range(3)
        for lon in range(4)
    }
    for path in all_keys:
        (tmp_store / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_store / path).write_bytes(path.encode())
    region = {"time": slice(2, 4), "longitude": slice(4, 8)}
    full_ds = xr.Dataset(
        {
            "group/var": xr.Variable(
                ("statistic", "time", "latitude", "longitude"),
                np.zeros((3, 4, 5, 7), dtype=np.float32),
                encoding={"shards": (1, 2, 2, 2), "chunks": (1, 1, 1, 1)},
            )
        }
    )
    _create_tmp_array(tmp_store, "group/var", full_ds["group/var"].variable, separator)

    copy_data_var(
        "group/var",
        region,
        full_ds.isel(region),
        tmp_store,
        zarr.storage.LocalStore(tmp_path / "primary.zarr", read_only=False),
    )

    def files(store: Path) -> set[str]:
        return {
            str(p.relative_to(store))
            for p in store.rglob("*")
            if p.is_file() and p.name != "zarr.json"
        }

    expected = {
        key(statistic, 1, lat, lon)
        for statistic in range(3)
        for lat in range(3)
        for lon in (2, 3)
    }
    assert files(tmp_path / "primary.zarr") == expected
    assert files(tmp_store) == all_keys - expected


def test_copy_data_var_copies_nothing_when_a_shard_was_not_written(
    tmp_path: Path,
) -> None:
    tmp_store = tmp_path / "tmp.zarr"
    (tmp_store / "var/c/0").mkdir(parents=True)
    for latitude in (0, 2):
        (tmp_store / f"var/c/0/{latitude}").write_bytes(b"shard")
    template_ds = xr.Dataset(
        {
            "var": xr.Variable(
                ("time", "latitude"),
                np.zeros((1, 3), dtype=np.float32),
                encoding={"shards": (1, 1), "chunks": (1, 1)},
            )
        }
    )
    _create_tmp_array(tmp_store, "var", template_ds["var"].variable)
    primary = tmp_path / "primary.zarr"
    replica = tmp_path / "replica.zarr"

    with pytest.raises(AssertionError, match=r"1 of 3 shards .* var/c/0/1"):
        copy_data_var(
            "var",
            {"time": slice(0, 1)},
            template_ds,
            tmp_store,
            zarr.storage.LocalStore(primary, read_only=False),
            [zarr.storage.LocalStore(replica, read_only=False)],
        )

    assert not [p for s in (primary, replica) for p in s.rglob("*") if p.is_file()]
    assert {p.name for p in (tmp_store / "var/c/0").iterdir()} == {"0", "2"}


# --- assert_fill_values_set tests ---


def test_assert_fill_values_set_passes_for_dataset_with_fill_values() -> None:
    ds = xr.Dataset(
        {"var": xr.Variable(("x",), [1.0], encoding={"fill_value": np.nan})},
        coords={"x": xr.Variable(("x",), [0], encoding={"fill_value": -1})},
    )
    assert_fill_values_set(ds)  # should not raise


def test_assert_fill_values_set_raises_for_missing_var_fill_value() -> None:
    ds = xr.Dataset(
        {"var": xr.Variable(("x",), [1.0])},  # no fill_value in encoding
        coords={"x": xr.Variable(("x",), [0], encoding={"fill_value": -1})},
    )
    with pytest.raises(AssertionError, match="var"):
        assert_fill_values_set(ds)


def test_assert_fill_values_set_raises_for_missing_coord_fill_value() -> None:
    ds = xr.Dataset(
        {"var": xr.Variable(("x",), [1.0], encoding={"fill_value": np.nan})},
        coords={"x": xr.Variable(("x",), [0])},  # no fill_value in encoding
    )
    with pytest.raises(AssertionError, match="x"):
        assert_fill_values_set(ds)


def test_assert_fill_values_set_passes_for_data_array_with_fill_value() -> None:
    da = xr.DataArray([1.0, 2.0], name="temperature")
    da.encoding["fill_value"] = np.nan
    assert_fill_values_set(da)  # should not raise


def test_assert_fill_values_set_raises_for_data_array_missing_fill_value() -> None:
    da = xr.DataArray([1.0, 2.0], name="temperature")
    with pytest.raises(AssertionError, match="temperature"):
        assert_fill_values_set(da)
