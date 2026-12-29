import contextlib
import json
import warnings
from collections.abc import Callable, Generator, Sized
from pathlib import Path
from typing import Any, Literal

import dask.array
import icechunk
import numpy as np
import pandas as pd
import xarray as xr
import zarr
import zarr.abc.store
import zarr.storage
from icechunk.store import IcechunkStore
from zarr.abc.store import Store

from reformatters.common.config import Config
from reformatters.common.config_models import BaseInternalAttrs, Coordinate, DataVar
from reformatters.common.iterating import (
    is_static_group,
    node_path_prefix,
    walk_data_arrays,
)
from reformatters.common.logging import get_logger
from reformatters.common.retry import retry
from reformatters.common.storage import StoreFactory, commit_if_icechunk
from reformatters.common.zarr import assert_fill_values_set, copy_zarr_metadata

log = get_logger(__name__)


@contextlib.contextmanager
def ignore_consolidated_metadata_spec_warning() -> Generator[None]:
    """Silence zarr's warning that consolidated metadata is not in the Zarr v3 spec.

    Unconsolidated metadata is also written so adding consolidated metadata is
    unlikely to impact interoperability.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Consolidated metadata is currently not part in the Zarr format 3 specification",
            category=UserWarning,
        )
        yield


def _to_zarr_metadata(
    template: xr.DataTree,
    store: Store | Path,
    mode: Literal["w", "w-"],
    consolidated: bool = True,
) -> None:
    static_nodes = [node for node in template.subtree if is_static_group(node)]
    if static_nodes:
        template = xr.DataTree.from_dict(
            {
                node.path: node.to_dataset(inherit=False)
                for node in template.subtree
                if not is_static_group(node)
            }
        )
    # safe_chunks=False avoids a per-chunk dask graph that OOMs large arrays (compute=False
    # writes no data chunks anyway). write_inherited_coords=True duplicates shared coords
    # into each group so groups open standalone.
    template.to_zarr(
        store,
        mode=mode,
        compute=False,
        write_inherited_coords=True,
        safe_chunks=False,
        write_empty_chunks=True,
        consolidated=consolidated and not static_nodes,
    )
    for node in static_nodes:
        node.to_dataset(inherit=False).load().to_zarr(
            store,
            group=node.path.removeprefix("/"),
            mode=mode,
            safe_chunks=False,
            write_empty_chunks=True,
            consolidated=False,
        )
    if static_nodes and consolidated:
        zarr.consolidate_metadata(store)


def write_metadata(
    template_ds: xr.DataTree,
    storage: zarr.storage.StoreLike | StoreFactory,
    mode: Literal["w", "w-"] | None = None,
    skip_icechunk_commit: bool = False,
    consolidated: bool = True,
) -> None:
    store: Store | Path
    replica_stores: list[Store]

    assert_fill_values_set(template_ds)

    if isinstance(storage, StoreFactory):
        store = storage.primary_store(writable=True)
        assert mode is None, "mode should not be provided if StoreFactory is provided"
        mode = storage.mode()
        replica_stores = storage.replica_stores(writable=True)
    else:
        assert isinstance(storage, (Store, Path))
        store = storage
        replica_stores = []
        if mode is None:
            assert isinstance(store, Path), f"Expected Path, got {type(store)}"
            mode = _get_mode_from_path_store(store)

    if mode == "w" and not isinstance(store, Path):
        raise ValueError(
            f"mode='w' is not allowed on remote stores (got {type(store).__name__}). "
            "Use copy_zarr_metadata to update metadata on existing stores."
        )

    with ignore_consolidated_metadata_spec_warning():
        for replica_store in replica_stores:
            log.info(f"Writing metadata to replica {replica_store} with mode {mode}")
            _to_zarr_metadata(template_ds, replica_store, mode, consolidated)

        log.info(f"Writing metadata to store {store} with mode {mode}")
        _to_zarr_metadata(template_ds, store, mode, consolidated)

    if isinstance(store, Path | str) and consolidated:
        sort_consolidated_metadata(Path(store) / "zarr.json")

    if not skip_icechunk_commit:
        commit_if_icechunk(
            message=f"Metadata written at {pd.Timestamp.now(tz='UTC').isoformat()}",
            primary_store=store,
            replica_stores=replica_stores,
        )


def _get_mode_from_path_store(store: Path) -> Literal["w", "w-"]:
    if store.parent.name == "templates":
        path_str = f"templates/{store.name}"
    else:
        path_str = store.name

    if path_str.endswith(("templates/latest.zarr", "-tmp.zarr")):
        return "w"  # Allow overwritting template config latest.zarr and local_tmp_store

    return "w-"  # Safe default - don't overwrite


def sort_consolidated_metadata(zarr_json_path: Path) -> None:
    """
    Sort the variable and coordinates in the consolidated metadata
    so template diffs are easier to read.
    """
    with open(zarr_json_path) as f:
        zarr_json = json.load(f)

    zarr_json["consolidated_metadata"]["metadata"] = dict(
        sorted(zarr_json["consolidated_metadata"]["metadata"].items())
    )

    with open(zarr_json_path, "w") as f:
        json.dump(zarr_json, f, indent=2)


def _structural_signature(
    var: xr.DataArray, append_dim: str, *, compare_append_axis: bool
) -> dict[str, Any]:
    """Structural fields of a variable that must stay stable for an existing store.

    Compares the on-disk format (encoding dtype/chunks/shards) plus dims. dtype is
    normalized through np.dtype because an in-code template stores it as a string
    ("float32") while a reopened store reports a numpy dtype.

    When ``compare_append_axis`` is False the append dimension's chunk/shard size is
    dropped from the comparison (see assert_no_structural_drift_from_existing_store).
    """

    def chunk_sizes(
        value: tuple[int, ...] | list[int] | int | None,
    ) -> tuple[int, ...] | None:
        if value is None:
            return None
        sizes = (value,) if isinstance(value, int) else tuple(value)
        if compare_append_axis:
            return sizes
        return tuple(
            size for axis, size in enumerate(sizes) if var.dims[axis] != append_dim
        )

    suffix = "" if compare_append_axis else " (non-append)"
    return {
        "dims": tuple(var.dims),
        "dtype": np.dtype(var.encoding["dtype"]),
        f"chunks{suffix}": chunk_sizes(var.encoding.get("chunks")),
        f"shards{suffix}": chunk_sizes(var.encoding.get("shards")),
    }


def _non_append_dimension_coords(
    tree: xr.DataTree, append_dim: str
) -> dict[str, xr.DataArray]:
    """Dimension coordinates (across all groups) other than the append dim, by name —
    the 1D axis labels (latitude/longitude, pressure_level, model_level, …). Reordering
    one relabels existing chunks. Excludes the growing append dim, 2D auxiliary coords
    (projected lat/lon, valid_time), and scalars (spatial_ref), which need not match."""
    coords: dict[str, xr.DataArray] = {}
    for node in tree.subtree:
        if is_static_group(node):
            continue
        for name, coord in node.to_dataset().coords.items():
            if coord.dims == (name,) and name != append_dim:
                coords[str(name)] = coord
    return coords


def _static_arrays(tree: xr.DataTree) -> dict[str, xr.DataArray]:
    return {
        f"{node_path_prefix(node)}{name}": ds[name]
        for node in tree.subtree
        if is_static_group(node)
        for ds in (node.to_dataset(inherit=False),)
        for name in ds.variables
    }


def _static_encoding_signature(var: xr.DataArray) -> str:
    def serialize(value: object) -> object:
        if isinstance(value, np.generic):
            return value.item()
        assert hasattr(value, "to_dict")
        assert callable(value.to_dict)
        return value.to_dict()

    return json.dumps(
        {
            name: var.encoding.get(name)
            for name in (
                "fill_value",
                "_FillValue",
                "filters",
                "compressors",
                "serializer",
                "units",
                "calendar",
            )
        },
        default=serialize,
        sort_keys=True,
    )


def assert_no_structural_drift_from_existing_store(
    template_ds: xr.DataTree, existing_ds: xr.DataTree, append_dim: str
) -> None:
    """Fail an operational update whose template would change the structure of the
    already-published store.

    Operational updates write new chunks into an existing archive and then swap in the
    template's metadata. If the template's structure has drifted from what readers
    currently see — a removed/renamed variable, or a changed dtype, dims, chunks, or
    shards — the update would corrupt the archive or break readers. This guard runs on
    worker 0 before any data is written and raises before damage is done.

    Compares every variable across all groups (by var.path) and every non-append
    dimension coordinate's values, plus the append coordinate's first value (a changed
    origin, reordered vertical level or moved lat/lon would relabel existing chunks).
    Only variables/coords present in `existing_ds` are checked, so the
    template may freely add new ones. Callers run this for operational updates;
    overwrite backfills run assert_safe_overwrite instead.

    The append dimension's chunk/shard size is compared in dev/prod but skipped under
    Config.env == test, where the integration auto-shrink helper sizes append-dim chunks
    to the (varying) template length. In production these sizes are fixed config, so any
    change is caught here as well as at PR time by the template-drift test.
    """
    mismatches = structural_mismatches(template_ds, existing_ds, append_dim)
    if mismatches:
        raise ValueError(
            "Update template structure does not match the existing store. "
            "Operational updates cannot change the structure of a published dataset; "
            "run a backfill to change structure. Mismatches:\n"
            + "\n".join(f"- {m}" for m in mismatches)
        )
    for node in existing_ds.subtree:
        if append_dim not in node.coords or node.sizes[append_dim] == 0:
            continue
        existing_origin = node.coords[append_dim].values[0]
        template_origin = template_ds[node.path].coords[append_dim].values[0]
        if existing_origin != template_origin:
            raise ValueError(
                f"{node.path}: {append_dim} origin differs: existing store starts at "
                f"{existing_origin}, update template starts at {template_origin}"
            )


def structural_mismatches(
    template_ds: xr.DataTree, existing_ds: xr.DataTree, append_dim: str
) -> list[str]:
    """Describe how the template's structure diverges from an existing store's, for
    every variable and non-append dimension coordinate present in `existing_ds`
    (the template may freely add new ones). Empty list means no drift."""
    compare_append_axis = not Config.is_test
    template_static = _static_arrays(template_ds)
    existing_static = _static_arrays(existing_ds)
    template_by_path = {**dict(walk_data_arrays(template_ds)), **template_static}
    existing_by_path = {**dict(walk_data_arrays(existing_ds)), **existing_static}
    mismatches: list[str] = []
    for path, existing_var in existing_by_path.items():
        if path not in template_by_path:
            mismatches.append(
                f"{path}: in existing store but missing from update template"
            )
            continue

        existing_sig = _structural_signature(
            existing_var, append_dim, compare_append_axis=compare_append_axis
        )
        template_sig = _structural_signature(
            template_by_path[path], append_dim, compare_append_axis=compare_append_axis
        )
        for field, existing_value in existing_sig.items():
            template_value = template_sig[field]
            if existing_value != template_value:
                mismatches.append(
                    f"{path}.{field}: existing store has {existing_value!r}, "
                    f"update template has {template_value!r}"
                )

        if path in existing_static:
            template_var = template_by_path[path]
            if path not in template_static:
                mismatches.append(
                    f"{path}: static array is no longer in a static group"
                )
            if not existing_var.identical(template_var):
                mismatches.append(f"{path}: static values or attributes differ")
            if _static_encoding_signature(existing_var) != _static_encoding_signature(
                template_var
            ):
                mismatches.append(f"{path}: static encoding differs")

    template_coords = _non_append_dimension_coords(template_ds, append_dim)
    for name, existing_coord in _non_append_dimension_coords(
        existing_ds, append_dim
    ).items():
        if name not in template_coords:
            mismatches.append(
                f"coord {name}: in existing store but missing from update template"
            )
        elif not existing_coord.equals(template_coords[name]):
            mismatches.append(f"coord {name}: values differ from the existing store")

    return mismatches


def assert_safe_overwrite(
    template_ds: xr.DataTree,
    existing_ds: xr.DataTree,
    append_dim: str,
    *,
    allow_new_arrays: bool,
    allow_expansion: bool,
) -> None:
    """Fail a backfill whose template would corrupt the existing store it overwrites.

    Always rejects structural drift of arrays present in the store, append dim labels
    that differ from the store's, changes to attributes that only a group has (they
    describe that group's data, such as its source), and any template smaller than the
    store along the append dim (trimming an existing store is never supported).
    `allow_new_arrays=False` additionally rejects arrays the store doesn't have yet
    (require --overwrite-metadata to add them); `allow_expansion=False` rejects a
    template longer than the store (require an explicit --append-dim-end with
    --overwrite-metadata and --overwrite-chunks to extend).
    """
    problems = structural_mismatches(template_ds, existing_ds, append_dim)

    if not allow_new_arrays:
        existing_paths = {path for path, _ in walk_data_arrays(existing_ds)} | set(
            _static_arrays(existing_ds)
        )
        new_paths = [
            path
            for path in {
                *dict(walk_data_arrays(template_ds)),
                *_static_arrays(template_ds),
            }
            if path not in existing_paths
        ]
        if new_paths:
            problems.append(
                f"template adds arrays not in the store: {new_paths} "
                "(pass --overwrite-metadata to add them)"
            )

    for node, template_size, existing_size in _append_dim_size_pairs(
        template_ds, existing_ds, append_dim
    ):
        sizes = (
            f"{node}: template has {template_size} {append_dim} steps but the "
            f"store has {existing_size}"
        )
        if template_size < existing_size:
            problems.append(f"{sizes}; trimming an existing store is never supported")
        elif template_size > existing_size and not allow_expansion:
            problems.append(
                f"{sizes}; extending requires an explicit --append-dim-end with both "
                "--overwrite-metadata and --overwrite-chunks"
            )

        existing_labels = existing_ds[node].to_dataset().get_index(append_dim)
        template_labels = template_ds[node].to_dataset().get_index(append_dim)
        if not np.array_equal(
            existing_labels[:template_size], template_labels[:existing_size]
        ):
            problems.append(
                f"{node}: {append_dim} labels differ from the store's, "
                "which would relabel its existing data"
            )

    for name, group in existing_ds.children.items():
        template_attrs = template_ds[name].attrs if name in template_ds.children else {}
        problems.extend(
            f"{name}: {attr} is {group.attrs[attr]!r} in the store but "
            f"{template_attrs.get(attr)!r} in the template"
            for attr in sorted(map(str, group.attrs.keys() - existing_ds.attrs.keys()))
            if template_attrs.get(attr) != group.attrs[attr]
        )

    if problems:
        raise ValueError(
            "Template is not safe to write over the existing store:\n"
            + "\n".join(f"- {p}" for p in problems)
        )


def assert_no_append_dim_retraction(
    template_ds: xr.DataTree, existing_ds: xr.DataTree, append_dim: str
) -> None:
    """Fail an operational update whose template would un-publish data readers can already see.

    An update's template is trimmed to what the run actually processed
    (`RegionJob.update_template_with_results`), so a source outage that yields nothing can
    trim back into already-published data, dropping whole shards of append-dim steps from
    the store's metadata. Raising here runs before the metadata write, so the published
    extent is unchanged.
    """
    retractions = [
        f"{node}: template has {template_size} {append_dim} steps but the "
        f"store has {existing_size}"
        for node, template_size, existing_size in _append_dim_size_pairs(
            template_ds, existing_ds, append_dim
        )
        if template_size < existing_size
    ]
    if retractions:
        raise ValueError(
            "Update template would retract already-published data. Operational updates "
            "only ever extend the published store; run a backfill to shrink it. "
            "Retractions:\n" + "\n".join(f"- {r}" for r in retractions)
        )


def _append_dim_size_pairs(
    template_ds: xr.DataTree, existing_ds: xr.DataTree, append_dim: str
) -> list[tuple[str, int, int]]:
    """(group path, template size, existing size) for each group both trees carry along
    `append_dim`."""
    existing_sizes = {
        node.path: node.sizes[append_dim]
        for node in existing_ds.subtree
        if append_dim in node.sizes
    }
    return [
        (node.path, node.sizes[append_dim], existing_sizes[node.path])
        for node in template_ds.subtree
        if append_dim in node.sizes and node.path in existing_sizes
    ]


def store_written_coords(template_ds: xr.DataTree) -> set[str]:
    """Coordinates the template renders entirely null are runtime state written by jobs
    (e.g. ingested_forecast_length); their store values must never be overwritten by a
    template metadata write into an existing store."""
    return {
        str(name)
        for node in template_ds.subtree
        for name, coord in node.to_dataset(inherit=False).coords.items()
        if bool(coord.isnull().all())
    }


def refresh_store_metadata(
    store_factory: StoreFactory,
    template_ds: xr.DataTree,
    append_dim: str,
    tmp_store: Path,
    *,
    consolidated: bool,
    align_append_dim: bool = False,
) -> None:
    """Rewrite attrs, encodings, and template-derived coordinate values on every
    existing store from the current template, trimmed to the store's committed extent
    so arrays are never resized. Arrays the template adds are created (all-NaN until
    backfilled); store-written coordinate values are preserved. Icechunk stores commit
    only when something actually changed.
    """

    def refresh_transaction() -> None:
        ordered_stores = [
            *store_factory.replica_stores(writable=True),
            store_factory.primary_store(writable=True),
        ]
        for store in ordered_stores:
            existing = xr.open_datatree(
                store,  # ty: ignore[invalid-argument-type]
                engine="zarr",
                decode_timedelta=True,
                chunks=None,
                consolidated=False,
            )
            # Group sizes are always equal: every group grows in one atomic commit, and
            # open_datatree above raises on a store where they differ.
            committed_size = existing.sizes.get(append_dim, 0)
            if committed_size == 0:
                log.info(
                    f"Store {store} is empty, initial sizing is the backfill's job"
                )
                continue

            start = (
                template_ds.to_dataset()
                .get_index(append_dim)
                .get_loc(existing.to_dataset().get_index(append_dim)[0])
                if align_append_dim
                else 0
            )
            assert isinstance(start, int)
            trimmed = xr.DataTree.from_dict(
                {
                    node.path: (
                        node.to_dataset(inherit=False)
                        if is_static_group(node)
                        else node.to_dataset(inherit=False).isel(
                            {append_dim: slice(start, start + committed_size)},
                        )
                    )
                    for node in template_ds.subtree
                }
            )
            assert_safe_overwrite(
                trimmed,
                existing,
                append_dim,
                allow_new_arrays=True,
                allow_expansion=False,
            )

            write_metadata(trimmed, tmp_store, mode="w", consolidated=consolidated)
            copy_zarr_metadata(
                trimmed,
                tmp_store,
                store,
                skip_unchanged=True,
                exclude_coord_value_chunks=store_written_coords(trimmed),
            )
            if (
                isinstance(store, IcechunkStore)
                and store.session.has_uncommitted_changes
            ):
                store.session.commit("Refresh metadata from template")
                log.info(f"Refreshed metadata from template on {store}")

    retry(
        refresh_transaction,
        max_attempts=5,
        retryable_exceptions=(icechunk.ConflictError,),
    )


def make_empty_variable(
    dims: tuple[str, ...],
    coords: dict[str, Any],
    dtype: np.typing.DTypeLike,
) -> xr.Variable:
    shape = tuple(len(coords[dim]) for dim in dims)

    array = dask.array.full(
        shape=shape,
        fill_value=np.nan,
        dtype=dtype,
        chunks=-1,
    )

    return xr.Variable(dims, array)


def _should_write_cf_fill_value(var_config: DataVar[BaseInternalAttrs]) -> bool:
    return np.issubdtype(np.dtype(var_config.encoding.dtype), np.floating) and (
        np.isnan(var_config.encoding.fill_value)
        or var_config.internal_attrs.source_fill_value is not None
        or var_config.encoding.serializer is not None
    )


def assign_var_metadata(
    var: xr.DataArray, var_config: DataVar[BaseInternalAttrs] | Coordinate
) -> xr.DataArray:
    var.encoding = var_config.encoding.model_dump(exclude_none=True)

    if not isinstance(var_config, Coordinate) and _should_write_cf_fill_value(
        var_config
    ):
        var.encoding["_FillValue"] = var_config.encoding.fill_value

    # Encoding time data requires a `units` key in `encoding`.
    # Ensure the value matches units value in the usual `attributes` location.
    if var_config.encoding.units is not None and var_config.attrs.units is not None:
        assert var_config.encoding.units == var_config.attrs.units

    var.attrs = {
        k: v
        for k, v in var_config.attrs.model_dump(exclude_none=True).items()
        if k != "units" or "units" not in var.encoding
    }
    return var


def empty_copy_with_reindex(
    template_ds: xr.Dataset,
    dim: str,
    new_coords: Sized,
    derive_coordinates_fn: Callable[
        [xr.Dataset],
        dict[str, xr.DataArray | tuple[tuple[str, ...], np.ndarray[Any, Any]]],
    ]
    | None = None,
) -> xr.Dataset:
    # Skip coords where one of the dims is `dim`, those need to
    # either be provided as `new_coords` or derived afterwards.
    coords = {v: c for v, c in template_ds.coords.items() if dim not in c.dims}
    coords = {dim: new_coords, **coords}

    ds = xr.Dataset({}, coords, template_ds.attrs.copy())

    data_vars = {}
    for var_name, var in template_ds.data_vars.items():
        nan_array = dask.array.full(
            fill_value=np.nan,
            shape=[ds.sizes[dim] for dim in var.dims],
            dtype=var.dtype,
            # Using actual chunk size causes OOM when writing metadata.
            # Check the chunks/shards in the encoding for the stored sizes.
            chunks=-1,
        )
        data_vars[var_name] = xr.Variable(
            var.dims,
            nan_array,
            attrs=var.attrs.copy(),
            encoding=var.encoding.copy(),
        )
    ds = ds.assign(data_vars)

    if derive_coordinates_fn is not None:
        ds = ds.assign_coords(derive_coordinates_fn(ds))

    for coord_name, template_coord in template_ds.coords.items():
        ds[coord_name].attrs = template_coord.attrs.copy()
        ds[coord_name].encoding = template_coord.encoding.copy()

    return ds
