import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Generic, TypeVar

import numpy as np
import pandas as pd
import pydantic
import xarray as xr
from pydantic import computed_field

from reformatters.common import template_utils
from reformatters.common.config_models import (
    ROOT,
    Coordinate,
    DatasetAttributes,
    DataVar,
    Group,
)
from reformatters.common.iterating import is_static_group
from reformatters.common.pydantic import FrozenBaseModel
from reformatters.common.types import (
    AppendDim,
    DatetimeLike,
    Dim,
    Dims,
    Timedelta,
    Timestamp,
    is_vertical_group,
)

DATA_VAR = TypeVar("DATA_VAR", bound=DataVar[Any])

# Value is ignored, coordinate reference system metadata is stored in attributes
SPATIAL_REF_COORDS = ((), np.array(0))


class TemplateConfig(FrozenBaseModel, Generic[DATA_VAR]):
    """Define a subclass of this class to configure the structure of a dataset."""

    dims: Dims
    append_dim: AppendDim
    append_dim_start: Timestamp
    append_dim_frequency: Timedelta

    @property
    def all_dims(self) -> tuple[Dim, ...]:
        """De-duplicated union of every group's dims, root dims first."""
        result: list[Dim] = []
        for group_dims in self.dims.values():
            for dim in group_dims:
                if dim not in result:
                    result.append(dim)
        return tuple(result)

    @property
    def groups(self) -> tuple[Group, ...]:
        """ROOT (holds shared coords) then each other declared group. Every non-root
        group must be used by a variable."""
        return (ROOT, *(g for g in self.dims if g is not ROOT))

    @computed_field
    @property
    def dataset_attributes(self) -> DatasetAttributes:
        raise NotImplementedError("Implement `dataset_attributes` in your subclass")

    @computed_field
    @property
    def coords(self) -> Sequence[Coordinate]:
        raise NotImplementedError("Implement `coords` in your subclass")

    @computed_field
    @property
    def data_vars(self) -> Sequence[DATA_VAR]:
        raise NotImplementedError("Implement `data_vars` in your subclass")

    def dimension_coordinates(self) -> dict[str, Any]:
        """Returns a dictionary of dimension names to coordinates for the dataset."""
        raise NotImplementedError("Implement `dimension_coordinates` in your subclass")

    def data_var_dims(self, var: DATA_VAR) -> tuple[Dim, ...]:
        """Dimensions of an array, in encoding order, drawn from its group's dims."""
        return self.dims[var.group]

    def static_groups(self) -> dict[str, xr.Dataset]:
        """Static child groups, with values, attrs and encodings.

        Set each array's encoding with Encoding.model_dump(exclude_none=True).
        These groups have no append dimension and are excluded from processing.
        """
        return {}

    def derive_coordinates(
        self,
        ds: xr.Dataset,  # noqa: ARG002
    ) -> dict[str, xr.DataArray | tuple[tuple[str, ...], np.ndarray[Any, Any]]]:
        """
        Compute non-dimension coordinates.
        For example, if init_time is the append dimension, `{"valid_time": ds["init_time"] + ds["lead_time"]}`
        """
        non_dimension_coords = {
            c.name for c in self.coords if c.name not in self.all_dims
        }
        missing = non_dimension_coords - {"spatial_ref"}
        if len(missing):
            raise NotImplementedError(
                f"Coordinates {missing} are defined in self.coords and should be returned from your template config's derive_coordinates method"
            )
        return {
            "spatial_ref": SPATIAL_REF_COORDS,
        }

    # ----- Most subclasses will not need to override the attributes and methods below -----

    @computed_field
    @property
    def dataset_id(self) -> str:
        return self.dataset_attributes.dataset_id

    @computed_field
    @property
    def version(self) -> str:
        return self.dataset_attributes.dataset_version

    def append_dim_coordinates(self, end: DatetimeLike) -> pd.DatetimeIndex:
        """
        Returns DatetimeIndex for the append dimension from the configured start time to the given end time.

        Args:
            end (DatetimeLike): End time (exclusive) for the coordinates
        """
        return pd.date_range(
            self.append_dim_start, end, freq=self.append_dim_frequency, inclusive="left"
        )

    def append_dim_labels(self, end: DatetimeLike) -> pd.Index:
        """
        Returns the template's append dimension labels, unique and ascending.
        Override to return fixed labels, ignoring `end`, when the append dimension does not grow.
        """
        return self.append_dim_coordinates(end)

    def get_template(self, end_time: DatetimeLike) -> xr.DataTree:
        """
        Returns the template as a DataTree, with the append dim expanded in data groups.

        Args:
            end_time (pd.Timestamp): End time (exclusive) for the append dimension

        Returns:
            xr.DataTree: Template tree with dimension coordinates
        """
        on_disk = xr.open_datatree(self.template_path(), decode_timedelta=True)
        static_group_names = set(self.static_groups())
        assert {
            node.name for node in on_disk.subtree if is_static_group(node)
        } == static_group_names, (
            "static groups in the template must match static_groups(); run update-template"
        )
        new_append_coords = self.append_dim_labels(end_time)

        nodes: dict[str, xr.Dataset] = {}
        for node in on_disk.subtree:
            if node.name in static_group_names:
                nodes[node.path] = node.to_dataset(inherit=False).load()
                continue
            ds = template_utils.empty_copy_with_reindex(
                node.to_dataset(),
                self.append_dim,
                new_append_coords,
                derive_coordinates_fn=self.derive_coordinates,
            )
            # Coordinates which are dask arrays are not written with .to_zarr(store, compute=False)
            # We want to write all coords when writing metadata, so ensure they are loaded as numpy arrays.
            for coordinate in ds.coords.values():
                coordinate.load()

            nodes[node.path] = ds

        template = xr.DataTree.from_dict(nodes)

        # Ensure attributes have not been changed without calling update_template()
        assert template.attrs["dataset_id"] == self.dataset_id
        assert template.attrs["dataset_version"] == self.version

        return template

    def update_template(self) -> None:
        """
        Updates the template file on disk with the latest configuration.
        """
        coords = self.dimension_coordinates()
        assert set(coords) == set(self.all_dims), (
            f"`dimension_coordinates` must return coordinates for all dims {self.all_dims}"
        )
        static_groups = self._assert_valid_structure()

        nodes = {
            self._group_node_path(group): self._build_node_dataset(group, coords)
            for group in self.groups
        }
        written_coords = {name for ds in nodes.values() for name in ds.coords}
        assert written_coords == {c.name for c in self.coords}, (
            f"coords {written_coords} written across groups must match self.coords "
            f"{ {c.name for c in self.coords} }"
        )
        for name, ds in static_groups.items():
            nodes[f"/{name}"] = ds.load()
        template = xr.DataTree.from_dict(nodes)
        assert {node.name for node in template.subtree if is_static_group(node)} == set(
            static_groups
        ), "detected static groups must match static_groups()"
        template_utils.write_metadata(template, self.template_path())

    @staticmethod
    def _group_node_path(group: Group) -> str:
        return "/" if group is ROOT else f"/{group}"

    def _build_node_dataset(self, group: Group, coords: dict[str, Any]) -> xr.Dataset:
        """Build one zarr group's empty dataset: its data vars plus its dims' coords
        (shared coords + any vertical coord) and the derived coords."""
        group_dims = self.dims[group]
        data_vars = {
            var.name: template_utils.make_empty_variable(
                self.data_var_dims(var), coords, var.encoding.dtype
            )
            for var in self.data_vars
            if var.group == group
        }
        ds = xr.Dataset(
            data_vars,
            {dim: coords[dim] for dim in group_dims},
            self.dataset_attributes.model_dump(exclude_none=True),
        )
        derived_coords = self.derive_coordinates(ds)
        assert set(derived_coords).isdisjoint(ds.dims), (
            "Return coordinates for dataset dimensions from `dimension_coordinates` "
            "rather than `derive_coordinates`."
        )
        ds = ds.assign_coords(derived_coords)

        for var in self.data_vars:
            if var.group == group:
                template_utils.assign_var_metadata(ds[var.name], var)
        coord_config = {c.name: c for c in self.coords}
        for coord_name in ds.coords:
            template_utils.assign_var_metadata(
                ds.coords[coord_name], coord_config[str(coord_name)]
            )
        return ds

    def _assert_valid_structure(self) -> dict[str, xr.Dataset]:
        """Enforce the group invariants."""
        # Pydantic does not validate field defaults
        pydantic.TypeAdapter(Dims).validate_python(self.dims)
        root_dims = self.dims[ROOT]
        for group, group_dims in self.dims.items():
            if group is ROOT:
                continue
            added = tuple(d for d in group_dims if d not in root_dims)
            expected = (group,) if is_vertical_group(group) else ()
            assert added == expected, (
                "a vertical group must add exactly its own dim to the root dims and a "
                f"baseline group none; dims[{group!r}] adds {added}, expected {expected}"
            )

        declared = set(self.dims)
        used = {var.group for var in self.data_vars}
        assert used <= declared, (
            f"data var group(s) {used - declared} are not declared in dims"
        )
        orphans = {g for g in self.dims if g is not ROOT} - used
        assert not orphans, f"group(s) {orphans} declared in dims but unused"

        paths = [var.path for var in self.data_vars]
        assert len(paths) == len(set(paths)), (
            f"duplicate (group, name) across data_vars: {paths}"
        )

        group_names = {g for g in self.dims if g is not ROOT}
        root_var_names = {var.name for var in self.data_vars if var.group is ROOT}
        assert root_var_names.isdisjoint(group_names), (
            f"root data var name(s) {root_var_names & group_names} collide with a group name"
        )

        for var in self.data_vars:
            var_dims = self.data_var_dims(var)
            assert self.append_dim in var_dims, (
                f"{var.path} must include the append dimension"
            )
            assert len(var_dims) == len(set(var_dims)), (
                f"{var.path} dims must be unique"
            )
            assert set(var_dims) <= set(self.dims[var.group]), (
                f"{var.path} dims must belong to its group dimensions"
            )
            assert var_dims == tuple(
                dim for dim in self.dims[var.group] if dim in var_dims
            ), f"{var.path} dims must be an ordered subset of its group's dims"
            if is_vertical_group(var.group):
                assert var.group in var_dims, (
                    f"{var.path} must include its vertical group dimension {var.group!r}"
                )
            n_dims = len(var_dims)
            for kind in ("chunks", "shards"):
                value = getattr(var.encoding, kind)
                if isinstance(value, tuple):
                    assert len(value) == n_dims, (
                        f"{var.path} encoding {kind} has {len(value)} entries, "
                        f"expected {n_dims} (the dims of {var.path!r})"
                    )

        append_dim_index = self.append_dim_labels(self.append_dim_start)
        if self.append_dim in ("time", "init_time"):
            assert isinstance(append_dim_index, pd.DatetimeIndex), (
                f"append dim {self.append_dim!r} must have datetime labels, "
                f"got {type(append_dim_index).__name__}"
            )
        assert append_dim_index.is_unique, (
            f"append dim {self.append_dim!r} labels must be unique"
        )
        assert append_dim_index.is_monotonic_increasing, (
            f"append dim {self.append_dim!r} labels must ascend"
        )

        append_dim_chunks = {self._append_dim_chunk_size(var) for var in self.data_vars}
        assert len(append_dim_chunks) <= 1, (
            f"all data vars must share one append-dim chunk size, got {append_dim_chunks}"
        )
        static_groups = self.static_groups()
        root_names = root_var_names | {coord.name for coord in self.coords}
        for name, ds in static_groups.items():
            assert name, "static group names must not be empty"
            assert "/" not in name, "static groups must be direct child groups"
            assert name not in group_names | root_names, (
                f"static group {name!r} collides with a data group or root array"
            )
            node = xr.DataTree.from_dict({"/": xr.Dataset(), f"/{name}": ds}).children[
                name
            ]
            assert is_static_group(node), (
                f"static group {name!r} must use a non-vertical name and "
                "must not include an append dimension"
            )
        return static_groups

    def _append_dim_chunk_size(self, var: DATA_VAR) -> int:
        dims = self.data_var_dims(var)
        chunks = var.encoding.chunks
        if isinstance(chunks, int):
            return chunks
        return chunks[dims.index(self.append_dim)]

    def append_dim_coordinate_chunk_size(self) -> int:
        """
        Returns a stable, fixed chunk size for the append dimension to allow
        expansion while making an effort to keep all coordinates in a single chunk.
        """
        # Give ourselves about 15 years of future dataset appending.
        # 10 as a minimum to ensure we have some buffer.
        num_years = max(2025 - self.append_dim_start.year + 15, 10)
        total_timedelta = pd.Timedelta(days=365 * num_years)
        result: float = total_timedelta / self.append_dim_frequency
        return int(result)

    def template_path(self) -> Path:
        """Returns the templates/latest.zarr which is a sibling of the template config file."""
        cls = self.__class__
        assert cls is not TemplateConfig, "template_path() should only be called from a subclass"  # fmt: skip
        subclass_template_config_file = sys.modules[cls.__module__].__file__
        assert subclass_template_config_file is not None
        return Path(subclass_template_config_file).parent / "templates" / "latest.zarr"
