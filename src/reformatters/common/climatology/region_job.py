from collections.abc import Hashable, Mapping, Sequence
from pathlib import Path
from typing import Any
from uuid import uuid4

import icechunk
import numpy as np
import pandas as pd
import pydantic
import xarray as xr
import zarr
from zarr.abc.store import Store

from reformatters.common.climatology.statistics import climatology_statistics
from reformatters.common.climatology.template_config import ClimatologyDataVar
from reformatters.common.download import DOWNLOAD_DIR
from reformatters.common.iterating import chunk_slices
from reformatters.common.materialized_region_job import MaterializedRegionJob
from reformatters.common.region_job import CoordinateValue, SourceFileCoord
from reformatters.common.types import Array2D, ArrayFloat32, Dim


class ClimatologySourceFileCoord(SourceFileCoord[CoordinateValue]):
    """One source variable over a job's tile, at every time of its baseline."""

    data_var: ClimatologyDataVar
    source_url: str

    def get_url(self) -> str:
        return self.source_url

    def out_loc(self) -> Mapping[Dim, CoordinateValue]:
        return {}


class ClimatologyRegionJob(
    MaterializedRegionJob[ClimatologyDataVar, ClimatologySourceFileCoord]
):
    """Computes every statistic of one variable over one tile, set by `split_dims`."""

    max_vars_per_job = 1
    raise_source_errors = True

    _counts: dict[str, Array2D[np.float32]] = pydantic.PrivateAttr(default_factory=dict)

    def source_storage(self) -> icechunk.Storage:
        """Storage of the Icechunk repository holding the source analysis dataset."""
        raise NotImplementedError("Return the source analysis dataset's storage")

    def generate_source_file_coords(
        self,
        processing_region_ds: xr.Dataset,  # noqa: ARG002
        data_var_group: Sequence[ClimatologyDataVar],
    ) -> Sequence[ClimatologySourceFileCoord]:
        tile = ",".join(
            f"{dim}={s.start}:{s.stop}" for dim, s in self.split_region.items()
        )
        coords = []
        for var in data_var_group:
            attrs = self._baseline_attrs(var)
            coords.append(
                ClimatologySourceFileCoord(
                    data_var=var,
                    source_url=f"{attrs['source_dataset_id']}@{attrs['source_snapshot_id']}/{var.name}[{tile}]",
                )
            )
        return coords

    def download_file(self, coord: ClimatologySourceFileCoord) -> Path:
        attrs = self._baseline_attrs(coord.data_var)
        repo = icechunk.Repository.open(self.source_storage())
        session = repo.readonly_session(snapshot_id=attrs["source_snapshot_id"])
        source_ds = xr.open_zarr(session.store, chunks=None)
        assert source_ds.attrs["dataset_id"] == attrs["source_dataset_id"]

        times = pd.date_range(
            f"{attrs['baseline_start_year']}-01-01",
            f"{attrs['baseline_end_year'] + 1}-01-01",
            freq=pd.Timedelta(days=1) / self.template_ds.sizes["hour"],
            inclusive="left",
        )
        tile = {
            dim: self.template_ds.coords[dim].values[s]
            for dim, s in self.split_region.items()
        }
        # Selecting by slice is several times faster than by an array of labels
        source_da = source_ds[coord.data_var.name].sel(
            time=slice(times[0], times[-1]),
            **{dim: slice(labels[0], labels[-1]) for dim, labels in tile.items()},
        )
        for dim, labels in {"time": times, **tile}.items():
            assert np.array_equal(source_da[dim], labels), (
                f"Source {dim} labels do not match the baseline's"
            )

        # Reading every source shard at once would hold several copies of the tile
        source_shards = source_da.encoding["shards"] or source_da.encoding["chunks"]
        shard_offset = (
            source_ds.indexes["time"].searchsorted(times[0]) % source_shards[0]
        )
        values = np.empty(source_da.shape, dtype=np.float32)
        for shard in chunk_slices(shard_offset + len(values), source_shards[0]):
            batch = slice(max(shard.start - shard_offset, 0), shard.stop - shard_offset)
            values[batch] = source_da[batch].values

        path = DOWNLOAD_DIR.absolute() / self.dataset_id / f"{uuid4()}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, values=values, time=times.values)
        return path

    def read_data(
        self, coord: ClimatologySourceFileCoord, data_var: ClimatologyDataVar
    ) -> ArrayFloat32:
        assert coord.downloaded_path is not None
        with np.load(coord.downloaded_path) as source:
            values = source["values"]
            times = pd.DatetimeIndex(source["time"])
        internal_attrs = data_var.internal_attrs
        statistics, self._counts[data_var.path] = climatology_statistics(
            values,
            times,
            hours=self.template_ds.coords["hour"].values.tolist(),
            window_half_width_days=internal_attrs.window_half_width_days,
            nan_is_not_applicable=internal_attrs.source_fill_value is not None,
            not_applicable_above=internal_attrs.not_applicable_above,
        )
        return statistics

    def process(
        self, primary_store: Store, replica_stores: list[Store]
    ) -> Mapping[str, Sequence[ClimatologySourceFileCoord]]:
        results = super().process(primary_store, replica_stores)
        # Counts are the same for every tile. One job writes them, because concurrent
        # Icechunk commits to the same chunk conflict.
        if all(s.start == 0 for s in self.split_region.values()):
            for var_path, counts in self._counts.items():
                for store in (*replica_stores, primary_store):
                    zarr.open_array(store, path=f"{var_path}_count", mode="r+")[:] = (
                        counts
                    )
        return results

    def _baseline_attrs(self, var: ClimatologyDataVar) -> Mapping[Hashable, Any]:
        return self.template_ds.children[str(var.group)].attrs
