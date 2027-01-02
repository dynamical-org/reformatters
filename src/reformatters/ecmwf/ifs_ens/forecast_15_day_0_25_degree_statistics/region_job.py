from collections.abc import Callable, Mapping, Sequence
from functools import cached_property
from itertools import product
from pathlib import Path

import icechunk
import numpy as np
import pandas as pd
import xarray as xr
from zarr.abc.store import Store

from reformatters.common.binary_rounding import round_float32_inplace
from reformatters.common.download import get_local_path
from reformatters.common.ensemble_statistics import (
    STANDARD_DEVIATION_KEEP_MANTISSA_BITS,
    ensemble_statistics,
)
from reformatters.common.iterating import chunk_slices, item
from reformatters.common.materialized_region_job import MaterializedRegionJob
from reformatters.common.region_job import (
    CoordinateValue,
    RegionJob,
    SourceFileCoord,
    SourceFileResult,
    SourceFileStatus,
)
from reformatters.common.types import (
    AppendDim,
    ArrayFloat32,
    DatetimeLike,
    Dim,
    Timestamp,
)
from reformatters.ecmwf.ecmwf_config_models import EcmwfDataVar

from .template_config import ELIGIBLE_MEMBERS, MEMBER_TEMPLATE_CONFIG

_MEMBER_BUCKET = "dynamical-ecmwf-ifs-ens"
_MEMBER_PREFIX = (
    f"{MEMBER_TEMPLATE_CONFIG.dataset_id}/v{MEMBER_TEMPLATE_CONFIG.version}.icechunk"
)


def member_storage() -> icechunk.Storage:
    return icechunk.s3_storage(
        bucket=_MEMBER_BUCKET,
        prefix=_MEMBER_PREFIX,
        region="us-west-2",
        anonymous=True,
    )


def open_member_dataset() -> xr.Dataset:
    repo = icechunk.Repository.open(member_storage())
    session = repo.readonly_session("main")
    return xr.open_zarr(session.store, chunks=None, decode_timedelta=True)


class MemberShardCoord(SourceFileCoord[CoordinateValue | slice]):
    """One variable of one init in the area of one member dataset shard."""

    var_name: str
    init_time: Timestamp
    # First and last labels
    latitude: tuple[float, float]
    longitude: tuple[float, float]

    def get_url(self) -> str:
        return f"s3://{_MEMBER_BUCKET}/{_MEMBER_PREFIX}/{self.var_name}"

    def out_loc(self) -> Mapping[Dim, CoordinateValue | slice]:
        return {
            "init_time": self.init_time,
            "latitude": slice(*self.latitude),
            "longitude": slice(*self.longitude),
        }


class EcmwfIfsEnsForecast15Day025DegreeStatisticsRegionJob(
    MaterializedRegionJob[EcmwfDataVar, MemberShardCoord]
):
    max_vars_per_job = 1
    raise_source_errors = True

    # Each member shard is ~1.8GB in memory
    download_parallelism: int = 1

    # Updates trim the published inits with update_template_with_results. Backfills do not.
    allow_missing_inits: bool = False

    @cached_property
    def _member_ds(self) -> xr.Dataset:
        """One snapshot of the member dataset for the whole job."""
        return open_member_dataset()

    def generate_source_file_coords(
        self,
        processing_region_ds: xr.Dataset,
        data_var_group: Sequence[EcmwfDataVar],
    ) -> Sequence[MemberShardCoord]:
        var_name = item(data_var_group).name
        member_var = item(
            v for v in MEMBER_TEMPLATE_CONFIG.data_vars if v.name == var_name
        )
        assert isinstance(member_var.encoding.shards, tuple)
        shard_sizes = dict(
            zip(
                MEMBER_TEMPLATE_CONFIG.data_var_dims(member_var),
                member_var.encoding.shards,
                strict=True,
            )
        )

        init_times = processing_region_ds["init_time"].values
        if self.allow_missing_inits:
            init_times = init_times[np.isin(init_times, self._member_ds["init_time"])]

        def shard_bounds(dim: Dim) -> list[tuple[float, float]]:
            labels = processing_region_ds[dim].values
            return [
                (float(labels[s][0]), float(labels[s][-1]))
                for s in chunk_slices(len(labels), shard_sizes[dim])
            ]

        return [
            MemberShardCoord(
                var_name=var_name,
                init_time=pd.Timestamp(init_time),
                latitude=latitude,
                longitude=longitude,
            )
            for init_time, latitude, longitude in product(
                init_times,
                shard_bounds("latitude"),
                shard_bounds("longitude"),
            )
        ]

    def download_file(self, coord: MemberShardCoord) -> Path:
        """Save the statistics of one member shard, which are far smaller than its members."""
        loc = coord.out_loc()
        members = self._member_ds[coord.var_name].sel(loc)
        template = self.template_ds.to_dataset().sel(loc)
        expected_labels = {
            "ensemble_member": ELIGIBLE_MEMBERS,
            **{dim: template[dim] for dim in ("lead_time", "latitude", "longitude")},
        }
        for dim, labels in expected_labels.items():
            assert np.array_equal(members[dim], labels), (
                f"Unexpected {dim} labels in the member dataset"
            )

        statistics = ensemble_statistics(
            members.transpose(
                "lead_time", "ensemble_member", "latitude", "longitude"
            ).values
        )
        path = get_local_path(
            self.dataset_id,
            f"{coord.var_name}/{coord.init_time:%Y%m%dT%H}_{coord.latitude[0]}_{coord.longitude[0]}.npy",
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, statistics)
        return path

    def read_data(
        self,
        coord: MemberShardCoord,
        data_var: EcmwfDataVar,  # noqa: ARG002
    ) -> ArrayFloat32:
        assert coord.downloaded_path is not None
        statistics: ArrayFloat32 = np.load(coord.downloaded_path)
        return statistics

    def apply_data_transformations(
        self, data_array: xr.DataArray, data_var: EcmwfDataVar
    ) -> None:
        mean_bits = data_var.internal_attrs.keep_mantissa_bits
        assert isinstance(mean_bits, int)
        for statistic, keep_mantissa_bits in {
            "mean": mean_bits,
            "standard_deviation": STANDARD_DEVIATION_KEEP_MANTISSA_BITS,
        }.items():
            values = data_array.sel(statistic=statistic).values
            # True while a shard holds one init. Otherwise the rounding would apply to a copy.
            assert values.flags.c_contiguous
            round_float32_inplace(values, keep_mantissa_bits=keep_mantissa_bits)

    def update_template_with_results(
        self, process_results: Mapping[str, Sequence[SourceFileResult]]
    ) -> xr.DataTree:
        """Trim to end before the first processed init that lacks any variable.

        The member dataset can gain inits while an update runs, so a job can find its init
        missing while jobs for other variables or later inits succeed.
        """
        complete_inits = set.intersection(
            *(
                {
                    result.out_loc[self.append_dim]
                    for result in process_results[str(var_name)]
                    if result.status == SourceFileStatus.Succeeded
                }
                for var_name in self.template_ds.to_dataset().data_vars
            )
        )
        inits = self.template_ds.to_dataset().get_index(self.append_dim)
        end = self.region.start
        while end < len(inits) and inits[end] in complete_inits:
            end += 1
        return self.template_ds.isel({self.append_dim: slice(None, end)})

    @classmethod
    def operational_update_jobs(
        cls,
        primary_store: Store,
        tmp_store: Path,
        get_template_fn: Callable[[DatetimeLike], xr.DataTree],
        append_dim: AppendDim,
        all_data_vars: Sequence[EcmwfDataVar],
        reformat_job_name: str,
        *,
        job_reference_time: Timestamp,
    ) -> tuple[Sequence[RegionJob[EcmwfDataVar, MemberShardCoord]], xr.DataTree]:
        """Jobs for the two newest inits at `job_reference_time`, and any older ones not yet stored."""
        frequency = MEMBER_TEMPLATE_CONFIG.append_dim_frequency
        newest_init = job_reference_time.floor(frequency)
        newest_stored_init = pd.Timestamp(
            xr.open_zarr(primary_store, chunks=None).get_index(append_dim)[-1]
        )
        template_ds = get_template_fn(newest_init + frequency)
        jobs = cls.get_jobs(
            tmp_store=tmp_store,
            template_ds=template_ds,
            append_dim=append_dim,
            all_data_vars=all_data_vars,
            reformat_job_name=reformat_job_name,
            filter_start=min(newest_stored_init, newest_init - frequency),
        )
        return [
            job.model_copy(update={"allow_missing_inits": True}) for job in jobs
        ], template_ds
