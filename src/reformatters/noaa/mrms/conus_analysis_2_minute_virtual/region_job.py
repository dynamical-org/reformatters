from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import ClassVar

import obstore
import pandas as pd
import xarray as xr
from pydantic import PrivateAttr
from zarr.abc.store import Store

from reformatters.common.download import s3_store
from reformatters.common.region_job import CoordinateValue, RegionJob, SourceFileCoord
from reformatters.common.types import AppendDim, DatetimeLike, Dim, Timedelta, Timestamp
from reformatters.common.virtual_region_job import VirtualRef, VirtualRegionJob

from .template_config import TIME_STEP, MrmsVirtualDataVar

SOURCE_PREFIX = "s3://noaa-mrms-pds/"
SOURCE_REGION = "us-east-1"
UPDATE_INTERVAL = pd.Timedelta(minutes=4)
_HALF_STEP = TIME_STEP / 2
_FILE_SUFFIX = ".grib2.gz"


def _file_prefix(product: str, day: Timestamp) -> str:
    return f"CONUS/{product}/{day:%Y%m%d}/MRMS_{product}_{day:%Y%m%d}-"


class MrmsVirtualSourceFileCoord(SourceFileCoord):
    time: Timestamp
    data_vars: tuple[MrmsVirtualDataVar]
    _observation_time: Timestamp | None = PrivateAttr(default=None)

    @property
    def observation_time(self) -> Timestamp | None:
        return self._observation_time

    def select_observation(self, time: Timestamp) -> None:
        self._observation_time = time

    @property
    def product(self) -> str:
        return self.data_vars[0].internal_attrs.product

    def get_url(self) -> str:
        stamp = (
            self.observation_time if self.observation_time is not None else self.time
        )
        return f"{SOURCE_PREFIX}{_file_prefix(self.product, stamp)}{stamp:%H%M%S}{_FILE_SUFFIX}"

    def out_loc(self) -> Mapping[Dim, CoordinateValue]:
        return {"time": self.time}


class NoaaMrmsConusAnalysis2MinuteVirtualRegionJob(
    VirtualRegionJob[MrmsVirtualDataVar, MrmsVirtualSourceFileCoord]
):
    operational_update_window: ClassVar[Timedelta] = pd.Timedelta(minutes=30)
    tick_interval: ClassVar[Timedelta] = pd.Timedelta(seconds=2)

    @classmethod
    def operational_update_jobs(
        cls,
        primary_store: Store,
        tmp_store: Path,
        get_template_fn: Callable[[DatetimeLike], xr.DataTree],
        append_dim: AppendDim,
        all_data_vars: Sequence[MrmsVirtualDataVar],
        reformat_job_name: str,
        job_fire_time: Timestamp | None = None,
    ) -> tuple[
        Sequence[RegionJob[MrmsVirtualDataVar, MrmsVirtualSourceFileCoord]],
        xr.DataTree,
    ]:
        fire = job_fire_time if job_fire_time is not None else pd.Timestamp.now()
        last_step = fire.floor(TIME_STEP) + UPDATE_INTERVAL
        return super().operational_update_jobs(
            primary_store=primary_store,
            tmp_store=tmp_store,
            get_template_fn=get_template_fn,
            append_dim=append_dim,
            all_data_vars=all_data_vars,
            reformat_job_name=reformat_job_name,
            job_fire_time=last_step + pd.Timedelta(seconds=1),
        )

    def generate_source_file_coords(
        self,
        processing_region_ds: xr.Dataset,
        data_var_group: Sequence[MrmsVirtualDataVar],
    ) -> Sequence[MrmsVirtualSourceFileCoord]:
        return [
            MrmsVirtualSourceFileCoord(time=time, data_vars=(var,))
            for var in data_var_group
            for time in processing_region_ds.get_index("time")
        ]

    def discover_available(
        self, pending: list[MrmsVirtualSourceFileCoord]
    ) -> list[tuple[MrmsVirtualSourceFileCoord, int]]:
        by_product: dict[str, dict[Timestamp, MrmsVirtualSourceFileCoord]] = (
            defaultdict(dict)
        )
        first_by_day: dict[tuple[str, Timestamp], Timestamp] = {}
        for coord in pending:
            product = coord.product
            by_product[product][coord.time] = coord
            earliest = coord.time - _HALF_STEP
            for day in {earliest.normalize(), coord.time.normalize()}:
                start = max(day, earliest)
                key = (product, day)
                first_by_day[key] = min(start, first_by_day.get(key, start))

        store = s3_store(SOURCE_PREFIX, region=SOURCE_REGION)
        selected: dict[tuple[str, Timestamp], tuple[Timestamp, int]] = {}
        for (product, day), earliest in first_by_day.items():
            prefix = _file_prefix(product, day)
            day_prefix = prefix.rsplit("/", 1)[0] + "/"
            # List again from the oldest pending window so late older keys remain discoverable.
            for batch in obstore.list(
                store, prefix=day_prefix, offset=f"{prefix}{earliest:%H%M%S}"
            ):
                for meta in batch:
                    path = meta["path"]
                    if not path.startswith(prefix) or not path.endswith(_FILE_SUFFIX):
                        continue
                    stamp = path.removeprefix(prefix).removesuffix(_FILE_SUFFIX)
                    if len(stamp) != 6 or not stamp.isascii() or not stamp.isdigit():
                        continue
                    time = pd.Timestamp(
                        datetime.strptime(f"{day:%Y%m%d}{stamp}", "%Y%m%d%H%M%S")
                    )
                    step = (time + _HALF_STEP).floor(TIME_STEP)
                    key = (product, step)
                    if step in by_product[product] and (
                        key not in selected or time < selected[key][0]
                    ):
                        selected[key] = (time, meta["size"])

        available = []
        for (product, step), (time, size) in selected.items():
            coord = by_product[product][step]
            coord.select_observation(time)
            available.append((coord, size))
        return available

    def file_refs(
        self, coord: MrmsVirtualSourceFileCoord, file_size: int
    ) -> list[VirtualRef]:
        assert coord.observation_time is not None
        return [
            VirtualRef(
                data_var=coord.data_vars[0],
                out_loc=coord.out_loc(),
                location=coord.get_url(),
                offset=0,
                length=file_size,
            )
        ]
