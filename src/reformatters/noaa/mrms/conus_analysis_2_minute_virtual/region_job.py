from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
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
UPDATE_INTERVAL = pd.Timedelta(minutes=20)
_HALF_STEP = TIME_STEP / 2
_FILE_SUFFIX = ".grib2.gz"
_MIN_SOURCE_FILE_BYTES = 100
_LIST_CONCURRENCY = 32

# Minimum S3 LastModified minus nominal 2-minute step, rounded down to 10 s, from anonymous listings of 2026-12-07 to 2026-12-10.
_PUBLISH_DELAY_FLOOR_SECONDS = {
    "PrecipRate_00.00": 150,
    "PrecipFlag_00.00": 50,
    "RadarOnly_QPE_01H_00.00": 150,
    "RadarQualityIndex_00.00": 60,
    "FLASH_QPE_FFGMAX_00.00": 320,
    "MergedReflectivityQCComposite_00.50": 70,
    "MESH_00.50": 70,
    "RotationTrack30min_00.50": 80,
    "RotationTrack60min_00.50": 90,
    "RotationTrackML30min_00.50": 80,
    "RotationTrackML60min_00.50": 90,
    "MergedAzShear_0-2kmAGL_00.50": 60,
    "MergedAzShear_3-6kmAGL_00.50": 60,
    "BrightBandBottomHeight_00.00": 620,
    "BrightBandTopHeight_00.00": 620,
    "EchoTop_18_00.50": 90,
    "EchoTop_30_00.50": 90,
    "EchoTop_50_00.50": 90,
    "EchoTop_60_00.50": 90,
    "FLASH_QPE_ARI01H_00.00": 310,
    "FLASH_QPE_ARI30M_00.00": 310,
    "FLASH_QPE_FFG01H_00.00": 320,
    "H50_Above_-20C_00.50": 90,
    "H50_Above_0C_00.50": 80,
    "H60_Above_-20C_00.50": 80,
    "H60_Above_0C_00.50": 90,
    "HeightCompositeReflectivity_00.50": 80,
    "HeightLowLevelCompositeReflectivity_00.50": 90,
    "LayerCompositeReflectivity_ANC_00.50": 80,
    "LayerCompositeReflectivity_High_00.50": 90,
    "LayerCompositeReflectivity_Low_00.50": 80,
    "LayerCompositeReflectivity_Super_00.50": 80,
    "LowLevelCompositeReflectivity_00.50": 80,
    "MESH_Max_30min_00.50": 60,
    "MESH_Max_60min_00.50": 70,
    "MergedBaseReflectivityQC_00.50": 60,
    "POSH_00.50": 70,
    "ReflectivityAtLowestAltitude_00.50": 90,
    "Reflectivity_-10C_00.50": 80,
    "Reflectivity_-15C_00.50": 80,
    "Reflectivity_-20C_00.50": 80,
    "Reflectivity_-5C_00.50": 80,
    "Reflectivity_0C_00.50": 90,
    "SHI_00.50": 70,
    "SeamlessHSRHeight_00.00": 60,
    "SeamlessHSR_00.00": 30,
    "VII_00.50": 70,
    "VIL_00.50": 70,
    "VIL_Density_00.50": 70,
}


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
    operational_update_window: ClassVar[Timedelta] = (
        pd.Timedelta(minutes=30) + UPDATE_INTERVAL
    )
    tick_interval: ClassVar[Timedelta] = pd.Timedelta(seconds=2)
    publish_delay_margin: ClassVar[Timedelta] = pd.Timedelta(seconds=20)

    _newest_seen: dict[str, Timestamp] = PrivateAttr(default_factory=dict)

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
        """List pending product-day windows concurrently and select the earliest stamp per step.

        To reduce list request count, updates list a product on every tick once its next
        step's publish floor minus the margin is reached, or immediately if the product
        has yet to be seen.
        Products with pending steps older than the newest step seen are listed every tick.
        Backfills list every pending product.
        """
        deferred_products: set[str] = set()
        if self.processing_mode == "update":
            now = pd.Timestamp.now(tz="UTC").tz_localize(None)
            deferred_products = {
                product
                for product, newest in self._newest_seen.items()
                if now
                < newest
                + TIME_STEP
                + pd.Timedelta(seconds=_PUBLISH_DELAY_FLOOR_SECONDS[product])
                - self.publish_delay_margin
            }
            deferred_products -= {
                coord.product
                for coord in pending
                if coord.product in deferred_products
                and coord.time < self._newest_seen[coord.product]
            }

        by_product: dict[str, dict[Timestamp, MrmsVirtualSourceFileCoord]] = (
            defaultdict(dict)
        )
        first_by_day: dict[tuple[str, Timestamp], Timestamp] = {}
        for coord in pending:
            product = coord.product
            assert product in _PUBLISH_DELAY_FLOOR_SECONDS, (
                f"Missing publish floor for {product}"
            )
            if product in deferred_products:
                continue
            by_product[product][coord.time] = coord
            earliest = coord.time - _HALF_STEP
            for day in {earliest.normalize(), coord.time.normalize()}:
                start = max(day, earliest)
                key = (product, day)
                first_by_day[key] = min(start, first_by_day.get(key, start))

        if not first_by_day:
            return []
        store = s3_store(SOURCE_PREFIX, region=SOURCE_REGION)

        def list_day(
            product_day: tuple[str, Timestamp], earliest: Timestamp
        ) -> list[tuple[Timestamp, Timestamp, int]]:
            product, day = product_day
            prefix = _file_prefix(product, day)
            day_prefix = prefix.rsplit("/", 1)[0] + "/"
            candidates = []
            # List again from the oldest pending window so late older keys remain discoverable.
            for batch in obstore.list(
                store, prefix=day_prefix, offset=f"{prefix}{earliest:%H%M%S}"
            ):
                for meta in batch:
                    if meta["size"] < _MIN_SOURCE_FILE_BYTES:
                        continue
                    path = meta["path"]
                    if not path.startswith(prefix) or not path.endswith(_FILE_SUFFIX):
                        continue
                    stamp = path.removeprefix(prefix).removesuffix(_FILE_SUFFIX)
                    time = pd.Timestamp(
                        datetime.strptime(f"{day:%Y%m%d}{stamp}", "%Y%m%d%H%M%S")
                    )
                    step = (time + _HALF_STEP).floor(TIME_STEP)
                    if step in by_product[product]:
                        candidates.append((step, time, meta["size"]))
            return candidates

        selected: dict[tuple[str, Timestamp], tuple[Timestamp, int]] = {}
        with ThreadPoolExecutor(max_workers=_LIST_CONCURRENCY) as pool:
            listings = pool.map(list_day, first_by_day, first_by_day.values())
            for (product, _), candidates in zip(first_by_day, listings, strict=True):
                for step, time, size in candidates:
                    key = (product, step)
                    if key not in selected or time < selected[key][0]:
                        selected[key] = (time, size)

        if self.processing_mode == "update" and selected:
            newest_seen = self._newest_seen.copy()
            for product, step in selected:
                newest_seen[product] = max(step, newest_seen.get(product, step))
            self._newest_seen = newest_seen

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
        (var,) = coord.data_vars
        return [
            VirtualRef(
                data_var=var,
                out_loc=coord.out_loc(),
                location=coord.get_url(),
                offset=0,
                length=file_size,
                coord_values={f"{var.name}_precise_time": coord.observation_time},
            )
        ]
