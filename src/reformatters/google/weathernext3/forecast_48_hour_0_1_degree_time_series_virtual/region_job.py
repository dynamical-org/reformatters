from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from functools import cached_property
from itertools import product
from pathlib import Path
from typing import ClassVar

import httpx
import pandas as pd
import xarray as xr
from zarr.abc.store import Store

from reformatters.common.download import USER_AGENT
from reformatters.common.logging import get_logger
from reformatters.common.region_job import CoordinateValue, RegionJob
from reformatters.common.retry import retry
from reformatters.common.types import AppendDim, DatetimeLike, Dim, Timedelta, Timestamp
from reformatters.common.virtual_region_job import VirtualRef
from reformatters.google.weathernext3.forecast_48_hour_0_1_degree_virtual.region_job import (
    GoogleWeathernext3Forecast48Hour01DegreeVirtualRegionJob,
)
from reformatters.google.weathernext3.forecast_virtual.region_job import (
    OPERATIONAL_SOURCE_LANDING_DELAY,
)
from reformatters.google.weathernext3.forecast_virtual.template_config import (
    STATISTICS,
    GoogleWeathernext3DataVar,
)
from reformatters.google.weathernext_virtual import listing
from reformatters.google.weathernext_virtual.region_job import (
    NativeSourceChunk,
    WeatherNextSourceFileCoord,
    WeatherNextVirtualRegionJob,
    utc_now,
)

from .template_config import SHARD_SHAPE

log = get_logger(__name__)

SOURCE_GRID = "res_0p1"
SOURCE_EPOCH = pd.Timestamp("2024-01-01", tz="UTC")
FIRST_LEAD = pd.Timedelta("1h")
MANIFEST_INIT_SPLIT = 24


class GoogleWeathernext3TimeSeriesSourceFileCoord(WeatherNextSourceFileCoord):
    data_vars: tuple[GoogleWeathernext3DataVar]
    statistic: str

    @cached_property
    def listing_prefix(self) -> str:
        source_index, remainder = divmod(
            self.init_time.tz_localize("UTC") - SOURCE_EPOCH, pd.Timedelta("1h")
        )
        assert source_index >= 0
        assert remainder == pd.Timedelta(0)
        source_name = self.data_vars[0].internal_attrs.source_name
        return (
            f"zarr/predictions.zarr/{SOURCE_GRID}/"
            f"{source_name}_{self.statistic}/c/{source_index}/"
        )

    def get_url(self) -> str:
        return f"{listing.PROXY_LOCATION_PREFIX}{self.listing_prefix}"

    def out_loc(self) -> Mapping[Dim, CoordinateValue]:
        return {
            "init_time": self.init_time,
            "lead_time": self.lead_time,
            "statistic": self.statistic,
        }


class GoogleWeathernext3TimeSeriesRegionJob(
    WeatherNextVirtualRegionJob[
        GoogleWeathernext3DataVar, GoogleWeathernext3TimeSeriesSourceFileCoord
    ]
):
    allow_shard_references: ClassVar[bool] = True
    manifest_init_split: ClassVar[int] = MANIFEST_INIT_SPLIT
    operational_update_window: ClassVar[Timedelta] = (
        GoogleWeathernext3Forecast48Hour01DegreeVirtualRegionJob.operational_update_window
    )

    @classmethod
    def operational_update_jobs(
        cls,
        primary_store: Store,
        tmp_store: Path,
        get_template_fn: Callable[[DatetimeLike], xr.DataTree],
        append_dim: AppendDim,
        all_data_vars: Sequence[GoogleWeathernext3DataVar],
        reformat_job_name: str,
        job_fire_time: Timestamp | None = None,
    ) -> tuple[
        Sequence[
            RegionJob[
                GoogleWeathernext3DataVar, GoogleWeathernext3TimeSeriesSourceFileCoord
            ]
        ],
        xr.DataTree,
    ]:
        fire = job_fire_time or utc_now()
        newest_init = (fire - OPERATIONAL_SOURCE_LANDING_DELAY).floor("h")
        return super().operational_update_jobs(
            primary_store,
            tmp_store,
            get_template_fn,
            append_dim,
            all_data_vars,
            reformat_job_name,
            job_fire_time=newest_init + pd.Timedelta("1h"),
        )

    @cached_property
    def _tile_origins(self) -> tuple[tuple[int, int, float, float], ...]:
        ds = self.template_ds.to_dataset()
        return tuple(
            (row, col, y, x)
            for (row, y), (col, x) in product(
                enumerate(ds["y"].values[:: SHARD_SHAPE[-2]]),
                enumerate(ds["x"].values[:: SHARD_SHAPE[-1]]),
            )
        )

    def _available_lead_times(
        self,
        init_time: Timestamp,  # noqa: ARG002
        processing_region_ds: xr.Dataset,  # noqa: ARG002
    ) -> Sequence[Timedelta]:
        return (FIRST_LEAD,)

    def _coords_for_step(
        self,
        init_time: Timestamp,
        lead_time: Timedelta,
        data_var_group: Sequence[GoogleWeathernext3DataVar],
    ) -> Sequence[GoogleWeathernext3TimeSeriesSourceFileCoord]:
        return [
            GoogleWeathernext3TimeSeriesSourceFileCoord(
                init_time=init_time,
                lead_time=lead_time,
                statistic=statistic,
                data_vars=(var,),
            )
            for var, statistic in product(data_var_group, STATISTICS)
        ]

    def _refs_per_step(self, var: GoogleWeathernext3DataVar) -> int:  # noqa: ARG002
        return len(self._tile_origins)

    def _assert_pending_refs_bounded(
        self, remaining: Sequence[GoogleWeathernext3TimeSeriesSourceFileCoord]
    ) -> None:
        bound = self.manifest_init_split * len(STATISTICS) * len(self.data_vars)
        assert len(remaining) <= bound, (
            "Pending arrays exceed one WeatherNext time-series manifest block"
        )

    def _source_chunks(
        self, coord: GoogleWeathernext3TimeSeriesSourceFileCoord
    ) -> Sequence[NativeSourceChunk[GoogleWeathernext3DataVar]]:
        base_loc = coord.out_loc()
        return [
            NativeSourceChunk(
                coord.data_vars[0],
                {**base_loc, "y": y, "x": x},
                f"{coord.get_url()}0/{row}/{col}",
            )
            for row, col, y, x in self._tile_origins
        ]

    def _listing_queries(
        self, coord: GoogleWeathernext3TimeSeriesSourceFileCoord
    ) -> Sequence[listing.ObjectListingQuery]:
        return (listing.ObjectListingQuery(prefix=coord.listing_prefix),)

    def discover_available(
        self, pending: list[GoogleWeathernext3TimeSeriesSourceFileCoord]
    ) -> list[tuple[GoogleWeathernext3TimeSeriesSourceFileCoord, int]]:
        ready = set()
        with httpx.Client(timeout=30, headers={"User-Agent": USER_AGENT}) as client:
            for init in sorted({coord.init_time for coord in pending}):
                marker_url = f"{listing.PROXY_LOCATION_PREFIX}zarr/sentinels/{init:%Y-%m-%dT%H}/{SOURCE_GRID}/success"

                def head_marker(url: str = marker_url) -> httpx.Response:
                    response = client.head(url)
                    if (
                        response.status_code in {408, 429}
                        or response.status_code >= 500
                    ):
                        response.raise_for_status()
                    return response

                response = retry(
                    head_marker,
                    retryable_exceptions=(httpx.RequestError, httpx.HTTPStatusError),
                )
                if response.status_code == 404:
                    continue
                response.raise_for_status()
                assert response.status_code == 200
                log.info(f"Success marker HTTP 200 for init={init:%Y-%m-%dT%HZ}")
                ready.add(init)

        candidates = [coord for coord in pending if coord.init_time in ready]
        available = super().discover_available(candidates)
        expected = Counter(coord.init_time for coord in candidates)
        found = Counter(coord.init_time for coord, _ in available)
        for init, count in expected.items():
            log.info(
                f"Inventory for init={init:%Y-%m-%dT%HZ} found {found[init]}/{count} arrays"
            )
        return [
            (coord, size)
            for coord, size in available
            if found[coord.init_time] == expected[coord.init_time]
        ]

    def process_virtual_refs(
        self,
        remaining: Sequence[GoogleWeathernext3TimeSeriesSourceFileCoord],
    ) -> Iterator[
        Sequence[
            tuple[GoogleWeathernext3TimeSeriesSourceFileCoord, Sequence[VirtualRef]]
        ]
    ]:
        pending = Counter(coord.init_time for coord in remaining)
        for batch in super().process_virtual_refs(remaining):
            found = Counter(coord.init_time for coord, _ in batch)
            assert all(count == pending[init] for init, count in found.items()), (
                "Cannot commit a partially built WeatherNext initialization"
            )
            yield batch
