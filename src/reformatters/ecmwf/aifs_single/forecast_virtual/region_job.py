from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Final, assert_never

import icechunk
import pandas as pd
import xarray as xr

from reformatters.common.config_models import ROOT, DataVar
from reformatters.common.download import (
    gcs_download_to_disk,
    s3_download_to_disk,
)
from reformatters.common.logging import get_logger
from reformatters.common.region_job import (
    CoordinateValue,
)
from reformatters.common.time_utils import whole_hours
from reformatters.common.types import Dim, Timedelta, is_vertical_group
from reformatters.common.virtual_region_job import VirtualRef, VirtualRegionJob
from reformatters.ecmwf.aifs_single.template_config import (
    aifs_single_stream_path,
)
from reformatters.ecmwf.ecmwf_grib_index import parse_index_file
from reformatters.ecmwf.ecmwf_virtual_source import (
    GCS_LOCATION_PREFIX,
    S3_LOCATION_PREFIX,
    S3_REGION,
    EcmwfVirtualSourceFileCoord,
    discover_ecmwf_available,
    ecmwf_virtual_chunk_containers,
)

from .template_config import (
    AIFS_2026_UPGRADE_DATE,
    PRESSURE_LEVELS,
    EcmwfAifsSingleVirtualDataVar,
)

log = get_logger(__name__)

# Inits before this date may reference s3://ecmwf-forecasts/ for files the GCS
# mirror lacks; inits on or after it reference GCS only.
S3_FALLBACK_BEFORE: Final = pd.Timestamp("2025-03-01")


def aifs_single_virtual_chunk_containers() -> tuple[
    icechunk.VirtualChunkContainer, ...
]:
    """Fresh container objects per call; icechunk containers can't be shared
    pydantic defaults."""
    return ecmwf_virtual_chunk_containers(s3_fallback_before=S3_FALLBACK_BEFORE)


class EcmwfAifsSingleForecastVirtualSourceFileCoord(EcmwfVirtualSourceFileCoord):
    """One AIFS Single forecast file (init_time, lead_time) and the vars it packs."""

    data_vars: Sequence[EcmwfAifsSingleVirtualDataVar]

    def _get_base_url(self) -> str:
        match self.source:
            case "gcs":
                location_prefix = GCS_LOCATION_PREFIX
            case "s3":
                assert self.init_time < S3_FALLBACK_BEFORE, (
                    f"{self.init_time} is on or after {S3_FALLBACK_BEFORE}; only "
                    "older inits may reference S3"
                )
                location_prefix = S3_LOCATION_PREFIX
            case _ as unreachable:
                assert_never(unreachable)
        stream_path = aifs_single_stream_path(self.init_time)
        init_date_str = self.init_time.strftime("%Y%m%d")
        init_hour_str = self.init_time.strftime("%H")
        return (
            f"{location_prefix}{init_date_str}/{init_hour_str}z/"
            f"{stream_path}/"
            f"{init_date_str}{init_hour_str}0000-{whole_hours(self.lead_time)}h-oper-fc"
        )

    def get_url(self) -> str:
        return self._get_base_url() + ".grib2"

    def get_index_url(self) -> str:
        return self._get_base_url() + ".index"

    def out_loc(self) -> Mapping[Dim, CoordinateValue]:
        return {"init_time": self.init_time, "lead_time": self.lead_time}

    def variable_out_loc(
        self, var: DataVar[Any]
    ) -> Mapping[Dim, CoordinateValue | tuple[CoordinateValue, ...]]:
        assert isinstance(var, EcmwfAifsSingleVirtualDataVar)
        if var.group is ROOT:
            return self.out_loc()
        has_10_hpa = (
            self.init_time >= AIFS_2026_UPGRADE_DATE and var.internal_attrs.has_10_hpa
        )
        return {
            **self.out_loc(),
            "pressure_level": tuple(
                level for level in PRESSURE_LEVELS if level != 10 or has_10_hpa
            ),
        }


class EcmwfAifsSingleForecastVirtualRegionJob(
    VirtualRegionJob[
        EcmwfAifsSingleVirtualDataVar, EcmwfAifsSingleForecastVirtualSourceFileCoord
    ]
):
    # A 20h window covers the newest init and two prior cycles
    # so a couple of missed runs still self-heal.
    operational_update_window: ClassVar[Timedelta] = pd.Timedelta("20h")

    def generate_source_file_coords(
        self,
        processing_region_ds: xr.Dataset,
        data_var_group: Sequence[EcmwfAifsSingleVirtualDataVar],
    ) -> Sequence[EcmwfAifsSingleForecastVirtualSourceFileCoord]:
        init_times = pd.to_datetime(processing_region_ds["init_time"].values)
        lead_times = pd.to_timedelta(processing_region_ds["lead_time"].values)

        coords = []
        for init_time in init_times:
            available_vars = [
                var
                for var in data_var_group
                if (date := var.internal_attrs.date_available) is None
                or date <= init_time
            ]
            for lead_time in lead_times:
                vars_in_file = [
                    var
                    for var in available_vars
                    if (
                        var.has_hour_0_values()
                        if lead_time == pd.Timedelta(0)
                        else not var.internal_attrs.lead_0_only
                    )
                ]
                if not vars_in_file:
                    continue
                coords.append(
                    EcmwfAifsSingleForecastVirtualSourceFileCoord(
                        init_time=init_time,
                        lead_time=lead_time,
                        data_vars=vars_in_file,
                    )
                )
        return coords

    def discover_available(
        self, pending: list[EcmwfAifsSingleForecastVirtualSourceFileCoord]
    ) -> list[tuple[EcmwfAifsSingleForecastVirtualSourceFileCoord, int]]:
        """Files GCS can serve (data and index listed), plus, for inits before
        S3_FALLBACK_BEFORE, files S3 can serve that GCS cannot; a fallback coord
        is switched to its S3 URL in place. `pending` must be GCS-sourced: a coord
        already switched to S3 is never offered again."""
        return discover_ecmwf_available(
            pending,
            s3_fallback_before=S3_FALLBACK_BEFORE,
        )

    def file_refs(
        self,
        coord: EcmwfAifsSingleForecastVirtualSourceFileCoord,
        file_size: int,
    ) -> list[VirtualRef]:
        match coord.source:
            case "gcs":
                index_path = gcs_download_to_disk(
                    coord.get_index_url(), self.dataset_id
                )
            case "s3":
                index_path = s3_download_to_disk(
                    coord.get_index_url(), self.dataset_id, region=S3_REGION
                )
            case _ as unreachable:
                assert_never(unreachable)
        try:
            index_df = parse_index_file(index_path, ensemble=False)
        finally:
            index_path.unlink()

        lookup = self._message_lookup(coord.data_vars)
        out_loc_base = dict(coord.out_loc())
        location = coord.get_url()
        refs = []
        entries = index_df.reset_index()
        for param, levtype, levelist, raw_offset, raw_length in zip(
            entries["param"],
            entries["levtype"],
            entries["levelist"],
            entries["_offset"],
            entries["_length"],
            strict=True,
        ):
            level = None if pd.isna(levelist) else int(levelist)
            matches = lookup.get((str(param), str(levtype), level))
            if not matches:
                continue
            offset, length = int(raw_offset), int(raw_length)
            # Byte ranges past the data file mean a stale/mismatched index; skip it.
            if length <= 0 or offset + length > file_size:
                log.warning(
                    f"Skipping {location}: index byte range falls outside the "
                    f"{file_size}-byte data file; stale or mismatched index"
                )
                return []
            for var, level_label in matches:
                refs.append(
                    VirtualRef(
                        data_var=var,
                        out_loc={**out_loc_base, **level_label},
                        location=location,
                        offset=offset,
                        length=length,
                    )
                )
        return refs

    def _message_lookup(
        self, data_vars: Sequence[EcmwfAifsSingleVirtualDataVar]
    ) -> dict[
        tuple[str, str, int | None],
        list[tuple[EcmwfAifsSingleVirtualDataVar, dict[Dim, CoordinateValue]]],
    ]:
        """Map each index (param, levtype, levelist) key to the variables it fills and
        the vertical label each ref carries. A root var contributes one entry (soil vars
        carry their level in grib_index_level_value); a pressure_level var one per
        template level (levels absent from a file, e.g. q at 10 hPa, match nothing)."""
        lookup: dict[
            tuple[str, str, int | None],
            list[tuple[EcmwfAifsSingleVirtualDataVar, dict[Dim, CoordinateValue]]],
        ] = {}
        for var in data_vars:
            param = var.internal_attrs.grib_index_param
            levtype = var.internal_attrs.grib_index_level_type
            if var.group is ROOT:
                level_value = var.internal_attrs.grib_index_level_value
                level = None if pd.isna(level_value) else int(level_value)
                lookup.setdefault((param, levtype, level), []).append((var, {}))
            else:
                assert is_vertical_group(var.group)
                dim = var.group  # group name equals its dimension name
                for level in self.template_ds[var.path].get_index(dim):
                    lookup.setdefault((param, levtype, int(level)), []).append(
                        (var, {dim: int(level)})
                    )
        return lookup
