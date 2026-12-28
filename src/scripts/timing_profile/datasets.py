from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import xarray as xr

from reformatters.common.dynamical_dataset import DynamicalDataset
from reformatters.common.iterating import group_by, split_groups
from reformatters.common.region_job import SourceFileCoord
from reformatters.common.virtual_region_job import VirtualRegionJob
from reformatters.contrib.noaa.ndvi_cdr.analysis.region_job import (
    NoaaNdviCdrAnalysisRegionJob,
)
from reformatters.dwd.icon_eu.icon_eu_region_job import DwdIconEuSourceFileCoord
from reformatters.eccc.hrdps.forecast.region_job import EcccHrdpsForecastSourceFileCoord
from reformatters.ecmwf.aifs_single.forecast.region_job import (
    EcmwfAifsSingleForecastSourceFileCoord,
)
from reformatters.ecmwf.archive_gribs.archive import format_init_time
from reformatters.ecmwf.archive_gribs.forecast_46_day_archiver import (
    ARCHIVE_BASE_URL,
    ECDS_VARIABLES,
)
from reformatters.ecmwf.archive_gribs.grib_inventory import INDEX_SUFFIX
from reformatters.ecmwf.archive_gribs.request_shards import initialization_selections
from reformatters.ecmwf.ifs_ens.forecast_15_day_0_25_degree.source_file_coord import (
    OpenDataSourceFileCoord,
)
from reformatters.ecmwf.ifs_ens.forecast_46_day_1_5_degree.region_job import (
    EcmwfIfsEns46DayRegionJob,
)
from reformatters.ecmwf.ifs_subs.forecast_46_day_daily_1_5_degree.region_job import (
    EcmwfIfsSubs46DayRegionJob,
)
from reformatters.google.weathernext_virtual.region_job import (
    WeatherNextVirtualRegionJob,
)
from reformatters.noaa.gefs.analysis_0_25_degree_virtual.region_job import (
    NoaaGefsAnalysis025DegreeVirtualSourceFileCoord,
)
from reformatters.noaa.gefs.gefs_config_models import (
    GEFS_PRE_EXTENSION_MAX,
    NoaaGefsVirtualDataVar,
)
from reformatters.noaa.gfs.analysis_virtual.region_job import (
    NoaaGfsAnalysisVirtualSourceFileCoord,
)
from reformatters.noaa.gfs.region_job import NoaaGfsSourceFileCoord
from reformatters.noaa.hrrr.analysis.region_job import NoaaHrrrAnalysisRegionJob
from reformatters.noaa.hrrr.analysis_virtual.region_job import (
    NoaaHrrrAnalysisVirtualSourceFileCoord,
)
from reformatters.noaa.hrrr.region_job import NoaaHrrrSourceFileCoord
from reformatters.ucsb_chc.chirps.region_job import (
    UcsbChcChirpsAnalysisMaterializedRegionJob,
    UcsbChcChirpsAnalysisSourceFileCoord,
)

from .sources import TimestampSource, canonical_url

IFS_46_DAY_REGION_JOBS = (EcmwfIfsEns46DayRegionJob, EcmwfIfsSubs46DayRegionJob)


@dataclass(frozen=True)
class Unit:
    anchor: pd.Timestamp
    tier: str
    files: tuple[frozenset[str], ...]
    anchor_minus_label: float
    visibility_groups: tuple[tuple[frozenset[str], ...], ...] = ()


def source_gap(dataset_id: str) -> str | None:
    if dataset_id.startswith("nasa-imerg"):
        return "PPS timestamps require credentials"
    if dataset_id.startswith("nasa-smap"):
        return "protected source; public production dates include reprocessing"
    if dataset_id == "u-arizona-swann-analysis":
        return "source mtimes rewritten in batches; not first-publication evidence"
    if "weathernext2-forecast-historical" in dataset_id:
        return "historical product has no operational arrival units"
    if dataset_id == "google-weathernext3-forecast-48-hour-0-1-degree":
        return "proxy timing listings omit the empty per-init success markers required for time series"
    return None


def anchor_spacing(dataset: DynamicalDataset[Any, Any]) -> pd.Timedelta:
    if dataset.dataset_id.startswith(("noaa-gfs-analysis", "noaa-gefs-analysis")):
        return pd.Timedelta("6h")
    return dataset.template_config.append_dim_frequency


def profile_anchors(
    dataset: DynamicalDataset[Any, Any], start: pd.Timestamp, end: pd.Timestamp
) -> pd.DatetimeIndex:
    if dataset.dataset_id.startswith("google-weathernext3-"):
        # Annual archives lack operational arrival times.
        first_operational_init = pd.Timestamp("2026-01-01", tz="UTC").tz_convert(
            start.tz
        )
        start = max(start, first_operational_init)
    spacing = anchor_spacing(dataset)
    return pd.date_range(start.ceil(spacing), end, freq=spacing, inclusive="left")


def usable_file(coord: SourceFileCoord) -> frozenset[str]:
    if isinstance(coord, DwdIconEuSourceFileCoord):
        return frozenset([coord.get_fallback_url()])
    if isinstance(coord, EcccHrdpsForecastSourceFileCoord):
        return frozenset([coord.get_datamart_url()])
    if isinstance(
        coord, (EcmwfAifsSingleForecastSourceFileCoord, OpenDataSourceFileCoord)
    ):
        return frozenset(
            [
                canonical_url(coord.get_url("gcs")),
                canonical_url(coord.get_index_url("gcs")),
            ]
        )
    url = canonical_url(coord.get_url())
    if isinstance(coord, (NoaaGfsSourceFileCoord, NoaaHrrrSourceFileCoord)):
        index_url = coord.get_idx_url()
    elif type(coord).get_index_url is not SourceFileCoord.get_index_url:
        index_url = coord.get_index_url()
    else:
        return frozenset([url])
    return frozenset([url, canonical_url(index_url)])


def timing_variables(dataset: DynamicalDataset[Any, Any]) -> list[Any]:
    variables = list(dataset.template_config.data_vars)
    if isinstance(variables[0], NoaaGefsVirtualDataVar):
        variables = [
            group[0]
            for group in group_by(
                variables,
                lambda var: (
                    var.internal_attrs.source_file_types,
                    var.has_hour_0_values(),
                    var.internal_attrs.available_from,
                ),
            )
        ]
    return variables


def archive_units(
    dataset: DynamicalDataset[Any, Any],
    anchors: pd.DatetimeIndex,
    label_offset: pd.Timedelta,
    source: TimestampSource,
) -> Iterator[Unit]:
    if issubclass(dataset.region_job_class, IFS_46_DAY_REGION_JOBS):
        files = [
            selection.file_name
            for selection in initialization_selections(ECDS_VARIABLES)
        ]
        for anchor in anchors:
            base = f"{ARCHIVE_BASE_URL}/{format_init_time(anchor)}/"
            yield Unit(
                anchor,
                "archive complete",
                tuple(
                    frozenset(
                        [
                            canonical_url(base + name),
                            canonical_url(base + name + INDEX_SUFFIX),
                        ]
                    )
                    for name in files
                ),
                0,
            )
        return
    if issubclass(dataset.region_job_class, UcsbChcChirpsAnalysisMaterializedRegionJob):
        product = dataset.region_job_class.model_fields["product"].default
        for anchor in anchors:
            coord = UcsbChcChirpsAnalysisSourceFileCoord(
                product=product, time=anchor - label_offset
            )
            yield Unit(
                anchor,
                "position",
                (frozenset([coord.get_url()]),),
                label_offset.total_seconds(),
            )
        return
    if issubclass(dataset.region_job_class, NoaaNdviCdrAnalysisRegionJob):
        for anchor in anchors:
            label = anchor - label_offset
            listing = source.list(f"s3://noaa-cdr-ndvi-pds/data/{label.year}/")
            urls = [
                url
                for url in listing.objects
                if f"_{label:%Y%m%d}_" in url and url.endswith(".nc")
            ]
            yield Unit(
                anchor,
                "position",
                (frozenset([max(urls)]),)
                if urls
                else (
                    frozenset(
                        [
                            f"s3://noaa-cdr-ndvi-pds/data/{label.year}/missing-{label:%Y%m%d}"
                        ]
                    ),
                ),
                label_offset.total_seconds(),
            )
        return


def expected_units(
    dataset: DynamicalDataset[Any, Any],
    start: pd.Timestamp,
    end: pd.Timestamp,
    source: TimestampSource,
) -> Iterator[Unit]:
    dataset_id = dataset.dataset_id
    config = dataset.template_config
    spacing = anchor_spacing(dataset)
    frequency = config.append_dim_frequency
    include_boundary = spacing > frequency or issubclass(
        dataset.region_job_class, NoaaHrrrAnalysisRegionJob
    )
    observational = config.append_dim == "time" and not dataset_id.startswith(
        ("noaa-gfs", "noaa-gefs", "noaa-hrrr")
    )
    label_offset = (
        frequency
        if observational and frequency >= pd.Timedelta(days=1)
        else pd.Timedelta(0)
    )
    anchors = profile_anchors(dataset, start, end)
    if issubclass(
        dataset.region_job_class,
        (
            *IFS_46_DAY_REGION_JOBS,
            NoaaNdviCdrAnalysisRegionJob,
            UcsbChcChirpsAnalysisMaterializedRegionJob,
        ),
    ):
        yield from archive_units(dataset, anchors, label_offset, source)
        return
    coords = config.dimension_coordinates()
    variables = timing_variables(dataset)
    for anchor in anchors:
        if config.append_dim == "init_time":
            times = pd.DatetimeIndex([anchor])
        elif include_boundary:
            # The boundary supplies accumulated values for the cycle's last position.
            times = pd.date_range(anchor, anchor + spacing, freq=frequency)
        else:
            times = pd.DatetimeIndex([anchor - label_offset])
        processing = xr.Dataset(coords={**coords, config.append_dim: times})
        tree = xr.DataTree(processing)
        job = dataset.region_job_class(
            tmp_store=Path(),
            template_ds=tree,
            data_vars=variables,
            append_dim=config.append_dim,
            region=slice(0, len(times)),
            reformat_job_name="timing-profile",
        )
        groups = job.source_file_var_groups(job.data_vars)
        groups = split_groups(
            groups,
            getattr(job, "max_vars_per_download_group", None) or len(job.data_vars),
        )
        tiers: dict[str, set[frozenset[str]]] = {}
        positions: dict[pd.Timestamp, set[frozenset[str]]] = {}
        for group in groups:
            for coord in job.generate_source_file_coords(processing, group):
                if (
                    spacing > frequency
                    or (
                        include_boundary
                        and coord.out_loc()[config.append_dim] != anchor
                    )
                ) and getattr(coord, "init_time", anchor) != anchor:
                    continue
                tier = "run" if config.append_dim == "init_time" else "position"
                if dataset_id.startswith("noaa-gefs-forecast-35-day"):
                    tier = (
                        "tier 1 (through f384)"
                        if coord.lead_time <= GEFS_PRE_EXTENSION_MAX
                        else "tier 2 (extension)"
                    )
                if isinstance(job, WeatherNextVirtualRegionJob):
                    files = frozenset(
                        canonical_url(chunk.location)
                        for chunk in job._source_chunks(coord)  # noqa: SLF001
                    )
                else:
                    files = usable_file(coord)
                tiers.setdefault(tier, set()).add(files)
                position = visibility_position(coord, spacing)
                if position is not None:
                    positions.setdefault(position, set()).add(files)
        yield from readiness_units(anchor, tiers, positions, label_offset, dataset_id)


def visibility_position(
    coord: SourceFileCoord, spacing: pd.Timedelta
) -> pd.Timestamp | None:
    if not isinstance(
        coord,
        (
            NoaaHrrrAnalysisVirtualSourceFileCoord,
            NoaaGfsAnalysisVirtualSourceFileCoord,
            NoaaGefsAnalysis025DegreeVirtualSourceFileCoord,
        ),
    ):
        return None
    valid_time = coord.init_time + coord.lead_time
    return valid_time if coord.init_time == valid_time.floor(spacing) else None


def readiness_units(
    anchor: pd.Timestamp,
    tiers: dict[str, set[frozenset[str]]],
    positions: dict[pd.Timestamp, set[frozenset[str]]],
    label_offset: pd.Timedelta,
    dataset_id: str,
) -> Iterator[Unit]:
    for tier, files in tiers.items():
        yield Unit(
            anchor,
            tier,
            tuple(sorted(files, key=sorted)),
            label_offset.total_seconds(),
            tuple(tuple(files) for files in positions.values()),
        )
        if dataset_id == "noaa-mrms-conus-analysis-hourly":
            # Validation requires these products, not the gauge passes, at the newest hour.
            yield Unit(
                anchor,
                "radar-only (exception)",
                tuple(
                    sorted(
                        (
                            file
                            for file in files
                            if any(
                                f"/MRMS_{product}_" in url
                                for url in file
                                for product in ("RadarOnly_QPE_01H", "PrecipFlag")
                            )
                        ),
                        key=sorted,
                    )
                ),
                label_offset.total_seconds(),
            )


def is_virtual(dataset: DynamicalDataset[Any, Any]) -> bool:
    return issubclass(dataset.region_job_class, VirtualRegionJob)
