import itertools
import re
from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any

import icechunk
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from reformatters.common import validation
from reformatters.common.iterating import item
from reformatters.common.storage import DatasetFormat, StorageConfig
from reformatters.noaa.gefs.forecast_16_day_0_5_degree_virtual.dynamical_dataset import (
    NoaaGefsForecast16Day05DegreeVirtualDataset,
)
from reformatters.noaa.gefs.forecast_16_day_0_5_degree_virtual.region_job import (
    NoaaGefsForecast16Day05DegreeVirtualRegionJob,
)
from reformatters.noaa.gefs.gefs_config_models import (
    NoaaGefsVirtualDataVar,
)
from reformatters.noaa.gefs.virtual_region_job import (
    NoaaGefsForecastVirtualSourceFileCoord,
)
from tests.chunk_utils import patch_template_to_variables
from tests.common.dynamical_dataset_test import (
    assert_configured_validators,
)

# 40N 100W, a land cell so the soil and snow bitmaps carry values there.
_LATITUDE, _LONGITUDE = 100, 160
# 0N 160W, open Pacific, where those same bitmaps are masked.
_OCEAN_LATITUDE, _OCEAN_LONGITUDE = 180, 40
# 72N 40W, the Greenland ice sheet, wholly snow covered in June.
_SNOW_LATITUDE, _SNOW_LONGITUDE = 36, 280

# One variable of every kind this dataset builds: each source product, each vertical
# group, each decoding filter, and the windowed and lead-0-absent shapes.
_FILTER_VARS = [
    "temperature_2m",  # a file, Kelvin source, Celsius filter
    "total_precipitation_surface",  # a file, accumulation, absent at lead 0
    "visibility_surface",  # b file, unscaled
    "average_snow_area_fraction_surface",  # b file, percent scaled to a fraction
    "pressure_level/temperature",  # levels split between the a and b files
    "pressure_level/specific_humidity",  # b file only
    "model_level/temperature",  # b file only
    "height_above_mean_sea_level/wind_u",  # b file only
]
# Two levels per group: one each side of the a/b split for pressure, and the ends of
# the model and height axes.
_TEST_LEVELS = {
    "pressure_level": (850.0, 500.0),
    "model_level": (1, 4),
    "height_above_mean_sea_level": (305.0, 4572.0),
}
# One init is 105 lead times x 31 members x 2 products of source files. Keep the ends
# of both axes (lead 0's structural gap, the 6 hour window at lead 6, the 240 hour step
# up in lead spacing, the 384 hour end, the control and the last perturbed member) and
# drop the interior.
_TEST_LEAD_TIMES = (
    pd.Timedelta("0h"),
    pd.Timedelta("3h"),
    pd.Timedelta("6h"),
    pd.Timedelta("240h"),
    pd.Timedelta("246h"),
    pd.Timedelta("384h"),
)
_TEST_ENSEMBLE_MEMBERS = (0, 30)


# Every filtered variable, in _cell_values order, at 40N 100W.
_LEAD_0_EXPECTED = [22.69966796875002, np.nan, 24100.0, np.nan, 14.898339843750023, -12.369287109374966, 0.010082061462402345, 0.001004, 22.437011718750057, 20.682226562500034, np.nan, 14.1606884765625]  # fmt: skip
# fmt: off
_EXPECTED_BY_LEAD = {
    "3h": [17.95281250000005, 0.15, 24100.0, 0.0, 14.443408203125045, -12.860595703124943, 0.00995024296283722, 0.0008001989476680755, 18.794277343750025, 19.318652343750045, np.nan, 12.2342431640625],
    "6h": [16.147812500000043, 0.2, 24100.0, 0.0, 14.380444335937511, -13.761791992187455, 0.009562717080116273, 0.001320283229827881, 16.361660156250025, 16.20261718750004, np.nan, 7.46295166015625],
    "240h": [24.30976562500001, 0.0, 24100.0, 0.0, 16.095922851562534, -7.9500244140624545, 0.007299999995231629, 0.001937, 23.692871093750057, 21.937167968750032, np.nan, 3.2834423828125],
    "246h": [16.75788574218751, 0.0, 24100.0, 0.0, 14.933789062500011, -8.549999999999955, 0.007365050048828125, 0.0019446008300781248, 17.650000000000034, 18.750000000000057, np.nan, 3.7874462890625002],
    "384h": [35.78531250000003, 0.0, 24100.0, 0.0, 29.450000000000045, -7.958032226562466, 0.006689999995231629, 0.0025114374389648437, 35.80275390625002, 34.39171875000005, np.nan, -0.85630126953125],
}
# fmt: on
_MEMBER_30_EXPECTED = [
    18.26951171875004,
    0.30000000000000004,
    24100.0,
    0.0,
    13.743383789062534,
    -12.594702148437477,
    0.009816732581853867,
    0.0007689999999999999,
    18.721035156250025,
    18.80857421875004,
    np.nan,
    9.45343017578125,
]  # fmt: skip
_APPENDED_EXPECTED = [14.74871093750005, 0.09, 24100.0, 0.0, 14.915209960937545, -12.749999999999943, 0.009567632260322572, 0.0008231205769777298, 15.065058593750052, 15.61492187500005, np.nan, 6.2233349609375]  # fmt: skip


def _fire_minutes(schedule: str) -> list[int]:
    """Minutes past midnight a `<minute> <hours> * * *` cron schedule fires at."""
    minute, hours, *_ = schedule.split()
    return [int(hour) * 60 + int(minute) for hour in hours.split(",")]


def make_dataset(tmp_path: Path) -> NoaaGefsForecast16Day05DegreeVirtualDataset:
    return NoaaGefsForecast16Day05DegreeVirtualDataset(
        primary_storage_config=StorageConfig(
            base_path=str(tmp_path), format=DatasetFormat.ICECHUNK
        ),
    )


@pytest.fixture
def dataset(tmp_path: Path) -> NoaaGefsForecast16Day05DegreeVirtualDataset:
    return make_dataset(tmp_path)


def _narrow_source_files(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the real coord generation but read only the corner lead times and members."""
    original = NoaaGefsForecast16Day05DegreeVirtualRegionJob.generate_source_file_coords

    def narrowed(
        self: NoaaGefsForecast16Day05DegreeVirtualRegionJob,
        processing_region_ds: xr.Dataset,
        data_var_group: Sequence[NoaaGefsVirtualDataVar],
    ) -> Sequence[NoaaGefsForecastVirtualSourceFileCoord]:
        return [
            coord
            for coord in original(self, processing_region_ds, data_var_group)
            if coord.lead_time in _TEST_LEAD_TIMES
            and coord.ensemble_member in _TEST_ENSEMBLE_MEMBERS
        ]

    monkeypatch.setattr(
        NoaaGefsForecast16Day05DegreeVirtualRegionJob,
        "generate_source_file_coords",
        narrowed,
    )


def _cell_values(cell: xr.Dataset) -> list[float]:
    """Every filtered variable at one (init, lead, member, latitude, longitude),
    a vertical-group variable once per test level."""
    values = []
    for path in _FILTER_VARS:
        group, _, _name = path.rpartition("/")
        if not group:
            values.append(cell[path].item())
            continue
        values.extend(
            cell[path].sel({group: level}).item() for level in _TEST_LEVELS[group]
        )
    return values


@pytest.mark.slow
def test_backfill_local_and_operational_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = make_dataset(tmp_path)
    _narrow_source_files(monkeypatch)
    patch_template_to_variables(
        monkeypatch, type(dataset.template_config), _FILTER_VARS
    )

    dataset.backfill_local(
        append_dim_end=pd.Timestamp("2024-06-01T06:00"),
        filter_start=pd.Timestamp("2024-06-01T00:00"),
        filter_variable_names=_FILTER_VARS,
    )

    ds = validation.open_flattened_dataset(
        dataset.store_factory.primary_store(), consolidated=False
    )
    assert float(ds["latitude"][_LATITUDE]) == 40.0
    assert float(ds["longitude"][_LONGITUDE]) == -100.0

    cell = ds.isel(latitude=_LATITUDE, longitude=_LONGITUDE).sel(
        init_time="2024-06-01T00:00"
    )

    # Lead 0 is the analysis step: the accumulation has no window there and stays NaN,
    # while the instant variables carry the values the source's own analysis file holds.
    lead_0 = cell.sel(lead_time=pd.Timedelta("0h"), ensemble_member=0)
    np.testing.assert_allclose(_cell_values(lead_0), _LEAD_0_EXPECTED)

    # Lead 3's accumulation window is 0-3 hours, lead 6's is 0-6, so the same forecast
    # accumulates more by lead 6. The 246 hour lead is the first on the coarse 6 hourly
    # part of the axis, where only a 6 hour window exists.
    for lead, expected in _EXPECTED_BY_LEAD.items():
        values = cell.sel(lead_time=pd.Timedelta(lead), ensemble_member=0)
        np.testing.assert_allclose(_cell_values(values), expected, err_msg=lead)

    # A perturbed member is a different forecast, read from a different source file.
    member_30 = cell.sel(lead_time=pd.Timedelta("3h"), ensemble_member=30)
    np.testing.assert_allclose(_cell_values(member_30), _MEMBER_30_EXPECTED)

    # A lead 0 NaN is structural for the two variables the source omits there, not a
    # gap: the accumulation has no window and snow cover a zero length averaging one.
    assert np.isnan(lead_0["total_precipitation_surface"].values)
    assert np.isnan(lead_0["average_snow_area_fraction_surface"].values)
    # 305 m above mean sea level is below the ground at this cell, where the terrain is
    # near 1000 m, so the lowest height level is NaN while the highest carries wind.
    assert np.isnan(lead_0["height_above_mean_sea_level/wind_u"].sel(height_above_mean_sea_level=305.0).values)  # fmt: skip

    # The source bitmaps snow cover over open water; gribberish decodes those cells to
    # NaN, which is what the declared fill value means to a CF-aware reader.
    at_lead_3 = ds.sel(
        init_time="2024-06-01T00:00", lead_time=pd.Timedelta("3h"), ensemble_member=0
    )
    ocean = at_lead_3.isel(latitude=_OCEAN_LATITUDE, longitude=_OCEAN_LONGITUDE)
    assert np.isnan(ocean["average_snow_area_fraction_surface"].values)
    assert not np.isnan(ocean["temperature_2m"].values)

    # The source publishes snow cover as a percentage; the declared filter divides it to
    # the fraction surface_snow_area_fraction means. A whole ice sheet cell reads 1, not
    # 100, and no cell anywhere exceeds 1.
    snow = at_lead_3["average_snow_area_fraction_surface"]
    assert float(snow.isel(latitude=_SNOW_LATITUDE, longitude=_SNOW_LONGITUDE)) == 1.0
    assert float(snow.max()) == 1.0

    # Visibility is clipped at the ceiling the field encodes, which its comment names.
    visibility = at_lead_3["visibility_surface"]
    assert float(visibility.max()) == 24100.0
    assert float((visibility == 24100.0).mean()) > 0.5

    original_update_jobs = (
        NoaaGefsForecast16Day05DegreeVirtualRegionJob.operational_update_jobs.__func__
    )

    def filtered_update_jobs(
        cls: type[NoaaGefsForecast16Day05DegreeVirtualRegionJob],
        *,
        all_data_vars: Sequence[NoaaGefsVirtualDataVar],
        **kwargs: Any,  # noqa: ANN401 - passthrough to the wrapped classmethod
    ) -> object:
        return original_update_jobs(
            cls,
            all_data_vars=[v for v in all_data_vars if v.path in _FILTER_VARS],
            **kwargs,
        )

    with monkeypatch.context() as update_monkeypatch:
        update_monkeypatch.setattr(
            pd.Timestamp,
            "now",
            classmethod(lambda *args, **kwargs: pd.Timestamp("2024-06-01T12:00")),
        )
        update_monkeypatch.setattr(
            NoaaGefsForecast16Day05DegreeVirtualRegionJob,
            "operational_update_jobs",
            classmethod(filtered_update_jobs),
        )
        dataset.update("test-update")

    updated = validation.open_flattened_dataset(
        dataset.store_factory.primary_store(), consolidated=False
    )
    assert updated.get_index("init_time").max() == pd.Timestamp("2024-06-01T06:00")

    appended = updated.isel(latitude=_LATITUDE, longitude=_LONGITUDE).sel(
        init_time="2024-06-01T06:00", lead_time=pd.Timedelta("3h"), ensemble_member=0
    )
    np.testing.assert_allclose(_cell_values(appended), _APPENDED_EXPECTED)

    assert_configured_validators(dataset)


def test_operational_kubernetes_resources(
    dataset: NoaaGefsForecast16Day05DegreeVirtualDataset,
) -> None:
    (update_cron_job,) = dataset.operational_kubernetes_resources("test-image-tag")

    # The first file lands ~init+3h46m and the last member's f384 ~init+7h11m, so the
    # fire leads the burst and the deadline covers its end and
    # overlaps the next cycle's fire.
    assert update_cron_job.schedule == "29 3,9,15,21 * * *"
    assert (
        update_cron_job.pod_active_deadline
        == update_cron_job.active_deadline
        == timedelta(hours=6, minutes=14, seconds=15)
    )
    assert dataset.virtual_poll_deadline_grace == timedelta(minutes=12, seconds=26)
    fire = pd.Timestamp("2026-08-28T03:29")
    assert dataset._virtual_poll_deadline(fire) == pd.Timestamp("2026-08-28T09:30:49")
    fire_to_next_fire = timedelta(hours=6)
    assert update_cron_job.pod_active_deadline > fire_to_next_fire
    # Each virtual Job has one worker.
    assert update_cron_job.workers_total == 1
    assert update_cron_job.parallelism == 1
    assert len(update_cron_job.secret_names) > 0

    assert not update_cron_job.suspend


def test_operational_update_window_spans_three_update_fires(
    dataset: NoaaGefsForecast16Day05DegreeVirtualDataset,
) -> None:
    """Two consecutive failed or lost updates still self-heal: the span the next fire
    re-sweeps reaches back past both. Derived from the schedule rather than pinned as
    hours, so changing the cron cadence alone cannot silently shrink the recovery."""
    (update_cron_job,) = dataset.operational_kubernetes_resources("test-image-tag")
    fires = _fire_minutes(update_cron_job.schedule)
    intervals = {b - a for a, b in itertools.pairwise(fires)}
    assert len(intervals) == 1, fires
    assert (
        NoaaGefsForecast16Day05DegreeVirtualRegionJob.operational_update_window
        == 3 * pd.Timedelta(minutes=item(intervals))
    )


def test_cron_job_names_fit_the_kubernetes_limit(
    dataset: NoaaGefsForecast16Day05DegreeVirtualDataset,
) -> None:
    """The abbreviated operational name is stable and fits the CronJob name limit."""
    for cron_job in dataset.operational_kubernetes_resources("test-image-tag"):
        assert cron_job.name.startswith("noaa-gefs-forecast-16-day-0-5-virtual-")
        assert len(cron_job.name) <= 52
        assert cron_job.dataset_id == dataset.dataset_id


def test_validators(
    dataset: NoaaGefsForecast16Day05DegreeVirtualDataset,
) -> None:
    validators = tuple(dataset.validators())
    (cell_completeness,) = (
        v for v in validators if isinstance(v, validation.CheckVirtualCellCompleteness)
    )
    assert cell_completeness.probe_threads == 3

    current_data = next(
        v for v in validators if isinstance(v, validation.CheckCurrentData)
    )
    assert current_data.max_delay == timedelta(hours=4, minutes=8)

    completeness = next(
        v
        for v in validators
        if isinstance(v, validation.CheckVirtualManifestCompleteness)
    )
    assert completeness.include_vars == "all"
    assert completeness.exclude_vars == ()
    # Every init the store reached must be whole; an init the source has not started
    # is skipped by the append-dim extent clamp.
    assert completeness.min_present_fraction == (1.0,)

    decode_health = next(
        v for v in validators if isinstance(v, validation.CheckVirtualDecodeHealth)
    )
    assert decode_health.positions == 1
    assert decode_health.allow_all_nan_vars == ()


def _resolved_split_size(
    split: icechunk.ManifestSplittingConfig, array_path: str
) -> int:
    for condition, dim_splits in split.split_sizes:
        regex = getattr(condition, "regex", None)
        if regex is None or re.search(regex, array_path):
            [(_dim_condition, size)] = dim_splits
            return size
    raise AssertionError(f"no split rule matched {array_path}")


def test_manifest_splits_hold_a_similar_number_of_refs_per_array(
    dataset: NoaaGefsForecast16Day05DegreeVirtualDataset,
) -> None:
    """Every array holds one ref per (lead time, ensemble member, level) of every init
    in the split, so the split size fixes both the manifest's ref count and its bytes.
    A vertical group's arrays hold a ref per level, so they are split finer to keep
    every manifest a similar size."""
    split = dataset.icechunk_virtual_config.manifest_split
    refs_per_init = 105 * 31

    root_split = _resolved_split_size(split, "/temperature_2m")
    assert root_split == 4
    root_refs = root_split * refs_per_init
    assert root_refs == 13_020

    # The smallest manifest in the store, and still far above the 1000 refs at which
    # icechunk trains its location dictionary.
    assert root_refs > 1000

    for group, levels, expected_split in (
        ("pressure_level", 31, 2),
        ("model_level", 4, 2),
        ("height_above_mean_sea_level", 8, 2),
    ):
        group_split = _resolved_split_size(split, f"/{group}/temperature")
        assert group_split == expected_split, group
        group_refs = group_split * refs_per_init * levels
        assert group_refs > root_refs, group
        # Well inside the 3 MiB a reader downloads to resolve any one chunk, at the
        # ~16.4 bytes/ref icechunk stores a compressed reference in.
        assert group_refs * 16.4 < 8 * 1024 * 1024, group


def test_virtual_container_matches_ref_prefix(
    dataset: NoaaGefsForecast16Day05DegreeVirtualDataset,
) -> None:
    (container,) = dataset.icechunk_virtual_config.containers
    assert container.url_prefix == "s3://noaa-gefs-pds/"
