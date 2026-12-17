import pandas as pd

from reformatters.common.types import Timedelta, Timestamp

SOURCE_PREFIX = (
    "gs://weathernext3_statistics_spatial/weathernext_3_0_0_statistics/zarr/"
)
ANNUAL_YEARS = (2024, 2025)


def source_horizon(init_time: Timestamp) -> Timedelta:
    return pd.Timedelta(hours=360 if init_time.hour % 6 == 0 else 48)


def source_store_url(init_time: Timestamp) -> str:
    if init_time.year in ANNUAL_YEARS:
        return f"{SOURCE_PREFIX}{init_time.year}/6hr_inits.zarr"
    return f"{SOURCE_PREFIX}2026_to_present/{init_time:%Y%m%d_%H}hr_01_preds/predictions.zarr"


def source_store_key(init_time: Timestamp) -> str:
    return source_store_url(init_time).split("/", 3)[3]


def annual_init_index(init_time: Timestamp) -> int | None:
    if init_time.year not in ANNUAL_YEARS:
        return None
    year_start = pd.Timestamp(year=init_time.year, month=1, day=1)
    index, remainder = divmod(init_time - year_start, pd.Timedelta("6h"))
    assert remainder == pd.Timedelta(0), (
        f"Annual WeatherNext 3 init is off cycle: {init_time}"
    )
    return index
