import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

from reformatters.common.iterating import chunk_slices, consume
from reformatters.common.types import Array1D, Array2D, ArrayFloat32, ArrayND

_PERCENTILES = {
    "median": 50,
    "percentile_1": 1,
    "percentile_10": 10,
    "percentile_25": 25,
    "percentile_75": 75,
    "percentile_90": 90,
    "percentile_99": 99,
}
STATISTICS = ("mean", "standard_deviation", *_PERCENTILES)
DAYS_OF_YEAR = np.arange(1, 367)

# Small enough that sample arrays stay in cache and reuse already mapped memory
_CELLS_PER_BLOCK = 256


def climatology_statistics(
    values: ArrayFloat32,
    times: pd.DatetimeIndex,
    *,
    hours: Sequence[int],
    window_half_width_days: int,
    nan_is_not_applicable: bool = False,
    not_applicable_above: float | None = None,
) -> tuple[ArrayFloat32, Array2D[np.float32]]:
    """Statistics (statistic, day_of_year, hour, *spatial) of `values` (time, *spatial),
    and the number of times pooled into each (day_of_year, hour).

    Each cell's statistics cover its applicable values only, and are NaN where it has none.
    A time whose values are all NaN is missing from the source and is not pooled, and any
    other NaN raises. With `nan_is_not_applicable`, every time is pooled and counted.
    """
    assert len(times) == len(values)
    n_cells = values[0].size
    if nan_is_not_applicable:
        pooled = np.ones(len(values), dtype=np.bool_)
    else:
        nan_cells = np.array([np.count_nonzero(np.isnan(v)) for v in values])
        pooled = nan_cells < n_cells
        if nan_cells[pooled].any():
            raise ValueError(
                f"Source values are partly NaN at {times[pooled & (nan_cells > 0)]}"
            )

    statistics = np.empty(
        (len(STATISTICS), len(DAYS_OF_YEAR), len(hours), *values.shape[1:]),
        dtype=np.float32,
    )
    counts = np.empty((len(DAYS_OF_YEAR), len(hours)), dtype=np.float32)
    cell_values = values.reshape(len(values), n_cells)
    cell_statistics = statistics.reshape(*statistics.shape[:3], n_cells)
    sample_days = times.day_of_year.to_numpy()
    sample_hours = times.hour.to_numpy()

    def compute_bucket(bucket: tuple[int, int]) -> None:
        day_index, hour_index = bucket
        in_window = _in_window(
            sample_days, int(DAYS_OF_YEAR[day_index]), window_half_width_days
        )
        time_indexes = np.flatnonzero(
            pooled & in_window & (sample_hours == hours[hour_index])
        )
        counts[day_index, hour_index] = len(time_indexes)
        for cells in chunk_slices(n_cells, _CELLS_PER_BLOCK):
            # Contiguous samples make the per cell sort and reductions fast
            samples = cell_values[time_indexes, cells].T.copy()
            if not_applicable_above is not None:
                samples[samples > not_applicable_above] = np.nan
            cell_statistics[:, day_index, hour_index, cells] = _sample_statistics(
                samples
            )

    with ThreadPoolExecutor(max_workers=os.process_cpu_count()) as executor:
        consume(executor.map(compute_bucket, product(range(365), range(len(hours)))))

    statistics[:, 365] = statistics[:, 364]
    counts[365] = counts[364]
    return statistics, counts


def _in_window(
    sample_days: Array1D[np.integer], day_of_year: int, half_width_days: int
) -> Array1D[np.bool_]:
    """Samples within `half_width_days` of `day_of_year` on a 365 day circle."""
    distance = (sample_days - day_of_year + 182) % 365 - 182
    return np.abs(distance) <= half_width_days


def _sample_statistics(samples: ArrayFloat32) -> ArrayND[np.float64]:
    """STATISTICS (statistic, cell) of the non-NaN `samples` (cell, sample). Sorts
    `samples` in place."""
    n_cells, n_samples = samples.shape
    if n_samples == 0:
        return np.full((len(STATISTICS), n_cells), np.nan)

    is_nan = np.isnan(samples)
    where = ~is_nan if is_nan.any() else True
    n_values = n_samples - np.count_nonzero(is_nan, axis=1)

    with np.errstate(invalid="ignore"):  # 0 / 0 is NaN for cells with no values
        mean = samples.sum(axis=1, dtype=np.float64, where=where) / n_values
        squared_deviations = np.square(samples - mean[:, np.newaxis])
        variance = squared_deviations.sum(axis=1, where=where) / n_values

    samples.sort(axis=1)  # NaNs last
    last = np.maximum(n_values - 1, 0)
    positions = np.array([[p / 100] for p in _PERCENTILES.values()]) * last
    lower = np.floor(positions).astype(np.int64)
    upper = np.minimum(lower + 1, last)
    cells = np.arange(n_cells)
    lower_values = samples[cells, lower].astype(np.float64)
    upper_values = samples[cells, upper].astype(np.float64)
    percentiles = lower_values + (upper_values - lower_values) * (positions - lower)

    return np.stack([mean, np.sqrt(variance), *percentiles])
