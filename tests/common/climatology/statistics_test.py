import warnings

import numpy as np
import pandas as pd
import pytest

from reformatters.common.climatology.statistics import (
    STATISTICS,
    climatology_statistics,
)
from reformatters.common.types import ArrayFloat32, ArrayND

PERCENTILES = [50, 1, 10, 25, 75, 90, 99]


def _daily_times(start: str, end: str) -> pd.DatetimeIndex:
    return pd.date_range(start, end, freq="1D")


def _random_values(times: pd.DatetimeIndex, *cells: int) -> ArrayFloat32:
    rng = np.random.default_rng(0)
    return rng.gamma(2, 3, size=(len(times), *cells)).astype(np.float32)


def _numpy_statistics(samples: ArrayFloat32) -> ArrayND[np.float64]:
    float64_samples = samples.astype(np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # Cells with no samples
        return np.stack(
            [
                np.nanmean(float64_samples, axis=0),
                np.nanstd(float64_samples, axis=0),
                *np.nanpercentile(float64_samples, PERCENTILES, axis=0),
            ]
        )


@pytest.mark.parametrize(
    ("half_width", "day_of_year", "first", "last"),
    [
        (7, 1, "2001-12-25", "2002-01-08"),
        (7, 365, "2001-12-24", "2002-01-07"),
        (7, 180, "2002-06-22", "2002-07-06"),
        (14, 1, "2001-12-18", "2002-01-15"),
        (14, 365, "2001-12-17", "2002-01-14"),
    ],
)
def test_window_wraps_across_the_new_year(
    half_width: int, day_of_year: int, first: str, last: str
) -> None:
    times = _daily_times("2001-07-10", "2002-07-09")
    in_window = (times >= pd.Timestamp(first)) & (times <= pd.Timestamp(last))
    # The mean of 0s and 1s is the fraction of samples expected, so 1 only if all are
    values = in_window.astype(np.float32)[:, np.newaxis]

    statistics, counts = climatology_statistics(
        values, times, hours=[0], window_half_width_days=half_width
    )

    assert statistics[STATISTICS.index("mean"), day_of_year - 1, 0, 0] == 1
    assert counts[day_of_year - 1, 0] == in_window.sum() == 2 * half_width + 1


def test_leap_days_are_pooled_and_day_366_copies_day_365() -> None:
    times = _daily_times("2003-01-01", "2004-12-31")
    values = _random_values(times, 2)

    statistics, counts = climatology_statistics(
        values, times, hours=[0], window_half_width_days=7
    )

    np.testing.assert_array_equal(statistics[:, 365], statistics[:, 364])
    assert counts[365, 0] == counts[364, 0]
    # December 31 of a leap year is one extra sample at both ends of the year
    assert counts[0, 0] == counts[364, 0] == 2 * 15 + 1
    assert counts[59, 0] == 2 * 15
    december_31 = np.flatnonzero(times == "2004-12-31")
    without, _ = climatology_statistics(
        np.delete(values, december_31, axis=0),
        times.delete(december_31),
        hours=[0],
        window_half_width_days=7,
    )
    assert (statistics[0, [0, 364]] != without[0, [0, 364]]).all()


def test_missing_times_lower_the_count_of_their_buckets_only() -> None:
    times = pd.date_range("2001-01-01", "2002-12-31T12:00", freq="12h")
    values = _random_values(times, 2, 3)
    values[times == "2001-07-01T12:00"] = np.nan

    statistics, counts = climatology_statistics(
        values, times, hours=[0, 12], window_half_width_days=7
    )

    july_1 = 182
    expected_counts = np.full((366, 2), 30)
    expected_counts[july_1 - 8 : july_1 + 7, 1] = 29
    np.testing.assert_array_equal(counts, expected_counts)
    assert not np.isnan(statistics).any()


def test_a_bucket_with_no_samples_is_nan_with_count_zero() -> None:
    times = _daily_times("2001-01-01", "2001-03-01")

    statistics, counts = climatology_statistics(
        _random_values(times, 2), times, hours=[0], window_half_width_days=7
    )

    assert counts[179, 0] == 0
    assert np.isnan(statistics[:, 179]).all()


@pytest.mark.parametrize("not_applicable_above", [None, 5.0])
def test_a_partly_nan_time_raises(not_applicable_above: float | None) -> None:
    times = _daily_times("2001-01-01", "2001-12-31")
    values = _random_values(times, 2, 3)
    values[100, 0, 0] = np.nan

    with pytest.raises(ValueError, match="2001-04-11"):
        climatology_statistics(
            values,
            times,
            hours=[0],
            window_half_width_days=7,
            not_applicable_above=not_applicable_above,
        )


def test_values_at_the_threshold_apply_and_values_above_do_not() -> None:
    times = _daily_times("2001-01-01", "2001-12-31")
    above = np.nextafter(np.float32(5), np.float32(6))
    values = np.tile(np.array([5, above], dtype=np.float32), (len(times), 1))

    statistics, _ = climatology_statistics(
        values, times, hours=[0], window_half_width_days=7, not_applicable_above=5
    )

    mean = statistics[STATISTICS.index("mean")]
    assert (mean[..., 0] == 5).all()
    assert np.isnan(mean[..., 1]).all()


@pytest.mark.parametrize("marker", ["nan", "threshold"])
def test_not_applicable_values_are_left_out_per_cell(marker: str) -> None:
    times = _daily_times("2001-01-01", "2003-12-31")
    n_cells = 300
    applicable = _random_values(times, n_cells)
    rng = np.random.default_rng(1)
    # From always to never applicable, so cells of one bucket have different sample counts
    not_applicable = rng.random((len(times), n_cells)) < np.linspace(0, 1, n_cells)
    applicable[not_applicable] = np.nan
    threshold = 1000.0
    values = (
        applicable
        if marker == "nan"
        else np.where(not_applicable, np.float32(threshold + 1), applicable)
    )

    statistics, counts = climatology_statistics(
        values,
        times,
        hours=[0],
        window_half_width_days=7,
        nan_is_not_applicable=marker == "nan",
        not_applicable_above=threshold if marker == "threshold" else None,
    )

    days = times.day_of_year
    for day in (8, 100, 250, 358):
        in_window = (days >= day - 7) & (days <= day + 7)
        np.testing.assert_allclose(
            statistics[:, day - 1, 0],
            _numpy_statistics(applicable[in_window]),
            rtol=2e-7,
        )
    assert np.isnan(statistics[..., -1]).all()
    np.testing.assert_array_equal(counts, 45)
