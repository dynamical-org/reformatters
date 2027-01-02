import numpy as np
import pytest

from reformatters.common.ensemble_statistics import (
    STATISTICS,
    ensemble_statistics,
    minimum_members,
)
from reformatters.common.types import ArrayFloat32

MEAN = STATISTICS.index("mean")
STANDARD_DEVIATION = STATISTICS.index("standard_deviation")


def _member_values(
    n_members: int = 51, offset: float = 0, scale: float = 1
) -> ArrayFloat32:
    rng = np.random.default_rng(0)
    # More cells than one calculation block, and not a multiple of it
    values = rng.normal(offset, scale, size=(2, n_members, 50, 90))
    return values.astype(np.float32)


@pytest.mark.parametrize(
    ("offset", "scale"),
    [(0, 1), pytest.param(101_325, 0.5, id="small_spread_on_a_large_offset")],
)
def test_matches_numpy_population_statistics(offset: float, scale: float) -> None:
    values = _member_values(offset=offset, scale=scale)
    statistics = ensemble_statistics(values)
    assert statistics.dtype == np.float32
    assert statistics.shape == (2, 2, 50, 90)
    expected = values.astype(np.float64)
    np.testing.assert_allclose(
        statistics[MEAN], expected.mean(axis=1), rtol=1e-6, atol=1e-7
    )
    np.testing.assert_allclose(
        statistics[STANDARD_DEVIATION], expected.std(axis=1, ddof=0), rtol=1e-6
    )


@pytest.mark.parametrize(("n_members", "n_required"), [(51, 34), (30, 20), (31, 21)])
def test_requires_two_thirds_of_members_in_each_cell(
    n_members: int, n_required: int
) -> None:
    assert minimum_members(n_members) == n_required
    values = _member_values(n_members)
    values[1, n_required:, 7, 8] = np.nan
    values[1, n_required - 1 :, 20, 30] = np.nan
    values[1, :, 49, 89] = np.nan

    statistics = ensemble_statistics(values)

    present = values[1, :n_required, 7, 8].astype(np.float64)
    np.testing.assert_allclose(
        statistics[:, 1, 7, 8], [present.mean(), present.std()], rtol=1e-6
    )
    is_nan = np.isnan(statistics)
    assert is_nan[:, 1, 20, 30].all()
    assert is_nan[:, 1, 49, 89].all()
    assert is_nan.sum() == 4


def test_identical_members_have_no_spread() -> None:
    values = np.full((1, 51, 2, 3), 273.15, dtype=np.float32)
    statistics = ensemble_statistics(values)
    np.testing.assert_array_equal(statistics[MEAN], values[:, 0])
    np.testing.assert_array_equal(statistics[STANDARD_DEVIATION], 0)
