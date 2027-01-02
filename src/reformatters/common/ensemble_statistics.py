import numpy as np

from reformatters.common.iterating import chunk_slices
from reformatters.common.types import ArrayFloat32

STATISTICS = ("mean", "standard_deviation")

# Rounds by at most 1.6%, well below the ~10% sampling error of a standard deviation from 50 members
STANDARD_DEVIATION_KEEP_MANTISSA_BITS = 5

# Small enough that the members of a block stay in CPU cache
_CELLS_PER_BLOCK = 2048


def minimum_members(n_eligible: int) -> int:
    """The fewest members with a value that statistics are calculated from, 2/3 of those eligible."""
    return -(-2 * n_eligible // 3)


def ensemble_statistics(values: ArrayFloat32) -> ArrayFloat32:
    """STATISTICS (statistic, lead, *cells) across the members of `values` (lead, member, *cells).

    `values` holds every eligible member, with NaN where a member has no value. Each cell's
    statistics cover the members present, and are NaN where fewer than `minimum_members` are. The standard
    deviation is the population standard deviation.
    """
    n_leads, n_members, *cells_shape = values.shape
    member_values = values.reshape(n_leads, n_members, -1)
    n_cells = member_values.shape[-1]
    statistics = np.empty((len(STATISTICS), n_leads, n_cells), dtype=np.float32)

    for lead in range(n_leads):
        for cells in chunk_slices(n_cells, _CELLS_PER_BLOCK):
            members = member_values[lead, :, cells]
            present = ~np.isnan(members)
            n_present = np.count_nonzero(present, axis=0)
            with np.errstate(
                invalid="ignore"
            ):  # 0 / 0 is NaN where no member is present
                mean = members.sum(axis=0, dtype=np.float64, where=present) / n_present
                variance = (
                    np.square(members - mean).sum(axis=0, where=present) / n_present
                )
            block = np.stack([mean, np.sqrt(variance)])
            block[:, n_present < minimum_members(n_members)] = np.nan
            statistics[:, lead, cells] = block

    return statistics.reshape(len(STATISTICS), n_leads, *cells_shape)
