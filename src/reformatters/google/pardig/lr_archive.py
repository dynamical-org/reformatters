import numpy as np
import pandas as pd

from reformatters.common.config_models import DatasetAttributes
from reformatters.common.types import DatetimeLike
from reformatters.common.validation import (
    ValidationContext,
    ValidationResult,
    Validator,
)
from reformatters.google.pardig.virtual_template_config import (
    FREQUENCY,
    pardig_attribution,
)

ARCHIVE_START = pd.Timestamp("1999-01-01T00:00:00Z")
ARCHIVE_END = pd.Timestamp("2024-01-01T00:00:00Z")
SOURCE_CHUNKS = (4, 1801, 3600)
SOURCE_CHUNK_PERIOD = FREQUENCY * SOURCE_CHUNKS[0]
SOURCE_BUCKET = "pardig_1"
SOURCE_MAP_PREFIX = "LR/zarr/1999_to_2023/predictions.zarr"

_LR_CATALOG = "https://developers.google.com/earth-engine/datasets/catalog/projects_gcp-public-data-weathernext_assets_PARDIG_1_LR"

LR_DATASET_ATTRIBUTES = DatasetAttributes(
    dataset_id="google-pardig-lr-analysis",
    dataset_version="0.1.0",
    name="Google PARDIG-LR analysis",
    description=(
        "Global 15-minute precipitation estimates from the experimental "
        "PARDIG Long-Record analysis by Google DeepMind and Google Research."
    ),
    attribution=pardig_attribution("LR", _LR_CATALOG),
    license="CC-BY-4.0",
    spatial_domain="Global",
    spatial_resolution="0.1 degrees (~10km)",
    time_domain=(
        f"{ARCHIVE_START:%Y-%m-%d %H:%M:%S} UTC to "
        f"{ARCHIVE_END - FREQUENCY:%Y-%m-%d %H:%M:%S} UTC"
    ),
    time_resolution="15 minutes",
)


def lr_archive_times(end: DatetimeLike) -> pd.DatetimeIndex:
    end_utc = min(pd.to_datetime(end, utc=True), ARCHIVE_END)
    return pd.date_range(
        ARCHIVE_START.tz_localize(None),
        end_utc.tz_localize(None),
        freq=FREQUENCY,
        inclusive="left",
    )


class CheckLrArchiveCoverage(Validator):
    def check(self, context: ValidationContext) -> ValidationResult:
        expected = lr_archive_times(ARCHIVE_END)
        actual = context.ds.get_index(context.append_dim)
        if not np.array_equal(actual.to_numpy(), expected.to_numpy()):
            return ValidationResult(
                passed=False,
                message=(
                    f"Expected every 15-minute {context.append_dim} from "
                    f"{expected[0]} through {expected[-1]} ({len(expected)} positions), "
                    f"found {len(actual)} from {actual[0] if len(actual) else None} "
                    f"through {actual[-1] if len(actual) else None}"
                ),
            )
        return ValidationResult(
            passed=True, message="All PARDIG-LR archive times are present"
        )
