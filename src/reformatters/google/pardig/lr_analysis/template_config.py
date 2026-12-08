from typing import ClassVar

import pandas as pd
from pydantic import computed_field

from reformatters.common.config_models import DatasetAttributes
from reformatters.common.types import DatetimeLike, Timestamp
from reformatters.google.pardig.lr_archive import (
    ARCHIVE_END,
    ARCHIVE_START,
    LR_DATASET_ATTRIBUTES,
    lr_archive_times,
)
from reformatters.google.pardig.template_config import (
    PardigMaterializedTemplateConfig,
)


class GooglePardigLrAnalysisTemplateConfig(PardigMaterializedTemplateConfig):
    append_dim_start: Timestamp = ARCHIVE_START.tz_localize(None)
    archive_end: ClassVar[Timestamp | None] = ARCHIVE_END

    def append_dim_coordinates(self, end: DatetimeLike) -> pd.DatetimeIndex:
        return lr_archive_times(end)

    @computed_field
    @property
    def dataset_attributes(self) -> DatasetAttributes:
        return LR_DATASET_ATTRIBUTES
