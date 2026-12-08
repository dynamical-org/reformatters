from typing import ClassVar

import pandas as pd
from pydantic import computed_field

from reformatters.common.config_models import DatasetAttributes
from reformatters.common.pydantic import replace
from reformatters.common.types import DatetimeLike, Timestamp
from reformatters.google.pardig.lr_archive import (
    ARCHIVE_END,
    ARCHIVE_START,
    LR_DATASET_ATTRIBUTES,
    SOURCE_CHUNKS,
    lr_archive_times,
)
from reformatters.google.pardig.virtual_template_config import (
    PardigVirtualTemplateConfig,
)


class GooglePardigLrAnalysisVirtualTemplateConfig(PardigVirtualTemplateConfig):
    append_dim_start: Timestamp = ARCHIVE_START.tz_localize(None)
    source_chunks: ClassVar[tuple[int, int, int]] = SOURCE_CHUNKS
    archive_end: ClassVar[Timestamp | None] = ARCHIVE_END

    def append_dim_coordinates(self, end: DatetimeLike) -> pd.DatetimeIndex:
        return lr_archive_times(end)

    @computed_field
    @property
    def dataset_attributes(self) -> DatasetAttributes:
        return replace(
            LR_DATASET_ATTRIBUTES,
            dataset_id="google-pardig-lr-analysis-virtual",
            dataset_version="0.1.0",
            name="Google PARDIG-LR analysis, virtual",
        )
