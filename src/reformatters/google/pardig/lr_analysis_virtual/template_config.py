from typing import ClassVar

import pandas as pd
from pydantic import computed_field

from reformatters.common.config_models import DatasetAttributes
from reformatters.common.types import DatetimeLike, Timestamp
from reformatters.google.pardig.virtual_template_config import (
    FREQUENCY,
    PardigVirtualTemplateConfig,
    pardig_attribution,
)

ARCHIVE_START = pd.Timestamp("1999-01-01T00:00:00Z")
ARCHIVE_END = pd.Timestamp("2024-01-01T00:00:00Z")
SOURCE_CHUNKS = (4, 1801, 3600)
SOURCE_CHUNK_PERIOD = FREQUENCY * SOURCE_CHUNKS[0]

_LR_CATALOG = "https://developers.google.com/earth-engine/datasets/catalog/projects_gcp-public-data-weathernext_assets_PARDIG_1_LR"


class GooglePardigLrAnalysisVirtualTemplateConfig(PardigVirtualTemplateConfig):
    append_dim_start: Timestamp = ARCHIVE_START.tz_localize(None)
    source_chunks: ClassVar[tuple[int, int, int]] = SOURCE_CHUNKS
    archive_end: ClassVar[Timestamp | None] = ARCHIVE_END

    def append_dim_coordinates(self, end: DatetimeLike) -> pd.DatetimeIndex:
        end_utc = min(pd.to_datetime(end, utc=True), ARCHIVE_END)
        return super().append_dim_coordinates(end_utc.tz_localize(None))

    @computed_field
    @property
    def dataset_attributes(self) -> DatasetAttributes:
        return DatasetAttributes(
            dataset_id="google-pardig-lr-analysis-virtual",
            dataset_version="0.1.0",
            name="Google PARDIG-LR analysis, virtual",
            description=(
                "Global 15-minute precipitation estimates from the experimental "
                "PARDIG Long-Record analysis by Google DeepMind and Google Research."
            ),
            attribution=pardig_attribution("LR", _LR_CATALOG),
            license="CC-BY-4.0",
            spatial_domain="Global",
            spatial_resolution="0.1 degrees (~10km)",
            time_domain="1999-01-01 00:00:00 UTC to 2023-12-31 23:45:00 UTC",
            time_resolution="15 minutes",
        )
