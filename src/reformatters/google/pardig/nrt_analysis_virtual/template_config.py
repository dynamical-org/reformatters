from typing import ClassVar

import pandas as pd
from pydantic import computed_field

from reformatters.common.config_models import DatasetAttributes
from reformatters.common.types import Timestamp
from reformatters.google.pardig.template_config import (
    GRID_SHAPE,
    PardigVirtualTemplateConfig,
    pardig_attribution,
)


class GooglePardigNrtAnalysisVirtualTemplateConfig(PardigVirtualTemplateConfig):
    append_dim_start: Timestamp = pd.Timestamp("2026-01-01T00:00:00Z").tz_convert(None)
    source_chunks: ClassVar[tuple[int, int, int]] = (1, *GRID_SHAPE)

    @computed_field
    @property
    def dataset_attributes(self) -> DatasetAttributes:
        return DatasetAttributes(
            dataset_id="google-pardig-nrt-analysis-virtual",
            dataset_version="0.1.0",
            name="Google PARDIG-NRT analysis, virtual",
            description=(
                "Global 15-minute precipitation estimates from the experimental "
                "PARDIG Near-Real-Time analysis by Google DeepMind and Google Research."
            ),
            attribution=pardig_attribution("NRT"),
            license="CC-BY-4.0",
            spatial_domain="Global",
            spatial_resolution="0.1 degrees (~10km)",
            time_domain="2026-01-01 00:00:00 UTC to Present",
            time_resolution="15 minutes",
        )
