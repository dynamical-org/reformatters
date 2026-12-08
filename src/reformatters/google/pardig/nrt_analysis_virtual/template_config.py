from typing import ClassVar

import numpy as np
import pandas as pd
from pydantic import computed_field

from reformatters.common.config_models import DatasetAttributes
from reformatters.common.types import Timestamp
from reformatters.google.pardig.virtual_template_config import (
    PardigVirtualTemplateConfig,
    pardig_attribution,
)

_NRT_CATALOG = "https://developers.google.com/earth-engine/datasets/catalog/projects_gcp-public-data-weathernext_assets_PARDIG_1_NRT"


class GooglePardigNrtAnalysisVirtualTemplateConfig(PardigVirtualTemplateConfig):
    append_dim_start: Timestamp = pd.Timestamp("2026-01-01T00:00:00Z").tz_convert(None)
    source_chunks: ClassVar[tuple[int, int, int]] = (1, 1801, 3600)

    def longitudes(self) -> np.ndarray:
        return np.arange(self.source_chunks[2]) * 0.1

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
            attribution=pardig_attribution("NRT", _NRT_CATALOG),
            license="CC-BY-4.0",
            spatial_domain="Global",
            spatial_resolution="0.1 degrees (~10km)",
            time_domain="2026-01-01 00:00:00 UTC to present",
            time_resolution="15 minutes",
        )
