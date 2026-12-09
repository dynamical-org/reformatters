from pydantic import computed_field

from reformatters.common.config_models import DatasetAttributes
from reformatters.common.types import Timestamp
from reformatters.google.pardig.nrt_source import HISTORICAL_START
from reformatters.google.pardig.template_config import (
    PardigMaterializedTemplateConfig,
    pardig_attribution,
)


class GooglePardigNrtAnalysisTemplateConfig(PardigMaterializedTemplateConfig):
    append_dim_start: Timestamp = HISTORICAL_START.tz_convert(None)

    @computed_field
    @property
    def dataset_attributes(self) -> DatasetAttributes:
        return DatasetAttributes(
            dataset_id="google-pardig-nrt-analysis",
            dataset_version="0.1.0",
            name="Google PARDIG-NRT analysis",
            description=(
                "Global 15-minute precipitation estimates from the experimental "
                "PARDIG Near-Real-Time analysis by Google DeepMind and Google Research."
            ),
            attribution=pardig_attribution("NRT"),
            license="CC-BY-4.0",
            spatial_domain="Global",
            spatial_resolution="0.1 degrees (~10km)",
            time_domain="2016-01-01 07:45:00 UTC to Present",
            time_resolution="15 minutes",
        )
