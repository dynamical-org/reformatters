from collections.abc import Sequence
from typing import ClassVar

from pydantic import computed_field
from zarr.codecs import BloscCodec

from reformatters.common.config_models import DatasetAttributes
from reformatters.common.pydantic import replace
from reformatters.google.weathernext3.forecast_48_hour_0_1_degree_virtual.template_config import (
    GoogleWeathernext3Forecast48Hour01DegreeVirtualTemplateConfig,
)
from reformatters.google.weathernext3.forecast_virtual.template_config import (
    GoogleWeathernext3DataVar,
)

SHARD_SHAPE = (1, 1, 48, 405, 360)
CHUNK_SHAPE = (1, 1, 48, 45, 45)


class GoogleWeathernext3Forecast48Hour01DegreeTimeSeriesVirtualTemplateConfig(
    GoogleWeathernext3Forecast48Hour01DegreeVirtualTemplateConfig
):
    dataset_id_value: ClassVar[str] = "google-weathernext3-forecast-48-hour-0-1-degree"
    dataset_version_value: ClassVar[str] = "0.1.1"
    dataset_name_value: ClassVar[str] = (
        "Google WeatherNext 3 forecast, 48 hour, 0.1 degree"
    )

    @computed_field
    @property
    def dataset_attributes(self) -> DatasetAttributes:
        attributes = super().dataset_attributes
        return replace(
            attributes,
            description=(
                f"{attributes.description} This virtual dataset references source data "
                "optimized for reading time series at a point."
            ),
        )

    @computed_field
    @property
    def data_vars(self) -> Sequence[GoogleWeathernext3DataVar]:
        compressor = BloscCodec(typesize=4, cname="zstd", shuffle="shuffle")
        return [
            replace(
                var,
                encoding=replace(
                    var.encoding,
                    chunks=CHUNK_SHAPE,
                    shards=SHARD_SHAPE,
                    compressors=[compressor.to_dict()],
                ),
            )
            for var in super().data_vars
        ]
