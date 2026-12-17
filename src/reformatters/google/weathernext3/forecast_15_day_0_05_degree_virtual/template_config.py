from typing import ClassVar

import pandas as pd

from reformatters.common.types import Timedelta, Timestamp
from reformatters.google.weathernext3.forecast_virtual.template_config import (
    GoogleWeathernext3ForecastVirtualTemplateConfig,
)


class GoogleWeathernext3Forecast15Day005DegreeVirtualTemplateConfig(
    GoogleWeathernext3ForecastVirtualTemplateConfig
):
    horizon_hours: ClassVar[int] = 360
    grid_degrees: ClassVar[float] = 0.05
    append_dim_start: Timestamp = pd.Timestamp("2024-01-01T00:00")
    append_dim_frequency: Timedelta = pd.Timedelta("6h")
    dataset_version_value: ClassVar[str] = "0.2.0"
    dataset_id_value: ClassVar[str] = (
        "google-weathernext3-forecast-15-day-0-05-degree-virtual"
    )
    dataset_name_value: ClassVar[str] = (
        "Google WeatherNext 3 forecast, 15 day, 0.05 degree, virtual"
    )
