from collections.abc import Sequence
from datetime import timedelta
from typing import override

from reformatters.common import validation
from reformatters.common.config_models import source_fill_value_var_names
from reformatters.common.dynamical_dataset import DynamicalDataset
from reformatters.common.kubernetes import CronJob
from reformatters.ecmwf.ifs_ens.forecast_46_day_1_5_degree.config_models import (
    EcmwfIfsEns46DayDataVar,
)
from reformatters.ecmwf.ifs_ens.forecast_46_day_1_5_degree.region_job import (
    EcmwfIfsEns46DayRegionJob,
    EcmwfIfsEns46DaySourceFileCoord,
)

from .template_config import EcmwfIfsEnsForecast46Day15DegreeTemplateConfig


class EcmwfIfsEnsForecast46Day15DegreeDataset(
    DynamicalDataset[EcmwfIfsEns46DayDataVar, EcmwfIfsEns46DaySourceFileCoord]
):
    template_config: EcmwfIfsEnsForecast46Day15DegreeTemplateConfig = (
        EcmwfIfsEnsForecast46Day15DegreeTemplateConfig()
    )
    region_job_class: type[EcmwfIfsEns46DayRegionJob] = EcmwfIfsEns46DayRegionJob

    @override
    def operational_kubernetes_resources(self, image_tag: str) -> Sequence[CronJob]:
        return ()

    def validators(self) -> Sequence[validation.Validator]:
        masked_vars = (
            *source_fill_value_var_names(self.template_config.data_vars),
            "pressure_level/specific_humidity",
        )
        return (
            validation.CheckCurrentData(max_delay=timedelta(hours=58, minutes=5)),
            validation.CheckRecentNans(append_dim_window=3, exclude_vars=masked_vars),
            validation.CheckRecentNans(
                append_dim_window=3,
                include_vars=masked_vars,
                max_nan_fraction=0.9999,
                spatial_sampling="quarter",
            ),
        )
