from collections.abc import Sequence
from datetime import timedelta
from typing import override

from reformatters.common import validation
from reformatters.common.dynamical_dataset import DynamicalDataset
from reformatters.common.kubernetes import CronJob
from reformatters.ecmwf.ifs_ens.forecast_46_day_1_5_degree.config_models import (
    EcmwfIfsEns46DayDataVar,
)
from reformatters.ecmwf.ifs_ens.forecast_46_day_1_5_degree.region_job import (
    EcmwfIfsEns46DayRegionJob,
    EcmwfIfsEns46DaySourceFileCoord,
)

from .template_config import (
    EcmwfIfsEnsForecast46Day6Hourly15DegreeTemplateConfig,
)


class EcmwfIfsEnsForecast46Day6Hourly15DegreeDataset(
    DynamicalDataset[EcmwfIfsEns46DayDataVar, EcmwfIfsEns46DaySourceFileCoord]
):
    template_config: EcmwfIfsEnsForecast46Day6Hourly15DegreeTemplateConfig = (
        EcmwfIfsEnsForecast46Day6Hourly15DegreeTemplateConfig()
    )
    region_job_class: type[EcmwfIfsEns46DayRegionJob] = EcmwfIfsEns46DayRegionJob

    @override
    def operational_kubernetes_resources(self, image_tag: str) -> Sequence[CronJob]:
        return ()

    def validators(self) -> Sequence[validation.Validator]:
        return (
            validation.CheckCurrentData(max_delay=timedelta(hours=58, minutes=5)),
            validation.CheckRecentNans(append_dim_window=3),
        )
