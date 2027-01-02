from collections.abc import Sequence
from datetime import timedelta

from reformatters.common import validation
from reformatters.common.dynamical_dataset import DynamicalDataset
from reformatters.common.kubernetes import CronJob, ReformatCronJob
from reformatters.ecmwf.ecmwf_config_models import EcmwfDataVar

from .region_job import (
    EcmwfIfsEnsForecast15Day025DegreeStatisticsRegionJob,
    MemberShardCoord,
)
from .template_config import EcmwfIfsEnsForecast15Day025DegreeStatisticsTemplateConfig


class EcmwfIfsEnsForecast15Day025DegreeStatisticsDataset(
    DynamicalDataset[EcmwfDataVar, MemberShardCoord]
):
    template_config: EcmwfIfsEnsForecast15Day025DegreeStatisticsTemplateConfig = (
        EcmwfIfsEnsForecast15Day025DegreeStatisticsTemplateConfig()
    )
    region_job_class: type[EcmwfIfsEnsForecast15Day025DegreeStatisticsRegionJob] = (
        EcmwfIfsEnsForecast15Day025DegreeStatisticsRegionJob
    )

    def operational_kubernetes_resources(self, image_tag: str) -> Sequence[CronJob]:
        workers = 2 * self.num_variable_groups()
        return [
            ReformatCronJob(
                name="ecmwf-ifs-ens-forecast-15-day-0-25-stats-update",
                schedule="50 8 * * *",
                suspend=True,
                concurrency_policy="Allow",
                pod_active_deadline=timedelta(hours=6),
                active_deadline=timedelta(hours=6),
                image=image_tag,
                dataset_id=self.dataset_id,
                cpu="3",
                memory="10G",
                shared_memory="1G",
                ephemeral_storage="20G",
                secret_names=self.store_factory.k8s_secret_names(),
                workers_total=workers,
                parallelism=workers,
            )
        ]

    def validators(self) -> Sequence[validation.Validator]:
        return (
            validation.CheckCurrentData(max_delay=timedelta(hours=8, minutes=50)),
            validation.CheckRecentNans(append_dim_window=2),
        )
