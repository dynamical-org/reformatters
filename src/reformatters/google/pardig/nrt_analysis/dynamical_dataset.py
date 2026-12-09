from collections.abc import Sequence
from datetime import timedelta

from reformatters.common import validation
from reformatters.common.config_models import BaseInternalAttrs, DataVar
from reformatters.common.dynamical_dataset import DynamicalDataset
from reformatters.common.kubernetes import CronJob, ReformatCronJob
from reformatters.common.materialized_update_trigger import MaterializedUpdateTrigger
from reformatters.google.pardig.materialized_resources import (
    MATERIALIZED_WORKER_RESOURCES,
)

from .region_job import GooglePardigNrtAnalysisRegionJob, NrtMaterializedSourceFileCoord
from .template_config import GooglePardigNrtAnalysisTemplateConfig

NRT_ANALYSIS_UPDATE_TRIGGER = MaterializedUpdateTrigger(
    target_cronjob="google-pardig-nrt-analysis-update"
)


class GooglePardigNrtAnalysisDataset(
    DynamicalDataset[DataVar[BaseInternalAttrs], NrtMaterializedSourceFileCoord]
):
    template_config: GooglePardigNrtAnalysisTemplateConfig = (
        GooglePardigNrtAnalysisTemplateConfig()
    )
    region_job_class: type[GooglePardigNrtAnalysisRegionJob] = (
        GooglePardigNrtAnalysisRegionJob
    )

    def operational_kubernetes_resources(self, image_tag: str) -> Sequence[CronJob]:
        return [
            ReformatCronJob(
                name=NRT_ANALYSIS_UPDATE_TRIGGER.target_cronjob,
                schedule="16 3,9,15,21 * * *",
                suspend=True,
                concurrency_policy="Allow",
                active_deadline=timedelta(hours=6),
                image=image_tag,
                dataset_id=self.dataset_id,
                secret_names=self.store_factory.k8s_secret_names(),
                **MATERIALIZED_WORKER_RESOURCES,
            )
        ]

    def validators(self) -> Sequence[validation.Validator]:
        return (
            validation.CheckCurrentData(max_delay=timedelta(hours=10, minutes=31)),
            validation.CheckRecentNans(
                max_nan_fraction=0.99, append_dim_window=96, sampled_points=4
            ),
        )
