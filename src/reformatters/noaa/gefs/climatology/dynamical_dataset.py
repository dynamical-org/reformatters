from collections.abc import Sequence
from datetime import timedelta

from reformatters.common import validation
from reformatters.common.climatology.region_job import ClimatologySourceFileCoord
from reformatters.common.climatology.template_config import ClimatologyDataVar
from reformatters.common.dynamical_dataset import DynamicalDataset
from reformatters.common.kubernetes import BackfillCronJob, CronJob

from .region_job import NoaaGefsClimatologyRegionJob
from .template_config import NoaaGefsClimatologyTemplateConfig


class NoaaGefsClimatologyDataset(
    DynamicalDataset[ClimatologyDataVar, ClimatologySourceFileCoord]
):
    template_config: NoaaGefsClimatologyTemplateConfig = (
        NoaaGefsClimatologyTemplateConfig()
    )
    region_job_class: type[NoaaGefsClimatologyRegionJob] = NoaaGefsClimatologyRegionJob

    def operational_kubernetes_resources(self, image_tag: str) -> Sequence[CronJob]:
        return [
            BackfillCronJob(
                name=f"{self.dataset_id}-backfill",
                image=image_tag,
                dataset_id=self.dataset_id,
                pod_active_deadline=timedelta(hours=2),
                cpu="3.5",
                memory="14G",
                shared_memory="2G",
                ephemeral_storage="20G",
                secret_names=self.store_factory.k8s_secret_names(),
            )
        ]

    def validators(self) -> Sequence[validation.Validator]:
        return (
            validation.CheckRecentNans(
                # A job writes every day of year of its tile at once
                append_dim_window=4,
                exclude_vars=[
                    var.path
                    for var in self.template_config.data_vars
                    if var.internal_attrs.not_applicable_above is not None
                ],
            ),
        )
