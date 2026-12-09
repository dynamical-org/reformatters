from collections.abc import Sequence
from typing import Annotated, Never

import typer

from reformatters.common.config_models import BaseInternalAttrs, DataVar
from reformatters.common.dynamical_dataset import DynamicalDataset
from reformatters.common.kubernetes import CronJob, ReformatCronJob
from reformatters.common.validation import Validator
from reformatters.google.pardig.historical_source import HistoricalMapCoord
from reformatters.google.pardig.lr_archive import CheckLrArchiveCoverage
from reformatters.google.pardig.materialized_resources import (
    MATERIALIZED_WORKER_RESOURCES,
)

from .region_job import GooglePardigLrAnalysisRegionJob
from .template_config import GooglePardigLrAnalysisTemplateConfig


class GooglePardigLrAnalysisDataset(
    DynamicalDataset[DataVar[BaseInternalAttrs], HistoricalMapCoord]
):
    template_config: GooglePardigLrAnalysisTemplateConfig = (
        GooglePardigLrAnalysisTemplateConfig()
    )
    region_job_class: type[GooglePardigLrAnalysisRegionJob] = (
        GooglePardigLrAnalysisRegionJob
    )

    def operational_kubernetes_resources(self, image_tag: str) -> Sequence[CronJob]:
        # Kubernetes backfills read their resource settings from the dataset's CronJob.
        return [
            ReformatCronJob(
                name=f"{self.dataset_id}-update",
                schedule="0 0 * * *",
                suspend=True,
                image=image_tag,
                dataset_id=self.dataset_id,
                secret_names=self.store_factory.k8s_secret_names(),
                **MATERIALIZED_WORKER_RESOURCES,
            )
        ]

    def validators(self) -> Sequence[Validator]:
        return (CheckLrArchiveCoverage(),)

    def update(
        self,
        reformat_job_name: Annotated[str, typer.Argument(envvar="JOB_NAME")],  # noqa: ARG002
        *,
        worker_index: Annotated[int, typer.Argument(envvar="WORKER_INDEX")] = 0,  # noqa: ARG002
        workers_total: Annotated[int, typer.Argument(envvar="WORKERS_TOTAL")] = 1,  # noqa: ARG002
    ) -> Never:
        """PARDIG-LR is static and uses backfills."""
        raise typer.BadParameter("PARDIG-LR is a static archive. Use a backfill.")
