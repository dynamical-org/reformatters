from collections.abc import Sequence
from datetime import timedelta
from typing import Annotated, Never

import icechunk
import typer
from pydantic import Field

from reformatters.common import validation
from reformatters.common.config_models import BaseInternalAttrs, DataVar
from reformatters.common.dynamical_dataset import DynamicalDataset
from reformatters.common.kubernetes import CronJob, ReformatCronJob
from reformatters.common.storage import IcechunkVirtualConfig, manifest_append_dim_split

from .region_job import (
    LOCATION_PREFIX,
    GooglePardigLrAnalysisVirtualRegionJob,
    GooglePardigLrSourceFileCoord,
)
from .template_config import GooglePardigLrAnalysisVirtualTemplateConfig


class GooglePardigLrAnalysisVirtualDataset(
    DynamicalDataset[DataVar[BaseInternalAttrs], GooglePardigLrSourceFileCoord]
):
    template_config: GooglePardigLrAnalysisVirtualTemplateConfig = (
        GooglePardigLrAnalysisVirtualTemplateConfig()
    )
    region_job_class: type[GooglePardigLrAnalysisVirtualRegionJob] = (
        GooglePardigLrAnalysisVirtualRegionJob
    )

    icechunk_virtual_config: IcechunkVirtualConfig = Field(
        default_factory=lambda: IcechunkVirtualConfig(
            containers=(
                icechunk.VirtualChunkContainer(LOCATION_PREFIX, icechunk.http_store()),
            ),
            manifest_split=manifest_append_dim_split(split_size=25_000, dim="time"),
        )
    )

    def operational_kubernetes_resources(self, image_tag: str) -> Sequence[CronJob]:
        # Kubernetes backfills read their resource settings from the dataset's CronJob.
        return [
            ReformatCronJob(
                name=f"{self.dataset_id}-update",
                schedule="0 0 * * *",
                suspend=True,
                pod_active_deadline=timedelta(hours=6),
                image=image_tag,
                dataset_id=self.dataset_id,
                cpu="1.7",
                memory="7G",
                secret_names=self.store_factory.k8s_secret_names(),
            )
        ]

    def validators(self) -> Sequence[validation.Validator]:
        return ()

    def update(
        self,
        reformat_job_name: Annotated[str, typer.Argument(envvar="JOB_NAME")],  # noqa: ARG002
        *,
        worker_index: Annotated[int, typer.Argument(envvar="WORKER_INDEX")] = 0,  # noqa: ARG002
        workers_total: Annotated[int, typer.Argument(envvar="WORKERS_TOTAL")] = 1,  # noqa: ARG002
    ) -> Never:
        """PARDIG-LR is static and uses backfills."""
        raise typer.BadParameter("PARDIG-LR is a static archive. Use a backfill.")
