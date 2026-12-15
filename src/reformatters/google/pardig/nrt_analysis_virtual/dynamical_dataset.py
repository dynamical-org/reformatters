from collections.abc import Sequence
from datetime import timedelta
from typing import ClassVar

import icechunk
from pydantic import Field

from reformatters.common import validation
from reformatters.common.config_models import BaseInternalAttrs, DataVar
from reformatters.common.dynamical_dataset import DynamicalDataset
from reformatters.common.kubernetes import CronJob, ReformatCronJob
from reformatters.common.materialized_update_trigger import MaterializedUpdateTrigger
from reformatters.common.storage import IcechunkVirtualConfig, manifest_append_dim_split
from reformatters.google.pardig.nrt_analysis.dynamical_dataset import (
    NRT_ANALYSIS_UPDATE_TRIGGER,
)
from reformatters.google.pardig.nrt_source import (
    GooglePardigNrtSourceFileCoord,
)

from .region_job import GCS_LOCATION_PREFIX, GooglePardigNrtAnalysisVirtualRegionJob
from .template_config import GooglePardigNrtAnalysisVirtualTemplateConfig


class GooglePardigNrtAnalysisVirtualDataset(
    DynamicalDataset[DataVar[BaseInternalAttrs], GooglePardigNrtSourceFileCoord]
):
    template_config: GooglePardigNrtAnalysisVirtualTemplateConfig = (
        GooglePardigNrtAnalysisVirtualTemplateConfig()
    )
    region_job_class: type[GooglePardigNrtAnalysisVirtualRegionJob] = (
        GooglePardigNrtAnalysisVirtualRegionJob
    )
    materialized_update_triggers: ClassVar[tuple[MaterializedUpdateTrigger, ...]] = (
        NRT_ANALYSIS_UPDATE_TRIGGER,
    )
    virtual_poll_deadline_grace: ClassVar[timedelta] = timedelta(minutes=6, seconds=46)

    icechunk_virtual_config: IcechunkVirtualConfig = Field(
        default_factory=lambda: IcechunkVirtualConfig(
            containers=(
                icechunk.VirtualChunkContainer(
                    GCS_LOCATION_PREFIX, icechunk.gcs_store()
                ),
            ),
            manifest_split=manifest_append_dim_split(split_size=25_000, dim="time"),
        )
    )

    def operational_kubernetes_resources(self, image_tag: str) -> Sequence[CronJob]:
        deadline = timedelta(hours=6, minutes=1) + self.virtual_poll_deadline_grace
        return [
            ReformatCronJob(
                name=f"{self.dataset_id}-update",
                schedule="47 5,11,17,23 * * *",
                concurrency_policy="Allow",
                active_deadline=deadline,
                pod_active_deadline=deadline,
                image=image_tag,
                dataset_id=self.dataset_id,
                cpu="1.7",
                memory="7G",
                secret_names=self.store_factory.k8s_secret_names(),
            )
        ]

    def validators(self) -> Sequence[validation.Validator]:
        return (
            validation.CheckCurrentData(max_delay=timedelta(hours=7, minutes=43)),
            validation.CheckVirtualManifestCompleteness(),
        )
