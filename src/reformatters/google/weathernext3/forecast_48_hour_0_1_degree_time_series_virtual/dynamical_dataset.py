from collections.abc import Sequence
from datetime import timedelta
from typing import ClassVar

from pydantic import Field

from reformatters.common import validation
from reformatters.common.dynamical_dataset import DynamicalDataset
from reformatters.common.kubernetes import CronJob, ReformatCronJob
from reformatters.common.storage import IcechunkVirtualConfig, manifest_append_dim_split
from reformatters.google.weathernext3.forecast_virtual.template_config import (
    GoogleWeathernext3DataVar,
)
from reformatters.google.weathernext_virtual.listing import (
    weathernext_virtual_chunk_containers,
)

from .region_job import (
    MANIFEST_INIT_SPLIT,
    GoogleWeathernext3TimeSeriesRegionJob,
    GoogleWeathernext3TimeSeriesSourceFileCoord,
)
from .template_config import (
    GoogleWeathernext3Forecast48Hour01DegreeTimeSeriesVirtualTemplateConfig,
)


class GoogleWeathernext3Forecast48Hour01DegreeTimeSeriesVirtualDataset(
    DynamicalDataset[
        GoogleWeathernext3DataVar, GoogleWeathernext3TimeSeriesSourceFileCoord
    ]
):
    template_config: GoogleWeathernext3Forecast48Hour01DegreeTimeSeriesVirtualTemplateConfig = GoogleWeathernext3Forecast48Hour01DegreeTimeSeriesVirtualTemplateConfig()
    region_job_class: type[GoogleWeathernext3TimeSeriesRegionJob] = (
        GoogleWeathernext3TimeSeriesRegionJob
    )
    virtual_poll_deadline_grace: ClassVar[timedelta] = timedelta(minutes=5, seconds=30)
    icechunk_virtual_config: IcechunkVirtualConfig = Field(
        default_factory=lambda: IcechunkVirtualConfig(
            containers=weathernext_virtual_chunk_containers(),
            manifest_split=manifest_append_dim_split(
                split_size=MANIFEST_INIT_SPLIT, dim="init_time"
            ),
        )
    )

    def operational_kubernetes_resources(self, image_tag: str) -> Sequence[CronJob]:
        deadline = (
            timedelta(hours=1, minutes=1, seconds=16) + self.virtual_poll_deadline_grace
        )
        return [
            ReformatCronJob(
                name="google-wn3-48h-0-1-degree-update",
                schedule="17 * * * *",
                concurrency_policy="Allow",
                pod_active_deadline=deadline,
                active_deadline=deadline,
                image=image_tag,
                dataset_id=self.dataset_id,
                cpu="1.7",
                memory="7G",
                secret_names=self.store_factory.k8s_secret_names(),
                suspend=False,
            ),
        ]

    def validators(self) -> Sequence[validation.Validator]:
        return (
            validation.CheckCurrentData(max_delay=timedelta(hours=9)),
            validation.CheckVirtualManifestCompleteness(
                min_present_fraction=(0.0, 0.0, 1.0)
            ),
            validation.CheckVirtualCellCompleteness(),
            validation.CheckVirtualDecodeHealth(
                positions="all",
                max_positions=2,
                sampled_leads=1,
                sampled_inner_chunks=3,
            ),
        )
