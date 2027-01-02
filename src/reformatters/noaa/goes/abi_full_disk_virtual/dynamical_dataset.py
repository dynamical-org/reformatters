from collections.abc import Sequence
from datetime import timedelta
from typing import ClassVar

import icechunk
from pydantic import Field

from reformatters.common import validation
from reformatters.common.dynamical_dataset import DynamicalDataset
from reformatters.common.kubernetes import CronJob, ReformatCronJob
from reformatters.common.storage import IcechunkVirtualConfig, manifest_append_dim_split

from .coverage import SOURCE_REGION, Coverage, bucket, satellites
from .region_job import (
    NoaaGoesAbiFullDiskVirtualRegionJob,
    NoaaGoesAbiFullDiskVirtualSourceFileCoord,
)
from .template_config import (
    NoaaGoesAbiDataVar,
    NoaaGoesAbiFullDiskVirtualTemplateConfig,
)

_TILE_SPLIT = 288
_STRIP_SPLIT = 720
_SCAN_TIME_SPLIT = 52_560


class NoaaGoesAbiFullDiskVirtualDataset(
    DynamicalDataset[NoaaGoesAbiDataVar, NoaaGoesAbiFullDiskVirtualSourceFileCoord]
):
    """Shared operation of the GOES ABI full disk virtual datasets. A dataset whose
    coverage ends is never updated after its backfill."""

    template_config: NoaaGoesAbiFullDiskVirtualTemplateConfig
    region_job_class: type[NoaaGoesAbiFullDiskVirtualRegionJob]

    update_schedule: ClassVar[str] = "1-59/10 * * * *"
    update_deadline: ClassVar[timedelta] = timedelta(minutes=13, seconds=30)
    update_cron_suspended: ClassVar[bool] = True
    max_delay: ClassVar[timedelta] = timedelta(minutes=19)
    virtual_poll_deadline_grace: ClassVar[timedelta] = timedelta(minutes=2, seconds=30)

    icechunk_virtual_config: IcechunkVirtualConfig = Field(
        default_factory=lambda data: _virtual_config(data["template_config"].coverage)
    )

    def operational_kubernetes_resources(self, image_tag: str) -> Sequence[CronJob]:
        return [
            ReformatCronJob(
                # Kubernetes CronJob names have at most 52 characters.
                name=f"{self.dataset_id.replace('abi-full-disk', 'abi-fd')}-update",
                schedule=self.update_schedule,
                concurrency_policy="Allow",
                active_deadline=self.update_deadline,
                pod_active_deadline=self.update_deadline,
                image=image_tag,
                dataset_id=self.dataset_id,
                cpu="1.7",
                memory="7G",
                secret_names=self.store_factory.k8s_secret_names(),
                workers_total=1,
                parallelism=1,
                suspend=self.update_cron_suspended or self._is_static(),
            )
        ]

    def validators(self) -> Sequence[validation.Validator]:
        integrity = (
            validation.CheckVirtualManifestCompleteness(),
            validation.CheckVirtualDecodeHealth(),
        )
        if self._is_static():
            return integrity
        return (validation.CheckCurrentData(max_delay=self.max_delay), *integrity)

    def _is_static(self) -> bool:
        return self.template_config.coverage.end is not None


def _virtual_config(coverage: Coverage) -> IcechunkVirtualConfig:
    return IcechunkVirtualConfig(
        containers=tuple(
            icechunk.VirtualChunkContainer(
                url_prefix=f"s3://{bucket(sat)}/",
                store=icechunk.s3_store(region=SOURCE_REGION, anonymous=True),
            )
            for sat in satellites(coverage.slot)
        ),
        manifest_split=manifest_append_dim_split(
            split_size={
                r"/scan_(start|end)_time$": _SCAN_TIME_SPLIT,
                None: _STRIP_SPLIT if coverage.era == "strip" else _TILE_SPLIT,
            },
            dim="time",
        ),
    )
