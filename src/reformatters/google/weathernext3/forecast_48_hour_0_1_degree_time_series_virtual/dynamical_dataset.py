from collections.abc import Sequence
from datetime import timedelta

from pydantic import Field

from reformatters.common import validation
from reformatters.common.dynamical_dataset import DynamicalDataset
from reformatters.common.kubernetes import CronJob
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
    icechunk_virtual_config: IcechunkVirtualConfig = Field(
        default_factory=lambda: IcechunkVirtualConfig(
            containers=weathernext_virtual_chunk_containers(),
            manifest_split=manifest_append_dim_split(
                split_size=MANIFEST_INIT_SPLIT, dim="init_time"
            ),
        )
    )

    def operational_kubernetes_resources(self, image_tag: str) -> Sequence[CronJob]:  # noqa: ARG002
        return []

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
                sampled_inner_tiles=3,
                max_workers=2,
                allow_all_nan_vars=("sea_surface_temperature",),
            ),
        )
