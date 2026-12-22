from collections.abc import Sequence
from typing import ClassVar

from pydantic import computed_field

from reformatters.common.config_models import DataVarAttrs
from reformatters.noaa.mrms.conus_analysis_2_minute_virtual.template_config import (
    MrmsGridResolution,
    MrmsVirtualDataVar,
    NoaaMrmsConusAnalysis2MinuteVirtualTemplateConfig,
)

_NO_COVERAGE = "Zero also means no radar coverage."


class Grid005TemplateConfig(NoaaMrmsConusAnalysis2MinuteVirtualTemplateConfig):
    grid_spacing: ClassVar[float] = 0.005
    grid_shape: ClassVar[tuple[int, int]] = (7000, 14000)
    grid_resolution: ClassVar[MrmsGridResolution] = "0.005 degrees (~500m)"

    @computed_field
    @property
    def data_vars(self) -> Sequence[MrmsVirtualDataVar]:
        variables = []
        for lower, upper, track_layer in ((0, 2, ""), (3, 6, "ML")):
            layer = f"{lower}-{upper} km above ground"
            suffix = f"{lower * 1000}_{upper * 1000}m"
            shear = f"MergedAzShear_{lower}-{upper}kmAGL"
            variables.append(
                self.product_var(
                    f"azimuthal_shear_{suffix}",
                    f"{shear}_00.50",
                    DataVarAttrs(
                        short_name=shear,
                        long_name=f"Azimuthal shear at {layer}",
                        units="s-1",
                        step_type="instant",
                        comment=_NO_COVERAGE,
                    ),
                    scale=1000,
                )
            )
            for minutes in (30, 60):
                track = f"RotationTrack{track_layer}{minutes}min"
                variables.append(
                    self.product_var(
                        f"rotation_track_{suffix}_{minutes}min",
                        f"{track}_00.50",
                        DataVarAttrs(
                            short_name=track,
                            long_name=f"Maximum {minutes}-minute azimuthal shear at {layer}",
                            units="s-1",
                            step_type="max",
                            comment=f"Maximum azimuthal shear over the trailing {minutes} minutes. {_NO_COVERAGE}",
                        ),
                        scale=1000,
                    )
                )
        return variables
