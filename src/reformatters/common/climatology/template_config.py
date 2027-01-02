from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import xarray as xr
from pydantic import computed_field

from reformatters.common.climatology.statistics import DAYS_OF_YEAR, STATISTICS
from reformatters.common.config_models import (
    BaseInternalAttrs,
    Coordinate,
    CoordinateAttrs,
    DataVar,
    Encoding,
    StatisticsApproximate,
)
from reformatters.common.pydantic import FrozenBaseModel, replace
from reformatters.common.template_config import TemplateConfig
from reformatters.common.time_utils import whole_hours
from reformatters.common.types import (
    AppendDim,
    BaselineGroup,
    DatetimeLike,
    Group,
    Timedelta,
    Timestamp,
)


class Baseline(FrozenBaseModel):
    """Whole years of one source snapshot, and the source variables to summarize over them."""

    start_year: int
    end_year: int
    source_snapshot_id: str
    var_names: tuple[str, ...]

    @property
    def group(self) -> BaselineGroup:
        return BaselineGroup(f"{self.start_year}-{self.end_year}")


class ClimatologyInternalAttrs(BaseInternalAttrs):
    window_half_width_days: int
    # Source values above this mean the quantity does not apply, such as no cloud ceiling
    not_applicable_above: float | None = None


class ClimatologyDataVar(DataVar[ClimatologyInternalAttrs]):
    pass


class ClimatologyTemplateConfig(TemplateConfig[ClimatologyDataVar]):
    """Day of year and hour statistics of a published analysis dataset, with one
    baseline group per span of years."""

    append_dim: AppendDim = "day_of_year"
    # Required by the base class but unused: append_dim_coordinates returns fixed labels
    append_dim_start: Timestamp = pd.Timestamp(0)
    append_dim_frequency: Timedelta = pd.Timedelta(days=1)

    baselines: Sequence[Baseline]

    source_template_config: ClassVar[TemplateConfig[Any]]
    encoding: ClassVar[Encoding]

    long_tailed_vars: ClassVar[frozenset[str]]
    not_applicable_above: ClassVar[Mapping[str, float]] = {}
    # Replaces the source comment of each variable that has not applicable values
    conditional_comments: ClassVar[Mapping[str, str]] = {}
    # Follows the source comment
    additional_comments: ClassVar[Mapping[str, str]] = {}

    def append_dim_coordinates(self, end: DatetimeLike) -> pd.Index:  # noqa: ARG002
        return pd.Index(DAYS_OF_YEAR, name=self.append_dim)

    def dimension_coordinates(self) -> dict[str, Any]:
        source = self.source_template_config
        source_coords = source.dimension_coordinates()
        del source_coords[source.append_dim]
        return {
            "statistic": np.asarray(STATISTICS, dtype=object),
            "day_of_year": self.append_dim_coordinates(self.append_dim_start),
            "hour": np.arange(0, 24, whole_hours(source.append_dim_frequency)),
            **source_coords,
        }

    def derive_coordinates(
        self, ds: xr.Dataset
    ) -> dict[str, xr.DataArray | tuple[tuple[str, ...], np.ndarray[Any, Any]]]:
        count_dims = ("day_of_year", "hour")
        # NaN until a job writes them, so a metadata refresh never overwrites them
        unwritten = np.full(
            [ds.sizes[dim] for dim in count_dims], np.nan, dtype=np.float32
        )
        return {
            **self.source_template_config.derive_coordinates(ds),
            **{f"{name}_count": (count_dims, unwritten) for name in ds.data_vars},
        }

    @computed_field
    @property
    def coords(self) -> Sequence[Coordinate]:
        source = self.source_template_config
        n_hours = len(self.dimension_coordinates()["hour"])
        var_names = {name for b in self.baselines for name in b.var_names}
        return (
            Coordinate(
                name="statistic",
                encoding=Encoding(
                    dtype="object", fill_value="", chunks=len(STATISTICS), shards=None
                ),
                attrs=CoordinateAttrs(
                    long_name="Statistic of the pooled samples",
                    units="1",
                    statistics_approximate=None,
                    comment="Percentiles are linearly interpolated between samples. standard_deviation is the population standard deviation.",
                ),
            ),
            Coordinate(
                name="day_of_year",
                encoding=Encoding(
                    dtype="int16", fill_value=0, chunks=len(DAYS_OF_YEAR), shards=None
                ),
                attrs=CoordinateAttrs(
                    long_name="Day of year",
                    units="1",
                    statistics_approximate=StatisticsApproximate(min=1, max=366),
                    comment="Ordinal day within the calendar year, so days after February are numbered one higher in leap years. Day 366 repeats day 365.",
                ),
            ),
            Coordinate(
                name="hour",
                encoding=Encoding(
                    dtype="int16", fill_value=-1, chunks=n_hours, shards=None
                ),
                attrs=CoordinateAttrs(
                    long_name="Hour of day (UTC)",
                    units="hour",
                    statistics_approximate=StatisticsApproximate(min=0, max=23),
                ),
            ),
            *(coord for coord in source.coords if coord.name != source.append_dim),
            *(
                Coordinate(
                    name=f"{var.name}_count",
                    encoding=Encoding(
                        dtype="float32",
                        fill_value=np.nan,
                        chunks=(len(DAYS_OF_YEAR), n_hours),
                        shards=None,
                    ),
                    attrs=CoordinateAttrs(
                        long_name=f"Number of times pooled for {var.name}",
                        # A cell of a conditional variable can have fewer observations
                        standard_name=(
                            None
                            if var.name in self.conditional_comments
                            else "number_of_observations"
                        ),
                        units="1",
                        statistics_approximate=None,
                    ),
                )
                for var in source.data_vars
                if var.name in var_names
            ),
        )

    @computed_field
    @property
    def data_vars(self) -> Sequence[ClimatologyDataVar]:
        source_vars = {var.name: var for var in self.source_template_config.data_vars}
        return [
            self._climatology_var(source_vars[name], baseline.group)
            for baseline in self.baselines
            for name in baseline.var_names
        ]

    def _climatology_var(
        self, source_var: DataVar[BaseInternalAttrs], group: BaselineGroup
    ) -> ClimatologyDataVar:
        name = source_var.name
        window_half_width_days = 14 if name in self.long_tailed_vars else 7
        internal_attrs = ClimatologyInternalAttrs(
            keep_mantissa_bits=source_var.internal_attrs.keep_mantissa_bits,
            source_fill_value=source_var.internal_attrs.source_fill_value,
            window_half_width_days=window_half_width_days,
            not_applicable_above=self.not_applicable_above.get(name),
        )
        is_conditional = name in self.conditional_comments
        assert is_conditional == (
            internal_attrs.source_fill_value is not None
            or internal_attrs.not_applicable_above is not None
        ), f"{name} needs a conditional comment only if it has not applicable values"

        source_comment = self.conditional_comments.get(name, source_var.attrs.comment)
        comment = [
            source_comment and f"{source_comment.removesuffix('.')}.",
            self.additional_comments.get(name),
            f"Statistics pool the source values at the same hour within {window_half_width_days} days of each day of year, across all baseline years. {name}_count is the number of times pooled.",
        ]
        flag_values = source_var.attrs.flag_values
        if flag_values is not None:
            assert flag_values == (0, 1), f"{name} statistics need 0 and 1 flags"
            comment.append(
                "The mean is the fraction of pooled times that are 1. Percentiles are 0 or 1, or in between where interpolated from one of each."
            )
        if is_conditional:
            comment.append(
                "The times that apply to a cell number at most the count, vary across the grid and can be few. NaN where there are none."
            )
        return ClimatologyDataVar(
            name=name,
            group=group,
            encoding=self.encoding,
            attrs=replace(
                source_var.attrs,
                comment=" ".join(filter(None, comment)),
                ancillary_variables=f"{name}_count",
                # Statistics of 0 and 1 flags can be fractions, which these would mislabel
                flag_values=None,
                flag_meanings=None,
            ),
            internal_attrs=internal_attrs,
        )

    def _build_node_dataset(self, group: Group, coords: dict[str, Any]) -> xr.Dataset:
        ds = super()._build_node_dataset(group, coords)
        for baseline in self.baselines:
            if baseline.group == group:
                return ds.assign_attrs(
                    baseline_start_year=baseline.start_year,
                    baseline_end_year=baseline.end_year,
                    source_dataset_id=self.source_template_config.dataset_id,
                    source_snapshot_id=baseline.source_snapshot_id,
                )
        return ds
