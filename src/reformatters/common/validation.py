from __future__ import annotations

import abc
import itertools
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import timedelta
from functools import partial
from math import prod
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Literal,
    assert_never,
    cast,
)

import numpy as np
import pandas as pd
import pydantic
import sentry_sdk
import xarray as xr
import zarr
import zarr.core.sync
import zarr.storage
from icechunk import ChunkType, Session
from icechunk.store import IcechunkStore
from zarr.abc.store import Store
from zarr.core.metadata import ArrayV3Metadata

from reformatters.common import iterating
from reformatters.common.config_models import split_var_path
from reformatters.common.logging import get_logger
from reformatters.common.pydantic import FrozenBaseModel
from reformatters.common.retry import retry
from reformatters.common.types import Dim, Timestamp
from reformatters.common.zarr import chunk_key_encoder, virtual_reference_shape

if TYPE_CHECKING:
    from reformatters.common.config_models import DataVar
    from reformatters.common.region_job import CoordinateValue, SourceFileCoord
    from reformatters.common.virtual_region_job import VirtualRegionJob

log = get_logger(__name__)


SpatialSamplingStrategy = Literal["all", "quarter", "random_points"]

# Default ThreadPool size per sampling strategy. Random points are tiny so we
# can saturate S3 with many concurrent reads; "all" reads big slabs so keep
# parallelism low to bound memory; "quarter" is in between.
_DEFAULT_MAX_WORKERS: dict[SpatialSamplingStrategy, int] = {
    "random_points": 12,
    "quarter": 4,
    "all": 2,
}
_NUM_RANDOM_POINTS = 2
# The current trailing shard plus the previous one, so a check still covers an update
# that began in the previous shard and appended the first position of a new one.
_DEFAULT_APPEND_DIM_SHARDS = 2
# Validation reads one snapshot, so its cache holds no dead manifest versions. It is
# sized to keep every manifest in an update window resident: once the cache is full, a
# lookup into a manifest it does not hold downloads that manifest again.
VALIDATION_CHUNK_REF_CACHE = 50_000_000


class ValidationResult(pydantic.BaseModel):
    """Result of a validation check."""

    passed: bool
    message: str
    checked_count: int | None = (
        None  # items/references checked, when the validator tracks it
    )


class OperationalValidationError(ValueError):
    """Raised by validate_dataset when one or more checks fail."""


@dataclass(frozen=True)
class ValidationContext:
    """Everything a validator may draw on. Each validator uses the subset it needs."""

    store: zarr.storage.StoreLike
    # The store's contents as one flat Dataset covering every group
    # (see open_flattened_dataset); variables are keyed by store path.
    ds: xr.Dataset
    append_dim: str
    # The template config's append_dim_frequency; None when no template is in play.
    append_dim_frequency: pd.Timedelta | None = None
    # The template config's declared variables; empty when no template is in play
    # (offline scripts, tests). Lets a check consult config that is not written to
    # the store (has_hour_0_values, internal attrs) and validate variable names.
    data_vars: Sequence[DataVar[Any]] = ()
    # The operational-window job, present when validating a virtual dataset.
    region_job: VirtualRegionJob[Any, Any] | None = None
    # The primary store's dataset, present when `store` is a replica.
    primary_ds: xr.Dataset | None = None

    def virtual_region_job(self) -> VirtualRegionJob[Any, Any]:
        assert self.region_job is not None, (
            "this check requires a virtual dataset's operational-window region job"
        )
        job = self.region_job
        if getattr(job, "rolling_positions", None) is not None:
            assert isinstance(self.store, IcechunkStore)
            return job.for_store(self.store)
        return job

    def known_var_paths(self) -> Sequence[str]:
        """The variable paths a check's include/exclude filters are validated against:
        the template's when available (the complete catalog, even when a partially
        backfilled store carries a subset), else the opened store's."""
        if self.data_vars:
            return [var.path for var in self.data_vars]
        return [str(name) for name in self.ds.data_vars]


class Validator(FrozenBaseModel, abc.ABC):
    """One operational check: configuration (validated pydantic fields) plus logic.

    Datasets list configured instances in DynamicalDataset.validators(); validate_dataset
    runs each against a ValidationContext. Unknown field names are rejected at
    construction, so a config typo fails when the dataset module imports, not at the
    first cron fire.
    """

    model_config = pydantic.ConfigDict(frozen=True, strict=True, extra="forbid")

    # True for checks that probe a virtual dataset's manifest; validate_dataset
    # requires a region_job when any listed check sets this.
    requires_virtual_dataset: ClassVar[bool] = False

    @property
    def name(self) -> str:
        """Identifies this check in log lines, failure messages, and the Sentry
        fingerprint. Includes the variable selection so multiple instances of one
        class are distinguishable."""
        label = self.selection_label() if isinstance(self, VariableSelection) else None
        return f"{type(self).__name__}({label})" if label else type(self).__name__

    @abc.abstractmethod
    def check(self, context: ValidationContext) -> ValidationResult: ...


class VariableSelection(FrozenBaseModel):
    """include_vars/exclude_vars fields for checks that can target a variable subset.

    Variables are named by store path (`<group>/<name>`, or the bare name at the root).
    Names are validated against the known catalog — a typo raises instead of silently
    checking nothing.
    """

    include_vars: Sequence[str] | Literal["all"] = "all"
    exclude_vars: Sequence[str] = ()

    def selects(self, var_path: str) -> bool:
        return (
            self.include_vars == "all" or var_path in self.include_vars
        ) and var_path not in self.exclude_vars

    def validate_var_names(self, known_var_paths: Sequence[str]) -> None:
        named = set(self.exclude_vars)
        if self.include_vars != "all":
            named |= set(self.include_vars)
        unknown = sorted(named - set(known_var_paths))
        if unknown:
            raise ValueError(
                f"{type(self).__name__} names unknown variables {unknown}. "
                f"Known variable paths: {sorted(known_var_paths)}"
            )
        if not any(self.selects(path) for path in known_var_paths):
            raise ValueError(f"{type(self).__name__} selects no variables")

    def selection_label(self) -> str | None:
        if self.include_vars != "all":
            return f"include={self._truncate(self.include_vars)}"
        if self.exclude_vars:
            return f"exclude={self._truncate(self.exclude_vars)}"
        return None

    @staticmethod
    def _truncate(names: Sequence[str], keep: int = 3) -> str:
        if len(names) <= keep:
            return ",".join(names)
        return f"{','.join(names[:keep])},+{len(names) - keep}"


def open_flattened_dataset(
    store: zarr.storage.StoreLike, *, consolidated: bool
) -> xr.Dataset:
    """Open a store as one flat Dataset covering every data group.

    xr.open_zarr reads only the root group, so a multi-group dataset's vertical-group
    variables (e.g. ``pressure_level/temperature``) would be invisible to validators —
    silently shrinking coverage to root-only. Opening the whole DataTree and flattening
    it (iterating.flatten_groups) exposes every group var keyed by its store path; root
    vars keep their bare names. Validators key variables — and their include/exclude
    filters — by that path, which is unique across groups. A single-group store flattens
    to exactly its root dataset. Static groups are excluded.
    """
    tree = xr.open_datatree(
        store,  # ty: ignore[invalid-argument-type]
        engine="zarr",
        chunks=None,
        consolidated=consolidated,
        decode_timedelta=True,  # so lead_time selects by pd.Timedelta label
    )
    return iterating.flatten_groups(tree, include_static=False)


def validate_dataset(
    validators: Sequence[Validator],
    *,
    store: zarr.storage.StoreLike,
    append_dim: str,
    dataset_id: str,
    append_dim_frequency: pd.Timedelta | None = None,
    data_vars: Sequence[DataVar[Any]] = (),
    region_job: VirtualRegionJob[Any, Any] | None = None,
    primary_ds: xr.Dataset | None = None,
) -> None:
    """
    Validate a zarr dataset by running a series of quality checks.

    Args:
        validators: the checks to run.
        store: the zarr/icechunk store to validate.
        append_dim: the dataset's append dimension.
        dataset_id: names the dataset in the failure message and Sentry fingerprint.
        append_dim_frequency: the template config's append-dim frequency.
        data_vars: the template config's declared variables (see ValidationContext).
        region_job: the operational-window job, required when any validator sets
            requires_virtual_dataset.
        primary_ds: the primary store's dataset, when `store` is a replica.

    Raises:
        OperationalValidationError: If any validation checks fail
    """
    log.info(f"Validating {dataset_id} {store}")

    virtual_checks = [v.name for v in validators if v.requires_virtual_dataset]
    assert not virtual_checks or region_job is not None, (
        f"{virtual_checks} require a region_job but validate_dataset was called without one"
    )

    consolidated = not isinstance(store, IcechunkStore)

    failures: list[tuple[str, str]] = []
    for validator in validators:
        # A fresh open per check bounds memory: nothing one check loaded keeps the
        # next check's working set alive.
        ds = open_flattened_dataset(store, consolidated=consolidated)
        context = ValidationContext(
            store=store,
            ds=ds,
            append_dim=append_dim,
            append_dim_frequency=append_dim_frequency,
            data_vars=tuple(data_vars),
            region_job=region_job,
            primary_ds=primary_ds,
        )
        result = validator.check(context)

        if not result.passed:
            # Warn don't error; the raise below creates a single Sentry issue.
            log.warning(f"Failed {validator.name}: {result.message}")
            failures.append((validator.name, result.message))
        else:
            log.info(f"Passed {validator.name}: {result.message}")

        ds.close()
        del ds

    if failures:
        message = f"{dataset_id} validation failed:\n" + "\n".join(
            f"- {name}: {message}" for name, message in failures
        )
        # Fingerprint by (dataset_id, failed check names), not message text, so repeated
        # failures carrying different per-run details group into one Sentry issue.
        sentry_sdk.get_isolation_scope().fingerprint = [
            dataset_id,
            *[name for name, _ in failures],
        ]
        raise OperationalValidationError(message)

    log.info(f"{dataset_id} validation passed all checks")


class CheckCurrentData(Validator):
    """Fail when the append dim does not reach the newest position that is due.

    A position is due `max_delay` after its own timestamp: expected source
    availability plus ingestion time and slack. Materialized datasets also account
    for their update schedule and processing time. The append_dim_frequency grid is
    anchored to the dataset's own positions, regardless of when validation runs.
    """

    max_delay: timedelta

    def check(self, context: ValidationContext) -> ValidationResult:
        append_dim = context.append_dim
        frequency = context.append_dim_frequency
        assert frequency is not None, (
            "CheckCurrentData requires the template's append_dim_frequency on the context"
        )
        index = context.ds.get_index(append_dim)
        if len(index) == 0:
            return ValidationResult(
                passed=False, message=f"Dataset has no {append_dim} positions"
            )
        first = pd.Timestamp(index.min())
        latest = pd.Timestamp(index.max())
        # The newest grid position whose deadline has passed.
        due = (
            first
            + ((pd.Timestamp.now() - self.max_delay - first) // frequency) * frequency
        )
        if due < first:
            return ValidationResult(
                passed=True,
                message=f"No {append_dim} position is due yet (positions are due "
                f"{self.max_delay} after their timestamp)",
            )
        if latest < due:
            return ValidationResult(
                passed=False,
                message=f"Missing {append_dim}={due.isoformat()}, which was due "
                f"{self.max_delay} after its timestamp "
                f"(latest present is {latest.isoformat()})",
            )
        return ValidationResult(
            passed=True,
            message=f"{append_dim} axis reaches {due.isoformat()}, the newest position "
            f"due {self.max_delay} after its timestamp "
            f"(latest is {latest.isoformat()})",
        )


class CheckRecentNans(VariableSelection, Validator):
    """Check the NaN fraction of recent append-dim positions, each independently.

    Set at most one of `append_dim_shards` (check every position in that many newest
    output shards) and `append_dim_window` (check that many newest positions). Neither
    means two shards, which covers the boundary case where an update begins in the
    previous trailing shard and appends the first position of a new one; raise
    `append_dim_shards` for an update that deliberately re-sweeps further back.
    CheckExpectedShards proves a shard exists; only this check sees the NaNs a
    transiently failed source file left inside one.

    `max_nan_fraction` is one threshold for every checked position, or a tuple indexed
    newest-first with the last value extending through the rest of the window — the
    same shape as CheckVirtualManifestCompleteness.min_present_fraction. A leading tier
    loosens positions the source is still filling in: `(0.45, 0.0)` allows the newest
    position 45% NaN while every older one must be complete, and a leading `1.0`
    excuses the newest position entirely (whole-grid strategies skip reading it).
    For variables that fill in over several positions on different schedules, separate
    instances with different include_vars/tiers check each group against what is
    complete by then, instead of one threshold loose enough for all of them.

    Default `spatial_sampling="random_points"` reads all non-spatial dims (lead times,
    ensemble members) at `sampled_points` random spatial points per variable, chosen
    once and read across the whole window in a single pass, so each zarr chunk is
    fetched once. A point that is NaN at every checked position carries no per-position
    signal (a structural hole, e.g. an ocean or out-of-domain cell) and is excluded;
    the check fails if every sampled point is like that, so raise `sampled_points` for
    datasets with large structural-NaN regions.

    A variable the store holds no lead_time=0 value for (see `stores_hour_0_values`)
    has that slice dropped before computing the NaN fraction.
    """

    max_nan_fraction: float | tuple[float, ...] = 0.0
    append_dim_window: int | None = None
    append_dim_shards: int | None = None
    sampled_points: int = 2
    spatial_sampling: SpatialSamplingStrategy = "random_points"
    max_workers: int | None = None

    @pydantic.model_validator(mode="after")
    def _validate_thresholds(self) -> CheckRecentNans:
        tiers = self._tiers
        assert self.append_dim_window is None or self.append_dim_shards is None, (
            "append_dim_window and append_dim_shards both bound how many append-dim "
            "positions are checked; set at most one"
        )
        assert self.append_dim_window is None or self.append_dim_window >= 1, (
            "append_dim_window must be >= 1"
        )
        assert self.append_dim_shards is None or self.append_dim_shards >= 1, (
            "append_dim_shards must be >= 1"
        )
        assert self.sampled_points >= 1, "sampled_points must be >= 1"
        assert len(tiers) >= 1, "max_nan_fraction needs at least one threshold"
        assert self.append_dim_window is None or len(tiers) <= self.append_dim_window, (
            f"max_nan_fraction has {len(tiers)} tiers which must fit in "
            f"append_dim_window={self.append_dim_window}"
        )
        assert all(0.0 <= t <= 1.0 for t in tiers), (
            f"max_nan_fraction values must be within [0, 1], got {tiers}"
        )
        assert min(tiers) < 1.0, (
            "every max_nan_fraction tier is 1.0, which no NaN fraction can exceed — "
            "this check would test nothing"
        )
        return self

    @property
    def _tiers(self) -> tuple[float, ...]:
        if isinstance(self.max_nan_fraction, tuple):
            return self.max_nan_fraction
        return (self.max_nan_fraction,)

    def _resolve_window(self, ds: xr.Dataset, append_dim: str) -> int:
        if self.append_dim_window is not None:
            return self.append_dim_window
        shards = self.append_dim_shards or _DEFAULT_APPEND_DIM_SHARDS
        shard_slices = iterating.dimension_slices(ds, append_dim, "shards")
        return ds.sizes[append_dim] - shard_slices[-shards:][0].start

    def _reads(
        self, positions: int, compared: Sequence[int]
    ) -> list[tuple[slice | list[int], int]]:
        """The append-dim selections to read, each with the recency of its oldest
        position (results come back keyed by recency within the selection)."""
        if self.spatial_sampling == "random_points":
            # Points are drawn once and every position read in a single selection, so
            # each zarr chunk is fetched once no matter how deep the window.
            return [(slice(None), 0)]
        # Spatial slabs are too big to hold for a whole window, so read per position.
        return [([positions - 1 - recency], recency) for recency in compared]

    def check(self, context: ValidationContext) -> ValidationResult:
        ds = context.ds
        append_dim = context.append_dim
        self.validate_var_names(context.known_var_paths())
        # A partially backfilled store (e2e tests) may carry a subset of the template.
        var_paths = [str(name) for name in ds.data_vars if self.selects(str(name))]
        if not var_paths:
            return ValidationResult(
                passed=False,
                message="None of the selected variables are in the store",
            )
        non_float = sorted(
            var_path
            for var_path in var_paths
            if not np.issubdtype(ds[var_path].dtype, np.floating)
        )
        if non_float:
            raise ValueError(
                f"{type(self).__name__} selects {non_float}, which cannot hold NaN. "
                "Exclude them; a NaN fraction is not defined for an integer variable."
            )

        template_vars = {var.path: var for var in context.data_vars}
        skip_lead_time_0_vars = {
            var_path
            for var_path in var_paths
            if not stores_hour_0_values(template_vars.get(var_path), ds[var_path])
        }

        tiers = self._tiers
        size = ds.sizes[append_dim]
        if size < len(tiers):
            return ValidationResult(
                passed=False,
                message=(
                    f"Only {size} {append_dim} position(s), need at least "
                    f"{len(tiers)} to check the {tiers} NaN thresholds"
                ),
            )

        selected_ds = ds[var_paths]
        positions = min(self._resolve_window(selected_ds, append_dim), size)
        window_ds = selected_ds.isel({append_dim: slice(size - positions, None)})
        # A tier of 1.0 excuses a position entirely, so never read for it.
        compared = [
            recency
            for recency in range(positions)
            if tiers[min(recency, len(tiers) - 1)] < 1.0
        ]

        max_workers = self.max_workers or _DEFAULT_MAX_WORKERS[self.spatial_sampling]
        fractions: dict[str, dict[int, float]] = {}
        unmeasured: set[str] = set()
        for indexer, oldest_recency in self._reads(positions, compared):
            read_fractions, read_unmeasured = _nan_fractions_by_position(
                _apply_spatial_sampling(
                    window_ds.isel({append_dim: indexer}),
                    self.spatial_sampling,
                    num_points=self.sampled_points,
                ),
                append_dim=append_dim,
                var_paths=var_paths,
                skip_lead_time_0_vars=skip_lead_time_0_vars,
                max_workers=max_workers,
            )
            for var_path, by_recency in read_fractions.items():
                fractions.setdefault(var_path, {}).update(
                    {
                        oldest_recency + recency: fraction
                        for recency, fraction in by_recency.items()
                    }
                )
            unmeasured |= read_unmeasured

        compared_set = set(compared)
        worst_by_var = {
            var_path: max(
                (
                    fraction
                    for recency, fraction in by_recency.items()
                    if recency in compared_set
                ),
                default=float("nan"),
            )
            for var_path, by_recency in fractions.items()
        }
        worst = ", ".join(
            f"{var_path}={fraction:.6f}"
            for var_path, fraction in sorted(worst_by_var.items())
        )
        # Combine: many info records in the same second are dropped before reaching Sentry.
        log.info(
            f"NaN fractions (max over {len(compared)} compared of {positions} recent "
            f"{append_dim} positions): {worst}"
        )

        problems = []
        if len(tiers) > positions:
            problems.append(
                f"only {positions} {append_dim} position(s) available for the "
                f"{tiers} NaN thresholds"
            )
        if unmeasured:
            problems.append(
                "No values selected to compute a NaN fraction for: "
                + ", ".join(sorted(unmeasured))
            )
        for recency in compared:
            threshold = tiers[min(recency, len(tiers) - 1)]
            excessive = {
                var_path: by_recency[recency]
                for var_path, by_recency in fractions.items()
                if recency in by_recency and by_recency[recency] > threshold
            }
            if excessive:
                position = _format_coord_value(
                    window_ds[append_dim].values[positions - 1 - recency]
                )
                problems.append(
                    f"{append_dim}={position} exceeds {threshold}: "
                    + ", ".join(
                        f"{var_path}={fraction:.6f}"
                        for var_path, fraction in sorted(excessive.items())
                    )
                )

        if problems:
            return ValidationResult(
                passed=False,
                message="Excessive NaN fraction:\n"
                + "\n".join(f"- {problem}" for problem in problems),
            )
        return ValidationResult(
            passed=True,
            message=f"All {len(compared)} checked {append_dim} positions (of the "
            f"{positions} most recent) have NaN fraction within {tiers}",
        )


def stores_hour_0_values(
    template_var: DataVar[Any] | None, data_array: xr.DataArray
) -> bool:
    """Whether `data_array` holds a value at lead_time=0.

    The template config is authoritative; the store's own `step_type` answers for a
    variable no template declares (an unregistered store, or a test fixture).
    """
    if template_var is not None:
        return template_var.stores_hour_0_values()
    return data_array.attrs.get("step_type", "instant") == "instant"


def _spatial_dims(ds: xr.Dataset) -> tuple[str] | tuple[str, str]:
    if "latitude" in ds.dims and "longitude" in ds.dims:
        return "longitude", "latitude"
    if "x" in ds.dims and "y" in ds.dims:
        return "x", "y"
    if "cell" in ds.dims:
        return ("cell",)
    raise ValueError("Can't infer spatial dimensions from dataset")


def _apply_spatial_sampling(
    ds: xr.Dataset,
    sampling_strategy: SpatialSamplingStrategy,
    num_points: int = _NUM_RANDOM_POINTS,
) -> xr.Dataset:
    rng = np.random.default_rng()

    if sampling_strategy == "all":
        return ds

    spatial_dims = _spatial_dims(ds)
    if len(spatial_dims) == 1:
        (dim,) = spatial_dims
        size = ds.sizes[dim]
        if sampling_strategy == "quarter":
            window_size = max(1, size // 4)
            start = int(rng.integers(0, size - window_size + 1))
            return ds.isel({dim: slice(start, start + window_size)})
        if sampling_strategy == "random_points":
            indices = rng.integers(0, size, size=num_points)
            return ds.isel({dim: xr.DataArray(indices, dims="point")})
        assert_never(sampling_strategy)

    x_dim, y_dim = spatial_dims
    x_size = ds.sizes[x_dim]
    y_size = ds.sizes[y_dim]

    if sampling_strategy == "quarter":
        x_slice = (
            slice(0, x_size // 2)
            if rng.integers(0, 2) == 0
            else slice(x_size // 2, x_size)
        )
        y_slice = (
            slice(0, y_size // 2)
            if rng.integers(0, 2) == 0
            else slice(y_size // 2, y_size)
        )
        return ds.isel({x_dim: x_slice, y_dim: y_slice})

    if sampling_strategy == "random_points":
        x_idxs = rng.integers(0, x_size, size=num_points)
        y_idxs = rng.integers(0, y_size, size=num_points)
        # Pair each x with each y to form N points (use a synthetic "point" dim).
        return ds.isel(
            {
                x_dim: xr.DataArray(x_idxs, dims="point"),
                y_dim: xr.DataArray(y_idxs, dims="point"),
            }
        )

    assert_never(sampling_strategy)


def _format_coord_value(value: object) -> str:
    if isinstance(value, np.datetime64):
        return pd.Timestamp(value).isoformat()
    if isinstance(value, np.timedelta64):
        return str(pd.Timedelta(value))
    if isinstance(value, float | np.floating):
        return f"{float(value):.4f}"
    return str(value)


def _summarize_coords(ds: xr.Dataset) -> str:
    parts = []
    for name in ds.coords:
        values = ds.coords[name].values.ravel()
        if values.size == 0:
            parts.append(f"{name}=<empty>")
        elif values.size == 1:
            parts.append(f"{name}={_format_coord_value(values[0])}")
        elif values.size <= 4:
            joined = ", ".join(_format_coord_value(v) for v in values)
            parts.append(f"{name}=[{joined}]")
        else:
            parts.append(
                f"{name}=[{_format_coord_value(values[0])}..{_format_coord_value(values[-1])}] (n={values.size})"
            )
    return ", ".join(parts)


def _nan_fractions_by_position(
    sample_ds: xr.Dataset,
    *,
    append_dim: str,
    var_paths: Sequence[str],
    skip_lead_time_0_vars: set[str],
    max_workers: int,
) -> tuple[dict[str, dict[int, float]], set[str]]:
    """Each variable's NaN fraction at each append-dim position of `sample_ds`.

    Fractions are keyed by recency (0 = newest). The second return value names the
    variables nothing could be measured for — an empty selection, or (for point
    sampling) every point being a structural hole.
    """
    log.info(
        f"Computing NaN fraction for {len(var_paths)} variables: {sorted(var_paths)} "
        f"over coordinates: {_summarize_coords(sample_ds)}"
    )

    fractions: dict[str, dict[int, float]] = {}
    unmeasured: set[str] = set()
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_var = {
            executor.submit(
                _var_nan_fractions,
                sample_ds,
                var_path,
                append_dim=append_dim,
                skip_lead_time_0_vars=skip_lead_time_0_vars,
            ): var_path
            for var_path in var_paths
        }
        for future in as_completed(future_to_var):
            var_path = future_to_var[future]
            by_recency = future.result()
            if by_recency is None:
                unmeasured.add(var_path)
            else:
                fractions[var_path] = by_recency

    return fractions, unmeasured


def _var_nan_fractions(
    ds: xr.Dataset,
    var_path: str,
    *,
    append_dim: str,
    skip_lead_time_0_vars: set[str],
) -> dict[int, float] | None:
    """One variable's NaN fraction per append-dim position, keyed by recency, or None
    when there is nothing to measure."""
    da = ds[var_path]
    if "lead_time" in da.dims and var_path in skip_lead_time_0_vars:
        da = da.isel(lead_time=slice(1, None))
    # An empty selection measures nothing; its mean is NaN, which is not > any
    # threshold, so measuring it would report a pass.
    if da.size == 0:
        return None
    # Deep copy after slicing to force eager load of just the needed region
    # (helps avoid memory leaks observed iterating null checks across vars).
    da = da.copy(deep=True)
    null = da.isnull()

    reduce_dims = [str(dim) for dim in null.dims if dim not in (append_dim, "point")]
    if "point" in null.dims:
        by_point = null.mean(dim=reduce_dims).transpose(append_dim, "point")
        # A point that is NaN at every position is a structural hole (ocean cell,
        # outside the domain): it carries no per-position signal, so drop it rather
        # than let it mask a real gap or fail the threshold on its own.
        has_signal = (by_point < 1.0).any(dim=append_dim).values
        if not has_signal.any():
            return None
        fractions = by_point.isel(point=np.flatnonzero(has_signal)).mean(dim="point")
    else:
        fractions = null.mean(dim=reduce_dims)

    values = [float(value) for value in np.atleast_1d(fractions.compute().values)]
    # values run oldest-first along the append dim; recency 0 is the newest.
    return dict(enumerate(reversed(values)))


class CheckReplicaMatchesPrimary(Validator):
    """Compare a replica store's data against the primary's.

    Coordinates are compared exactly; a random subset of variables is compared over
    the last append-dim chunk at a random spatial window.
    """

    def check(self, context: ValidationContext) -> ValidationResult:
        replica_ds = context.ds
        primary_ds = context.primary_ds
        assert primary_ds is not None, (
            "CheckReplicaMatchesPrimary runs on replica stores; validate_dataset "
            "was called without a primary_ds"
        )
        append_dim = context.append_dim

        rng = np.random.default_rng()
        problem_coords = []
        for coord in primary_ds.coords:
            try:
                xr.testing.assert_equal(primary_ds[coord], replica_ds[coord])
            except AssertionError as e:
                log.warning(e, exc_info=True)
                problem_coords.append(coord)
        if problem_coords:
            return ValidationResult(
                passed=False,
                message=f"Data in replica and primary stores are different for coords: {problem_coords}",
            )

        num_variables_to_check = min(5, len(primary_ds.data_vars))
        data_var_names = [str(k) for k in primary_ds.data_vars]
        variables_to_check = rng.choice(
            data_var_names, num_variables_to_check, replace=False
        )

        last_chunk = iterating.dimension_slices(primary_ds, append_dim, "chunks")[-1]
        problem_vars = []

        window_size = 100

        for var in variables_to_check:
            # Create random slices of `window_size` along non-append dimensions
            non_append_dim_slices = {
                dim_name: slice(
                    *(
                        start := int(
                            rng.integers(0, max(1, dim_size - window_size - 1))
                        ),
                        start + window_size,
                    )
                )
                for dim_name, dim_size in replica_ds[var].sizes.items()
                if dim_name != append_dim
            }

            # We create deep copies here to avoid sharing memory with the original dataset
            replica_ds_last_chunk = (
                replica_ds[var]
                .isel({append_dim: last_chunk, **non_append_dim_slices})
                .copy(deep=True)
            )
            primary_ds_last_chunk = (
                primary_ds[var]
                .isel({append_dim: last_chunk, **non_append_dim_slices})
                .copy(deep=True)
            )

            try:
                log.info(f"Comparing {var} in replica and primary stores")
                xr.testing.assert_equal(replica_ds_last_chunk, primary_ds_last_chunk)
            except AssertionError as e:
                log.warning(e, exc_info=True)
                problem_vars.append(str(var))

            replica_ds_last_chunk.close()
            primary_ds_last_chunk.close()
            del replica_ds_last_chunk
            del primary_ds_last_chunk

        if problem_vars:
            return ValidationResult(
                passed=False,
                message=f"Data in replica and primary stores are different for at least the following vars: {problem_vars}",
            )
        return ValidationResult(
            passed=True,
            message="Data in tested subset of replica and primary stores is the same",
        )


class CheckExpectedShards(Validator):
    """Check that every shard the store's metadata declares is present.

    The write path passes write_empty_chunks=True, so even an all-fill shard is
    written and a missing shard always means a failed write.
    """

    def check(self, context: ValidationContext) -> ValidationResult:
        store = context.store
        ds = context.ds
        assert isinstance(store, Store), (
            f"CheckExpectedShards lists store keys, which requires a zarr Store, got {type(store)}"
        )
        log.info(f"Checking for expected shards in {store}")

        problem_vars = []
        var_missing_shard_indexes = {}

        for var in map(str, ds.data_vars):  # our keys are strs, xr types as Hashable
            shard_counts_per_dim = [
                len(iterating.chunk_slices(size, shard_size))
                for size, shard_size in zip(
                    ds[var].shape, ds[var].encoding["shards"], strict=True
                )
            ]
            ranges = [range(shard_count) for shard_count in shard_counts_per_dim]
            array, actual_var_keys = retry(
                partial(_open_array_and_list_keys, store, var),
                max_attempts=3,
            )
            encode_key = chunk_key_encoder(array)
            expected_shard_keys = {
                encode_key(index): "/".join(map(str, index))
                for index in itertools.product(*ranges)
            }

            # During operational updates we trim down the dataset to only include
            # data that was fully processed. This means there may be some extra shards present
            # in the store, but the metadata has been trimmed such that they are not exposed.
            # As such, we don't expect these two sets to necessarily be equal, but we do expect
            # that expected_shard_keys should be a proper subset of actual_var_keys.
            missing_shard_indexes = {
                shard_index
                for key, shard_index in expected_shard_keys.items()
                if key not in actual_var_keys
            }
            if len(missing_shard_indexes) > 0:
                problem_vars.append(var)
                var_missing_shard_indexes[var] = sorted(missing_shard_indexes)

        if len(problem_vars) > 0:
            summary = ", ".join(
                f"{var} ({len(var_missing_shard_indexes[var])} missing)"
                for var in problem_vars
            )
            shard_lists = [var_missing_shard_indexes[var] for var in problem_vars]
            if len(problem_vars) > 1 and all(
                s == shard_lists[0] for s in shard_lists[1:]
            ):
                details = (
                    f"all missing the same shards: {_truncate_shards(shard_lists[0])}"
                )
            else:
                details = ", ".join(
                    f"{var}: {_truncate_shards(var_missing_shard_indexes[var])}"
                    for var in problem_vars
                )
            return ValidationResult(
                passed=False,
                message=f"Missing shards: {summary}. {details}",
            )

        return ValidationResult(
            passed=True,
            message="All variables have expected shards",
        )


def _truncate_shards(shards: Sequence[str], keep: int = 3) -> str:
    if len(shards) <= keep * 2:
        return f"[{', '.join(shards)}]"
    head = ", ".join(shards[:keep])
    tail = ", ".join(shards[-keep:])
    return f"[{head}, ..., {tail}]"


def _open_array_and_list_keys(store: Store, var: str) -> tuple[zarr.Array, set[str]]:
    array = zarr.open_array(store, path=var, mode="r")
    return array, zarr.core.sync.sync(_list_keys(store, var))


async def _list_keys(store: Store, prefix: str) -> set[str]:
    return {key async for key in store.list_prefix(prefix)}


class CheckVirtualManifestCompleteness(VariableSelection, Validator):
    """Assert each recent append-dim position is sufficiently present in the manifest.

    The virtual analog of CheckExpectedShards. Re-runs the region job's own
    source_file_coords + filter_already_present over its window (a handful of recent
    steps; whole-archive coverage is manifest_scan) and checks, per position, the fraction
    of expected source files present against `min_present_fraction` — indexed newest-first,
    older positions held to its last value. Regenerating the dataset's own coords excludes
    structural absences (hour-0 accumulated vars, etc.). One ref-existence probe per source
    file, no decode.

    Positions past the store's append-dim extent are skipped: the window runs ahead of what
    the source has published, and an update grows the append dim only as far as the refs it
    writes. So a wholly un-ingested recent stretch is CheckCurrentData's job, while this
    check covers interior gaps.

      (1.0,)      every append-dim position whole (default).
      (0.5, 1.0)  the newest may be half-ingested (e.g. GEFS 35-day's slow long lead
                  times); older append-dim positions whole.
      (0.0, 1.0)  the newest is excused entirely; every older position whole.

    With `source_has_permanent_gaps`, expected files are those already in the manifest
    or reported as published by the region job's discovery. The same tiers apply,
    and a position with no expected files passes.

    `include_vars` / `exclude_vars` narrow the check to the source files carrying those
    variables — a file is expected when it carries any of them — so variables publishing
    on different schedules can be checked separately, each held to a whole 1.0 from the
    position where its own files are expected. The split must fall on source-file
    boundaries (asserted): presence is probed through each file's representative
    variable, so a file carrying both checked and unchecked variables could pass on a
    variable this instance does not cover.
    """

    min_present_fraction: tuple[float, ...] = (1.0,)
    source_has_permanent_gaps: bool = False

    requires_virtual_dataset: ClassVar[bool] = True

    @pydantic.model_validator(mode="after")
    def _validate_thresholds(self) -> CheckVirtualManifestCompleteness:
        assert self.min_present_fraction, "min_present_fraction must be non-empty"
        assert self.min_present_fraction[-1] == 1.0, (
            "the last min_present_fraction tier holds for every older append-dim "
            "position, so it must be 1.0; loosen only the leading tiers, which cover "
            f"positions the source may still be filling in (got {self.min_present_fraction})"
        )
        return self

    def check(self, context: ValidationContext) -> ValidationResult:
        region_job = context.virtual_region_job()
        store = context.store
        assert isinstance(store, IcechunkStore)
        append_dim = region_job.append_dim
        self.validate_var_names([var.path for var in region_job.data_vars])

        ingested_through = context.ds.get_index(append_dim).max()
        candidates = [
            coord
            for coord in region_job.source_file_coords()
            if coord.out_loc()[append_dim] <= ingested_through
            and self._carries_selected_var(coord, region_job)
        ]
        expected_per_position = Counter(c.out_loc()[append_dim] for c in candidates)
        positions = sorted(expected_per_position, reverse=True)  # newest first
        if len(positions) < len(self.min_present_fraction):
            return ValidationResult(
                passed=False,
                message=(
                    f"Only {len(positions)} ingested {append_dim} position(s) in the "
                    f"validation window, need at least {len(self.min_present_fraction)} "
                    f"to check the {self.min_present_fraction} completeness thresholds"
                ),
            )

        missing = region_job.filter_already_present(candidates, store)
        missing_per_position = Counter(c.out_loc()[append_dim] for c in missing)
        present_per_position = expected_per_position - missing_per_position
        if self.source_has_permanent_gaps and missing:
            awaited_per_position = Counter(
                c.out_loc()[append_dim]
                for c, _ in region_job.discover_available(missing)
            )
        else:
            awaited_per_position = missing_per_position
        problems = []
        for recency, position in enumerate(positions):
            required = self.min_present_fraction[
                min(recency, len(self.min_present_fraction) - 1)
            ]
            present = present_per_position[position]
            expected = present + awaited_per_position[position]
            if expected and present / expected < required:
                problems.append(
                    f"{append_dim}={position}: {present}/{expected} present "
                    f"({present / expected:.1%} < required {required:.0%})"
                )
        if problems:
            return ValidationResult(
                passed=False,
                message="Incomplete manifest:\n"
                + "\n".join(f"- {p}" for p in problems),
            )
        return ValidationResult(
            passed=True,
            message=(
                f"All {len(positions)} ingested {append_dim} positions (through "
                f"{ingested_through}) meet completeness thresholds "
                f"{self.min_present_fraction}"
            ),
        )

    def _carries_selected_var(
        self, coord: SourceFileCoord, region_job: VirtualRegionJob[Any, Any]
    ) -> bool:
        if self.include_vars == "all" and not self.exclude_vars:
            return True
        file_vars = getattr(coord, "data_vars", None) or region_job.data_vars
        selected = [self.selects(var.path) for var in file_vars]
        assert all(selected) or not any(selected), (
            f"{coord.get_url()} carries both selected and unselected variables "
            f"({self.name}). Presence is probed through the file's representative "
            "variable, which may be one this instance does not cover, so a "
            "partially-checked file could pass while a checked variable has no "
            "references. Split checks along source-file boundaries."
        )
        return any(selected)


class AllowedMissingCells(FrozenBaseModel):
    """Cells CheckVirtualCellCompleteness accepts as missing: `var` at every append-dim
    position from `since` on, narrowed to the labels in `where` (a dim left out covers
    all its labels). An entry excuses missing cells; it never requires them to be missing.
    """

    model_config = pydantic.ConfigDict(frozen=True, strict=True, extra="forbid")

    var: str
    since: Timestamp
    reason: str
    where: Mapping[Dim, tuple[Any, ...]] = pydantic.Field(default_factory=dict)

    @pydantic.field_validator("since")
    @classmethod
    def _naive_utc(cls, since: pd.Timestamp) -> pd.Timestamp:
        assert not pd.isna(since), "since must be a timestamp"
        return since.tz_convert(None) if since.tzinfo is not None else since

    @pydantic.model_validator(mode="after")
    def _validate_fields(self) -> AllowedMissingCells:
        assert self.reason.strip(), (
            f"{self.var}: reason must say why the gap is accepted"
        )
        assert all(self.where.values()), f"{self.var}: every where dim needs labels"
        return self


class CheckVirtualCellCompleteness(Validator):
    """Assert every cell a fully ingested source file should carry has a reference.

    A source file's references commit together, so once every file sharing an out_loc
    is present a cell without a reference is a gap, not lateness. Over the region job's window (positions up to the store's extent), files are
    grouped by out_loc; a group with any file still absent is deferred to
    CheckVirtualManifestCompleteness. A file's expected cells are each variable it
    declares, at its variable_out_loc labels, across every chunk of the variable's other
    multi-chunk dims. Probes reference existence only, no decode.

    `allowed_missing` lists accepted gaps, such as a variable the source stopped
    publishing. An entry that covers checked cells which are all present is logged as
    stale but does not fail.
    """

    allowed_missing: Sequence[AllowedMissingCells] = ()
    probe_threads: int = pydantic.Field(default=2, ge=1)

    requires_virtual_dataset: ClassVar[bool] = True

    def check(self, context: ValidationContext) -> ValidationResult:
        region_job = context.virtual_region_job()
        store = context.store
        assert isinstance(store, IcechunkStore)
        append_dim = region_job.append_dim
        layouts = _ChunkLayouts(region_job.template_ds)
        self.validate_allowed_missing(
            region_job.template_ds,
            append_dim,
            [var.path for var in region_job.data_vars],
        )

        ingested_through = context.ds.get_index(append_dim).max()
        candidates = [
            coord
            for coord in region_job.source_file_coords()
            if coord.out_loc()[append_dim] <= ingested_through
        ]
        absent = {id(c) for c in region_job.filter_already_present(candidates, store)}
        groups = iterating.group_by(
            candidates, lambda c: tuple(sorted(c.out_loc().items()))
        )
        complete = [
            files for files in groups if not any(id(c) in absent for c in files)
        ]
        deferred_count = len(groups) - len(complete)

        expected = _expected_chunk_indices(
            region_job, layouts, [c for files in complete for c in files]
        )
        checked_count = 0
        missing_count = 0
        missing_rows: list[str] = []
        omitted_rows = 0
        excused_count = 0
        covered_present = Counter[int]()
        excused_by_entry = Counter[int]()
        with ThreadPoolExecutor(self.probe_threads) as pool:
            for var_path, indices in expected.items():
                is_missing = ~_chunks_referenced(
                    store.session, var_path, indices, pool, self.probe_threads
                )
                checked_count += len(indices)
                excused = np.zeros(len(indices), dtype=bool)
                for entry_i, entry in enumerate(self.allowed_missing):
                    if entry.var != var_path:
                        continue
                    covers = layouts.covers(entry, indices, append_dim)
                    covered_present[entry_i] += int((covers & ~is_missing).sum())
                    excused_by_entry[entry_i] += int((covers & is_missing).sum())
                    excused |= covers
                excused_count += int((excused & is_missing).sum())
                unexcused = indices[is_missing & ~excused]
                missing_count += len(unexcused)
                append_axis = layouts.dims(var_path).index(append_dim)
                for position in np.unique(unexcused[:, append_axis]):
                    if len(missing_rows) < 10:
                        at_position = unexcused[unexcused[:, append_axis] == position]
                        missing_rows.append(
                            layouts.describe(var_path, append_dim, at_position)
                        )
                    else:
                        omitted_rows += 1

        stale = [
            entry
            for entry_i, entry in enumerate(self.allowed_missing)
            if covered_present[entry_i] and not excused_by_entry[entry_i]
        ]
        for entry in stale:
            log.warning(
                f"{self.name}: allowed_missing entry for {entry.var} covers only "
                f"present cells and may no longer be needed ({entry.reason})"
            )

        summary = (
            f"{checked_count} cells checked in {len(complete)} fully ingested source "
            f"file groups; {deferred_count} groups deferred until all their files are "
            f"present; {excused_count} missing cells excused by allowed_missing; "
            f"{len(stale)} stale allowed_missing entries"
        )
        if missing_count:
            assert context.region_job is not None
            rolling_positions = context.region_job.rolling_positions
            remedy = (
                "If it has these messages, re-ingest them with an overwrite backfill "
                "where the dataset allows one. If it no longer publishes them, add "
                if rolling_positions is None
                else f"The gap stays until its position rolls out of the store, which "
                f"keeps the newest {rolling_positions} positions. "
                "If the source no longer publishes these messages, add "
            )
            rows = missing_rows + (
                [f"... and {omitted_rows} more"] if omitted_rows else []
            )
            return ValidationResult(
                passed=False,
                checked_count=checked_count,
                message=(
                    f"{missing_count} expected cells in fully ingested source files "
                    f"have no reference ({summary}):\n"
                    + "\n".join(f"- {row}" for row in rows)
                    + f"\nCheck the source. {remedy}"
                    "AllowedMissingCells(var=..., since=..., where=..., reason=...) to "
                    "this check in the dataset's validators()."
                ),
            )
        return ValidationResult(
            passed=True,
            checked_count=checked_count,
            message=f"No missing cells: {summary}",
        )

    def validate_allowed_missing(
        self, template: xr.DataTree, append_dim: str, var_paths: Sequence[str]
    ) -> None:
        """Raise ValueError when an allowed_missing entry names a variable, dim or label
        the template does not have, or narrows a dim whose references span several labels."""
        for entry in self.allowed_missing:
            if entry.var not in var_paths:
                raise ValueError(
                    f"{self.name}: allowed_missing names unknown variable {entry.var}"
                )
            template_var = template[entry.var]
            assert isinstance(template_var, xr.DataArray)
            kind = (
                "shard" if template_var.encoding.get("shards") is not None else "chunk"
            )
            chunks = dict(
                zip(
                    template_var.dims,
                    virtual_reference_shape(template_var.encoding),
                    strict=True,
                )
            )
            for dim, labels in entry.where.items():
                if dim not in template_var.dims or dim == append_dim:
                    raise ValueError(
                        f"{self.name}: allowed_missing for {entry.var} narrows {dim}, "
                        f"which is not one of its non-append dims {template_var.dims}"
                    )
                if chunks[dim] != 1:
                    raise ValueError(
                        f"{self.name}: allowed_missing for {entry.var} narrows {dim}, "
                        f"whose {kind}s hold several labels; a missing {kind} can only "
                        "be excused whole"
                    )
                positions = template_var.get_index(dim).get_indexer(pd.Index(labels))
                unknown = [
                    label
                    for label, pos in zip(labels, positions, strict=True)
                    if pos < 0
                ]
                if unknown:
                    raise ValueError(
                        f"{self.name}: allowed_missing for {entry.var} names {dim} "
                        f"labels {unknown} that are not in the template"
                    )


class _ChunkLayouts:
    """Per-variable chunk geometry from a template, cached because DataTree variable
    lookups are slow relative to the per-file work that consults them."""

    def __init__(self, template: xr.DataTree) -> None:
        self._template = template
        self._cache: dict[
            str, tuple[tuple[str, ...], tuple[int, ...], dict[str, pd.Index]]
        ] = {}
        self._chunk_positions: dict[
            tuple[str, str, tuple[Any, ...], tuple[type, ...]], np.ndarray
        ] = {}

    def _layout(
        self, var_path: str
    ) -> tuple[tuple[str, ...], tuple[int, ...], dict[str, pd.Index]]:
        if var_path not in self._cache:
            template_var = self._template[var_path]
            assert isinstance(template_var, xr.DataArray)
            dims = tuple(str(d) for d in template_var.dims)
            chunks = virtual_reference_shape(template_var.encoding)
            indexes = {dim: template_var.get_index(dim) for dim in dims}
            self._cache[var_path] = (dims, chunks, indexes)
        return self._cache[var_path]

    def dims(self, var_path: str) -> tuple[str, ...]:
        return self._layout(var_path)[0]

    def chunk_indices(
        self,
        var_path: str,
        loc: Mapping[Dim, CoordinateValue | tuple[CoordinateValue, ...]],
    ) -> np.ndarray:
        """Chunk indices (one row per chunk) of `var_path` within `loc`: its labels on
        the dims it names, every chunk of other multi-chunk dims. Labels the template
        lacks (e.g. before a rolling store's origin) are dropped."""
        dims, chunks, indexes = self._layout(var_path)
        axes = []
        for dim, chunk in zip(dims, chunks, strict=True):
            size = len(indexes[dim])
            if dim in loc:
                value = loc[cast("Dim", dim)]
                labels = value if isinstance(value, tuple) else (value,)
                key = (var_path, dim, labels, tuple(map(type, labels)))
                if key not in self._chunk_positions:
                    positions = indexes[dim].get_indexer(pd.Index(labels))
                    positions = positions[positions >= 0]
                    assert np.all(positions % chunk == 0), (
                        f"{var_path}: a {dim} label does not fall on a chunk boundary"
                    )
                    self._chunk_positions[key] = positions // chunk
                axes.append(self._chunk_positions[key])
            elif chunk < size:
                axes.append(np.arange(-(-size // chunk)))
            else:
                axes.append(np.zeros(1, dtype=np.int64))
        grid = np.meshgrid(*axes, indexing="ij")
        return np.stack([axis.ravel() for axis in grid], axis=-1).astype(np.int64)

    def covers(
        self, entry: AllowedMissingCells, indices: np.ndarray, append_dim: str
    ) -> np.ndarray:
        dims, chunks, indexes = self._layout(entry.var)
        append_axis = dims.index(append_dim)
        first = int(indexes[append_dim].searchsorted(entry.since))
        mask = indices[:, append_axis] >= -(-first // chunks[append_axis])
        for dim, labels in entry.where.items():
            axis = dims.index(dim)
            positions = indexes[dim].get_indexer(pd.Index(labels))
            mask &= np.isin(indices[:, axis], positions // chunks[axis])
        return mask

    def describe(self, var_path: str, append_dim: str, indices: np.ndarray) -> str:
        """`var_path` at one append-dim position: how many cells, and which labels."""
        dims, chunks, indexes = self._layout(var_path)
        parts = []
        for axis, (dim, chunk) in enumerate(zip(dims, chunks, strict=True)):
            if chunk >= len(indexes[dim]) and dim != append_dim:
                continue
            labels = [
                _format_label(indexes[dim][int(i) * chunk])
                for i in np.unique(indices[:, axis])
            ]
            if dim == append_dim:
                parts.insert(0, f"{dim}={labels[0]}")
            else:
                parts.append(f"{dim}={_truncate_shards(labels)}")
        return f"{var_path}: {len(indices)} missing at " + "; ".join(parts)


def _chunks_referenced(
    session: Session,
    var_path: str,
    indices: np.ndarray,
    pool: ThreadPoolExecutor,
    parts: int,
    *,
    max_attempts: int = 8,
) -> np.ndarray:
    """Whether each chunk index (one row each) of `var_path` has a reference, looked up
    in `parts` slices on `pool`. Raises if a lookup still fails after `max_attempts`."""
    array_path = f"/{var_path}"
    rows = indices.tolist()

    def referenced(part: list[list[int]]) -> list[bool]:
        flags = []
        for row in part:
            try:
                chunk_type = session.chunk_type(array_path, row)
            except Exception:  # noqa: BLE001 - retried below, raises once exhausted
                chunk_type = retry(
                    partial(session.chunk_type, array_path, row),
                    max_attempts=max_attempts - 1,
                )
            flags.append(chunk_type != ChunkType.uninitialized)
        return flags

    step = max(1, -(-len(rows) // parts))
    results = pool.map(
        lambda start: referenced(rows[start : start + step]),
        range(0, len(rows), step),
    )
    return np.fromiter(
        itertools.chain.from_iterable(results), dtype=bool, count=len(rows)
    )


def _expected_chunk_indices(
    region_job: VirtualRegionJob[Any, Any],
    layouts: _ChunkLayouts,
    coords: Sequence[SourceFileCoord],
) -> dict[str, np.ndarray]:
    """The distinct chunk indices `coords` are expected to fill, by variable path, in
    index order (which keeps manifest probes local)."""
    per_var: dict[str, list[np.ndarray]] = {}
    for coord in coords:
        file_vars = getattr(coord, "data_vars", None) or region_job.data_vars
        for var in file_vars:
            indices = layouts.chunk_indices(var.path, coord.variable_out_loc(var))
            per_var.setdefault(var.path, []).append(indices)
    return {
        var_path: np.unique(np.concatenate(arrays), axis=0)
        for var_path, arrays in per_var.items()
    }


def _format_label(label: object) -> str:
    if isinstance(label, pd.Timestamp):
        return label.strftime("%Y-%m-%dT%H:%M")
    if isinstance(label, pd.Timedelta):
        return f"{label / pd.Timedelta(hours=1):g}h"
    if isinstance(label, float | np.floating):
        return f"{float(label):g}"
    return str(label)


class CheckVirtualDecodeHealth(Validator):
    """Decode the references that are present and assert they are readable.

    Completeness checks that references *exist*; this checks the ones that exist actually
    decode — the per-variable serializer (e.g. GribberishCodec) and virtual-container
    authorization, end to end. Over the recent window it keeps only the source files
    present in the manifest (filter_already_present), so a not-yet-published ref is never
    mistaken for a decode failure, then decodes a bounded sample of them. `positions`
    selects which append-dim positions to check: an int targets that many of the newest
    positions with data (default 1 — so a broken newest reference is caught at the next
    validation, not a cycle later; use more when the newest position does not carry every
    variable), while "all" covers the whole window, optionally capped to `max_positions`
    evenly spaced positions for a whole-archive offline sweep. Within a position it
    samples `sampled_leads` lead times (first + last + evenly spaced interior) across
    every member, and `sampled_levels` levels of any vertical dim (e.g. pressure_level)
    so a group var is decode-checked at a bounded set of levels rather than every one.
    A variable fails if any sampled chunk errors or all of its sampled chunks decode
    entirely NaN. Fails — never silently passes — when no references are present.
    On sharded arrays, `sampled_inner_chunks` bounds the number of full inner chunks
    read per sampled file and variable, including the first and last in the selection.

    `allow_all_nan_vars` explicitly names variables that may legitimately carry their
    missing state across every sampled chunk. They still fail on decode errors or missing
    sampled chunk references.
    """

    positions: int | Literal["all"] = 1
    sampled_leads: int = 5
    sampled_levels: int = 3
    sampled_inner_chunks: int | None = pydantic.Field(default=None, ge=2)
    max_positions: int | None = None
    max_workers: int = 32
    allow_all_nan_vars: Sequence[str] = ()
    # Offline opt-in. Given (var_path, out_loc), returns presence by vertical label
    # (None for root variables). A variable with no reference at a position is skipped
    # (not decoded, not a failure) -- reference existence is the availability check's
    # concern. When None (operational default) every declared variable is decoded and a
    # missing reference reads as fill NaN and fails, which is how the operational check
    # catches removed/renamed/unpulled vars.
    reference_presence: (
        Callable[[str, Mapping[str, Any]], Mapping[Any, bool]] | None
    ) = None

    requires_virtual_dataset: ClassVar[bool] = True

    @pydantic.model_validator(mode="after")
    def _validate_positions(self) -> CheckVirtualDecodeHealth:
        if isinstance(self.positions, int):
            assert self.positions >= 1, "positions must be >= 1"
            assert self.max_positions is None, (
                "max_positions caps positions='all'; an int positions already bounds "
                "the check"
            )
        return self

    def check(self, context: ValidationContext) -> ValidationResult:
        region_job = context.virtual_region_job()
        store = context.store
        assert isinstance(store, IcechunkStore)
        ds = context.ds
        unknown = sorted(set(self.allow_all_nan_vars) - set(context.known_var_paths()))
        if unknown:
            raise ValueError(
                f"{type(self).__name__} names unknown allow_all_nan_vars {unknown}. "
                f"Known variable paths: {sorted(context.known_var_paths())}"
            )
        append_dim = region_job.append_dim
        candidates = region_job.source_file_coords()
        if not candidates:
            return ValidationResult(
                passed=False,
                checked_count=0,
                message=f"No source files in the {append_dim} window to decode-check",
            )
        absent = {id(c) for c in region_job.filter_already_present(candidates, store)}
        present = [c for c in candidates if id(c) not in absent]
        if not present:
            return ValidationResult(
                passed=False,
                checked_count=0,
                message=f"No present references in the {append_dim} window to decode",
            )

        present_positions = sorted({c.out_loc()[append_dim] for c in present})
        targets = self._select_targets(present_positions)
        to_decode = self._sample_leads(
            [c for c in present if c.out_loc()[append_dim] in targets]
        )

        min_nan_fraction: dict[str, float] = {}
        first_error: dict[str, str] = {}
        no_reference_vars: set[str] = set()
        decoded_refs = 0
        group = zarr.open_group(store, mode="r")
        decode = partial(
            self._decode_coord, region_job=region_job, store=store, group=group, ds=ds
        )
        with ThreadPoolExecutor(self.max_workers) as pool:
            for results, skipped in pool.map(decode, to_decode):
                decoded_refs += len(results)
                for var_path, nan_fraction, error in results:
                    min_nan_fraction[var_path] = min(
                        min_nan_fraction.get(var_path, float("inf")), nan_fraction
                    )
                    if error is not None and var_path not in first_error:
                        first_error[var_path] = error
                if self.reference_presence is not None:
                    no_reference_vars |= skipped

        problems = (
            ["No sampled variable had a reference at the selected positions"]
            if self.reference_presence is not None and decoded_refs == 0
            else []
        )
        for var_path in sorted(min_nan_fraction):
            if var_path in first_error:
                problems.append(f"{var_path}: {first_error[var_path]}")
            elif (
                min_nan_fraction[var_path] >= 1.0
                and var_path not in self.allow_all_nan_vars
            ):
                problems.append(f"{var_path}: every sampled chunk decoded entirely NaN")

        target_label = ", ".join(str(p) for p in sorted(targets))
        inner_chunk_coverage = (
            f" (up to {self.sampled_inner_chunks} inner chunks per sharded variable per source file)"
            if self.sampled_inner_chunks is not None
            else ""
        )
        if problems:
            return ValidationResult(
                passed=False,
                checked_count=decoded_refs,
                message=f"Decode health failures at {append_dim}={target_label}{inner_chunk_coverage}:\n"
                + "\n".join(f"- {p}" for p in problems),
            )
        message = (
            f"Decoded {len(to_decode)} present source files across "
            f"{len(min_nan_fraction)} variables at {append_dim}={target_label}{inner_chunk_coverage} "
            "— all readable"
        )
        if self.reference_presence is not None and no_reference_vars:
            message += (
                f" ({len(no_reference_vars)} variable(s) had no reference at sampled "
                "positions — reference existence is reported by the "
                "availability/manifest check)"
            )
        return ValidationResult(
            passed=True, message=message, checked_count=decoded_refs
        )

    def _select_targets(self, present_positions: Sequence[Any]) -> set[Any]:
        if isinstance(self.positions, int):
            return set(present_positions[-self.positions :])
        if self.max_positions and len(present_positions) > self.max_positions:
            return {
                present_positions[i]
                for i in np.unique(
                    np.linspace(0, len(present_positions) - 1, self.max_positions)
                    .round()
                    .astype(int)
                )
            }
        return set(present_positions)

    def _decode_coord(
        self,
        coord: SourceFileCoord,
        region_job: VirtualRegionJob[Any, Any],
        store: IcechunkStore,
        group: zarr.Group,
        ds: xr.Dataset,
    ) -> tuple[list[tuple[str, float, str | None]], set[str]]:
        loc = coord.out_loc()
        # A coord's data_vars are exactly the variables its file carries (e.g. no
        # accumulated vars at hour 0), so every one should decode to data.
        file_vars = getattr(coord, "data_vars", None) or region_job.data_vars
        results = []
        skipped: set[str] = set()
        for var in file_vars:
            var_loc = coord.variable_out_loc(var)
            presence = (
                self.reference_presence(var.path, cast("Mapping[str, Any]", var_loc))
                if self.reference_presence is not None
                else None
            )
            array_data = ds[var.path]
            selection = {
                dim: list(value) if isinstance(value, tuple) else value
                for dim, value in var_loc.items()
                if dim in array_data.dims
            }
            da = self._sample_levels(array_data.sel(selection), var.path, presence)
            if presence is not None and not any(presence.values()):
                skipped.add(var.path)
                continue
            points = None
            if (
                self.sampled_inner_chunks is not None
                and array_data.encoding.get("shards") is not None
            ):
                points = self._inner_chunk_points(
                    array_data, da, self.sampled_inner_chunks
                )
            try:
                # Retried so a transient object store failure is not reported as
                # a decode failure; a genuine decode error still fails fast.
                values = retry(
                    (lambda da=da: da.copy(deep=True).load().values)
                    if points is None
                    else partial(self._read_inner_chunks, array_data, points),
                    max_attempts=3,
                )
            except Exception as e:  # noqa: BLE001 - any decode failure is a validation failure
                results.append(
                    (
                        var.path,
                        1.0,
                        f"decode error ({type(e).__name__}: {e})",
                    )
                )
                continue

            nan_fraction = float(np.isnan(values).mean())
            error = None
            if (
                nan_fraction >= 1.0
                and var.path in self.allow_all_nan_vars
                and not self._sampled_refs_present(
                    da, loc, var, region_job, store, group, points
                )
            ):
                error = "sampled chunk reference is missing"
            results.append((var.path, nan_fraction, error))
        return results, skipped

    @staticmethod
    def _inner_chunk_points(
        array: xr.DataArray, selection: xr.DataArray, limit: int
    ) -> tuple[np.ndarray, ...]:
        """Sample at most `limit` inner chunk origins across the selected shards."""
        axis_origins = []
        for dim, shard, chunk in zip(
            array.dims,
            virtual_reference_shape(array.encoding),
            array.encoding["chunks"],
            strict=True,
        ):
            labels = pd.Index(np.atleast_1d(selection[dim].values))
            positions = array.get_index(dim).get_indexer(labels)
            starts = np.unique(positions // shard) * shard
            origins = (
                starts[:, None] + np.arange(0, min(shard, array.sizes[dim]), chunk)
            ).ravel()
            axis_origins.append(origins[origins < array.sizes[dim]])

        counts = tuple(map(len, axis_origins))
        total = prod(counts)
        sample = np.linspace(0, total - 1, min(limit, total), dtype=np.intp)
        return tuple(
            axis[indices]
            for axis, indices in zip(
                axis_origins, np.unravel_index(sample, counts), strict=True
            )
        )

    @staticmethod
    def _read_inner_chunks(
        array: xr.DataArray, points: tuple[np.ndarray, ...]
    ) -> np.ndarray:
        # Separate reads keep Zarr from coalescing the byte ranges between inner chunks.
        return np.concatenate(
            [
                array.isel(
                    {
                        dim: slice(start, min(start + size, array.sizes[dim]))
                        for dim, start, size in zip(
                            array.dims, point, array.encoding["chunks"], strict=True
                        )
                    }
                ).values.ravel()
                for point in zip(*points, strict=True)
            ]
        )

    @staticmethod
    def _sampled_refs_present(
        da: xr.DataArray,
        out_loc: Mapping[Dim, CoordinateValue],
        var: DataVar[Any],
        region_job: VirtualRegionJob[Any, Any],
        store: IcechunkStore,
        group: zarr.Group,
        points: tuple[np.ndarray, ...] | None = None,
    ) -> bool:
        array = group[var.path]
        assert isinstance(array, zarr.Array)
        metadata = array.metadata
        assert isinstance(metadata, ArrayV3Metadata)
        if (shards := array.shards) is not None:
            if points is None:
                template_var = region_job.template_ds[var.path]
                assert isinstance(template_var, xr.DataArray)
                positions = tuple(
                    template_var.get_index(dim).get_indexer(
                        pd.Index(np.atleast_1d(da[dim].values))
                    )
                    for dim in template_var.dims
                )
            else:
                positions = points
            axes = [axis // size for axis, size in zip(positions, shards, strict=True)]
            shard_indices = (
                itertools.product(*(np.unique(axis) for axis in axes))
                if points is None
                else set(zip(*axes, strict=True))
            )
            keys = [
                f"{array.path}/{metadata.chunk_key_encoding.encode_chunk_key(tuple(map(int, index)))}"
                for index in shard_indices
            ]
            return all(zarr.core.sync.sync(store.exists(key)) for key in keys)

        locations: list[dict[Dim, CoordinateValue]] = [dict(out_loc)]
        spatial_dims = {"y", "x", "latitude", "longitude"}
        for dim_name in da.dims:
            if dim_name in spatial_dims or dim_name in out_loc:
                continue
            dim = cast("Dim", dim_name)
            locations = [
                {**location, dim: cast("CoordinateValue", label)}
                for location in locations
                for label in da.get_index(dim_name)
            ]

        keys = []
        for location in locations:
            index = region_job.chunk_key(location, var)
            assert index is not None
            encoded = metadata.chunk_key_encoding.encode_chunk_key(index)
            keys.append(f"{array.path}/{encoded}")
        return all(zarr.core.sync.sync(store.exists(key)) for key in keys)

    def _sample_leads(
        self, coords: Sequence[SourceFileCoord]
    ) -> Sequence[SourceFileCoord]:
        """Down-sample to `sampled_leads` lead times (first + last + evenly spaced
        interior), keeping every other coordinate (e.g. all members). Coords without a
        lead_time (analysis) are returned unchanged."""
        leads = sorted(
            {c.out_loc()["lead_time"] for c in coords if "lead_time" in c.out_loc()}
        )
        if len(leads) <= self.sampled_leads:
            return coords
        keep = {
            leads[i]
            for i in np.linspace(0, len(leads) - 1, self.sampled_leads)
            .round()
            .astype(int)
        }
        return [c for c in coords if c.out_loc().get("lead_time") in keep]

    def _sample_levels(
        self,
        da: xr.DataArray,
        var_path: str | None = None,
        reference_presence: Mapping[Any, bool] | None = None,
    ) -> xr.DataArray:
        """Down-sample any vertical (non-spatial) dim to `sampled_levels` evenly spaced
        levels, so a group var is decode-checked at a bounded set of levels rather than
        all of them. With `reference_presence`, sample only referenced levels.
        Presence labels must match the selected group dimension (None at root).
        Single-level vars (only spatial dims left) are returned unchanged."""
        spatial = ("y", "x", "latitude", "longitude")
        level_dim = split_var_path(var_path)[0] if var_path is not None else None
        if reference_presence is not None:
            if var_path is None:
                raise ValueError("Reference presence requires a variable path")
            if level_dim is None:
                expected_labels = [None]
            elif level_dim in da.dims:
                expected_labels = list(da.get_index(level_dim))
            elif level_dim in da.coords and da[level_dim].ndim == 0:
                expected_labels = [da[level_dim].item()]
            else:
                raise ValueError(
                    f"{var_path}: reference presence requires group dimension "
                    f"{level_dim!r}; array dimensions are {da.dims}"
                )
            expected = set(expected_labels)
            missing = [
                label for label in expected_labels if label not in reference_presence
            ]
            unexpected = [
                label for label in reference_presence if label not in expected
            ]
            if missing or unexpected:
                raise ValueError(
                    f"{var_path}: reference presence labels for {level_dim or 'root'} "
                    f"do not match selection; missing={missing!r}, "
                    f"unexpected={unexpected!r}"
                )
        isel: dict[Any, Any] = {}
        for dim in da.dims:
            if dim in spatial:
                continue
            if reference_presence is not None and dim == level_dim:
                labels = [
                    label for label in da.get_index(dim) if reference_presence[label]
                ]
                da = da.sel({dim: labels})
            size = da.sizes[dim]
            if size > self.sampled_levels:
                isel[dim] = np.unique(
                    np.linspace(0, size - 1, self.sampled_levels).round().astype(int)
                )
        return da.isel(isel) if isel else da
