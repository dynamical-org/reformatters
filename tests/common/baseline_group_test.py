"""A materialized dataset with baseline groups and fixed integer append dimension labels."""

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pydantic
import pytest
import xarray as xr
from pydantic import computed_field

from reformatters.common import (
    materialized_region_job as materialized_region_job_module,
)
from reformatters.common import template_utils
from reformatters.common.config_models import (
    ROOT,
    BaseInternalAttrs,
    Coordinate,
    CoordinateAttrs,
    DatasetAttributes,
    DataVar,
    DataVarAttrs,
    Encoding,
)
from reformatters.common.dynamical_dataset import DynamicalDataset
from reformatters.common.materialized_region_job import MaterializedRegionJob
from reformatters.common.region_job import SourceFileCoord
from reformatters.common.storage import DatasetFormat, StorageConfig
from reformatters.common.template_config import TemplateConfig
from reformatters.common.types import (
    AppendDim,
    ArrayFloat32,
    BaselineGroup,
    DatetimeLike,
    Dim,
    Dims,
    Group,
    Timedelta,
    Timestamp,
)

BASELINE_A = BaselineGroup("2000-2019")
BASELINE_B = BaselineGroup("2021-2026")
DIMS: tuple[Dim, ...] = ("day_of_year", "hour", "latitude", "longitude")
DAYS = np.arange(1, 367)
HOURS = np.array([0, 12])
LATITUDES = np.array([10, 11, 12])
LONGITUDES = np.array([20, 21])
SHARD_DAYS = 183
APPEND_DIM_END = pd.Timestamp("2000-01-01")


class BaselineDataVar(DataVar[BaseInternalAttrs]):
    name: str = "temperature_2m"
    encoding: Encoding = Encoding(
        dtype="float32",
        fill_value=np.nan,
        chunks=(61, 2, 3, 2),
        shards=(SHARD_DAYS, 2, 3, 2),
    )
    attrs: DataVarAttrs = DataVarAttrs(
        units="K", long_name="Temperature", short_name="t", step_type="instant"
    )
    internal_attrs: BaseInternalAttrs = BaseInternalAttrs(
        keep_mantissa_bits="no-rounding"
    )


def _dims(*baselines: BaselineGroup) -> Dims:
    return {ROOT: DIMS, **dict.fromkeys(baselines, DIMS)}


class BaselineTemplateConfig(TemplateConfig[BaselineDataVar]):
    dims: Dims = _dims(BASELINE_A)
    append_dim: AppendDim = "day_of_year"
    append_dim_start: Timestamp = pd.Timestamp("2000-01-01")
    append_dim_frequency: Timedelta = pd.Timedelta("1D")
    path: Path
    first_day: int = 1

    @computed_field
    @property
    def dataset_attributes(self) -> DatasetAttributes:
        return DatasetAttributes(
            dataset_id="baseline-group-test",
            dataset_version="0.1.0",
            name="Baseline group test",
            description="Synthetic baseline group dataset.",
            attribution="Test.",
            license="CC-BY-4.0",
            spatial_domain="Global",
            spatial_resolution="0.25 degrees (~20km)",
            time_domain="Baselines",
            time_resolution="12 hourly",
        )

    def append_dim_coordinates(self, end: DatetimeLike) -> pd.Index:  # noqa: ARG002
        return pd.RangeIndex(self.first_day, self.first_day + len(DAYS))

    def dimension_coordinates(self) -> dict[str, Any]:
        return {
            "day_of_year": self.append_dim_coordinates(self.append_dim_start),
            "hour": HOURS,
            "latitude": LATITUDES,
            "longitude": LONGITUDES,
        }

    @computed_field
    @property
    def coords(self) -> Sequence[Coordinate]:
        return [
            Coordinate(
                name=name,
                encoding=Encoding(
                    dtype="int64", chunks=chunks, shards=None, fill_value=0
                ),
                attrs=CoordinateAttrs(units=None, statistics_approximate=None),
            )
            for name, chunks in [*((dim, 400) for dim in DIMS), ("spatial_ref", ())]
        ]

    @computed_field
    @property
    def data_vars(self) -> Sequence[BaselineDataVar]:
        return [BaselineDataVar(group=group) for group in self.dims if group != ROOT]

    def template_path(self) -> Path:
        return self.path


def _values(group: str, day_of_year: int) -> ArrayFloat32:
    first_year = int(group[:4])
    cells = np.arange(12, dtype=np.float32).reshape(2, 3, 2)
    return cells + 100 * day_of_year + 100_000 * (first_year - 2000)


class BaselineSourceFileCoord(SourceFileCoord):
    day_of_year: int

    def get_url(self) -> str:
        return f"https://test.org/{self.day_of_year}"


class BaselineRegionJob(
    MaterializedRegionJob[BaselineDataVar, BaselineSourceFileCoord]
):
    def generate_source_file_coords(
        self,
        processing_region_ds: xr.Dataset,
        data_var_group: Sequence[BaselineDataVar],  # noqa: ARG002
    ) -> Sequence[BaselineSourceFileCoord]:
        return [
            BaselineSourceFileCoord(day_of_year=int(day))
            for day in processing_region_ds["day_of_year"].values
        ]

    def download_file(self, coord: BaselineSourceFileCoord) -> Path:  # noqa: ARG002
        return Path("unused-source-file")

    def read_data(
        self, coord: BaselineSourceFileCoord, data_var: BaselineDataVar
    ) -> ArrayFloat32:
        return _values(str(data_var.group), coord.day_of_year)


class BaselineDataset(DynamicalDataset[BaselineDataVar, BaselineSourceFileCoord]):
    template_config: BaselineTemplateConfig
    region_job_class: type[BaselineRegionJob] = BaselineRegionJob


def _dataset(
    tmp_path: Path, *baselines: BaselineGroup, first_day: int = 1
) -> BaselineDataset:
    dataset = BaselineDataset(
        template_config=BaselineTemplateConfig(
            dims=_dims(*baselines),
            path=tmp_path / "templates/latest.zarr",
            first_day=first_day,
        ),
        primary_storage_config=StorageConfig(
            base_path="unused", format=DatasetFormat.ICECHUNK
        ),
    )
    dataset.update_template()
    return dataset


def _assert_values(dataset: BaselineDataset, group: BaselineGroup) -> None:
    ds = xr.open_zarr(dataset.store_factory.primary_store(), group=group, chunks=None)
    np.testing.assert_array_equal(ds["day_of_year"].values, DAYS)
    np.testing.assert_array_equal(
        ds["temperature_2m"].values,
        np.stack([_values(group, int(day)) for day in DAYS]),
    )


def test_baseline_group_template_adds_no_dimension(tmp_path: Path) -> None:
    template = _dataset(tmp_path, BASELINE_A).template_config.get_template(
        APPEND_DIM_END
    )
    assert set(template.children) == {BASELINE_A}
    baseline = template.children[BASELINE_A].to_dataset()
    assert baseline["temperature_2m"].dims == DIMS
    assert set(baseline.dims) == set(template.to_dataset().dims) == set(DIMS)
    np.testing.assert_array_equal(baseline["day_of_year"].values, DAYS)


def test_baseline_group_must_not_add_a_dimension(tmp_path: Path) -> None:
    class ExtraDimConfig(BaselineTemplateConfig):
        def data_var_dims(self, var: BaselineDataVar) -> tuple[Dim, ...]:  # noqa: ARG002
            return DIMS

    config = ExtraDimConfig(
        dims={ROOT: DIMS, BASELINE_A: (*DIMS, "statistic")},
        path=tmp_path / "templates/latest.zarr",
    )
    with pytest.raises(AssertionError):
        config._assert_valid_structure()


@pytest.mark.parametrize("name", ["2000-19", "foo", "2000-2019-a", "2000_2019"])
def test_malformed_group_names_rejected(tmp_path: Path, name: str) -> None:
    group = BaselineGroup(name)
    path = tmp_path / "templates/latest.zarr"
    with pytest.raises(pydantic.ValidationError):
        BaselineDataVar(group=group)
    with pytest.raises(pydantic.ValidationError):
        BaselineTemplateConfig(dims=_dims(group), path=path)


def test_malformed_group_name_in_class_defaults_rejected(tmp_path: Path) -> None:
    malformed = BaselineGroup("2000-19")

    class MalformedDataVar(BaselineDataVar):
        group: Group = malformed

    class MalformedConfig(BaselineTemplateConfig):
        dims: Dims = _dims(malformed)

        @computed_field
        @property
        def data_vars(self) -> Sequence[BaselineDataVar]:
            return [MalformedDataVar()]

    config = MalformedConfig(path=tmp_path / "templates/latest.zarr")
    with pytest.raises(pydantic.ValidationError):
        config.update_template()
    assert not config.path.exists()


@pytest.fixture
def _thread_pool_shard_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Avoid the cost of spawning processes to write shards."""
    monkeypatch.setattr(
        materialized_region_job_module, "ProcessPoolExecutor", ThreadPoolExecutor
    )


def _main_snapshot(dataset: BaselineDataset) -> str:
    [(_, repo)] = dataset.store_factory.icechunk_repos(sort="primary-first")
    return repo.lookup_branch("main")


@pytest.mark.usefixtures("_thread_pool_shard_writes")
def test_backfill_then_add_second_baseline_group(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path, BASELINE_A)
    dataset.backfill(APPEND_DIM_END, "first", worker_index=0, workers_total=1)
    _assert_values(dataset, BASELINE_A)

    before = _main_snapshot(dataset)

    dataset = _dataset(tmp_path, BASELINE_A, BASELINE_B)
    dataset.backfill(
        APPEND_DIM_END,
        "second",
        worker_index=0,
        workers_total=1,
        overwrite_chunks=True,
        overwrite_metadata=True,
        filter_variable_names=[f"{BASELINE_B}/temperature_2m"],
    )
    _assert_values(dataset, BASELINE_B)
    _assert_values(dataset, BASELINE_A)

    [(_, repo)] = dataset.store_factory.icechunk_repos(sort="primary-first")
    diff = repo.diff(from_snapshot_id=before, to_branch="main")
    assert f"/{BASELINE_B}/temperature_2m" in diff.updated_chunks
    assert f"/{BASELINE_A}/temperature_2m" not in diff.updated_chunks


@pytest.mark.usefixtures("_thread_pool_shard_writes")
def test_shifted_labels_cannot_relabel_an_existing_baseline(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path, BASELINE_A)
    dataset.backfill(APPEND_DIM_END, "first", worker_index=0, workers_total=1)
    before = _main_snapshot(dataset)

    shifted = _dataset(tmp_path, BASELINE_A, BASELINE_B, first_day=2)
    with pytest.raises(ValueError, match="relabel"):
        shifted.backfill(
            APPEND_DIM_END,
            "second",
            worker_index=0,
            workers_total=1,
            overwrite_chunks=True,
            overwrite_metadata=True,
            filter_variable_names=[f"{BASELINE_B}/temperature_2m"],
        )
    with pytest.raises(ValueError, match="relabel"):
        template_utils.refresh_store_metadata(
            shifted.store_factory,
            shifted.template_config.get_template(APPEND_DIM_END),
            "day_of_year",
            tmp_path / "refresh.zarr",
            consolidated=True,
        )

    assert _main_snapshot(dataset) == before
    _assert_values(dataset, BASELINE_A)
