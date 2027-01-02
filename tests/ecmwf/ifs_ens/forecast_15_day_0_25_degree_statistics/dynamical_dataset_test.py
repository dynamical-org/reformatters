from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import icechunk
import numpy as np
import pandas as pd
import pytest
import typer
import xarray as xr
from zarr.storage import MemoryStore

from reformatters.common import materialized_region_job, validation
from reformatters.common.binary_rounding import round_float32_inplace
from reformatters.common.kubernetes import VALIDATION_FAILURE_EXIT_CODE, ReformatCronJob
from reformatters.common.storage import DatasetFormat, StorageConfig
from reformatters.common.types import ArrayFloat32
from reformatters.ecmwf.ifs_ens.forecast_15_day_0_25_degree_statistics import region_job
from reformatters.ecmwf.ifs_ens.forecast_15_day_0_25_degree_statistics.dynamical_dataset import (
    EcmwfIfsEnsForecast15Day025DegreeStatisticsDataset,
)
from tests.chunk_utils import shrink_chunks_and_shards

VAR_NAMES = ["temperature_2m", "precipitation_surface"]


@pytest.fixture
def dataset() -> EcmwfIfsEnsForecast15Day025DegreeStatisticsDataset:
    return EcmwfIfsEnsForecast15Day025DegreeStatisticsDataset(
        primary_storage_config=StorageConfig(
            base_path="noop",
            k8s_secret_name="noop-secret",  # noqa: S106
            format=DatasetFormat.ICECHUNK,
        )
    )


def test_operational_resources(
    dataset: EcmwfIfsEnsForecast15Day025DegreeStatisticsDataset,
) -> None:
    (cron_job,) = dataset.operational_kubernetes_resources("test-image-tag")
    assert isinstance(cron_job, ReformatCronJob)
    assert cron_job.suspend
    assert cron_job.workers_total == 2 * len(dataset.template_config.data_vars)


@pytest.mark.parametrize("init_index", [-1, -2])
def test_validation_fails_when_a_lead_is_missing_from_an_updated_init(
    init_index: int, dataset: EcmwfIfsEnsForecast15Day025DegreeStatisticsDataset
) -> None:
    config = dataset.template_config
    data_vars = [var for var in config.data_vars if var.name in VAR_NAMES]
    template_ds = config.get_template(pd.Timestamp("2020-10-18")).to_dataset()
    ds = template_ds[VAR_NAMES].isel(
        latitude=slice(None, None, 180), longitude=slice(None, None, 360)
    )
    ds = xr.ones_like(ds).compute()
    (check,) = [
        v for v in dataset.validators() if isinstance(v, validation.CheckRecentNans)
    ]

    def result() -> validation.ValidationResult:
        return check.check(
            validation.ValidationContext(
                store=MemoryStore(), ds=ds, append_dim="init_time", data_vars=data_vars
            )
        )

    assert result().passed
    ds["precipitation_surface"][init_index, :, 40] = np.nan
    failed = result()
    assert not failed.passed
    init = str(ds["init_time"].values[init_index])[:10]
    assert f"init_time={init}" in failed.message
    assert "precipitation_surface" in failed.message


def _member_ds(template_ds: xr.Dataset, n_inits: int) -> xr.Dataset:
    """Three members on the template's grid, different in every cell and variable."""
    coords = {
        "init_time": pd.date_range("2020-10-15", periods=n_inits),
        "lead_time": template_ds["lead_time"].values,
        "ensemble_member": np.arange(3),
        "latitude": template_ds["latitude"].values,
        "longitude": template_ds["longitude"].values,
    }
    shape = [len(labels) for labels in coords.values()]
    rng = np.random.default_rng(0)
    return xr.Dataset(
        {
            name: (tuple(coords), rng.uniform(1, 30, shape).astype(np.float32))
            for name in VAR_NAMES
        },
        coords,
    )


def _expected(member_ds: xr.Dataset, var_name: str) -> ArrayFloat32:
    members = member_ds[var_name].astype(np.float64)
    mean = members.mean("ensemble_member").values.astype(np.float32)
    std = members.std("ensemble_member").values.astype(np.float32)
    round_float32_inplace(mean, keep_mantissa_bits=7)
    round_float32_inplace(std, keep_mantissa_bits=5)
    return np.stack([mean, std], axis=1)


def _assert_published(
    dataset: EcmwfIfsEnsForecast15Day025DegreeStatisticsDataset, member_ds: xr.Dataset
) -> None:
    ds = xr.open_zarr(dataset.store_factory.primary_store(), chunks=None)
    np.testing.assert_array_equal(ds["init_time"], member_ds["init_time"])
    for name in VAR_NAMES:
        np.testing.assert_array_equal(ds[name], _expected(member_ds, name))


def _failed_checks(
    dataset: EcmwfIfsEnsForecast15Day025DegreeStatisticsDataset,
) -> list[str]:
    store = dataset.store_factory.primary_store()
    context = validation.ValidationContext(
        store=store,
        ds=validation.open_flattened_dataset(store, consolidated=False),
        append_dim="init_time",
        append_dim_frequency=dataset.template_config.append_dim_frequency,
        data_vars=dataset.template_config.data_vars,
    )
    validators = [*dataset.validators(), validation.CheckExpectedShards()]
    return [v.name for v in validators if not v.check(context).passed]


def _set_now(monkeypatch: pytest.MonkeyPatch, now: str) -> None:
    monkeypatch.setattr(pd.Timestamp, "now", Mock(return_value=pd.Timestamp(now)))


def _shrink_dataset(
    dataset: EcmwfIfsEnsForecast15Day025DegreeStatisticsDataset,
    monkeypatch: pytest.MonkeyPatch,
    cells: Mapping[str, slice] = {},
) -> xr.Dataset:
    """Use two variables, two leads, three members and the selected cells. Returns the template."""
    config_class = type(dataset.template_config)
    data_vars = [v for v in dataset.template_config.data_vars if v.name in VAR_NAMES]
    original_get_template = dataset.template_config.get_template

    def get_template(self: object, end: pd.Timestamp) -> xr.DataTree:
        ds = original_get_template(end).to_dataset()[VAR_NAMES]
        return xr.DataTree(
            shrink_chunks_and_shards(
                ds.isel({"lead_time": slice(2), **cells}),
                dims=("lead_time", "latitude", "longitude"),
            )
        )

    monkeypatch.setattr(config_class, "data_vars", data_vars)
    monkeypatch.setattr(config_class, "get_template", get_template)
    monkeypatch.setattr(region_job, "ELIGIBLE_MEMBERS", np.arange(3))
    return get_template(None, pd.Timestamp("2020-10-16")).to_dataset()


@pytest.mark.slow
def test_backfill_local_and_operational_update(
    dataset: EcmwfIfsEnsForecast15Day025DegreeStatisticsDataset,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    member_path = str(tmp_path / "members.icechunk")
    member_repo = icechunk.Repository.create(
        icechunk.local_filesystem_storage(member_path)
    )
    monkeypatch.setattr(
        region_job,
        "member_storage",
        lambda: icechunk.local_filesystem_storage(member_path),
    )

    def publish_members(member_ds: xr.Dataset) -> None:
        session = member_repo.writable_session("main")
        member_ds.to_zarr(session.store, mode="w", consolidated=False)
        session.commit("Update")

    member_ds = _member_ds(_shrink_dataset(dataset, monkeypatch), n_inits=3)

    member_ds["temperature_2m"][0, 1, 2, 700, 1400] = np.nan
    # The member dataset is published before the newest init's last lead arrives
    incomplete = member_ds.isel(init_time=slice(2)).copy(deep=True)
    incomplete["temperature_2m"][1, 1] = np.nan
    publish_members(incomplete)
    dataset.backfill_local(append_dim_end=pd.Timestamp("2020-10-17"))

    _assert_published(dataset, incomplete)
    ds = xr.open_zarr(dataset.store_factory.primary_store(), chunks=None)
    assert ds["temperature_2m"][1, :, 1].isnull().all()
    assert ds["temperature_2m"][0].notnull().all()

    _set_now(monkeypatch, "2020-10-17T08:50")
    publish_members(member_ds)
    dataset.update("test-update")
    _assert_published(dataset, member_ds)


@pytest.mark.parametrize(
    ("jobs_without_their_init", "n_published"),
    [
        pytest.param({(v, i) for v in VAR_NAMES for i in (2, 3)}, 2, id="late"),
        pytest.param({(VAR_NAMES[0], 3)}, 3, id="newest_arrives_between_jobs"),
        pytest.param({(VAR_NAMES[0], 2)}, 2, id="gap_before_a_later_success"),
    ],
)
def test_update_holds_back_incomplete_inits_until_a_re_pass(
    jobs_without_their_init: set[tuple[str, int]],
    n_published: int,
    dataset: EcmwfIfsEnsForecast15Day025DegreeStatisticsDataset,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    template_ds = _shrink_dataset(
        dataset, monkeypatch, {"latitude": slice(5), "longitude": slice(4)}
    )
    member_ds = _member_ds(template_ds, n_inits=4)
    monkeypatch.setattr(region_job, "open_member_dataset", lambda: member_ds)
    monkeypatch.setattr(
        materialized_region_job, "ProcessPoolExecutor", ThreadPoolExecutor
    )
    monkeypatch.chdir(tmp_path)
    dataset.backfill_local(append_dim_end=pd.Timestamp("2020-10-17"))
    _set_now(monkeypatch, "2020-10-18T08:50")

    def members_when_job_starts(job: region_job.RegionJob) -> xr.Dataset:
        init_index = job.region.start
        missing = (job.data_vars[0].name, init_index) in jobs_without_their_init
        return member_ds.isel(init_time=slice(init_index)) if missing else member_ds

    with monkeypatch.context() as context:
        context.setattr(
            dataset.region_job_class, "_member_ds", property(members_when_job_starts)
        )
        with pytest.raises(typer.Exit) as exit_info:
            dataset.update("test-update")
    assert exit_info.value.exit_code == VALIDATION_FAILURE_EXIT_CODE
    _assert_published(dataset, member_ds.isel(init_time=slice(n_published)))
    assert _failed_checks(dataset) == ["CheckCurrentData"]

    dataset.update("test-update-r1")
    _assert_published(dataset, member_ds)
    assert _failed_checks(dataset) == []
