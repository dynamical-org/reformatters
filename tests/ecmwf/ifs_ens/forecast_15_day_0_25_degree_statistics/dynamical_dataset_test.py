from pathlib import Path
from unittest.mock import Mock

import icechunk
import numpy as np
import pandas as pd
import pytest
import typer
import xarray as xr
from zarr.storage import MemoryStore

from reformatters.common import validation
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
    """Three members on the full grid, different in every cell and variable."""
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


@pytest.mark.slow
def test_backfill_local_and_operational_update(
    dataset: EcmwfIfsEnsForecast15Day025DegreeStatisticsDataset,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config_class = type(dataset.template_config)
    data_vars = [v for v in dataset.template_config.data_vars if v.name in VAR_NAMES]
    original_get_template = dataset.template_config.get_template

    def get_template(self: object, end: pd.Timestamp) -> xr.DataTree:
        ds = original_get_template(end).to_dataset()[VAR_NAMES]
        return xr.DataTree(
            shrink_chunks_and_shards(
                ds.sel(lead_time=slice("0h", "3h")),
                dims=("lead_time", "latitude", "longitude"),
            )
        )

    monkeypatch.setattr(config_class, "data_vars", data_vars)
    monkeypatch.setattr(config_class, "get_template", get_template)

    member_path = str(tmp_path / "members.icechunk")
    member_repo = icechunk.Repository.create(
        icechunk.local_filesystem_storage(member_path)
    )
    monkeypatch.setattr(
        region_job,
        "member_storage",
        lambda: icechunk.local_filesystem_storage(member_path),
    )

    monkeypatch.setattr(region_job, "ELIGIBLE_MEMBERS", np.arange(3))

    def publish_members(member_ds: xr.Dataset) -> None:
        session = member_repo.writable_session("main")
        member_ds.to_zarr(session.store, mode="w", consolidated=False)
        session.commit("Update")

    template_ds = get_template(None, pd.Timestamp("2020-10-16")).to_dataset()
    member_ds = _member_ds(template_ds, n_inits=3)

    member_ds["temperature_2m"][0, 1, 2, 700, 1400] = np.nan
    # The member dataset is published before the newest init's last lead arrives
    incomplete = member_ds.isel(init_time=slice(2)).copy(deep=True)
    incomplete["temperature_2m"][1, 1] = np.nan
    publish_members(incomplete)
    dataset.backfill_local(append_dim_end=pd.Timestamp("2020-10-17"))

    ds = xr.open_zarr(dataset.store_factory.primary_store(), chunks=None)
    for name in VAR_NAMES:
        np.testing.assert_array_equal(ds[name], _expected(incomplete, name))
    assert ds["temperature_2m"][1, :, 1].isnull().all()
    assert ds["temperature_2m"][0].notnull().all()

    monkeypatch.setattr(
        pd.Timestamp, "now", Mock(return_value=pd.Timestamp("2020-10-17T08:50"))
    )
    repaired = member_ds.isel(init_time=slice(2))

    def update_without_newest_init(job_name: str) -> None:
        with pytest.raises(typer.Exit) as exit_info:
            dataset.update(job_name)
        assert exit_info.value.exit_code == VALIDATION_FAILURE_EXIT_CODE
        failure = str(exit_info.value.__cause__)
        assert "CheckCurrentData" in failure
        assert "CheckRecentNans" not in failure
        ds = xr.open_zarr(dataset.store_factory.primary_store(), chunks=None)
        np.testing.assert_array_equal(ds["init_time"], repaired["init_time"])
        for name in VAR_NAMES:
            np.testing.assert_array_equal(ds[name], _expected(repaired, name))

    # The newest member init is late
    publish_members(repaired)
    update_without_newest_init("test-update")

    # The newest member init is published after one variable's jobs started
    with monkeypatch.context() as context:
        context.setattr(
            dataset.region_job_class,
            "_member_ds",
            property(
                lambda job: (
                    repaired if job.data_vars[0].name == VAR_NAMES[0] else member_ds
                )
            ),
        )
        update_without_newest_init("test-update-r1")

    publish_members(member_ds)
    dataset.update("test-update-r2")

    updated_ds = xr.open_zarr(dataset.store_factory.primary_store(), chunks=None)
    np.testing.assert_array_equal(updated_ds["init_time"], member_ds["init_time"])
    for name in VAR_NAMES:
        np.testing.assert_array_equal(updated_ds[name], _expected(member_ds, name))
