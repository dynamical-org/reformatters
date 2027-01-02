from datetime import timedelta
from pathlib import Path
from unittest.mock import Mock

import icechunk
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from reformatters.common import validation
from reformatters.common.binary_rounding import round_float32_inplace
from reformatters.common.kubernetes import ReformatCronJob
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


def test_validators_cover_both_inits_of_an_update(
    dataset: EcmwfIfsEnsForecast15Day025DegreeStatisticsDataset,
) -> None:
    (cron_job,) = dataset.operational_kubernetes_resources("test-image-tag")
    current_data, recent_nans = dataset.validators()
    assert isinstance(current_data, validation.CheckCurrentData)
    minute, hour, *_ = cron_job.schedule.split()
    assert current_data.max_delay == timedelta(hours=int(hour), minutes=int(minute))
    assert isinstance(recent_nans, validation.CheckRecentNans)
    assert recent_nans.append_dim_window == 2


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

    publish_members(member_ds)
    monkeypatch.setattr(
        pd.Timestamp, "now", Mock(return_value=pd.Timestamp("2020-10-17T08:50"))
    )
    dataset.update("test-update")

    updated_ds = xr.open_zarr(dataset.store_factory.primary_store(), chunks=None)
    np.testing.assert_array_equal(updated_ds["init_time"], member_ds["init_time"])
    for name in VAR_NAMES:
        np.testing.assert_array_equal(updated_ds[name], _expected(member_ds, name))
