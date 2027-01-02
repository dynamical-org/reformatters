from collections.abc import Mapping
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import icechunk
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from zarr.storage import MemoryStore

from reformatters.common.iterating import item
from reformatters.ecmwf.ifs_ens.forecast_15_day_0_25_degree_statistics import region_job
from reformatters.ecmwf.ifs_ens.forecast_15_day_0_25_degree_statistics.region_job import (
    EcmwfIfsEnsForecast15Day025DegreeStatisticsRegionJob as RegionJob,
)
from reformatters.ecmwf.ifs_ens.forecast_15_day_0_25_degree_statistics.template_config import (
    MEMBER_TEMPLATE_CONFIG,
    EcmwfIfsEnsForecast15Day025DegreeStatisticsTemplateConfig,
)

CONFIG = EcmwfIfsEnsForecast15Day025DegreeStatisticsTemplateConfig()
INIT = pd.Timestamp("2020-10-16")
TEMPLATE = CONFIG.get_template(INIT + pd.Timedelta("1D"))
TEMPLATE_DS = TEMPLATE.to_dataset()


def _job(tmp_path: Path, var_name: str = "temperature_2m") -> RegionJob:
    return RegionJob(
        tmp_store=tmp_path / "tmp.zarr",
        template_ds=TEMPLATE,
        data_vars=[item(v for v in CONFIG.data_vars if v.name == var_name)],
        append_dim="init_time",
        region=slice(1, 2),
        reformat_job_name="test",
    )


def _member_ds(changed_coords: Mapping[str, Any] = {}) -> xr.Dataset:
    """Three members over the southeasternmost member shard, which is the smallest."""
    coords: dict[str, Any] = {
        "init_time": [INIT],
        "lead_time": TEMPLATE_DS["lead_time"].values,
        "ensemble_member": np.arange(3),
        "latitude": TEMPLATE_DS["latitude"].values[640:],
        "longitude": TEMPLATE_DS["longitude"].values[1280:],
        **changed_coords,
    }
    shape = [len(labels) for labels in coords.values()]
    values = np.random.default_rng(0).normal(size=shape).astype(np.float32)
    return xr.Dataset({"temperature_2m": (tuple(coords), values)}, coords)


def test_source_coords_cover_every_cell_once(tmp_path: Path) -> None:
    job = _job(tmp_path)
    _, region_ds = job._get_region_datasets()
    coords = job.generate_source_file_coords(region_ds, job.data_vars)
    assert len(coords) == 15
    covered = xr.DataArray(
        np.zeros((721, 1440), dtype=int),
        {dim: region_ds[dim].values for dim in ("latitude", "longitude")},
    )
    for coord in coords:
        loc = dict(coord.out_loc())
        assert loc.pop("init_time") == INIT
        covered.loc[loc] += 1
    assert (covered == 1).all()


def test_member_shard_statistics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    member_ds = _member_ds()
    monkeypatch.setattr(region_job, "open_member_dataset", lambda _: member_ds)
    monkeypatch.setattr(region_job, "ELIGIBLE_MEMBERS", np.arange(3))
    job = _job(tmp_path)
    _, region_ds = job._get_region_datasets()
    coord = job.generate_source_file_coords(region_ds, job.data_vars)[-1]

    path = job.download_file(coord)
    try:
        statistics = job.read_data(
            coord.model_copy(update={"downloaded_path": path}), job.data_vars[0]
        )
    finally:
        path.unlink()

    assert statistics.shape == region_ds["temperature_2m"].sel(coord.out_loc()).shape
    members = member_ds["temperature_2m"].sel(init_time=INIT).astype(np.float64)
    np.testing.assert_allclose(
        statistics,
        np.stack([members.mean("ensemble_member"), members.std("ensemble_member")]),
        rtol=1e-5,
        atol=1e-7,
    )


@pytest.mark.parametrize(
    ("member_ds", "error"),
    [
        pytest.param(_member_ds({"init_time": [INIT - pd.Timedelta("1D")]}), KeyError, id="missing_init"),
        pytest.param(
            _member_ds({"lead_time": TEMPLATE_DS["lead_time"].values + np.timedelta64(1, "h")}),
            AssertionError,
            id="different_lead_times",
        ),
        pytest.param(
            _member_ds({"latitude": TEMPLATE_DS["latitude"].values[640:-1]}),
            AssertionError,
            id="different_grid",
        ),
        pytest.param(_member_ds({"ensemble_member": [0, 2]}), AssertionError, id="missing_member"),
    ],
)  # fmt: skip
def test_unexpected_member_labels_raise(
    member_ds: xr.Dataset,
    error: type[Exception],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(region_job, "open_member_dataset", lambda _: member_ds)
    monkeypatch.setattr(region_job, "ELIGIBLE_MEMBERS", np.arange(3))
    job = _job(tmp_path)
    _, region_ds = job._get_region_datasets()
    coord = job.generate_source_file_coords(region_ds, job.data_vars)[-1]
    with pytest.raises(error):
        job.download_file(coord)


def test_source_read_error_fails_the_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        region_job, "open_member_dataset", Mock(side_effect=OSError("unreadable"))
    )
    with pytest.raises(OSError, match="unreadable"):
        _job(tmp_path).process(primary_store=MemoryStore(), replica_stores=[])


@pytest.mark.parametrize(
    ("var_name", "mean_bits"),
    [("temperature_2m", 7), ("wind_u_10m", 6), ("pressure_surface", 11)],
)
def test_mean_keeps_member_precision_and_standard_deviation_is_coarser(
    var_name: str, mean_bits: int, tmp_path: Path
) -> None:
    job = _job(tmp_path, var_name)
    values = np.random.default_rng(0).uniform(1, 2, size=(1, 2, 85, 8, 8))
    data_array = xr.DataArray(
        values.astype(np.float32),
        {"statistic": TEMPLATE_DS["statistic"].values},
        TEMPLATE_DS[var_name].dims,
    )
    job.apply_data_transformations(data_array, job.data_vars[0])
    for statistic, bits in (("mean", mean_bits), ("standard_deviation", 5)):
        # Between 1 and 2, values with n mantissa bits are the multiples of 2^-n
        steps = data_array.sel(statistic=statistic).values * 2**bits
        np.testing.assert_array_equal(steps, np.round(steps))
        assert (steps % 2 == 1).any()


def _inits(end: str) -> xr.Dataset:
    return xr.Dataset(coords={"init_time": pd.date_range("2020-10-15", end)})


def _commit_inits(repo: icechunk.Repository, branch: str, end: str) -> str:
    session = repo.writable_session(branch)
    _inits(end).to_zarr(session.store, mode="w", consolidated=False)
    return session.commit("Update")


@pytest.fixture
def member_repo(monkeypatch: pytest.MonkeyPatch) -> icechunk.Repository:
    member_storage = icechunk.in_memory_storage()
    monkeypatch.setattr(region_job, "member_storage", lambda: member_storage)
    return icechunk.Repository.create(member_storage)


def _update_inits_and_snapshot(
    newest_stored: str, job_reference_time: pd.Timestamp, tmp_path: Path
) -> tuple[list[str], str]:
    """Each job's init and the member snapshot every job reads."""
    stats_repo = icechunk.Repository.create(icechunk.in_memory_storage())
    primary_store = stats_repo.writable_session("main").store
    _inits(newest_stored).to_zarr(primary_store, consolidated=False)
    jobs, template_ds = RegionJob.operational_update_jobs(
        primary_store=primary_store,
        tmp_store=tmp_path,
        get_template_fn=CONFIG.get_template,
        append_dim="init_time",
        all_data_vars=CONFIG.data_vars,
        reformat_job_name="test",
        job_reference_time=job_reference_time,
    )
    template_inits = template_ds.to_dataset().get_index("init_time")
    newest_read = {
        job._member_ds.get_index("init_time")[-1]
        for job in jobs
        if isinstance(job, RegionJob)
    }
    assert newest_read == {template_inits[-1]}
    assert all(len(job.data_vars) == 1 for job in jobs)
    snapshot = item({j.member_snapshot_id for j in jobs if isinstance(j, RegionJob)})
    assert snapshot is not None
    return [str(template_inits[job.region][0].date()) for job in jobs], snapshot


def _utc_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC").tz_localize(None)


@pytest.mark.parametrize(
    ("newest_stored", "newest_member", "expected"),
    [
        pytest.param("2021-01-09", "2021-01-10", ["2021-01-09", "2021-01-10"], id="daily_update"),
        pytest.param("2021-01-10", "2021-01-10", ["2021-01-09", "2021-01-10"], id="re_pass"),
        pytest.param("2021-01-07", "2021-01-10", ["2021-01-07", "2021-01-08", "2021-01-09", "2021-01-10"], id="missed_days"),
    ],
)  # fmt: skip
def test_operational_update_window(
    newest_stored: str,
    newest_member: str,
    expected: list[str],
    member_repo: icechunk.Repository,
    tmp_path: Path,
) -> None:
    _commit_inits(member_repo, "main", newest_member)
    inits, _ = _update_inits_and_snapshot(newest_stored, _utc_now(), tmp_path)
    assert inits == [init for init in expected for _ in CONFIG.data_vars]


def test_workers_agree_when_the_member_dataset_is_published_between_their_starts(
    member_repo: icechunk.Repository, tmp_path: Path
) -> None:
    published = _commit_inits(member_repo, "main", "2021-01-09")
    # A member update in progress, whose commits join main's history once published
    member_repo.create_branch("job", published)
    _commit_inits(member_repo, "job", "2021-01-10")
    job_reference_time = _utc_now()

    first_worker = _update_inits_and_snapshot(
        "2021-01-09", job_reference_time, tmp_path
    )
    newly_published = _commit_inits(member_repo, "job", "2021-01-10")
    member_repo.reset_branch("main", newly_published)
    second_worker = _update_inits_and_snapshot(
        "2021-01-09", job_reference_time, tmp_path
    )

    inits, snapshot = first_worker
    assert snapshot == published
    assert set(inits) == {"2021-01-08", "2021-01-09"}
    assert second_worker == first_worker

    next_inits, next_snapshot = _update_inits_and_snapshot(
        "2021-01-09", _utc_now(), tmp_path
    )
    assert next_snapshot == newly_published
    assert set(next_inits) == {"2021-01-09", "2021-01-10"}


@pytest.mark.slow
def test_member_store_matches_its_template() -> None:
    member_ds = region_job.open_member_dataset()
    for dim, labels in MEMBER_TEMPLATE_CONFIG.dimension_coordinates().items():
        if dim != "init_time":
            np.testing.assert_array_equal(member_ds[dim], labels)
    for var in CONFIG.data_vars:
        assert var.name in member_ds
