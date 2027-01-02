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
from reformatters.common.region_job import SourceFileResult, SourceFileStatus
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
    monkeypatch.setattr(region_job, "open_member_dataset", lambda: member_ds)
    monkeypatch.setattr(region_job, "ELIGIBLE_MEMBERS", np.arange(3))
    monkeypatch.chdir(tmp_path)
    job = _job(tmp_path)
    _, region_ds = job._get_region_datasets()
    coord = job.generate_source_file_coords(region_ds, job.data_vars)[-1]

    path = job.download_file(coord)
    statistics = job.read_data(
        coord.model_copy(update={"downloaded_path": path}), job.data_vars[0]
    )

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
    monkeypatch.setattr(region_job, "open_member_dataset", lambda: member_ds)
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


@pytest.mark.parametrize("reference_time", ["2021-01-10T00:00", "2021-01-10T08:50"])
@pytest.mark.parametrize(
    ("newest_stored", "expected"),
    [
        pytest.param("2021-01-09", ["2021-01-09", "2021-01-10"], id="daily_update"),
        pytest.param("2021-01-10", ["2021-01-09", "2021-01-10"], id="re_pass"),
        pytest.param("2021-01-07", ["2021-01-07", "2021-01-08", "2021-01-09", "2021-01-10"], id="missed_days"),
    ],
)  # fmt: skip
def test_operational_update_window_does_not_depend_on_the_member_dataset(
    newest_stored: str,
    expected: list[str],
    reference_time: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        region_job,
        "open_member_dataset",
        Mock(side_effect=AssertionError("Workers can see different member inits")),
    )
    repo = icechunk.Repository.create(icechunk.in_memory_storage())
    primary_store = repo.writable_session("main").store
    stored_inits = pd.date_range("2020-10-15", newest_stored)
    xr.Dataset(coords={"init_time": stored_inits}).to_zarr(
        primary_store, consolidated=False
    )

    jobs, template_ds = RegionJob.operational_update_jobs(
        primary_store=primary_store,
        tmp_store=tmp_path,
        get_template_fn=CONFIG.get_template,
        append_dim="init_time",
        all_data_vars=CONFIG.data_vars,
        reformat_job_name="test",
        job_reference_time=pd.Timestamp(reference_time),
    )

    template_inits = template_ds.to_dataset().get_index("init_time")
    job_inits = [str(template_inits[job.region][0].date()) for job in jobs]
    assert all(len(job.data_vars) == 1 for job in jobs)
    assert job_inits == [init for init in expected for _ in CONFIG.data_vars]


def test_only_updates_skip_an_init_the_member_dataset_does_not_have(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    member_ds = _member_ds({"init_time": [INIT - pd.Timedelta("1D")]})
    monkeypatch.setattr(region_job, "open_member_dataset", lambda: member_ds)
    backfill_job = _job(tmp_path)
    update_job = backfill_job.model_copy(update={"allow_missing_inits": True})
    _, region_ds = backfill_job._get_region_datasets()
    assert not update_job.generate_source_file_coords(region_ds, update_job.data_vars)
    with pytest.raises(KeyError):
        backfill_job.process(primary_store=MemoryStore(), replica_stores=[])


@pytest.mark.parametrize(
    ("wind_inits", "last_published"),
    [
        pytest.param([16, 17, 18], 18, id="complete"),
        pytest.param([16, 17], 17, id="newest_missing"),
        pytest.param([16, 18], 16, id="gap_before_a_later_success"),
        pytest.param([17, 18], 15, id="first_missing"),
        pytest.param([], 15, id="none"),
    ],
)
def test_published_range_ends_before_the_first_init_missing_a_variable(
    wind_inits: list[int], last_published: int, tmp_path: Path
) -> None:
    def results(days: list[int]) -> list[SourceFileResult]:
        return [
            SourceFileResult(
                status=SourceFileStatus.Succeeded,
                out_loc={"init_time": pd.Timestamp(2020, 10, day)},
                url="",
            )
            for day in days
        ]

    process_results = {var.path: results([16, 17, 18]) for var in CONFIG.data_vars}
    process_results["wind_u_10m"] = results(wind_inits)
    job = _job(tmp_path).model_copy(
        update={"template_ds": CONFIG.get_template(pd.Timestamp("2020-10-19"))}
    )
    trimmed = job.update_template_with_results(process_results).to_dataset()
    assert trimmed.get_index("init_time")[-1] == pd.Timestamp(2020, 10, last_published)


@pytest.mark.slow
def test_member_store_matches_its_template() -> None:
    member_ds = region_job.open_member_dataset()
    for dim, labels in MEMBER_TEMPLATE_CONFIG.dimension_coordinates().items():
        if dim != "init_time":
            np.testing.assert_array_equal(member_ds[dim], labels)
    for var in CONFIG.data_vars:
        assert var.name in member_ds
