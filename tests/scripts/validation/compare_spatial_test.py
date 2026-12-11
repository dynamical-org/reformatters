from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from matplotlib import colormaps
from matplotlib.collections import Collection
from typer.testing import CliRunner

from scripts.validation import compare_spatial, plots
from scripts.validation.availability import run_value_availability
from scripts.validation.compare_spatial import (
    _compute_spatial_stats,
    _downsample_for_plot,
    _select_analysis_snapshot,
    _select_forecast_snapshot,
    _spatial_color_range,
    _variable_spatial_snapshot,
    align_reference_spatially,
    run_compare_spatial,
    select_reference_time,
)
from scripts.validation.compare_timeseries import run_compare_timeseries
from scripts.validation.summary import _spatial_table
from scripts.validation.utils import (
    RunContext,
    VariableStats,
    get_two_random_points,
    load_zarr_dataset,
)
from scripts.validation.value_timeseries import run_value_timeseries


def _render_spatial_maps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    var: str,
    validation: list[float],
    reference: list[float],
    *,
    cells: bool = False,
) -> tuple[Collection, Collection]:
    for name, values in (("validation", validation), ("reference", reference)):
        ds = xr.Dataset(
            {var: (("time", "latitude", "longitude"), np.reshape(values, (1, 2, 3)))},
            coords={
                "time": [np.datetime64("2026-11-03")],
                "latitude": [63.0, 60.0],
                "longitude": [2.0, 4.0, 6.0],
            },
        )
        if cells and name == "validation":
            ds = ds.stack(cell=("latitude", "longitude"), create_index=False)
        ds.to_zarr(tmp_path / f"{name}.zarr", zarr_format=2, consolidated=True)

    close = Mock()
    with monkeypatch.context() as patch:
        patch.setattr(compare_spatial.plt, "close", close)
        result = CliRunner().invoke(
            plots.app,
            [
                "compare-spatial",
                str(tmp_path / "validation.zarr"),
                "--reference-url",
                str(tmp_path / "reference.zarr"),
                "--variable",
                var,
                "--output-dir",
                str(tmp_path),
            ],
            catch_exceptions=False,
        )
    assert result.exit_code == 0, result.output
    figure = close.call_args.args[0]
    compare_spatial.plt.close(figure)
    assert (tmp_path / f"spatial_{var}.png").stat().st_size > 0
    return figure.axes[0].collections[0], figure.axes[1].collections[0]


@pytest.mark.parametrize(
    ("var", "cells"),
    [("precipitation_rate_surface", False), ("precipitation_surface", True)],
)
def test_precipitation_maps_distinguish_light_rain_dry_and_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, var: str, cells: bool
) -> None:
    data = [0, np.nan, 1e-5, 2e-5, 1e-3, 1e-3]
    ref, val = _render_spatial_maps(
        tmp_path, monkeypatch, var, data, [*data[:-1], 1e-2], cells=cells
    )
    ref_colors, val_colors = map(np.asarray, (ref.get_facecolor(), val.get_facecolor()))
    np.testing.assert_allclose(ref_colors[:5], val_colors[:5])
    np.testing.assert_allclose(val_colors[0], colormaps["viridis"](0.0))
    np.testing.assert_allclose(val_colors[1], [1, 1, 1, 1])
    assert np.linalg.norm(val_colors[2] - val_colors[3]) > 0.01


def test_precipitation_maps_distinguish_all_dry_from_all_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref, val = _render_spatial_maps(
        tmp_path, monkeypatch, "precipitation_rate_surface", [np.nan] * 6, [0.0] * 6
    )
    np.testing.assert_allclose(
        np.asarray(ref.get_facecolor())[0], colormaps["viridis"](0.0)
    )
    np.testing.assert_allclose(np.asarray(val.get_facecolor())[0], [1, 1, 1, 1])


def test_percent_frozen_precipitation_keeps_linear_colors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = [0, 25, 50, 75, 100, np.nan]
    _, val = _render_spatial_maps(
        tmp_path, monkeypatch, "percent_frozen_precipitation_surface", data, data
    )
    np.testing.assert_allclose(
        np.asarray(val.get_facecolor())[1], colormaps["viridis"](0.25)
    )


def test_downsampling_bounds_unstructured_plot_cost(
    unstructured_ds: xr.Dataset,
) -> None:
    ds = xr.concat([unstructured_ds, unstructured_ds.isel(cell=[0])], dim="cell")
    ds = ds.assign_coords(cell=np.arange(13))
    sampled = _downsample_for_plot(ds, max_plot_dim=2)
    assert 1 < sampled.sizes["cell"] <= 4
    xr.testing.assert_identical(sampled, ds.sel(cell=sampled.cell))
    xr.testing.assert_identical(_downsample_for_plot(sampled, max_plot_dim=2), sampled)


@pytest.mark.parametrize("missing", [False, True])
def test_unstructured_forecast_renders_spatial_and_point_reports(
    unstructured_ds: xr.Dataset, tmp_path: Path, missing: bool
) -> None:
    init = pd.date_range("2026-11-03", periods=2, freq="D")
    lead = pd.to_timedelta([0, 6, 12], unit="h")
    ds = unstructured_ds.expand_dims(init_time=init, lead_time=lead).copy(deep=True)
    ds = ds.assign_coords(
        valid_time=(
            ("init_time", "lead_time"),
            init.values[:, None] + lead.values[None, :],
        )
    )
    if missing:
        ds["temperature_2m"][:] = np.nan
    times = pd.date_range(init[0], init[-1] + lead[-1], freq="6h")
    ref = xr.Dataset(
        {
            "temperature_2m": (
                ("time", "latitude", "longitude"),
                np.ones((len(times), 3, 4)),
            )
        },
        coords={
            "time": times,
            "latitude": [63.0, 61.5, 60.0],
            "longitude": [2.0, 4.0, 6.0, 8.0],
        },
    )
    p1, p2, coords1, coords2 = get_two_random_points(ds, [(60.0, 2.0), (63.0, 8.0)])
    ctx = RunContext(
        output_dir=tmp_path,
        validation_url="unused",
        reference_url=None,
        validation_ds=ds,
        reference_ds=ref,
        started_at=init[0],
        point1_sel=p1,
        point2_sel=p2,
        point1_lat=coords1[0],
        point1_lon=coords1[1],
        point2_lat=coords2[0],
        point2_lon=coords2[1],
        ensemble_member=None,
        variables=["temperature_2m"],
        init_time=str(init[0]),
        lead_time="6",
    )
    run_value_availability(ctx)
    run_value_timeseries(ctx)
    run_compare_timeseries(ctx)
    run_compare_spatial(ctx)
    stats = ctx.stats_for("temperature_2m")
    for plot in (
        stats.availability_plot,
        stats.value_ts_plot,
        stats.temporal_plot,
        stats.spatial_plot,
    ):
        assert plot is not None
        assert (tmp_path / plot).stat().st_size > 0
    np.testing.assert_allclose(
        ctx.availability["temperature_2m"].fraction, 0.0 if missing else 1.0
    )
    if missing:
        assert stats.val_spatial_mean is not None
        assert np.isnan(stats.val_spatial_mean)
    else:
        assert stats.val_spatial_mean == 5.5
        assert stats.value_mean_p1 == 0.0
        assert stats.value_mean_p2 == 11.0
        assert stats.val_temporal_mean_p2 == 11.0


def _reference_ds() -> xr.Dataset:
    latitude = np.arange(90, -91, -45)
    longitude = np.arange(-180, 180, 45)
    return xr.Dataset(
        {
            "temperature_2m": (
                ("latitude", "longitude"),
                np.zeros((len(latitude), len(longitude))),
            )
        },
        coords={"latitude": latitude, "longitude": longitude},
    )


def test_align_reference_spatially_keeps_full_longitude_for_geographic_xy(
    geographic_xy_store: str,
) -> None:
    ds = load_zarr_dataset(geographic_xy_store)
    reference_ds = _reference_ds()

    aligned = align_reference_spatially(ds, reference_ds)

    # The dataset's own 0 to 360 longitude bounds would have cropped this to one
    # hemisphere; latitude bounds still apply.
    np.testing.assert_array_equal(
        aligned.longitude.values, reference_ds.longitude.values
    )
    np.testing.assert_array_equal(aligned.latitude.values, reference_ds.latitude.values)


@pytest.mark.parametrize(
    ("var", "label", "comparable"),
    [
        ("pressure_level/wind_u", "mean", True),
        ("derived_radar_reflectivity_1000m", "standard_deviation", False),
        ("temperature_2m_standard_deviation", None, False),
    ],
)
def test_spatial_statistic_selection_labels_and_reference(
    statistic_context: RunContext,
    monkeypatch: pytest.MonkeyPatch,
    var: str,
    label: str | None,
    comparable: bool,
) -> None:
    ctx = statistic_context
    ctx.variables = [var]
    figure = Mock()
    draw = Mock()
    monkeypatch.setattr(
        "scripts.validation.compare_spatial.plt.subplots",
        Mock(return_value=(figure, np.full((1, 3), Mock()))),
    )
    monkeypatch.setattr("scripts.validation.compare_spatial.plt.close", Mock())
    monkeypatch.setattr(
        "scripts.validation.compare_spatial._draw_spatial_triplet", draw
    )
    run_compare_spatial(ctx)
    args = draw.call_args.args
    data, ref_data = args[4:6]
    assert data.dims == ("latitude", "longitude")
    assert (ref_data is not None) == comparable
    assert ctx.stats[var].ref_available_spatial == comparable
    assert ctx.stats[var].label_value == label
    if label is not None:
        assert f"[statistic={label}]" in args[9]
    if not comparable:
        assert args[10] == "Validation only\nNo comparable reference"
    if var.startswith("pressure_level/"):
        assert "[pressure_level=500]" in args[9]
        assert float(ref_data.mean()) == 2.0


def test_all_nan_declared_mean_stays_visible(
    statistic_context: RunContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = statistic_context
    ctx.variables = ["wind_u_10m"]
    ctx.validation_ds["wind_u_10m"].loc[{"statistic": "mean"}] = np.nan
    draw = Mock()
    monkeypatch.setattr(
        "scripts.validation.compare_spatial.plt.subplots",
        Mock(return_value=(Mock(), np.full((1, 3), Mock()))),
    )
    monkeypatch.setattr("scripts.validation.compare_spatial.plt.close", Mock())
    monkeypatch.setattr(
        "scripts.validation.compare_spatial._draw_spatial_triplet", draw
    )
    run_compare_spatial(ctx)
    assert draw.call_args.args[4].isnull().all()
    assert ctx.stats["wind_u_10m"].label_value == "mean"
    mean = ctx.stats["wind_u_10m"].val_spatial_mean
    assert mean is not None
    assert np.isnan(mean)


@pytest.mark.parametrize("reference", [False, True])
def test_all_nan_selected_mean_renders_without_switching_statistic(
    statistic_context: RunContext,
    reference: bool,
) -> None:
    ctx = statistic_context
    ctx.variables = ["wind_u_10m"]
    ctx.validation_ds["wind_u_10m"].loc[{"statistic": "mean"}] = np.nan
    if not reference:
        assert ctx.reference_ds is not None
        ctx.reference_ds = ctx.reference_ds.drop_vars("wind_u_10m")
    run_compare_spatial(ctx)
    assert ctx.stats["wind_u_10m"].label_value == "mean"
    assert (ctx.output_dir / "spatial_wind_u_10m.png").exists()


def test_spatial_color_range_uses_available_values_without_hiding_nan_slice() -> None:
    assert _spatial_color_range(np.array([]), np.array([2.0, 7.0])) == (
        2.0,
        7.0,
    )
    assert _spatial_color_range(np.array([]), np.array([])) == (0.0, 1.0)


@pytest.mark.parametrize("wind", [False, True])
def test_spatial_statistics_preserve_values_and_extrema(wind: bool) -> None:
    data = xr.DataArray([[350.0, np.nan], [10.0, np.nan]], dims=("y", "x"))
    if wind:
        data.attrs.update(standard_name="wind_from_direction", units="degree")
    stats = VariableStats(name="test")
    val_clean, ref_clean = _compute_spatial_stats(data, data.copy(), stats)
    np.testing.assert_array_equal(val_clean, [350.0, 10.0])
    np.testing.assert_array_equal(ref_clean, val_clean)
    for prefix in ("val", "ref"):
        assert getattr(stats, f"{prefix}_spatial_min") == 10.0
        assert getattr(stats, f"{prefix}_spatial_max") == 350.0
        assert getattr(stats, f"{prefix}_spatial_mean") == pytest.approx(
            0.0 if wind else 180.0, abs=1e-10
        )


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize(
    ("delta", "outcome"),
    [
        ("0h", "pass"),
        ("6h", "pass"),
        ("6h1s", "warn"),
        ("24h", "warn"),
        ("24h1s", "fail"),
    ],
)
def test_reference_time_drift_boundaries(
    direction: int,
    delta: str,
    outcome: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    requested = pd.Timestamp("2026-11-03T12")
    actual = requested + direction * pd.Timedelta(delta)
    reference = xr.Dataset(coords={"time": [actual]})
    warning = Mock()
    monkeypatch.setattr(compare_spatial.log, "warning", warning)
    if outcome == "fail":
        with pytest.raises(ValueError, match="exceeds 24 hours") as error:
            select_reference_time(reference, requested)
        assert str(requested) in str(error.value)
        assert str(actual) in str(error.value)
    else:
        selected, message = select_reference_time(reference, requested)
        assert (message is not None) == (outcome == "warn")
        assert pd.Timestamp(selected.time.item()) == actual
        assert warning.call_count == (1 if outcome == "warn" else 0)


def test_empty_reference_fails_clearly() -> None:

    with pytest.raises(ValueError, match="Reference archive is empty"):
        select_reference_time(
            xr.Dataset(coords={"time": pd.DatetimeIndex([])}),
            pd.Timestamp("2026-11-03"),
        )


def test_sparse_spatial_selection_is_per_variable(sparse_context: RunContext) -> None:
    ctx = sparse_context
    run_compare_spatial(ctx)
    static = ctx.stats["geopotential_height_surface"]
    ordinary = ctx.stats["temperature_2m"]
    control = ctx.stats["pressure_level/geopotential"]
    assert static.spatial_member == control.spatial_member == 0
    assert ordinary.spatial_member == 25
    assert static.val_spatial_mean == 100.0
    assert control.val_spatial_mean == 5000.0
    assert ordinary.val_spatial_mean == 2.0
    assert "lead=0h" in (static.spatial_time_label or "")
    assert "lead=150h" in (ordinary.spatial_time_label or "")
    assert static.ref_spatial_time_label == "2026-11-03T00:00:00"
    assert ordinary.ref_spatial_time_label == "2026-11-09T06:00:00"
    assert ctx.ensemble_member == 25
    assert "lead=150h" in (ctx.spatial_time_label or "")


def test_drift_warning_persists_in_report(sparse_context: RunContext) -> None:

    ctx = sparse_context
    ctx.variables = ["temperature_2m"]
    assert ctx.reference_ds is not None
    ctx.reference_ds = ctx.reference_ds.sel(time=slice(None, "2026-11-08T18"))
    run_compare_spatial(ctx)
    stats = ctx.stats_for("temperature_2m")
    assert stats.reference_time_warning is not None
    report = "\n".join(_spatial_table(stats, ctx))
    assert "Warning" in report
    assert "2026-11-09 06:00:00" in report
    assert "2026-11-08 18:00:00" in report
    assert str(pd.Timedelta("12h")) in report


def test_variable_without_reference_skips_drift_check(
    sparse_context: RunContext,
) -> None:
    ctx = sparse_context
    ctx.variables = ["temperature_2m"]
    assert ctx.reference_ds is not None
    ctx.reference_ds = ctx.reference_ds.drop_vars("temperature_2m").isel(
        time=slice(0, 0)
    )
    run_compare_spatial(ctx)
    stats = ctx.stats_for("temperature_2m")
    assert stats.val_spatial_mean == 2.0
    assert not stats.ref_available_spatial
    assert stats.reference_time_warning is None


@pytest.mark.parametrize("unit", ["ns", "us"])
@pytest.mark.parametrize("virtual", [False, True])
def test_spatial_snapshot_preserves_requested_lead_and_checks_reference(
    sparse_context: RunContext,
    unit: str,
    virtual: bool,
) -> None:
    ctx = sparse_context
    ctx.is_virtual = virtual
    ctx.validation_ds = ctx.validation_ds.assign_coords(
        lead_time=ctx.validation_ds.lead_time.values.astype(f"timedelta64[{unit}]")
    )
    assert ctx.validation_ds.lead_time.dtype == np.dtype(f"timedelta64[{unit}]")
    assert ctx.reference_ds is not None
    snapshot = _select_forecast_snapshot(
        ctx.validation_ds, ctx.reference_ds, ctx.init_time, "150"
    )
    var = "temperature_2m"
    stats = ctx.stats_for(var)
    selected, reference, comparable = _variable_spatial_snapshot(
        ctx, var, snapshot, ctx.reference_ds, stats
    )
    assert pd.Timedelta(selected.lead_time.item()) == pd.Timedelta("150h")
    assert pd.Timestamp(selected.valid_time.item()) == pd.Timestamp("2026-11-09T06")
    assert pd.Timestamp(reference.time.item()) == pd.Timestamp("2026-11-09T06")
    assert comparable
    assert stats.spatial_valid_time == "2026-11-09T06:00:00"
    stale_reference = ctx.reference_ds.isel(time=slice(0, 1))
    with pytest.raises(ValueError, match="exceeds 24 hours") as error:
        _variable_spatial_snapshot(ctx, var, snapshot, stale_reference, stats)
    assert "2026-11-09 06:00:00" in str(error.value)
    assert "2026-11-03 00:00:00" in str(error.value)


@pytest.mark.parametrize("time", [None, "2026-11-03T06:00:00"])
def test_analysis_snapshot_selects_requested_time_and_checks_reference(
    sparse_context: RunContext,
    time: str | None,
) -> None:
    ctx = sparse_context
    ctx.is_virtual = False
    ctx.validation_ds = (
        ctx.validation_ds[["temperature_2m"]]
        .isel(lead_time=0, ensemble_member=0, drop=True)
        .drop_vars("valid_time")
        .rename({"init_time": "time"})
    )
    assert ctx.reference_ds is not None
    requested = pd.Timestamp(time or "2026-11-03T00:00:00")
    snapshot = _select_analysis_snapshot(ctx.validation_ds, time)
    stats = ctx.stats_for("temperature_2m")
    selected, reference, comparable = _variable_spatial_snapshot(
        ctx, "temperature_2m", snapshot, ctx.reference_ds, stats
    )
    assert pd.Timestamp(selected.time.item()) == requested
    assert pd.Timestamp(reference.time.item()) == requested
    assert stats.spatial_valid_time == requested.isoformat()
    assert comparable
    stale_reference = ctx.reference_ds.isel(time=slice(0, 1)).assign_coords(
        time=[requested - pd.Timedelta("25h")]
    )
    with pytest.raises(ValueError, match="exceeds 24 hours"):
        _variable_spatial_snapshot(
            ctx, "temperature_2m", snapshot, stale_reference, stats
        )
