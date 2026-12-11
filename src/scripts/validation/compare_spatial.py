from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib import colormaps
from matplotlib.axes import Axes
from matplotlib.collections import Collection
from matplotlib.colors import AsinhNorm, Colormap, Normalize

from reformatters.common.logging import get_logger
from scripts.validation.utils import (
    RunContext,
    VariableStats,
    deterministic_reference_allowed,
    end_date_option,
    format_lead_time,
    get_spatial_dimensions,
    get_two_random_points,
    has_geographic_xy,
    init_time_option,
    is_forecast_dataset,
    is_virtual_store,
    lead_time_option,
    level_label,
    level_option,
    load_retried,
    load_zarr_dataset,
    output_dir_option,
    parse_lead_time,
    reference_url_option,
    report_mean,
    resolve_output_dir,
    resolve_reference_url,
    restrict_plot_coverage,
    scope_time_period,
    select_plot_member,
    select_random_ensemble_member,
    select_var_slice,
    select_variables_for_plotting,
    start_date_option,
    statistic_option,
    time_option,
    var_slug,
    variables_option,
)

log = get_logger(__name__)

_PRECIPITATION_VARIABLES = {
    "convective_precipitation_surface",
    "frozen_precipitation_surface",
    "large_scale_precipitation_surface",
    "precipitation_rate_surface",
    "precipitation_surface",
    "total_precipitation_surface",
    "total_snow_precipitation_surface",
}


def align_reference_spatially(ds: xr.Dataset, reference_ds: xr.Dataset) -> xr.Dataset:
    if has_geographic_xy(ds):
        # This dataset is global and labels longitude 0 to 360, so its bounds would
        # crop the reference to one hemisphere. Its latitude bounds still apply.
        return reference_ds.sel(latitude=slice(ds.latitude.max(), ds.latitude.min()))
    return reference_ds.sel(
        latitude=slice(ds.latitude.max(), ds.latitude.min()),
        longitude=slice(ds.longitude.min(), ds.longitude.max()),
    )


def _select_forecast_snapshot(
    ds: xr.Dataset,
    reference_ds: xr.Dataset,
    init_time: str | None,
    lead_time: str | None,
) -> xr.Dataset:
    rng = np.random.default_rng()

    if init_time is None:
        # Default to a recent-but-settled position (10 steps back) so the snapshot has
        # complete forecasts and all mid-archive-introduced variables present, instead
        # of a random init that may land in an early era with many not-yet-introduced
        # (all-NaN) variables. Tiny archives (< 10 inits) fall back to the first init.
        idx = max(-10, -ds.sizes["init_time"])
        selected_init_time = pd.Timestamp(ds.init_time.isel(init_time=idx).item())
    else:
        selected_init_time = pd.Timestamp(init_time)
    if lead_time is None:
        # Prefer leads whose valid time the reference covers; a lead past the
        # reference's last analysis compares against a snapshot hours older.
        candidate_leads = ds.lead_time.values
        ref_min = (
            pd.Timestamp(reference_ds.time.min().item())
            if reference_ds.sizes["time"]
            else pd.Timestamp.min
        )
        ref_max = (
            pd.Timestamp(reference_ds.time.max().item())
            if reference_ds.sizes["time"]
            else pd.Timestamp.max
        )
        covered = [
            lead
            for lead in candidate_leads
            if ref_min <= selected_init_time + pd.Timedelta(lead) <= ref_max
        ]
        selected_lead_time = rng.choice(covered or candidate_leads, 1)[0]
    else:
        selected_lead_time = parse_lead_time(lead_time)

    return ds.sel(init_time=selected_init_time, lead_time=selected_lead_time)


def select_reference_time(
    reference_ds: xr.Dataset, requested: pd.Timestamp
) -> tuple[xr.Dataset, str | None]:
    if not reference_ds.sizes["time"]:
        raise ValueError(
            f"Reference archive is empty; requested valid time {requested}"
        )
    selected = reference_ds.sel(time=requested, method="nearest")
    actual = pd.Timestamp(selected.time.item())
    drift = abs(actual - requested)
    message = (
        f"Requested valid time {requested}; reference time {actual}; difference {drift}"
    )
    if drift > pd.Timedelta(hours=24):
        raise ValueError(f"{message} exceeds 24 hours")
    warning = f"{message} exceeds 6 hours" if drift > pd.Timedelta(hours=6) else None
    if warning is not None:
        log.warning(warning)
    return selected, warning


def _select_analysis_snapshot(ds: xr.Dataset, time: str | None) -> xr.Dataset:
    if time is None:
        # Default to a recent-but-settled position (10 steps back); see
        # _select_forecast_snapshot. Tiny archives fall back to the first time.
        idx = max(-10, -ds.sizes["time"])
        selected_time = pd.Timestamp(ds.time.isel(time=idx).item())
    else:
        selected_time = pd.Timestamp(time)
    return ds.sel(time=selected_time)


def _downsample_for_plot(ds: xr.Dataset, max_plot_dim: int = 1000) -> xr.Dataset:
    spatial_dims = get_spatial_dimensions(ds)
    if len(spatial_dims) == 1:
        dim = spatial_dims[0]
        max_points = max_plot_dim**2
        stride = max(1, (ds.sizes[dim] + max_points - 1) // max_points)
        return ds.isel({dim: slice(None, None, stride)})
    strides: dict[str, int] = {}
    for dim in ("latitude", "longitude", "y", "x"):
        if dim in ds.dims and ds.sizes[dim] > max_plot_dim:
            strides[dim] = ds.sizes[dim] // max_plot_dim
    if strides:
        ds = ds.isel(
            {dim: slice(None, None, stride) for dim, stride in strides.items()}
        )
    return ds


def _format_spatial_time_label(ds: xr.Dataset, is_forecast: bool) -> str:
    if is_forecast:
        init_str = pd.Timestamp(ds.init_time.item()).strftime("%Y-%m-%dT%H:%M")
        lead = format_lead_time(pd.Timedelta(ds.lead_time.item()))
        return f"init={init_str}, lead={lead}"
    return pd.Timestamp(ds.time.item()).strftime("%Y-%m-%dT%H:%M")


def _compute_spatial_stats(
    data: xr.DataArray, ref_data: xr.DataArray | None, stats: VariableStats
) -> tuple[np.ndarray, np.ndarray]:
    """Update stats and return (data_clean, ref_clean) flattened arrays."""
    data_clean = data.values.flat[~np.isnan(data.values.flat)]
    if data_clean.size == 0:
        stats.val_spatial_min = stats.val_spatial_max = stats.val_spatial_mean = float(
            "nan"
        )
    else:
        stats.val_spatial_min = float(np.min(data_clean))
        stats.val_spatial_max = float(np.max(data_clean))
        stats.val_spatial_mean = float(report_mean(data))

    if ref_data is not None:
        ref_clean = ref_data.values.flat[~np.isnan(ref_data.values.flat)]
        stats.ref_available_spatial = True
        if ref_clean.size:
            stats.ref_spatial_min = float(np.min(ref_clean))
            stats.ref_spatial_max = float(np.max(ref_clean))
            stats.ref_spatial_mean = float(report_mean(ref_data))
    else:
        ref_clean = np.array([])
        stats.ref_available_spatial = False

    return data_clean, ref_clean


def _spatial_color_range(
    data_clean: np.ndarray,
    ref_clean: np.ndarray,
) -> tuple[float, float]:
    """Shared (vmin, vmax) for the reference and validation maps."""
    combined_clean = np.concatenate([data_clean, ref_clean])
    vmin = float(combined_clean.min()) if combined_clean.size else 0.0
    vmax = float(combined_clean.max()) if combined_clean.size else 1.0
    return vmin, vmax


def _spatial_color_scale(
    var: str, data_clean: np.ndarray, ref_clean: np.ndarray
) -> tuple[Normalize, Colormap | None, list[float] | None]:
    vmin, vmax = _spatial_color_range(data_clean, ref_clean)
    if var not in _PRECIPITATION_VARIABLES:
        return Normalize(vmin=vmin, vmax=vmax), None, None

    has_wet_values = (data_clean.size > 0 or ref_clean.size > 0) and vmax > 0
    upper = vmax if has_wet_values else 1.0
    norm = AsinhNorm(linear_width=0.01 * upper, vmin=0, vmax=upper)
    cmap = colormaps["viridis"].with_extremes(bad="white")
    ticks = (
        np.asarray(norm.inverse([0, 0.25, 0.5, 0.75, 1])).tolist()
        if has_wet_values
        else [0.0]
    )
    return norm, cmap, ticks


def _draw_spatial_map(
    ax: Axes, data: xr.DataArray, norm: Normalize, cmap: Colormap | None
) -> Collection:
    if len(get_spatial_dimensions(data)) == 1:
        figure = ax.get_figure()
        assert figure is not None
        bounds = ax.get_window_extent().transformed(figure.dpi_scale_trans.inverted())
        # Overlap squares to cover the longitude stretch of cells at high latitudes.
        marker_size = 4 * bounds.width * bounds.height * 72**2 / data.size
        return ax.scatter(
            data.longitude,
            data.latitude,
            c=data.values,
            s=marker_size,
            marker="s",
            linewidths=0,
            rasterized=True,
            norm=norm,
            cmap=cmap,
            plotnonfinite=cmap is not None,
        )
    return ax.pcolormesh(
        data.longitude, data.latitude, data.values, norm=norm, cmap=cmap
    )


def _draw_spatial_triplet(
    ax_ref: Axes,
    ax_val: Axes,
    ax_hist: Axes,
    var: str,
    data: xr.DataArray,
    ref_data: xr.DataArray | None,
    data_clean: np.ndarray,
    ref_clean: np.ndarray,
    units: str | None,
    ds_title: str,
    ref_title: str,
    share_axis_limits: bool,
) -> None:
    """Draw reference map, validation map, and histogram onto provided axes.

    `share_axis_limits` widens the validation map to the reference's extent as well, so
    the two maps cover one window. Pass False when the two label the same globe
    differently, which would otherwise squeeze each map into part of its axis.
    """
    norm, cmap, ticks = _spatial_color_scale(var, data_clean, ref_clean)
    tick_format = "{x:.2g}" if ticks is not None else None

    lon_min = float(data.longitude.min())
    lon_max = float(data.longitude.max())
    lat_min = float(data.latitude.min())
    lat_max = float(data.latitude.max())

    # Reference map
    if ref_data is not None:
        im1 = _draw_spatial_map(ax_ref, ref_data, norm, cmap)
        plt.colorbar(im1, ax=ax_ref, label=units or "", ticks=ticks, format=tick_format)
        if share_axis_limits:
            lon_min = min(lon_min, float(ref_data.longitude.min()))
            lon_max = max(lon_max, float(ref_data.longitude.max()))
            lat_min = min(lat_min, float(ref_data.latitude.min()))
            lat_max = max(lat_max, float(ref_data.latitude.max()))
    else:
        ax_ref.text(
            0.5,
            0.5,
            "No comparable\nreference field",
            ha="center",
            va="center",
            transform=ax_ref.transAxes,
            fontsize=12,
            color="gray",
        )
    ax_ref.set_title(ref_title, fontsize=10)
    ax_ref.set_aspect("auto")
    ax_ref.set_xlabel("Longitude")
    ax_ref.set_ylabel("Latitude")

    # Validation map
    im2 = _draw_spatial_map(ax_val, data, norm, cmap)
    plt.colorbar(im2, ax=ax_val, label=units or "", ticks=ticks, format=tick_format)
    ax_val.set_title(ds_title, fontsize=10)
    ax_val.set_aspect("auto")
    ax_val.set_xlabel("Longitude")
    ax_val.set_ylabel("Latitude")
    ax_val.set_xlim(lon_min, lon_max)
    ax_val.set_ylim(lat_min, lat_max)

    # Histogram
    if data_clean.size == 0:
        ax_hist.text(
            0.5,
            0.5,
            "All validation data is\nNaN at this step",
            ha="center",
            va="center",
            transform=ax_hist.transAxes,
            fontsize=12,
            color="gray",
        )
        return

    if ref_data is not None and ref_clean.size:
        data_min = min(np.min(data_clean), np.min(ref_clean))
        data_max = max(np.max(data_clean), np.max(ref_clean))
        ax_hist.hist(
            ref_clean,
            bins=40,
            alpha=0.7,
            label=ref_title.splitlines()[0] if ref_title else "reference",
            color="blue",
            range=(data_min, data_max),
            density=True,
            stacked=True,
        )
    else:
        data_min = float(np.min(data_clean))
        data_max = float(np.max(data_clean))

    ax_hist.hist(
        data_clean,
        bins=40,
        alpha=0.7,
        label=ds_title.splitlines()[0] if ds_title else "validation",
        color="red",
        range=(data_min, data_max),
        density=True,
        stacked=True,
    )
    if data_min != data_max:
        ax_hist.set_xlim(data_min, data_max)
    if var in _PRECIPITATION_VARIABLES:
        ax_hist.set_yscale("log")
    ax_hist.set_xlabel(units or "")
    ax_hist.set_ylabel("Density")
    ax_hist.set_title(f"Distribution\n{var}", fontsize=10)
    ax_hist.legend(fontsize="small", frameon=False)
    ax_hist.grid(True, alpha=0.3)


def _reference_data(
    ref_ds: xr.Dataset, var: str, slice_sel: dict[str, object], stats: VariableStats
) -> xr.DataArray | None:
    """Reference field for `var` at the sampled level, or None if not comparable."""
    if not deterministic_reference_allowed(stats) or var not in ref_ds.data_vars:
        return None
    level_sel = {
        dim: value for dim, value in slice_sel.items() if dim != stats.label_dim
    }
    ref_data = ref_ds[var]
    if level_sel:
        dim = next(iter(level_sel))
        if dim not in ref_data.dims:
            return None  # reference lacks this level dim; nothing to compare against
        ref_data = ref_data.sel(level_sel, method="nearest")
    return load_retried(ref_data)


def _variable_spatial_snapshot(
    ctx: RunContext,
    var: str,
    snapshot: xr.Dataset,
    reference_ds: xr.Dataset,
    stats: VariableStats,
) -> tuple[xr.Dataset, xr.Dataset, bool]:
    is_forecast = is_forecast_dataset(ctx.validation_ds)
    append_dim = "init_time" if is_forecast else "time"
    position = pd.Timestamp(snapshot[append_dim].item())
    covered = restrict_plot_coverage(ctx, var, ctx.validation_ds, position)
    covered, member = select_plot_member(covered, ctx.ensemble_member)
    ds = covered.sel({append_dim: position})
    if is_forecast:
        lead = pd.Timedelta(snapshot.lead_time.item())
        if lead not in ds.get_index("lead_time"):
            lead = ds.lead_time.values[0]
        ds = ds.sel(lead_time=lead)
    ds = _downsample_for_plot(ds)
    valid_time = pd.Timestamp(ds.valid_time.item() if is_forecast else ds.time.item())
    stats.spatial_member = member
    stats.spatial_valid_time = valid_time.isoformat()
    stats.reference_time_warning = None
    ref_ds = reference_ds
    comparable = (
        deterministic_reference_allowed(stats)
        and var in ref_ds.data_vars
        and (stats.level_dim is None or stats.level_dim in ref_ds[var].dims)
    )
    stats.ref_spatial_time_label = None
    if comparable:
        ref_ds, stats.reference_time_warning = select_reference_time(ref_ds, valid_time)
        ref_time_label = pd.Timestamp(ref_ds.time.item()).isoformat()
        stats.ref_spatial_time_label = ref_time_label
    return ds, ref_ds, comparable


def run_compare_spatial(ctx: RunContext) -> None:
    """Produce per-variable spatial comparison plots in ctx.output_dir."""
    assert ctx.reference_ds is not None, "compare-spatial requires a reference dataset"

    # Spatial plots are over a single member; ctx.validation_ds keeps the full
    # ensemble dim so the availability scan can see every member.
    validation_ds = ctx.validation_ds
    if "ensemble_member" in validation_ds.dims and ctx.ensemble_member is None:
        _, ctx.ensemble_member = select_random_ensemble_member(validation_ds)
        log.info(f"Ensemble member (random): {ctx.ensemble_member}")

    is_forecast = is_forecast_dataset(validation_ds)
    spatially_aligned_ref = align_reference_spatially(validation_ds, ctx.reference_ds)
    snapshot = (
        _select_forecast_snapshot(
            validation_ds, spatially_aligned_ref, ctx.init_time, ctx.lead_time
        )
        if is_forecast
        else _select_analysis_snapshot(validation_ds, ctx.time)
    )
    ctx.spatial_time_label = _format_spatial_time_label(snapshot, is_forecast)
    val_label = validation_ds.attrs.get("name", "validation")
    ref_label = ctx.reference_ds.attrs.get("name", "reference")
    log.info(
        f"compare-spatial: {len(ctx.variables)} variables at {ctx.spatial_time_label}"
    )

    for var in ctx.variables:
        stats = ctx.stats_for(var)
        slice_sel = select_var_slice(ctx, var, stats)
        level_note = level_label(stats)
        ds, ref_ds, comparable = _variable_spatial_snapshot(
            ctx, var, snapshot, spatially_aligned_ref, stats
        )
        member = stats.spatial_member
        assert stats.spatial_valid_time is not None
        valid_time = pd.Timestamp(stats.spatial_valid_time)
        val_time_label = _format_spatial_time_label(ds, is_forecast)
        ref_time_label = stats.ref_spatial_time_label or "n/a"

        data = ds[var]
        if slice_sel:
            data = data.sel(slice_sel)
        data = load_retried(data)
        ref_data = (
            _reference_data(ref_ds, var, slice_sel, stats) if comparable else None
        )
        data_clean, ref_clean = _compute_spatial_stats(data, ref_data, stats)

        stats.spatial_time_label = f"{val_time_label}, valid={valid_time.isoformat()}"
        if member is not None:
            stats.spatial_time_label += f", member={member}"
        stats.spatial_plot = f"spatial_{var_slug(var)}.png"

        ds_title = val_label
        if member is not None:
            ds_title += f" (ensemble {member})"
        ds_title += (
            f"\n{var}{level_note} @ {val_time_label}\nvalid={valid_time.isoformat()}"
        )
        ref_title = (
            f"{ref_label}\n{var}{level_note} @ {ref_time_label}"
            if ref_data is not None
            else "Validation only\nNo comparable reference"
        )

        if stats.reference_time_warning is not None:
            warning = stats.reference_time_warning.replace("; ", "\n")
            ref_title += f"\nWARNING: {warning}"

        # Per-variable figure
        fig_v, axes_v = plt.subplots(1, 3, figsize=(15, 3.375), squeeze=False)
        _draw_spatial_triplet(
            axes_v[0, 0],
            axes_v[0, 1],
            axes_v[0, 2],
            var,
            data,
            ref_data,
            data_clean,
            ref_clean,
            stats.units,
            ds_title,
            ref_title,
            share_axis_limits=not has_geographic_xy(validation_ds),
        )
        fig_v.tight_layout()
        fig_v.savefig(ctx.output_dir / stats.spatial_plot, dpi=80, bbox_inches="tight")
        plt.close(fig_v)

        ref_note = (
            f"ref[{stats.ref_spatial_min:.3g}, {stats.ref_spatial_max:.3g}]"
            if stats.ref_available_spatial and stats.ref_spatial_min is not None
            else "ref=n/a"
        )
        log.info(
            f"  spatial {var}: val[{stats.val_spatial_min:.3g}, "
            f"{stats.val_spatial_max:.3g}] mean={stats.val_spatial_mean:.3g} {ref_note}"
        )


def compare_spatial(
    validation_url: str,
    reference_url: str | None = reference_url_option,
    variables: list[str] | None = variables_option,
    show_plot: bool = False,
    init_time: str | None = init_time_option,
    lead_time: str | None = lead_time_option,
    time: str | None = time_option,
    start_date: str | None = start_date_option,
    end_date: str | None = end_date_option,
    level: float | None = level_option,
    statistic: str | None = statistic_option,
    output_dir: Path | None = output_dir_option,
) -> None:
    """Create per-variable spatial comparison plots between two zarr datasets."""
    log.info(f"Loading validation dataset: {validation_url}")
    validation_ds = load_zarr_dataset(validation_url)
    if start_date or end_date:
        validation_ds = scope_time_period(validation_ds, start_date, end_date)

    is_forecast = is_forecast_dataset(validation_ds)
    log.info(f"Detected {'forecast' if is_forecast else 'analysis'} dataset")

    reference_url = resolve_reference_url(reference_url)
    log.info(f"Loading reference dataset: {reference_url}")
    reference_ds = load_zarr_dataset(reference_url)

    selected_vars = select_variables_for_plotting(validation_ds, variables)

    point1_sel, point2_sel, (lat1, lon1), (lat2, lon2) = get_two_random_points(
        validation_ds
    )

    out = resolve_output_dir(validation_url, output_dir)
    log.info(f"output dir: {out}")

    ctx = RunContext(
        output_dir=out,
        validation_url=validation_url,
        reference_url=reference_url,
        validation_ds=validation_ds,
        reference_ds=reference_ds,
        started_at=pd.Timestamp.now(tz="UTC"),
        point1_sel=point1_sel,
        point2_sel=point2_sel,
        point1_lat=lat1,
        point1_lon=lon1,
        point2_lat=lat2,
        point2_lon=lon2,
        ensemble_member=None,
        variables=selected_vars,
        is_virtual=is_virtual_store(validation_url),
        level_override=level,
        statistic_override=statistic,
        init_time=init_time,
        lead_time=lead_time,
        time=time,
    )
    run_compare_spatial(ctx)

    if show_plot:
        plt.show()
