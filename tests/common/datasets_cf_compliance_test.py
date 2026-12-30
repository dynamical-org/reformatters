import json
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from difflib import get_close_matches
from pathlib import Path
from typing import Any, get_args

import cf_xarray  # noqa: F401 - needed for ds.cf accessor
import pytest
import xarray as xr

from reformatters.common import validation
from reformatters.common.config_models import DataVar
from reformatters.common.dynamical_dataset import DynamicalDataset
from reformatters.common.types import Dim
from reformatters.common.virtual_region_job import VirtualRegionJob
from reformatters.noaa.rrfs.template_config import NoaaRrfsForecastTemplateConfig
from tests.dataset_helpers import IMPLEMENTED_DATASETS

# Downloaded from https://codes.ecmwf.int/parameter-database/api/v1/param/?format=json
ECMWF_PARAMS_PATH = Path(__file__).parent / "ecmwf_params.json"
ECMWF_PARAM_DB_URL = "https://codes.ecmwf.int/grib/param-db/"

# Downloaded from https://cfconventions.org/Data/cf-standard-names/current/src/cf-standard-name-table.xml
CF_STANDARD_NAME_TABLE_PATH = Path(__file__).parent / "cf-standard-name-table.xml"


@pytest.fixture(scope="module")
def template_dataset() -> Iterator[Callable[[Path], xr.Dataset]]:
    datasets: dict[Path, xr.Dataset] = {}
    with ExitStack() as stack:

        def open_template(path: Path) -> xr.Dataset:
            if path not in datasets:
                ds = xr.open_zarr(path)
                stack.callback(ds.close)
                datasets[path] = ds
            return datasets[path]

        yield open_template


@pytest.fixture(scope="session")
def ecmwf_params() -> list[dict[str, Any]]:
    """Load the ECMWF parameter database from the local JSON file."""
    with open(ECMWF_PARAMS_PATH) as f:
        params: list[dict[str, Any]] = json.load(f)
        return params


@pytest.fixture(scope="session")
def ecmwf_shortnames(ecmwf_params: list[dict[str, Any]]) -> set[str]:
    """Get all ECMWF shortnames."""
    return {p["shortname"] for p in ecmwf_params}


@pytest.fixture(scope="session")
def ecmwf_names(ecmwf_params: list[dict[str, Any]]) -> set[str]:
    """Get all ECMWF parameter names (long names)."""
    return {p["name"] for p in ecmwf_params}


@pytest.fixture(scope="session")
def ecmwf_shortname_to_id(ecmwf_params: list[dict[str, Any]]) -> dict[str, int]:
    """Map ECMWF shortnames to their parameter IDs for linking."""
    return {p["shortname"]: p["id"] for p in ecmwf_params}


@pytest.fixture(scope="session")
def ecmwf_name_to_id(ecmwf_params: list[dict[str, Any]]) -> dict[str, int]:
    """Map ECMWF names to their parameter IDs for linking."""
    return {p["name"]: p["id"] for p in ecmwf_params}


@pytest.fixture(scope="session")
def ecmwf_shortname_to_names(ecmwf_params: list[dict[str, Any]]) -> dict[str, set[str]]:
    """Map ECMWF shortnames to all long names that share that shortname."""
    result: dict[str, set[str]] = {}
    for p in ecmwf_params:
        result.setdefault(p["shortname"], set()).add(p["name"])
    return result


@pytest.fixture(scope="session")
def ecmwf_shortname_to_canonical(
    ecmwf_params: list[dict[str, Any]],
) -> dict[str, tuple[int, str]]:
    """Map each ECMWF shortname to its canonical (lowest-id) (id, name) pair.

    When a shortname is re-published in extended / vendor-local GRIB tables with
    different capitalization (e.g. "tcc" exists as id 164 'Total cloud cover' AND
    id 228164 'Total Cloud Cover'), the lowest-id entry is treated as canonical.
    """
    result: dict[str, tuple[int, str]] = {}
    for p in ecmwf_params:
        shortname = p["shortname"]
        if shortname not in result or p["id"] < result[shortname][0]:
            result[shortname] = (p["id"], p["name"])
    return result


@pytest.fixture(scope="session")
def cf_standard_name_to_canonical_units() -> dict[str, str]:
    """
    Load the CF Standard Name Table from the local XML file.
    Returns a dict mapping standard_name -> canonical_units.
    """
    xml = ET.parse(CF_STANDARD_NAME_TABLE_PATH).getroot()  # noqa: S314 trusted local file
    result: dict[str, str] = {}
    for entry in xml.findall(".//entry"):
        standard_name = entry.get("id")
        canonical_units_elem = entry.find("canonical_units")
        if standard_name is not None and canonical_units_elem is not None:
            # A dimensionless entry (e.g. soil_type) carries an empty element.
            result[standard_name] = canonical_units_elem.text or ""
    return result


# These datasets reference their source's native chunks, whose spatial axes are
# geographic, so their x/y dimension coordinates carry latitude/longitude metadata
# rather than the projection coordinate metadata x/y otherwise implies. Their own
# template config tests cover that metadata.
GEOGRAPHIC_XY_DATASET_IDS = {
    "google-weathernext2-forecast-historical-virtual",
    "google-weathernext2-forecast-operational-virtual",
    "google-weathernext3-forecast-15-day-0-1-degree-virtual",
    "google-weathernext3-forecast-15-day-0-05-degree-virtual",
    "google-weathernext3-forecast-48-hour-0-1-degree",
    "google-weathernext3-forecast-48-hour-0-1-degree-virtual",
    "google-weathernext3-forecast-48-hour-0-05-degree-virtual",
}


@pytest.mark.parametrize(
    "dataset", IMPLEMENTED_DATASETS, ids=[d.dataset_id for d in IMPLEMENTED_DATASETS]
)
def test_cf_latitude_longitude_recognized(
    dataset: DynamicalDataset[Any, Any],
    template_dataset: Callable[[Path], xr.Dataset],
) -> None:
    """
    Ensure latitude and longitude coordinates are recognized as CF coordinates.
    CF requires these to have standard_name and units attributes.
    Latitude/longitude dimension coordinates should also have axis attributes.
    """
    template_config = dataset.template_config
    template_path = template_config.template_path()

    ds = template_dataset(template_path)

    _check_cf_spatial_coordinates(ds, dataset.dataset_id)


def _check_cf_spatial_coordinates(ds: xr.Dataset, dataset_id: str) -> None:
    # Check if this is a projected coordinate system (has x, y as dimension coords)
    if "x" in ds.dims and "y" in ds.dims:
        assert "x" in ds.coords
        assert "y" in ds.coords
        is_projected = True
    elif "latitude" in ds.dims and "longitude" in ds.dims:
        assert "latitude" in ds.coords
        assert "longitude" in ds.coords
        is_projected = False
    elif "latitude" in ds.coords and "longitude" in ds.coords:
        spatial_dims = validation._spatial_dims(ds)
        assert len(spatial_dims) == 1
        assert ds.latitude.dims == spatial_dims
        assert ds.longitude.dims == spatial_dims
        is_projected = False
    else:
        raise ValueError(
            f"Unknown spatial coordinate dimensions for dataset {dataset_id}. "
            f"Expected latitude/longitude or x/y as dimension coordinates, "
            f"or latitude/longitude on one spatial dimension."
        )

    # Check latitude is recognized
    if "latitude" in ds.coords:
        assert "latitude" in ds.cf.coordinates, (
            f"latitude coordinate not recognized by cf_xarray. "
            f"Ensure it has standard_name='latitude', units='degree_north'. "
            f"Current attrs: {dict(ds['latitude'].attrs)}"
        )
        # Verify latitude attrs are CF compliant
        lat_attrs = ds["latitude"].attrs
        assert lat_attrs.get("standard_name") == "latitude", (
            f"latitude missing standard_name='latitude', got: {lat_attrs.get('standard_name')}"
        )
        assert lat_attrs.get("units") == "degree_north", (
            f"latitude missing units='degree_north', got: {lat_attrs.get('units')}"
        )
        # Only check for axis if latitude is a dimension coordinate (not projected)
        if "latitude" in ds.dims:
            assert lat_attrs.get("axis") == "Y", (
                f"latitude missing axis='Y', got: {lat_attrs.get('axis')}"
            )

    # Check longitude is recognized
    if "longitude" in ds.coords:
        assert "longitude" in ds.cf.coordinates, (
            f"longitude coordinate not recognized by cf_xarray. "
            f"Ensure it has standard_name='longitude', units='degree_east'. "
            f"Current attrs: {dict(ds['longitude'].attrs)}"
        )
        # Verify longitude attrs are CF compliant
        lon_attrs = ds["longitude"].attrs
        assert lon_attrs.get("standard_name") == "longitude", (
            f"longitude missing standard_name='longitude', got: {lon_attrs.get('standard_name')}"
        )
        assert lon_attrs.get("units") == "degree_east", (
            f"longitude missing units='degree_east', got: {lon_attrs.get('units')}"
        )
        # Only check for axis if longitude is a dimension coordinate (not projected)
        if "longitude" in ds.dims:
            assert lon_attrs.get("axis") == "X", (
                f"longitude missing axis='X', got: {lon_attrs.get('axis')}"
            )

    # For projected datasets, check x and y have correct CF attributes.
    # CF names the axes of a rotated pole grid grid_longitude/grid_latitude,
    # in degrees, rather than the projection_[xy]_coordinate of a metre based grid.
    if is_projected and dataset_id not in GEOGRAPHIC_XY_DATASET_IDS:
        rotated_pole = (
            ds["spatial_ref"].attrs.get("grid_mapping_name")
            == "rotated_latitude_longitude"
        )
        expected_x_standard_name = (
            "grid_longitude" if rotated_pole else "projection_x_coordinate"
        )
        expected_y_standard_name = (
            "grid_latitude" if rotated_pole else "projection_y_coordinate"
        )
        if "x" in ds.coords:
            x_attrs = ds["x"].attrs
            assert x_attrs.get("standard_name") == expected_x_standard_name, (
                f"x missing standard_name='{expected_x_standard_name}', got: {x_attrs.get('standard_name')}"
            )
            assert x_attrs.get("axis") == "X", (
                f"x missing axis='X', got: {x_attrs.get('axis')}"
            )
        if "y" in ds.coords:
            y_attrs = ds["y"].attrs
            assert y_attrs.get("standard_name") == expected_y_standard_name, (
                f"y missing standard_name='{expected_y_standard_name}', got: {y_attrs.get('standard_name')}"
            )
            assert y_attrs.get("axis") == "Y", (
                f"y missing axis='Y', got: {y_attrs.get('axis')}"
            )


@pytest.fixture
def auxiliary_lat_lon_dataset() -> xr.Dataset:
    return xr.Dataset(
        {"temperature": ("cell", [280.0, 281.0])},
        coords={
            "latitude": (
                "cell",
                [45.0, 46.0],
                {"standard_name": "latitude", "units": "degree_north"},
            ),
            "longitude": (
                "cell",
                [5.0, 6.0],
                {"standard_name": "longitude", "units": "degree_east"},
            ),
        },
    )


def test_cf_spatial_coordinates_accept_auxiliary_lat_lon_without_axis(
    auxiliary_lat_lon_dataset: xr.Dataset,
) -> None:
    _check_cf_spatial_coordinates(auxiliary_lat_lon_dataset, "unstructured-forecast")


@pytest.mark.parametrize("coord", ["latitude", "longitude"])
@pytest.mark.parametrize("attr", ["standard_name", "units"])
def test_cf_spatial_coordinates_reject_missing_auxiliary_metadata(
    auxiliary_lat_lon_dataset: xr.Dataset, coord: str, attr: str
) -> None:
    del auxiliary_lat_lon_dataset[coord].attrs[attr]

    with pytest.raises(AssertionError):
        _check_cf_spatial_coordinates(
            auxiliary_lat_lon_dataset, "unstructured-forecast"
        )


def test_cf_spatial_coordinates_reject_auxiliary_longitude_on_another_dimension(
    auxiliary_lat_lon_dataset: xr.Dataset,
) -> None:
    ds = auxiliary_lat_lon_dataset.assign_coords(
        longitude=("other", [5.0, 6.0], auxiliary_lat_lon_dataset.longitude.attrs)
    )

    with pytest.raises(AssertionError):
        _check_cf_spatial_coordinates(ds, "unstructured-forecast")


@pytest.mark.parametrize(
    "dataset", IMPLEMENTED_DATASETS, ids=[d.dataset_id for d in IMPLEMENTED_DATASETS]
)
def test_cf_time_coordinates_recognized(
    dataset: DynamicalDataset[Any, Any],
    template_dataset: Callable[[Path], xr.Dataset],
) -> None:
    """
    Ensure time-related coordinates are recognized by cf_xarray.
    CF convention requires time coordinates to have standard_name and appropriate units.
    """
    template_config = dataset.template_config
    template_path = template_config.template_path()

    ds = template_dataset(template_path)

    # Analysis dataset: just time coordinate
    if "time" in ds.coords:
        assert "init_time" not in ds.coords
        assert "lead_time" not in ds.coords

    # Forecast dataset: init_time and lead_time coordinates
    if "init_time" in ds.coords:
        assert "lead_time" in ds.coords
        assert "time" not in ds.coords

    # Check for time coordinate (used in analysis datasets)
    if "time" in ds.coords and "time" in ds.dims:
        time_attrs = ds["time"].attrs
        assert time_attrs.get("standard_name") == "time", (
            f"time coordinate missing standard_name='time', got: {time_attrs.get('standard_name')}"
        )
        assert time_attrs.get("axis") == "T", (
            f"time coordinate missing axis='T', got: {time_attrs.get('axis')}"
        )

    # Check for init_time coordinate (used in forecast datasets)
    if "init_time" in ds.coords and "init_time" in ds.dims:
        init_time_attrs = ds["init_time"].attrs
        assert init_time_attrs.get("standard_name") == "forecast_reference_time", (
            f"init_time coordinate missing standard_name='forecast_reference_time', got: {init_time_attrs.get('standard_name')}"
        )

    # Check for lead_time coordinate (used in forecast datasets)
    if "lead_time" in ds.coords and "lead_time" in ds.dims:
        lead_time_attrs = ds["lead_time"].attrs
        assert lead_time_attrs.get("standard_name") == "forecast_period", (
            f"lead_time coordinate missing standard_name='forecast_period', got: {lead_time_attrs.get('standard_name')}"
        )

    # Check for valid_time coordinate
    if "valid_time" in ds.coords:
        valid_time_attrs = ds["valid_time"].attrs
        assert valid_time_attrs.get("standard_name") == "time", (
            f"valid_time coordinate missing standard_name='time', got: {valid_time_attrs.get('standard_name')}"
        )


@pytest.mark.parametrize(
    "dataset", IMPLEMENTED_DATASETS, ids=[d.dataset_id for d in IMPLEMENTED_DATASETS]
)
def test_cf_ensemble_member_recognized(
    dataset: DynamicalDataset[Any, Any],
    template_dataset: Callable[[Path], xr.Dataset],
) -> None:
    """
    Ensure ensemble_member coordinate is CF compliant where present.
    """
    template_config = dataset.template_config
    template_path = template_config.template_path()

    ds = template_dataset(template_path)

    if "ensemble_member" in ds.coords:
        ens_attrs = ds["ensemble_member"].attrs
        assert ens_attrs.get("standard_name") == "realization", (
            f"ensemble_member missing standard_name='realization', got: {ens_attrs.get('standard_name')}"
        )


# The CF axis attribute every dimension coordinate must carry, keyed by
# dimension name. None means the dimension is not one of the CF X/Y/Z/T axes
# (forecast time components, ensemble realization, statistic) and must declare
# no axis. Coordinates that are not dimensions (e.g. HRRR's 2D latitude/longitude
# on a projected grid, valid_time, spatial_ref) must likewise declare no axis.
DIM_EXPECTED_AXIS: dict[str, str | None] = {
    "time": "T",
    # init_time/lead_time are identified by standard_name (forecast_reference_time /
    # forecast_period), not axis; CF reserves axis="T" for the single time axis.
    "init_time": None,
    "lead_time": None,
    "ensemble_member": None,
    "latitude": "Y",
    "longitude": "X",
    "x": "X",
    "y": "Y",
    "cell": None,
    "statistic": None,
    # Lookup keys into a yearly cycle, not a point in time.
    "day_of_year": None,
    "hour": None,
    "pressure_level": "Z",
    "model_level": "Z",
    "height_above_mean_sea_level": "Z",
    "depth_below_ground": "Z",
}
# Force a decision here whenever a new dimension is added to the Dim type.
assert set(DIM_EXPECTED_AXIS) == set(get_args(Dim.__value__))


@pytest.mark.parametrize(
    "dataset", IMPLEMENTED_DATASETS, ids=[d.dataset_id for d in IMPLEMENTED_DATASETS]
)
def test_cf_dimension_coordinate_axis(
    dataset: DynamicalDataset[Any, Any],
) -> None:
    """
    Every dimension coordinate carries exactly the CF axis its dimension
    requires (and dimensions that are not CF axes declare none). Coordinates
    that are not dimensions — e.g. 2D latitude/longitude on a projected grid —
    must not declare an axis at all.
    """
    dataset_dims = {
        dim for dims in dataset.template_config.dims.values() for dim in dims
    }
    errors: list[str] = []
    for coord in dataset.template_config.coords:
        axis = coord.attrs.axis
        if coord.name in dataset_dims:
            expected = DIM_EXPECTED_AXIS[coord.name]
            if axis != expected:
                errors.append(
                    f"Dimension coordinate '{coord.name}' must have axis={expected!r}, "
                    f"got {axis!r}."
                )
        elif axis is not None:
            errors.append(
                f"Non-dimension coordinate '{coord.name}' must not declare an axis, "
                f"got axis={axis!r}."
            )
    assert not errors, (
        f"CF axis errors in dataset '{dataset.dataset_id}':\n\n" + "\n\n".join(errors)
    )


@pytest.mark.parametrize(
    "dataset", IMPLEMENTED_DATASETS, ids=[d.dataset_id for d in IMPLEMENTED_DATASETS]
)
def test_cf_coordinates_have_long_name(
    dataset: DynamicalDataset[Any, Any],
    template_dataset: Callable[[Path], xr.Dataset],
) -> None:
    """
    Ensure all coordinates have a long_name attribute as recommended by CF.
    """
    template_config = dataset.template_config
    template_path = template_config.template_path()

    ds = template_dataset(template_path)

    for coord_name in ds.coords:
        # spatial_ref is a special CRS coordinate and doesn't need long_name
        if coord_name == "spatial_ref":
            continue
        coord_attrs = ds[coord_name].attrs
        assert "long_name" in coord_attrs, (
            f"Coordinate '{coord_name}' missing 'long_name' attribute. "
            f"CF conventions recommend all variables have a long_name. "
            f"Current attrs: {dict(coord_attrs)}"
        )


@pytest.mark.parametrize(
    "dataset", IMPLEMENTED_DATASETS, ids=[d.dataset_id for d in IMPLEMENTED_DATASETS]
)
def test_cf_data_variables_have_long_name(
    dataset: DynamicalDataset[Any, Any],
    template_dataset: Callable[[Path], xr.Dataset],
) -> None:
    """
    Ensure all data variables have a long_name attribute as required by CF.
    """
    template_config = dataset.template_config
    template_path = template_config.template_path()

    ds = template_dataset(template_path)

    for var_name in ds.data_vars:
        var_attrs = ds[var_name].attrs
        assert "long_name" in var_attrs, (
            f"Data variable '{var_name}' missing 'long_name' attribute. "
            f"CF conventions require all data variables have a long_name. "
            f"Current attrs: {dict(var_attrs)}"
        )
        assert isinstance(var_attrs["long_name"], str), (
            f"Data variable '{var_name}' has 'long_name' that is not a string. "
            f"Current value: {var_attrs['long_name']!r}"
        )
        assert var_attrs["long_name"] != "", (
            f"Data variable '{var_name}' has an empty 'long_name' attribute."
        )


# --- CF standard_name and units validation ---

# Variable names for which CF Conventions does NOT define a standard name.
# Standard names accepted for CF but not yet in a published table, with the canonical
# units the accepted entry defines. Move each to the table check by refreshing
# cf-standard-name-table.xml once the release carrying it is out.
CF_STANDARD_NAMES_PENDING_PUBLICATION: dict[str, str] = {
    # Accepted 2026-06-24, after table v94 was cut; covers frozen lake water as well as
    # frozen sea water, which is what HRRR's ice cover reports.
    # https://github.com/cf-convention/vocabularies/issues/271
    "floating_ice_area_fraction": "1",
}

ALLOWED_MISSING_STANDARD_NAME: set[str] = {
    "snow_albedo_surface",
    "sea_surface_height",
    "net_long_wave_radiation_run_total_atmosphere_top",
    "total_column_rain_water_atmosphere",
    # RRFS ceiling requires cloud-cover criteria; CF cloud_base_altitude does not.
    # CF condensed soil water includes ice; WTMP includes inland water as well as sea water.
    # CF surface_snow_density is snow cover; RRFS SDEN is the density of falling snow.
    # Remaining local diagnostics and size-restricted aerosol species lack exact CF quantities.
    "aerosol_emission_flux_atmosphere_dust_dry_below_10um",
    "aerosol_emission_flux_atmosphere_particulate_organic_matter_dry_below_2p5um",
    "average_mass_density_8m_total_aerosol_below_10um",
    "average_mass_density_8m_total_aerosol_below_2p5um",
    "categorical_precipitation_exceeding_100_year_average_recurrence_interval_run_total_surface",
    "categorical_precipitation_exceeding_100_year_average_recurrence_interval_surface",
    "categorical_precipitation_exceeding_10_year_average_recurrence_interval_run_total_surface",
    "categorical_precipitation_exceeding_10_year_average_recurrence_interval_surface",
    "categorical_precipitation_exceeding_2_year_average_recurrence_interval_run_total_surface",
    "categorical_precipitation_exceeding_2_year_average_recurrence_interval_surface",
    "categorical_precipitation_exceeding_5_year_average_recurrence_interval_run_total_surface",
    "categorical_precipitation_exceeding_5_year_average_recurrence_interval_surface",
    "cloud_ceiling_height",
    "column_integrated_mass_density_atmosphere_dust_dry_below_10um",
    "column_integrated_mass_density_atmosphere_dust_dry_below_2p5um",
    "column_integrated_mass_density_atmosphere_dust_dry_from_2p5_to_10um",
    "column_integrated_mass_density_atmosphere_particulate_organic_matter_dry_below_2p5um",
    "direct_evaporation_cease_soil_moisture_surface",
    "downdraft_convective_available_potential_energy_400_0mb",
    "effective_layer_shear_u_level_of_free_convection",
    "effective_layer_shear_v_level_of_free_convection",
    "effective_layer_storm_motion_u_level_of_free_convection",
    "effective_layer_storm_motion_v_level_of_free_convection",
    "exchange_coefficient_surface",
    "horizontal_moisture_convergence_30_0mb",
    "horizontal_moisture_convergence_850mb",
    "horizontal_moisture_convergence_950mb",
    "horizontal_moisture_convergence_atmosphere",
    "liquid_volumetric_soil_moisture",
    "mass_density_8m_dust_dry_below_2p5um",
    "mass_density_8m_dust_dry_from_2p5_to_10um",
    "mass_density_8m_particulate_organic_matter_dry_below_2p5um",
    "mass_density_height_atmosphere",
    "mass_density_height_base",
    "mass_density_height_top",
    "mass_grid_levels_surface",
    "maximum_lightning_atmosphere",
    "maximum_lightning_threat_1m",
    "maximum_lightning_threat_2m",
    "maximum_snow_albedo_surface",
    "minimal_stomatal_resistance_surface",
    "new_snow_density_surface",
    "number_of_soil_layers_in_root_zone_surface",
    "sublimation_evaporation_from_snow_surface",
    "updraft_helicity_5000_2000m",
    "velocity_grid_levels_surface",
    "water_temperature_surface",
    "wildfire_potential_surface",
    # GEFS aviation icing fields and two derived diagnostics; CF names none of them.
    # The 5-wave height is a zonally filtered field, not geopotential_height itself.
    "icing_probability",
    "icing_severity",
    "montgomery_stream_function_320k",
    "five_wave_geopotential_height_500mb",
    "snow_phase_change_heat_flux_surface",
    "percent_frozen_precipitation_surface",
    "categorical_snow_surface",
    "categorical_ice_pellets_surface",
    "categorical_freezing_rain_surface",
    "categorical_rain_surface",
    "categorical_precipitation_type_surface",
    # NASA IMERG quality index (dimensionless, no CF standard name)
    "precipitation_quality_index_surface",
    "flash_qpe_ffg_max_surface",
    "radar_quality_index",
    "maximum_estimated_hail_size",
    "bright_band_bottom_height",
    "bright_band_top_height",
    "composite_reflectivity_height",
    "composite_reflectivity_height_0_4000m",
    "echo_top_height_18dbz",
    "echo_top_height_30dbz",
    "echo_top_height_50dbz",
    "echo_top_height_50dbz_above_0c_isotherm",
    "echo_top_height_50dbz_above_minus_20c_isotherm",
    "echo_top_height_60dbz",
    "echo_top_height_60dbz_above_0c_isotherm",
    "echo_top_height_60dbz_above_minus_20c_isotherm",
    "flash_qpe_ari_01h_surface",
    "flash_qpe_ari_30m_surface",
    "flash_qpe_ffg_01h_surface",
    "maximum_estimated_hail_size_30min",
    "maximum_estimated_hail_size_60min",
    "probability_of_severe_hail",
    "seamless_hybrid_scan_reflectivity_height",
    "severe_hail_index",
    "vertically_integrated_ice_atmosphere",
    "vertically_integrated_liquid_density",
    "azimuthal_shear_0_2000m",
    "azimuthal_shear_3000_6000m",
    "rotation_track_0_2000m_30min",
    "rotation_track_0_2000m_60min",
    "rotation_track_3000_6000m_30min",
    "rotation_track_3000_6000m_60min",
    "soil_water_runoff",
    "qa",
    # snowfall_surface is a snow depth rate (m s-1); CF has no standard name for this quantity
    "snowfall_surface",
    # ECMWF S2S soil moisture is a mass per soil volume (kg m-3); CF does not name it.
    "soil_moisture_0_20cm",
    "soil_moisture_0_100cm",
    # HRRR forecast-48-hour-virtual single-level/surface fields with no CF standard name.
    "column_integrated_mass_density_atmosphere",
    "critical_angle_0_500m",
    "echo_top",
    "effective_layer_helicity_surface",
    "enhanced_stretching_potential_0_3000m",
    "freezing_rain_run_total_surface",
    "frozen_precipitation_run_total_surface",
    "frozen_precipitation_surface",
    "layer_thickness_261k_256k",
    "lightning_atmosphere",
    "lightning_threat_1m",
    "lightning_threat_2m",
    "mass_density_8m",
    "maximum_downward_vertical_velocity_100_1000mb",
    "maximum_hail_diameter_0p1sigma",
    "maximum_hail_diameter_atmosphere",
    "maximum_hail_diameter_surface",
    "maximum_updraft_helicity_2000_0m",
    "maximum_updraft_helicity_3000_0m",
    "maximum_updraft_helicity_5000_2000m",
    "maximum_wind_u_component_10m",
    "maximum_wind_v_component_10m",
    "minimum_updraft_helicity_2000_0m",
    "minimum_updraft_helicity_3000_0m",
    "minimum_updraft_helicity_5000_2000m",
    "moisture_availability_0m_underground",
    "relative_humidity_with_respect_to_precipitable_water_atmosphere",
    "storm_relative_helicity_1000_0m",
    "storm_relative_helicity_3000_0m",
    "u_component_storm_motion_0_6000m",
    "v_component_storm_motion_0_6000m",
    "vegetation_type_surface",
    "vertical_u_component_shear_0_1000m",
    "vertical_u_component_shear_0_6000m",
    "vertical_v_component_shear_0_1000m",
    "vertical_v_component_shear_0_6000m",
    "vertically_integrated_liquid_atmosphere",
    "visible_beam_downward_solar_flux_surface",
    "visible_diffuse_downward_solar_flux_surface",
    # HRRR model_level (wrfnat) microphysics fields with no CF standard name.
    "mass_density",
    "number_concentration_cloud_ice",
    "number_concentration_cloud_droplets",
    "number_concentration_rain",
    "number_concentration_water_friendly_aerosol",
    "number_concentration_ice_friendly_aerosol",
    "rain_mixing_ratio",
    "snow_mixing_ratio",
    "graupel",
    # ECMWF sub-gridscale orography statics with no CF standard name.
    "standard_deviation_of_sub_gridscale_orography_surface",
    "slope_of_sub_gridscale_orography_surface",
    # GFS virtual single-level / surface fields with no CF standard name. UFLX and VFLX
    # are momentum fluxes whose sign is opposite CF's surface_downward_*_stress, and
    # U-GWD and V-GWD gravity wave stresses whose sign is opposite CF's
    # atmosphere_*ward_stress_due_to_gravity_wave_drag.
    "apparent_temperature_2m",
    # CF's air_pressure_at_cloud_base and air_pressure_at_cloud_top mean the base of
    # the lowest and the top of the highest cloud in the whole column, which none of
    # these fixed low, middle and high band products is: the convective cloud base
    # this catalog also publishes lies below the low band's base on a majority of
    # overlapping cells. CF qualifies cloud base and top by cloud class and by
    # instrument but not by pressure band, so these carry no standard name.
    "average_pressure_high_cloud_bottom",
    "average_pressure_high_cloud_top",
    "average_pressure_low_cloud_bottom",
    "average_pressure_low_cloud_top",
    "average_pressure_middle_cloud_bottom",
    "average_pressure_middle_cloud_top",
    "average_temperature_high_cloud_top",
    "average_temperature_low_cloud_top",
    "average_temperature_middle_cloud_top",
    "clear_sky_uv_b_downward_solar_flux_surface",
    "cloud_work_function_atmosphere",
    "eastward_gravity_wave_surface_stress",
    "graupel_model_level_1",
    "haines_index_surface",
    "icao_standard_atmosphere_reference_height_max_wind",
    "icao_standard_atmosphere_reference_height_tropopause",
    "ice_growth_rate_10m_amsl",
    "ice_temperature_surface",
    "instantaneous_categorical_freezing_rain_surface",
    "instantaneous_categorical_ice_pellets_surface",
    "instantaneous_categorical_rain_surface",
    "instantaneous_categorical_snow_surface",
    "liquid_volumetric_soil_moisture_0_10cm",
    "liquid_volumetric_soil_moisture_10_40cm",
    "liquid_volumetric_soil_moisture_40_100cm",
    "liquid_volumetric_soil_moisture_100_200cm",
    "momentum_flux_u_component_surface",
    "momentum_flux_v_component_surface",
    "northward_gravity_wave_surface_stress",
    "potential_evaporation_rate_surface",
    "rain_mixing_ratio_model_level_1",
    "snow_mixing_ratio_model_level_1",
    # CF's soil_type is a flag variable; GFS interpolates the STATSGO class numbers, so
    # the values are neither integer codes nor translatable through flag_values.
    "soil_type_surface",
    "u_component_storm_motion_6000_0m",
    "uv_b_downward_solar_flux_surface",
    "v_component_storm_motion_6000_0m",
    "ventilation_rate_planetary_boundary_layer",
}

# (standard_name, units) pairs that are intentionally non-canonical but allowed for all datasets.

CF_UNITS_VARIANCES_ALLOWLIST: set[tuple[str, str]] = {
    # Numeric CF soil classes carry dimensionless codes and flag labels.
    ("soil_type", "1"),
    ("air_temperature", "degree_Celsius"),
    ("air_temperature_at_cloud_top", "degree_Celsius"),
    ("tropopause_air_temperature", "degree_Celsius"),
    ("dew_point_temperature", "degree_Celsius"),
    ("surface_temperature", "degree_Celsius"),
    ("soil_temperature", "degree_Celsius"),
    ("cloud_area_fraction", "percent"),
    ("cloud_area_fraction_in_atmosphere_layer", "percent"),
    ("vegetation_area_fraction", "percent"),
    ("relative_humidity", "percent"),
    # HRRR turbulent kinetic energy carries GRIB's J kg-1; CF canonical is m2 s-2.
    ("specific_turbulent_kinetic_energy_of_air", "J kg-1"),
    # HRRR mixing ratios carry GRIB's kg kg-1; CF canonical for these names is the
    # dimensionless "1" (mass of constituent per mass of dry air).
    ("cloud_ice_mixing_ratio", "kg kg-1"),
    ("cloud_liquid_water_mixing_ratio", "kg kg-1"),
    ("sea_surface_temperature", "degree_Celsius"),
    # GFS ozone carries GRIB's kg kg-1; CF canonical for a mass fraction is "1".
    ("mass_fraction_of_ozone_in_air", "kg kg-1"),
    # GFS albedo carries GRIB's percent; CF canonical is a 0-1 fraction.
    ("surface_albedo", "percent"),
}

# (standard_name, units, dataset_id) for dataset-specific unit variances.
CF_UNITS_VARIANCES_DATASET_ALLOWLIST: set[tuple[str, str, str]] = {
    # U Arizona SWANN uses mm for snow variables to match source data conventions
    ("surface_snow_thickness", "mm", "u-arizona-swann-analysis"),
    ("lwe_thickness_of_surface_snow_amount", "mm", "u-arizona-swann-analysis"),
}


@pytest.mark.parametrize(
    "dataset", IMPLEMENTED_DATASETS, ids=[d.dataset_id for d in IMPLEMENTED_DATASETS]
)
def test_cf_standard_name_and_units(
    dataset: DynamicalDataset[Any, Any],
    cf_standard_name_to_canonical_units: dict[str, str],
) -> None:
    """
    For each data variable:
    1. standard_name must be set unless covered by a missing-name allowlist
    2. If standard_name is set, it must exist in the CF Standard Name Table
    3. If standard_name is set, units must match CF canonical units (with allowlist)
    4. standard_name must be properly written to and recognized in the zarr template
    """
    template_config = dataset.template_config
    template_path = template_config.template_path()

    # Flattened so vertical-group vars (keyed by path, e.g. pressure_level/temperature)
    # are visible; xr.open_zarr would expose only the root group.
    ds = validation.open_flattened_dataset(template_path, consolidated=False)
    recognized_standard_names = ds.cf.standard_names

    errors: list[str] = []

    for var_config in template_config.data_vars:
        standard_name = var_config.attrs.standard_name
        units = var_config.attrs.units

        if standard_name is None:
            if (
                var_config.name not in ALLOWED_MISSING_STANDARD_NAME
                and (dataset.dataset_id, var_config.name)
                not in DATASET_MISSING_STANDARD_NAME_EXEMPT
            ):
                errors.append(
                    f"Variable '{var_config.name}' does not have a standard_name defined, "
                    f"but is not in ALLOWED_MISSING_STANDARD_NAME. "
                    f"If CF Conventions defines a standard name for this variable, add it to the DataVarAttrs. "
                    f"If CF Conventions does NOT define a standard name, "
                    f"add '{var_config.name}' to ALLOWED_MISSING_STANDARD_NAME."
                )
            continue

        # standard_name is set — validate it
        if standard_name in CF_STANDARD_NAMES_PENDING_PUBLICATION:
            expected_units = CF_STANDARD_NAMES_PENDING_PUBLICATION[standard_name]
            if units != expected_units:
                errors.append(
                    f"Variable '{var_config.name}' has standard_name='{standard_name}' "
                    f"with units='{units}', but the accepted CF entry defines "
                    f"'{expected_units}'."
                )
            continue
        if standard_name not in cf_standard_name_to_canonical_units:
            errors.append(
                f"Variable '{var_config.name}' has standard_name='{standard_name}', "
                f"which is not in the official CF Standard Name Table. "
                f"See https://cfconventions.org/Data/cf-standard-names/current/build/cf-standard-name-table.html"
            )
            continue

        # Check units match CF canonical units
        canonical_units = cf_standard_name_to_canonical_units[standard_name]
        if (
            units != canonical_units
            and (standard_name, units) not in CF_UNITS_VARIANCES_ALLOWLIST
            and (standard_name, units, dataset.dataset_id)
            not in CF_UNITS_VARIANCES_DATASET_ALLOWLIST
        ):
            errors.append(
                f"Variable '{var_config.name}' has standard_name='{standard_name}' with units='{units}', "
                f"but expected canonical units '{canonical_units}'. "
                f"If this is an intentional exception, add to CF_UNITS_VARIANCES_ALLOWLIST or CF_UNITS_VARIANCES_DATASET_ALLOWLIST."
            )

        # Check standard_name is properly recognized in the zarr template
        if standard_name not in recognized_standard_names:
            errors.append(
                f"Variable '{var_config.name}' has standard_name='{standard_name}' configured "
                f"but cf_xarray did not recognize it in the zarr template. "
                f"Run 'uv run main {dataset.dataset_id} update-template' to regenerate the template."
            )
        elif var_config.path not in recognized_standard_names[standard_name]:
            errors.append(
                f"Variable '{var_config.name}' has standard_name='{standard_name}' configured "
                f"but is not recognized by cf_xarray in the zarr template. "
                f"Found: {recognized_standard_names[standard_name]}. "
                f"Run 'uv run main {dataset.dataset_id} update-template' to regenerate the template."
            )

    # Also check coordinate standard_names and units are valid CF
    for var_name in ds.coords:
        standard_name = ds[var_name].attrs.get("standard_name")
        units = ds[var_name].attrs.get("units")
        if standard_name is None or units is None:
            continue

        if standard_name not in cf_standard_name_to_canonical_units:
            errors.append(
                f"Coordinate '{var_name}' has standard_name='{standard_name}', "
                f"which is not in the official CF Standard Name Table."
            )

    assert not errors, (
        f"CF standard_name/units errors in dataset '{dataset.dataset_id}':\n\n"
        + "\n\n".join(errors)
    )


# --- ECMWF parameter validation ---

# Variables that don't have ECMWF parameter database entries and are exempt from ECMWF validation.
ECMWF_SHORTNAME_EXEMPT: set[str] = {
    # NOAA local table products without an ECMWF equivalent.
    "aemflx",
    "dcape",
    "elmelt",
    "hgtmd",
    "qpfari",
    "sbta1610",
    "sbta1611",
    "sbta1612",
    "sbta1613",
    "sbta1614",
    "sbta1615",
    "sbta1616",
    "sbta167",
    "sbta168",
    "sbta169",
    "sbta1810",
    "sbta1811",
    "sbta1812",
    "sbta1813",
    "sbta1814",
    "sbta1815",
    "sbta1816",
    "sbta188",
    "sbta189",
    "ueid",
    "uesh",
    "veid",
    "vesh",
    "wfirepot",
    # NCEP icing probability; the ECMWF database names icing severity but no probability
    "icip",
    # NOAA NDVI CDR variables
    "ndvi_raw",
    "ndvi_usable",
    "qa",
    # NASA SMAP soil moisture variables
    "soil_moisture_am",
    "soil_moisture_pm",
    # DWD ICON-specific variables
    "aswdifd_s",
    "aswdir_s",
    # 80m level fields with no ECMWF equivalent (NOAA GFS, NOAA GEFS, NOAA HRRR, ECCC HRDPS)
    "80u",
    "80v",
    "80t",
    "80sp",
    "80si",
    "80wdir",
    # NOAA MRMS products without ECMWF equivalents.
    "FLASH_QPE_FFGMAX",
    "BrightBandBottomHeight",
    "BrightBandTopHeight",
    "EchoTop_18",
    "EchoTop_30",
    "EchoTop_50",
    "EchoTop_60",
    "FLASH_QPE_ARI01H",
    "FLASH_QPE_ARI30M",
    "FLASH_QPE_FFG01H",
    "H50_Above_-20C",
    "H50_Above_0C",
    "H60_Above_-20C",
    "H60_Above_0C",
    "HeightCompositeReflectivity",
    "HeightLowLevelCompositeReflectivity",
    "LayerCompositeReflectivity_ANC",
    "LayerCompositeReflectivity_High",
    "LayerCompositeReflectivity_Low",
    "LayerCompositeReflectivity_Super",
    "LowLevelCompositeReflectivity",
    "MESH_Max_30min",
    "MESH_Max_60min",
    "MergedBaseReflectivityQC",
    "POSH",
    "ReflectivityAtLowestAltitude",
    "Reflectivity_-10C",
    "Reflectivity_-15C",
    "Reflectivity_-20C",
    "Reflectivity_-5C",
    "Reflectivity_0C",
    "SHI",
    "SeamlessHSR",
    "SeamlessHSRHeight",
    "VII",
    "VIL_Density",
    "MESH",
    "MergedAzShear_0-2kmAGL",
    "MergedAzShear_3-6kmAGL",
    "RotationTrack30min",
    "RotationTrack60min",
    "RotationTrackML30min",
    "RotationTrackML60min",
    # NASA IMERG quality index (no ECMWF equivalent)
    "pqi",
    # HRRR forecast-48-hour-virtual fields with no ECMWF parameter-database entry.
    "aotk",
    "cangle",
    "colmd",
    "dzdt",
    "efhl",
    "esp",
    "frozr",
    "ltngsd",
    "maxdvv",
    "maxref",
    "maxuvv",
    "maxuw",
    "maxvw",
    "mnuphl",
    "retop",
    "rhpw",
    "sbt113",
    "sbt114",
    "sbt123",
    "sbt124",
    "ulwrf",
    "uswrf",
    "vegmax",
    "vegmin",
    # HRRR model_level (wrfnat) microphysics short names with no ECMWF entry.
    "nccice",
    "ncifa",
    "nconcd",
    "ncwfa",
    "spncr",
}

ECMWF_LONGNAME_EXEMPT: set[str] = {
    # NOAA local table products without an ECMWF equivalent.
    "Aerosol emission flux",
    "Downdraft convective available potential energy",
    "Effective layer U storm motion",
    "Effective layer V storm motion",
    "Effective layer U shear",
    "Effective layer V shear",
    "Equilibrium level temperature",
    "Height of aerosol mass density",
    "Number of mass grid levels",
    "Number of velocity grid levels",
    "Precipitation exceeding 10-year average recurrence interval",
    "Precipitation exceeding 100-year average recurrence interval",
    "Precipitation exceeding 2-year average recurrence interval",
    "Precipitation exceeding 5-year average recurrence interval",
    "Simulated brightness temperature for ABI GOES-16, band 10",
    "Simulated brightness temperature for ABI GOES-16, band 11",
    "Simulated brightness temperature for ABI GOES-16, band 12",
    "Simulated brightness temperature for ABI GOES-16, band 13",
    "Simulated brightness temperature for ABI GOES-16, band 14",
    "Simulated brightness temperature for ABI GOES-16, band 15",
    "Simulated brightness temperature for ABI GOES-16, band 16",
    "Simulated brightness temperature for ABI GOES-16, band 7",
    "Simulated brightness temperature for ABI GOES-16, band 8",
    "Simulated brightness temperature for ABI GOES-16, band 9",
    "Simulated brightness temperature for ABI GOES-18, band 10",
    "Simulated brightness temperature for ABI GOES-18, band 11",
    "Simulated brightness temperature for ABI GOES-18, band 12",
    "Simulated brightness temperature for ABI GOES-18, band 13",
    "Simulated brightness temperature for ABI GOES-18, band 14",
    "Simulated brightness temperature for ABI GOES-18, band 15",
    "Simulated brightness temperature for ABI GOES-18, band 16",
    "Simulated brightness temperature for ABI GOES-18, band 8",
    "Simulated brightness temperature for ABI GOES-18, band 9",
    "Wildfire potential",
    # NCEP icing probability; the ECMWF database names icing severity but no probability
    "Icing probability",
    # Non-meteorological or dataset-specific variables
    "Normalized Difference Vegetation Index (usable)",
    "quality_assurance",
    "Soil Moisture (AM)",
    "Soil Moisture (PM)",
    # NASA IMERG quality index (no ECMWF equivalent)
    "Quality index for precipitation",
    # 80m level fields with no ECMWF equivalent (NOAA GFS, NOAA GEFS, NOAA HRRR, ECCC HRDPS)
    "80 metre U wind component",
    "80 metre V wind component",
    "80 metre temperature",
    "80 metre pressure",
    "80 metre wind speed",
    "80 metre wind direction",
    # NOAA MRMS products without ECMWF equivalents.
    "FLASH QPE-to-FFG percentage maximum",
    "18 dBZ echo top height above mean sea level",
    "30 dBZ echo top height above mean sea level",
    "50 dBZ echo top height above -20 °C isotherm",
    "50 dBZ echo top height above 0 °C isotherm",
    "50 dBZ echo top height above mean sea level",
    "60 dBZ echo top height above -20 °C isotherm",
    "60 dBZ echo top height above 0 °C isotherm",
    "60 dBZ echo top height above mean sea level",
    "Base radar reflectivity",
    "Bright band bottom height above ground",
    "Bright band top height above ground",
    "FLASH QPE average recurrence interval 1 hour",
    "FLASH QPE average recurrence interval 30 minutes",
    "FLASH QPE-to-FFG percentage 1 hour",
    "Height of 0-4000 m composite radar reflectivity above mean sea level",
    "Height of composite radar reflectivity above mean sea level",
    "Height of seamless hybrid scan reflectivity above ground",
    "Maximum estimated hail size over 30 minutes",
    "Maximum estimated hail size over 60 minutes",
    "Maximum/Composite radar reflectivity at 0-4000 m",
    "Maximum/Composite radar reflectivity at 0-7315 m",
    "Maximum/Composite radar reflectivity at 10058-18288 m",
    "Maximum/Composite radar reflectivity at 2000-4500 m",
    "Maximum/Composite radar reflectivity at 7315-18288 m",
    "Probability of severe hail",
    "Radar reflectivity at -10 °C isotherm",
    "Radar reflectivity at -15 °C isotherm",
    "Radar reflectivity at -20 °C isotherm",
    "Radar reflectivity at -5 °C isotherm",
    "Radar reflectivity at 0 °C isotherm",
    "Reflectivity at lowest altitude",
    "Seamless hybrid scan reflectivity",
    "Severe hail index",
    "Vertically integrated ice",
    "Vertically integrated liquid density",
    "Maximum estimated hail size",
    "Azimuthal shear at 0-2 km above ground",
    "Azimuthal shear at 3-6 km above ground",
    "Maximum 30-minute azimuthal shear at 0-2 km above ground",
    "Maximum 60-minute azimuthal shear at 0-2 km above ground",
    "Maximum 30-minute azimuthal shear at 3-6 km above ground",
    "Maximum 60-minute azimuthal shear at 3-6 km above ground",
    # HRRR forecast-48-hour-virtual fields with no ECMWF parameter-database entry.
    "Aerosol optical thickness",
    "Boundary layer cloud cover",
    "Column-integrated mass density",
    "Critical angle",
    "Echo top",
    "Effective layer helicity",
    "Enhanced stretching potential",
    "Hourly maximum of simulated reflectivity",
    "Ice pellets",
    "Maximum lightning threat 1 (graupel flux)",
    "Maximum lightning threat 2 (vertically integrated ice)",
    "Maximum 10 metre wind speed u component",
    "Maximum 10 metre wind speed v component",
    "Maximum downward vertical velocity",
    "Maximum upward vertical velocity",
    "Maximum vegetation fraction",
    "Minimum updraft helicity",
    "Minimum vegetation fraction",
    "Relative humidity with respect to precipitable water",
    "Simulated brightness temperature (channel 113)",
    "Simulated brightness temperature (channel 114)",
    "Simulated brightness temperature (channel 123)",
    "Simulated brightness temperature (channel 124)",
    "Upward long-wave radiation flux",
    "Upward short-wave radiation flux",
    "Vertical velocity (geometric)",
    # HRRR model_level (wrfnat) microphysics long names with no ECMWF entry.
    "Number concentration of cloud ice",
    "Number concentration of water-friendly aerosols",
    "Number concentration of ice-friendly aerosols",
    "Number concentration of cloud droplets",
    "Number concentration of rain",
}


def _format_ecmwf_suggestions(
    value: str,
    all_values: set[str],
    value_to_id: dict[str, int],
    n: int = 5,
) -> str:
    """Format suggestions for ECMWF parameter values with links."""
    matches = get_close_matches(value, list(all_values), n=n, cutoff=0.4)
    if not matches:
        return f"No close matches found. See {ECMWF_PARAM_DB_URL}"

    suggestions = []
    for match in matches:
        param_id = value_to_id.get(match)
        if param_id:
            suggestions.append(f"  - '{match}' ({ECMWF_PARAM_DB_URL}?id={param_id})")
        else:
            suggestions.append(f"  - '{match}'")
    return "Possible matches:\n" + "\n".join(suggestions)


@pytest.mark.parametrize(
    "dataset", IMPLEMENTED_DATASETS, ids=[d.dataset_id for d in IMPLEMENTED_DATASETS]
)
def test_ecmwf_parameter_compliance(
    dataset: DynamicalDataset[Any, Any],
    ecmwf_shortnames: set[str],
    ecmwf_names: set[str],
    ecmwf_shortname_to_id: dict[str, int],
    ecmwf_name_to_id: dict[str, int],
    ecmwf_shortname_to_names: dict[str, set[str]],
    ecmwf_shortname_to_canonical: dict[str, tuple[int, str]],
) -> None:
    """
    For each data variable, validate ECMWF parameter compliance:
    1. short_name must be in the ECMWF parameter database (or exempt)
    2. long_name must be in the ECMWF parameter database (or exempt)
    3. If both are in the ECMWF database, they must refer to the same parameter
    4. long_name must exactly match the canonical (lowest-id) ECMWF entry for
       that short_name. Guards against using alt-capitalization duplicates that
       appear in ECMWF extended tables (228xxx) or vendor-local tables (500xxx).
    """
    template_config = dataset.template_config
    errors: list[str] = []

    for var_config in template_config.data_vars:
        short_name = var_config.attrs.short_name
        long_name = var_config.attrs.long_name
        short_exempt = (
            short_name in ECMWF_SHORTNAME_EXEMPT
            or (
                dataset.dataset_id,
                short_name,
            )
            in DATASET_ECMWF_SHORTNAME_EXEMPT
        )
        long_exempt = (
            long_name in ECMWF_LONGNAME_EXEMPT
            or (
                dataset.dataset_id,
                long_name,
            )
            in DATASET_ECMWF_LONGNAME_EXEMPT
        )

        # Check short_name
        if not short_exempt and short_name not in ecmwf_shortnames:
            suggestions = _format_ecmwf_suggestions(
                short_name, ecmwf_shortnames, ecmwf_shortname_to_id
            )
            errors.append(
                f"Variable '{var_config.name}' has short_name='{short_name}' "
                f"which is not in the ECMWF parameter database.\n{suggestions}"
            )

        # Check long_name
        if not long_exempt and long_name not in ecmwf_names:
            suggestions = _format_ecmwf_suggestions(
                long_name, ecmwf_names, ecmwf_name_to_id
            )
            errors.append(
                f"Variable '{var_config.name}' has long_name='{long_name}' "
                f"which is not in the ECMWF parameter database.\n{suggestions}"
            )

        # Check short_name and long_name refer to the same ECMWF parameter
        if (
            not short_exempt
            and not long_exempt
            and short_name in ecmwf_shortnames
            and long_name in ecmwf_names
        ):
            names_for_shortname = ecmwf_shortname_to_names[short_name]
            if long_name not in names_for_shortname:
                param_id = ecmwf_shortname_to_id[short_name]
                errors.append(
                    f"Variable '{var_config.name}' has short_name='{short_name}' "
                    f"(ECMWF long_names for this shortname: {sorted(names_for_shortname)}) "
                    f"but long_name='{long_name}'. They must refer to the same ECMWF parameter. "
                    f"See {ECMWF_PARAM_DB_URL}?id={param_id}"
                )

        # Prefer the canonical (lowest-id) ECMWF entry for this short_name when
        # a case-only variant would otherwise slip through. ECMWF extended tables
        # (228xxx) and vendor-local tables (500xxx) sometimes re-publish a
        # parameter with different capitalization (e.g. 'tcc' exists as id 164
        # 'Total cloud cover' AND id 228164 'Total Cloud Cover'); we only want
        # the lowest-id form. This check ignores cases where the canonical name
        # differs semantically (e.g. 'sd' means 'Snow depth' in table 1 but
        # 'Snow depth water equivalent' in extended table 228).
        if (
            not short_exempt
            and not long_exempt
            and short_name in ecmwf_shortname_to_canonical
        ):
            canonical_id, canonical_name = ecmwf_shortname_to_canonical[short_name]
            if (
                long_name != canonical_name
                and long_name.casefold() == canonical_name.casefold()
            ):
                errors.append(
                    f"Variable '{var_config.name}' has long_name='{long_name}' "
                    f"but the canonical ECMWF entry for short_name='{short_name}' is "
                    f"'{canonical_name}' (lowest-id match, id={canonical_id}). "
                    f"The non-canonical form appears only in extended / vendor-local "
                    f"GRIB tables. See {ECMWF_PARAM_DB_URL}?id={canonical_id}"
                )

    assert not errors, (
        f"ECMWF parameter errors in dataset '{dataset.dataset_id}':\n\n"
        + "\n\n".join(errors)
    )


# --- Cross-dataset metadata consistency ---

# Dataset-specific exceptions for cross-dataset consistency checks.
# Format: (variable_or_coord_name, attribute_name, dataset_id)
# These are intentional exceptions where source data conventions differ.
CROSS_DATASET_CONSISTENCY_EXCEPTIONS: set[tuple[str, str, str]] = {
    # Statistics over pooled times rather than over ensemble members.
    ("statistic", "long_name", "noaa-gefs-climatology"),
    ("statistic", "long_name", "noaa-hrrr-climatology"),
    # The mean of 0 and 1 flags is a fraction, which flag attributes would mislabel.
    ("categorical_freezing_rain_surface", "flag_values", "noaa-hrrr-climatology"),
    ("categorical_freezing_rain_surface", "flag_meanings", "noaa-hrrr-climatology"),
    ("categorical_ice_pellets_surface", "flag_values", "noaa-hrrr-climatology"),
    ("categorical_ice_pellets_surface", "flag_meanings", "noaa-hrrr-climatology"),
    ("categorical_rain_surface", "flag_values", "noaa-hrrr-climatology"),
    ("categorical_rain_surface", "flag_meanings", "noaa-hrrr-climatology"),
    ("categorical_snow_surface", "flag_values", "noaa-hrrr-climatology"),
    ("categorical_snow_surface", "flag_meanings", "noaa-hrrr-climatology"),
    # GRIB's TCDC, and so ECMWF's tcc, names both the column total and the fraction
    # within a single layer. GFS publishes both, at "entire atmosphere" and at
    # "boundary layer cloud layer", so one dataset carries the two meanings.
    ("tcc", "long_name", "noaa-gfs-analysis-virtual"),
    # GRIB's PWAT, and so ECMWF's pwat, names both the column total and the water
    # vapour in a single layer. The 0.5 degree GEFS datasets publish both, at
    # "entire atmosphere" and at "30-0 mb above ground", so those two datasets carry
    # the two meanings under one short and long name and take CF's two different
    # standard names.
    ("pwat", "standard_name", "noaa-gefs-forecast-16-day-0-5-degree-virtual"),
    ("pwat", "standard_name", "noaa-gefs-forecast-35-day-0-5-degree-virtual"),
    (
        "Precipitable water",
        "standard_name",
        "noaa-gefs-forecast-16-day-0-5-degree-virtual",
    ),
    (
        "Precipitable water",
        "standard_name",
        "noaa-gefs-forecast-35-day-0-5-degree-virtual",
    ),
    ("tcc", "standard_name", "noaa-gfs-analysis-virtual"),
    ("tcc", "long_name", "noaa-gfs-forecast-virtual"),
    ("tcc", "standard_name", "noaa-gfs-forecast-virtual"),
    ("tcc", "long_name", "noaa-gefs-forecast-16-day-0-5-degree-virtual"),
    (
        "tcc",
        "long_name",
        "noaa-gefs-forecast-35-day-0-5-degree-virtual",
    ),
    ("tcc", "standard_name", "noaa-gefs-forecast-16-day-0-5-degree-virtual"),
    (
        "tcc",
        "standard_name",
        "noaa-gefs-forecast-35-day-0-5-degree-virtual",
    ),
    # HRRR is on a Lambert-conformal grid whose GRIB messages set the grid-relative
    # wind flag, so its components follow the grid axes (x_wind/y_wind) rather than
    # east and north. The lat-lon datasets carry genuinely earth-relative winds.
    ("wind_u_10m", "standard_name", "noaa-hrrr-analysis-virtual"),
    ("wind_u_10m", "standard_name", "noaa-hrrr-forecast-48-hour-virtual"),
    ("wind_u_10m", "standard_name", "noaa-hrrr-forecast-18-hour-virtual"),
    ("wind_u_10m", "standard_name", "noaa-hrrr-forecast-48-hour"),
    ("wind_u_10m", "standard_name", "noaa-hrrr-analysis"),
    ("wind_u_10m", "standard_name", "noaa-hrrr-climatology"),
    ("wind_v_10m", "standard_name", "noaa-hrrr-analysis-virtual"),
    ("wind_v_10m", "standard_name", "noaa-hrrr-forecast-48-hour-virtual"),
    ("wind_v_10m", "standard_name", "noaa-hrrr-forecast-18-hour-virtual"),
    ("wind_v_10m", "standard_name", "noaa-hrrr-forecast-48-hour"),
    ("wind_v_10m", "standard_name", "noaa-hrrr-analysis"),
    ("wind_v_10m", "standard_name", "noaa-hrrr-climatology"),
    ("wind_u_80m", "standard_name", "noaa-hrrr-analysis-virtual"),
    ("wind_u_80m", "standard_name", "noaa-hrrr-forecast-48-hour-virtual"),
    ("wind_u_80m", "standard_name", "noaa-hrrr-forecast-18-hour-virtual"),
    ("wind_u_80m", "standard_name", "noaa-hrrr-forecast-48-hour"),
    ("wind_u_80m", "standard_name", "noaa-hrrr-analysis"),
    ("wind_u_80m", "standard_name", "noaa-hrrr-climatology"),
    ("wind_v_80m", "standard_name", "noaa-hrrr-analysis-virtual"),
    ("wind_v_80m", "standard_name", "noaa-hrrr-forecast-48-hour-virtual"),
    ("wind_v_80m", "standard_name", "noaa-hrrr-forecast-18-hour-virtual"),
    ("wind_v_80m", "standard_name", "noaa-hrrr-forecast-48-hour"),
    ("wind_v_80m", "standard_name", "noaa-hrrr-analysis"),
    ("wind_v_80m", "standard_name", "noaa-hrrr-climatology"),
    ("wind_u", "standard_name", "noaa-hrrr-analysis-virtual"),
    ("wind_u", "standard_name", "noaa-hrrr-forecast-48-hour-virtual"),
    ("wind_u", "standard_name", "noaa-hrrr-forecast-18-hour-virtual"),
    ("wind_u", "standard_name", "noaa-hrrr-forecast-48-hour"),
    ("wind_u", "standard_name", "noaa-hrrr-analysis"),
    ("wind_v", "standard_name", "noaa-hrrr-analysis-virtual"),
    ("wind_v", "standard_name", "noaa-hrrr-forecast-48-hour-virtual"),
    ("wind_v", "standard_name", "noaa-hrrr-forecast-18-hour-virtual"),
    ("wind_v", "standard_name", "noaa-hrrr-forecast-48-hour"),
    ("wind_v", "standard_name", "noaa-hrrr-analysis"),
    ("10u", "standard_name", "noaa-hrrr-analysis-virtual"),
    ("10u", "standard_name", "noaa-hrrr-forecast-48-hour-virtual"),
    ("10u", "standard_name", "noaa-hrrr-forecast-18-hour-virtual"),
    ("10u", "standard_name", "noaa-hrrr-forecast-48-hour"),
    ("10u", "standard_name", "noaa-hrrr-analysis"),
    ("10u", "standard_name", "noaa-hrrr-climatology"),
    ("10v", "standard_name", "noaa-hrrr-analysis-virtual"),
    ("10v", "standard_name", "noaa-hrrr-forecast-48-hour-virtual"),
    ("10v", "standard_name", "noaa-hrrr-forecast-18-hour-virtual"),
    ("10v", "standard_name", "noaa-hrrr-forecast-48-hour"),
    ("10v", "standard_name", "noaa-hrrr-analysis"),
    ("10v", "standard_name", "noaa-hrrr-climatology"),
    ("80u", "standard_name", "noaa-hrrr-analysis-virtual"),
    ("80u", "standard_name", "noaa-hrrr-forecast-48-hour-virtual"),
    ("80u", "standard_name", "noaa-hrrr-forecast-18-hour-virtual"),
    ("80u", "standard_name", "noaa-hrrr-forecast-48-hour"),
    ("80u", "standard_name", "noaa-hrrr-analysis"),
    ("80u", "standard_name", "noaa-hrrr-climatology"),
    ("80v", "standard_name", "noaa-hrrr-analysis-virtual"),
    ("80v", "standard_name", "noaa-hrrr-forecast-48-hour-virtual"),
    ("80v", "standard_name", "noaa-hrrr-forecast-18-hour-virtual"),
    ("80v", "standard_name", "noaa-hrrr-forecast-48-hour"),
    ("80v", "standard_name", "noaa-hrrr-analysis"),
    ("80v", "standard_name", "noaa-hrrr-climatology"),
    ("u", "standard_name", "noaa-hrrr-analysis-virtual"),
    ("u", "standard_name", "noaa-hrrr-forecast-48-hour-virtual"),
    ("u", "standard_name", "noaa-hrrr-forecast-18-hour-virtual"),
    ("u", "standard_name", "noaa-hrrr-forecast-48-hour"),
    ("u", "standard_name", "noaa-hrrr-analysis"),
    ("v", "standard_name", "noaa-hrrr-analysis-virtual"),
    ("v", "standard_name", "noaa-hrrr-forecast-48-hour-virtual"),
    ("v", "standard_name", "noaa-hrrr-forecast-18-hour-virtual"),
    ("v", "standard_name", "noaa-hrrr-forecast-48-hour"),
    ("v", "standard_name", "noaa-hrrr-analysis"),
    ("10 metre U wind component", "standard_name", "noaa-hrrr-analysis-virtual"),
    (
        "10 metre U wind component",
        "standard_name",
        "noaa-hrrr-forecast-48-hour-virtual",
    ),
    (
        "10 metre U wind component",
        "standard_name",
        "noaa-hrrr-forecast-18-hour-virtual",
    ),
    ("10 metre U wind component", "standard_name", "noaa-hrrr-forecast-48-hour"),
    ("10 metre U wind component", "standard_name", "noaa-hrrr-analysis"),
    ("10 metre U wind component", "standard_name", "noaa-hrrr-climatology"),
    ("10 metre V wind component", "standard_name", "noaa-hrrr-analysis-virtual"),
    (
        "10 metre V wind component",
        "standard_name",
        "noaa-hrrr-forecast-48-hour-virtual",
    ),
    (
        "10 metre V wind component",
        "standard_name",
        "noaa-hrrr-forecast-18-hour-virtual",
    ),
    ("10 metre V wind component", "standard_name", "noaa-hrrr-forecast-48-hour"),
    ("10 metre V wind component", "standard_name", "noaa-hrrr-analysis"),
    ("10 metre V wind component", "standard_name", "noaa-hrrr-climatology"),
    ("80 metre U wind component", "standard_name", "noaa-hrrr-analysis-virtual"),
    (
        "80 metre U wind component",
        "standard_name",
        "noaa-hrrr-forecast-48-hour-virtual",
    ),
    (
        "80 metre U wind component",
        "standard_name",
        "noaa-hrrr-forecast-18-hour-virtual",
    ),
    ("80 metre U wind component", "standard_name", "noaa-hrrr-forecast-48-hour"),
    ("80 metre U wind component", "standard_name", "noaa-hrrr-analysis"),
    ("80 metre U wind component", "standard_name", "noaa-hrrr-climatology"),
    ("80 metre V wind component", "standard_name", "noaa-hrrr-analysis-virtual"),
    (
        "80 metre V wind component",
        "standard_name",
        "noaa-hrrr-forecast-48-hour-virtual",
    ),
    (
        "80 metre V wind component",
        "standard_name",
        "noaa-hrrr-forecast-18-hour-virtual",
    ),
    ("80 metre V wind component", "standard_name", "noaa-hrrr-forecast-48-hour"),
    ("80 metre V wind component", "standard_name", "noaa-hrrr-analysis"),
    ("80 metre V wind component", "standard_name", "noaa-hrrr-climatology"),
    ("U component of wind", "standard_name", "noaa-hrrr-analysis-virtual"),
    ("U component of wind", "standard_name", "noaa-hrrr-forecast-48-hour-virtual"),
    ("U component of wind", "standard_name", "noaa-hrrr-forecast-18-hour-virtual"),
    ("U component of wind", "standard_name", "noaa-hrrr-forecast-48-hour"),
    ("U component of wind", "standard_name", "noaa-hrrr-analysis"),
    ("V component of wind", "standard_name", "noaa-hrrr-analysis-virtual"),
    ("V component of wind", "standard_name", "noaa-hrrr-forecast-48-hour-virtual"),
    ("V component of wind", "standard_name", "noaa-hrrr-forecast-18-hour-virtual"),
    ("V component of wind", "standard_name", "noaa-hrrr-forecast-48-hour"),
    ("V component of wind", "standard_name", "noaa-hrrr-analysis"),
    # RTMA and URMA component winds follow their projected grid axes.
    ("wind_u_10m", "standard_name", "noaa-rtma-analysis-virtual"),
    ("wind_u_10m", "standard_name", "noaa-rtma-ru-analysis-virtual"),
    ("wind_u_10m", "standard_name", "noaa-urma-analysis-virtual"),
    ("wind_v_10m", "standard_name", "noaa-rtma-analysis-virtual"),
    ("wind_v_10m", "standard_name", "noaa-rtma-ru-analysis-virtual"),
    ("wind_v_10m", "standard_name", "noaa-urma-analysis-virtual"),
    ("10u", "standard_name", "noaa-rtma-analysis-virtual"),
    ("10u", "standard_name", "noaa-rtma-ru-analysis-virtual"),
    ("10u", "standard_name", "noaa-urma-analysis-virtual"),
    ("10v", "standard_name", "noaa-rtma-analysis-virtual"),
    ("10v", "standard_name", "noaa-rtma-ru-analysis-virtual"),
    ("10v", "standard_name", "noaa-urma-analysis-virtual"),
    ("10 metre U wind component", "standard_name", "noaa-rtma-analysis-virtual"),
    ("10 metre U wind component", "standard_name", "noaa-rtma-ru-analysis-virtual"),
    ("10 metre U wind component", "standard_name", "noaa-urma-analysis-virtual"),
    ("10 metre V wind component", "standard_name", "noaa-rtma-analysis-virtual"),
    ("10 metre V wind component", "standard_name", "noaa-rtma-ru-analysis-virtual"),
    ("10 metre V wind component", "standard_name", "noaa-urma-analysis-virtual"),
    # U Arizona SWANN uses mm for snow variables to match source data conventions,
    # while other datasets use CF-compliant meters.
    # Excepted by var_name, short_name, and long_name since all three groupings detect the conflict.
    ("snow_depth", "units", "u-arizona-swann-analysis"),
    ("snow_water_equivalent", "units", "u-arizona-swann-analysis"),
    ("sd", "units", "u-arizona-swann-analysis"),
    ("sde", "units", "u-arizona-swann-analysis"),
    ("Snow depth", "units", "u-arizona-swann-analysis"),
    ("Snow depth water equivalent", "units", "u-arizona-swann-analysis"),
    # ECMWF's land-sea mask is a 0-1 land fraction (land_area_fraction), while
    # NOAA HRRR's is binary (land_binary_mask); each dataset describes its own
    # values honestly under the shared name.
    ("land_sea_mask_surface", "standard_name", "ecmwf-aifs-single-forecast-virtual"),
    ("land_sea_mask_surface", "standard_name", "ecmwf-aifs-ens-forecast-virtual"),
    ("lsm", "standard_name", "ecmwf-aifs-single-forecast-virtual"),
    ("lsm", "standard_name", "ecmwf-aifs-ens-forecast-virtual"),
    ("Land-sea mask", "standard_name", "ecmwf-aifs-single-forecast-virtual"),
    ("Land-sea mask", "standard_name", "ecmwf-aifs-ens-forecast-virtual"),
    ("land_sea_mask_surface", "flag_values", "ecmwf-aifs-single-forecast-virtual"),
    ("land_sea_mask_surface", "flag_values", "ecmwf-aifs-ens-forecast-virtual"),
    ("land_sea_mask_surface", "flag_meanings", "ecmwf-aifs-single-forecast-virtual"),
    ("land_sea_mask_surface", "flag_meanings", "ecmwf-aifs-ens-forecast-virtual"),
    # HRRR's ice cover is binary and carries flags, while GFS's is an area
    # fraction taking any value between 0 and 1.
    ("ice_cover_surface", "flag_values", "noaa-gfs-analysis-virtual"),
    ("ice_cover_surface", "flag_values", "noaa-gfs-forecast-virtual"),
    ("ice_cover_surface", "flag_meanings", "noaa-gfs-analysis-virtual"),
    ("ice_cover_surface", "flag_meanings", "noaa-gfs-forecast-virtual"),
    # ECCC HRDPS, RTMA and URMA publish an instantaneous 10 m gust, while DWD and ECMWF publish the
    # maximum since the previous post-processing; each names the quantity it carries.
    ("wind_gust_10m", "short_name", "eccc-hrdps-forecast"),
    ("wind_gust_10m", "long_name", "eccc-hrdps-forecast"),
    ("wind_gust_10m", "step_type", "eccc-hrdps-forecast"),
    ("wind_gust_10m", "short_name", "noaa-rtma-analysis-virtual"),
    ("wind_gust_10m", "short_name", "noaa-rtma-ru-analysis-virtual"),
    ("wind_gust_10m", "short_name", "noaa-urma-analysis-virtual"),
    ("wind_gust_10m", "long_name", "noaa-rtma-analysis-virtual"),
    ("wind_gust_10m", "long_name", "noaa-rtma-ru-analysis-virtual"),
    ("wind_gust_10m", "long_name", "noaa-urma-analysis-virtual"),
    ("wind_gust_10m", "step_type", "noaa-rtma-analysis-virtual"),
    ("wind_gust_10m", "step_type", "noaa-rtma-ru-analysis-virtual"),
    ("wind_gust_10m", "step_type", "noaa-urma-analysis-virtual"),
    # GFS and GEFS report categorical precipitation presence over a source-defined
    # window, while HRRR reports presence at the valid time.
    ("categorical_snow_surface", "step_type", "noaa-gfs-forecast"),
    ("categorical_snow_surface", "step_type", "noaa-gfs-analysis"),
    ("categorical_snow_surface", "step_type", "noaa-gefs-analysis"),
    ("categorical_snow_surface", "step_type", "noaa-gefs-analysis-0-25-degree-virtual"),
    (
        "categorical_snow_surface",
        "step_type",
        "noaa-gefs-forecast-10-day-0-25-degree-virtual",
    ),
    (
        "categorical_snow_surface",
        "step_type",
        "noaa-gefs-forecast-16-day-0-5-degree-virtual",
    ),
    (
        "categorical_snow_surface",
        "step_type",
        "noaa-gefs-forecast-35-day-0-5-degree-virtual",
    ),
    ("categorical_snow_surface", "step_type", "noaa-gefs-forecast-35-day"),
    ("categorical_snow_surface", "step_type", "noaa-gfs-analysis-virtual"),
    ("categorical_snow_surface", "step_type", "noaa-gfs-forecast-virtual"),
    ("categorical_ice_pellets_surface", "step_type", "noaa-gfs-forecast"),
    ("categorical_ice_pellets_surface", "step_type", "noaa-gfs-analysis"),
    ("categorical_ice_pellets_surface", "step_type", "noaa-gefs-analysis"),
    (
        "categorical_ice_pellets_surface",
        "step_type",
        "noaa-gefs-analysis-0-25-degree-virtual",
    ),
    (
        "categorical_ice_pellets_surface",
        "step_type",
        "noaa-gefs-forecast-10-day-0-25-degree-virtual",
    ),
    (
        "categorical_ice_pellets_surface",
        "step_type",
        "noaa-gefs-forecast-16-day-0-5-degree-virtual",
    ),
    (
        "categorical_ice_pellets_surface",
        "step_type",
        "noaa-gefs-forecast-35-day-0-5-degree-virtual",
    ),
    (
        "categorical_ice_pellets_surface",
        "step_type",
        "noaa-gefs-forecast-35-day",
    ),
    ("categorical_ice_pellets_surface", "step_type", "noaa-gfs-analysis-virtual"),
    ("categorical_ice_pellets_surface", "step_type", "noaa-gfs-forecast-virtual"),
    ("categorical_freezing_rain_surface", "step_type", "noaa-gfs-forecast"),
    ("categorical_freezing_rain_surface", "step_type", "noaa-gfs-analysis"),
    ("categorical_freezing_rain_surface", "step_type", "noaa-gefs-analysis"),
    (
        "categorical_freezing_rain_surface",
        "step_type",
        "noaa-gefs-analysis-0-25-degree-virtual",
    ),
    (
        "categorical_freezing_rain_surface",
        "step_type",
        "noaa-gefs-forecast-10-day-0-25-degree-virtual",
    ),
    (
        "categorical_freezing_rain_surface",
        "step_type",
        "noaa-gefs-forecast-16-day-0-5-degree-virtual",
    ),
    (
        "categorical_freezing_rain_surface",
        "step_type",
        "noaa-gefs-forecast-35-day-0-5-degree-virtual",
    ),
    (
        "categorical_freezing_rain_surface",
        "step_type",
        "noaa-gefs-forecast-35-day",
    ),
    ("categorical_freezing_rain_surface", "step_type", "noaa-gfs-analysis-virtual"),
    ("categorical_freezing_rain_surface", "step_type", "noaa-gfs-forecast-virtual"),
    ("categorical_rain_surface", "step_type", "noaa-gfs-forecast"),
    ("categorical_rain_surface", "step_type", "noaa-gfs-analysis"),
    ("categorical_rain_surface", "step_type", "noaa-gefs-analysis"),
    ("categorical_rain_surface", "step_type", "noaa-gefs-analysis-0-25-degree-virtual"),
    (
        "categorical_rain_surface",
        "step_type",
        "noaa-gefs-forecast-10-day-0-25-degree-virtual",
    ),
    (
        "categorical_rain_surface",
        "step_type",
        "noaa-gefs-forecast-16-day-0-5-degree-virtual",
    ),
    (
        "categorical_rain_surface",
        "step_type",
        "noaa-gefs-forecast-35-day-0-5-degree-virtual",
    ),
    ("categorical_rain_surface", "step_type", "noaa-gefs-forecast-35-day"),
    ("categorical_rain_surface", "step_type", "noaa-gfs-analysis-virtual"),
    ("categorical_rain_surface", "step_type", "noaa-gfs-forecast-virtual"),
    # GEFS publishes window-average surface heat fluxes, while HRRR publishes them
    # at the valid time.
    ("latent_heat_flux_surface", "step_type", "noaa-gefs-analysis-0-25-degree-virtual"),
    (
        "latent_heat_flux_surface",
        "step_type",
        "noaa-gefs-forecast-10-day-0-25-degree-virtual",
    ),
    (
        "latent_heat_flux_surface",
        "step_type",
        "noaa-gefs-forecast-16-day-0-5-degree-virtual",
    ),
    (
        "latent_heat_flux_surface",
        "step_type",
        "noaa-gefs-forecast-35-day-0-5-degree-virtual",
    ),
    (
        "sensible_heat_flux_surface",
        "step_type",
        "noaa-gefs-analysis-0-25-degree-virtual",
    ),
    (
        "sensible_heat_flux_surface",
        "step_type",
        "noaa-gefs-forecast-10-day-0-25-degree-virtual",
    ),
    (
        "sensible_heat_flux_surface",
        "step_type",
        "noaa-gefs-forecast-16-day-0-5-degree-virtual",
    ),
    (
        "sensible_heat_flux_surface",
        "step_type",
        "noaa-gefs-forecast-35-day-0-5-degree-virtual",
    ),
    # GFS and GEFS publish window-average total cloud cover.
    ("total_cloud_cover_atmosphere", "step_type", "noaa-gfs-forecast"),
    ("total_cloud_cover_atmosphere", "step_type", "noaa-gfs-analysis"),
    ("total_cloud_cover_atmosphere", "step_type", "noaa-gefs-analysis"),
    ("total_cloud_cover_atmosphere", "step_type", "noaa-gefs-climatology"),
    (
        "total_cloud_cover_atmosphere",
        "step_type",
        "noaa-gefs-analysis-0-25-degree-virtual",
    ),
    (
        "total_cloud_cover_atmosphere",
        "step_type",
        "noaa-gefs-forecast-10-day-0-25-degree-virtual",
    ),
    (
        "total_cloud_cover_atmosphere",
        "step_type",
        "noaa-gefs-forecast-16-day-0-5-degree-virtual",
    ),
    (
        "total_cloud_cover_atmosphere",
        "step_type",
        "noaa-gefs-forecast-35-day-0-5-degree-virtual",
    ),
    (
        "total_cloud_cover_atmosphere",
        "step_type",
        "noaa-gefs-forecast-35-day",
    ),
    ("total_cloud_cover_atmosphere", "step_type", "noaa-gfs-analysis-virtual"),
    ("total_cloud_cover_atmosphere", "step_type", "noaa-gfs-forecast-virtual"),
    # IFS ENS 15-day is instantaneous while IFS ENS 46-day is a 24-hour mean
    # under the same variable name.
    (
        "total_cloud_cover_atmosphere",
        "step_type",
        "ecmwf-ifs-ens-forecast-46-day-daily-1-5-degree",
    ),
    (
        "total_cloud_cover_atmosphere",
        "step_type",
        "ecmwf-ifs-subs-forecast-46-day-daily-1-5-degree",
    ),
    # GEFS publishes window-average upward radiation fluxes, while HRRR publishes
    # them at the valid time.
    (
        "upward_short_wave_radiation_flux_surface",
        "step_type",
        "noaa-gefs-analysis-0-25-degree-virtual",
    ),
    (
        "upward_short_wave_radiation_flux_surface",
        "step_type",
        "noaa-gefs-forecast-10-day-0-25-degree-virtual",
    ),
    (
        "upward_short_wave_radiation_flux_surface",
        "step_type",
        "noaa-gefs-forecast-16-day-0-5-degree-virtual",
    ),
    (
        "upward_short_wave_radiation_flux_surface",
        "step_type",
        "noaa-gefs-forecast-35-day-0-5-degree-virtual",
    ),
    (
        "upward_long_wave_radiation_flux_surface",
        "step_type",
        "noaa-gefs-analysis-0-25-degree-virtual",
    ),
    (
        "upward_long_wave_radiation_flux_surface",
        "step_type",
        "noaa-gefs-forecast-10-day-0-25-degree-virtual",
    ),
    (
        "upward_long_wave_radiation_flux_surface",
        "step_type",
        "noaa-gefs-forecast-16-day-0-5-degree-virtual",
    ),
    (
        "upward_long_wave_radiation_flux_surface",
        "step_type",
        "noaa-gefs-forecast-35-day-0-5-degree-virtual",
    ),
    (
        "upward_long_wave_radiation_flux_top_of_atmosphere",
        "step_type",
        "noaa-gefs-analysis-0-25-degree-virtual",
    ),
    (
        "upward_long_wave_radiation_flux_top_of_atmosphere",
        "step_type",
        "noaa-gefs-forecast-10-day-0-25-degree-virtual",
    ),
    (
        "upward_long_wave_radiation_flux_top_of_atmosphere",
        "step_type",
        "noaa-gefs-forecast-16-day-0-5-degree-virtual",
    ),
    (
        "upward_long_wave_radiation_flux_top_of_atmosphere",
        "step_type",
        "noaa-gefs-forecast-35-day-0-5-degree-virtual",
    ),
    # HRRR publishes instantaneous downward radiation fluxes while the other
    # sources publish interval averages.
    (
        "downward_short_wave_radiation_flux_surface",
        "step_type",
        "noaa-hrrr-forecast-48-hour",
    ),
    (
        "downward_short_wave_radiation_flux_surface",
        "step_type",
        "noaa-hrrr-analysis",
    ),
    (
        "downward_short_wave_radiation_flux_surface",
        "step_type",
        "noaa-hrrr-climatology",
    ),
    (
        "downward_short_wave_radiation_flux_surface",
        "step_type",
        "noaa-hrrr-analysis-virtual",
    ),
    (
        "downward_short_wave_radiation_flux_surface",
        "step_type",
        "noaa-hrrr-forecast-48-hour-virtual",
    ),
    (
        "downward_short_wave_radiation_flux_surface",
        "step_type",
        "noaa-hrrr-forecast-18-hour-virtual",
    ),
    (
        "downward_long_wave_radiation_flux_surface",
        "step_type",
        "noaa-hrrr-forecast-48-hour",
    ),
    (
        "downward_long_wave_radiation_flux_surface",
        "step_type",
        "noaa-hrrr-analysis",
    ),
    (
        "downward_long_wave_radiation_flux_surface",
        "step_type",
        "noaa-hrrr-climatology",
    ),
    (
        "downward_long_wave_radiation_flux_surface",
        "step_type",
        "noaa-hrrr-analysis-virtual",
    ),
    (
        "downward_long_wave_radiation_flux_surface",
        "step_type",
        "noaa-hrrr-forecast-48-hour-virtual",
    ),
    (
        "downward_long_wave_radiation_flux_surface",
        "step_type",
        "noaa-hrrr-forecast-18-hour-virtual",
    ),
    # GFS publishes interval-average upward radiation and heat fluxes while
    # HRRR publishes them at the valid time.
    ("latent_heat_flux_surface", "step_type", "noaa-gfs-analysis-virtual"),
    ("latent_heat_flux_surface", "step_type", "noaa-gfs-forecast-virtual"),
    ("sensible_heat_flux_surface", "step_type", "noaa-gfs-analysis-virtual"),
    ("sensible_heat_flux_surface", "step_type", "noaa-gfs-forecast-virtual"),
    ("ground_heat_flux_surface", "step_type", "noaa-gfs-analysis-virtual"),
    ("ground_heat_flux_surface", "step_type", "noaa-gfs-forecast-virtual"),
    (
        "ground_heat_flux_surface",
        "step_type",
        "noaa-gefs-forecast-16-day-0-5-degree-virtual",
    ),
    (
        "ground_heat_flux_surface",
        "step_type",
        "noaa-gefs-forecast-35-day-0-5-degree-virtual",
    ),
    (
        "upward_short_wave_radiation_flux_surface",
        "step_type",
        "noaa-gfs-analysis-virtual",
    ),
    (
        "upward_short_wave_radiation_flux_surface",
        "step_type",
        "noaa-gfs-forecast-virtual",
    ),
    (
        "upward_long_wave_radiation_flux_surface",
        "step_type",
        "noaa-gfs-analysis-virtual",
    ),
    (
        "upward_long_wave_radiation_flux_surface",
        "step_type",
        "noaa-gfs-forecast-virtual",
    ),
    (
        "upward_short_wave_radiation_flux_top_of_atmosphere",
        "step_type",
        "noaa-gfs-analysis-virtual",
    ),
    (
        "upward_short_wave_radiation_flux_top_of_atmosphere",
        "step_type",
        "noaa-gefs-forecast-16-day-0-5-degree-virtual",
    ),
    (
        "upward_short_wave_radiation_flux_top_of_atmosphere",
        "step_type",
        "noaa-gefs-forecast-35-day-0-5-degree-virtual",
    ),
    (
        "upward_short_wave_radiation_flux_top_of_atmosphere",
        "step_type",
        "noaa-gfs-forecast-virtual",
    ),
    (
        "upward_long_wave_radiation_flux_top_of_atmosphere",
        "step_type",
        "noaa-gefs-forecast-16-day-0-5-degree-virtual",
    ),
    (
        "upward_long_wave_radiation_flux_top_of_atmosphere",
        "step_type",
        "noaa-gefs-forecast-35-day-0-5-degree-virtual",
    ),
    (
        "upward_long_wave_radiation_flux_top_of_atmosphere",
        "step_type",
        "noaa-gfs-analysis-virtual",
    ),
    (
        "upward_long_wave_radiation_flux_top_of_atmosphere",
        "step_type",
        "noaa-gfs-forecast-virtual",
    ),
    # IFS ENS 46-day publishes 24-hour means for these state variables.
    (
        "snow_water_equivalent_surface",
        "step_type",
        "ecmwf-ifs-ens-forecast-46-day-daily-1-5-degree",
    ),
    (
        "snow_water_equivalent_surface",
        "step_type",
        "ecmwf-ifs-subs-forecast-46-day-daily-1-5-degree",
    ),
    (
        "skin_temperature_surface",
        "step_type",
        "ecmwf-ifs-ens-forecast-46-day-daily-1-5-degree",
    ),
    (
        "skin_temperature_surface",
        "step_type",
        "ecmwf-ifs-subs-forecast-46-day-daily-1-5-degree",
    ),
    (
        "sea_surface_temperature",
        "step_type",
        "ecmwf-ifs-ens-forecast-46-day-daily-1-5-degree",
    ),
    (
        "sea_surface_temperature",
        "step_type",
        "ecmwf-ifs-subs-forecast-46-day-daily-1-5-degree",
    ),
    (
        "total_column_water_atmosphere",
        "step_type",
        "ecmwf-ifs-ens-forecast-46-day-daily-1-5-degree",
    ),
    (
        "total_column_water_atmosphere",
        "step_type",
        "ecmwf-ifs-subs-forecast-46-day-daily-1-5-degree",
    ),
    # MRMS, IFS ENS, and HRDPS use source-defined precipitation-type code tables.
    (
        "categorical_precipitation_type_surface",
        "flag_values",
        "noaa-mrms-conus-analysis-hourly",
    ),
    (
        "categorical_precipitation_type_surface",
        "flag_meanings",
        "noaa-mrms-conus-analysis-hourly",
    ),
    (
        "categorical_precipitation_type_surface",
        "flag_values",
        "noaa-mrms-conus-analysis-2-minute-0-01-degree-virtual",
    ),
    (
        "categorical_precipitation_type_surface",
        "flag_meanings",
        "noaa-mrms-conus-analysis-2-minute-0-01-degree-virtual",
    ),
    (
        "categorical_precipitation_type_surface",
        "flag_values",
        "eccc-hrdps-forecast",
    ),
    (
        "categorical_precipitation_type_surface",
        "flag_meanings",
        "eccc-hrdps-forecast",
    ),
    # HRDPS is on a rotated pole grid, whose CF axes are grid_longitude/grid_latitude in
    # degrees, rather than the metre based projection_[xy]_coordinate of the other
    # projected datasets.
    ("x", "long_name", "eccc-hrdps-forecast"),
    ("x", "standard_name", "eccc-hrdps-forecast"),
    ("x", "units", "eccc-hrdps-forecast"),
    ("y", "long_name", "eccc-hrdps-forecast"),
    ("y", "standard_name", "eccc-hrdps-forecast"),
    ("y", "units", "eccc-hrdps-forecast"),
}

type MetadataValue = str | tuple[int, ...] | None


_RRFS_DATASETS = [
    d
    for d in IMPLEMENTED_DATASETS
    if isinstance(d.template_config, NoaaRrfsForecastTemplateConfig)
]

# RRFS ice is fractional, and atmospheric MCONV is a column integral.
CROSS_DATASET_CONSISTENCY_EXCEPTIONS |= {
    (key, attribute, dataset.dataset_id)
    for dataset in _RRFS_DATASETS
    if dataset.dataset_id
    in {
        "noaa-rrfs-forecast-18-hour-virtual",
        "noaa-rrfs-forecast-84-hour-virtual",
    }
    for key, attribute in {
        ("ice_cover_surface", "long_name"),
        ("icec", "long_name"),
        ("ice_cover_surface", "flag_values"),
        ("ice_cover_surface", "flag_meanings"),
        ("horizontal_moisture_convergence_atmosphere", "units"),
        ("mconv", "units"),
        ("Horizontal moisture convergence", "units"),
    }
}

# Grid-relative winds and vertical subsets share GRIB/ECMWF quantity labels.
# Coded RUC soil types support CF soil_type, unlike interpolated GFS classes.
CROSS_DATASET_CONSISTENCY_EXCEPTIONS |= {
    (key, "standard_name", dataset.dataset_id)
    for dataset in _RRFS_DATASETS
    for var in dataset.template_config.data_vars
    if var.attrs.standard_name
    in {
        "x_wind",
        "y_wind",
        "mass_content_of_water_vapor_in_atmosphere_layer",
        "geopotential_height_at_cloud_top",
        "sea_ice_area_fraction",
        "soil_type",
    }
    for key in (var.name, var.attrs.short_name, var.attrs.long_name)
}
# Source averages and instantaneous albedo differ from other windows.
CROSS_DATASET_CONSISTENCY_EXCEPTIONS |= {
    (var.name, "step_type", dataset.dataset_id)
    for dataset in _RRFS_DATASETS
    for var in dataset.template_config.data_vars
    if var.attrs.step_type == "avg" or var.name == "albedo_surface"
}
# RUC's STATSGO and modified IGBP tables have their own category sets.
CROSS_DATASET_CONSISTENCY_EXCEPTIONS |= {
    (var.name, attribute, dataset.dataset_id)
    for dataset in _RRFS_DATASETS
    for var in dataset.template_config.data_vars
    if var.name in {"soil_type_surface", "vegetation_type_surface"}
    for attribute in ("flag_values", "flag_meanings")
}
# RRFS snow density is falling snow; CF surface_snow_density is the snowpack.
CROSS_DATASET_CONSISTENCY_EXCEPTIONS |= {
    (key, "standard_name", dataset.dataset_id)
    for dataset in _RRFS_DATASETS
    for var in dataset.template_config.data_vars
    if var.name == "new_snow_density_surface"
    for key in (var.attrs.short_name, var.attrs.long_name)
}


_REFS_PRODUCTS_DATASET_IDS = (
    "noaa-refs-forecast-hourly-virtual",
    "noaa-refs-forecast-3-hourly-virtual",
)
_REFS_PRODUCTS_DATASETS = tuple(
    d for d in IMPLEMENTED_DATASETS if d.dataset_id in _REFS_PRODUCTS_DATASET_IDS
)
_REFS_TEMPERATURE_STANDARD_DEVIATIONS = {
    var.name
    for dataset in _REFS_PRODUCTS_DATASETS
    for var in dataset.template_config.data_vars
    if not var.has_statistic
    and var.internal_attrs.source_families == ("sprd",)
    and var.name.endswith("_standard_deviation")
}
_REFS_DERIVED_FAMILIES = {"prob", "eas", "ffri", "pmmn", "lpmm", "avrg"}
_REFS_LOCAL_QUANTITIES = {
    "CRAIN",
    "CFRZR",
    "CICEP",
    "CSNOW",
    "VWSH",
    "var discipline=0 center=7 local_table=1 parmcat=6 parm=202",
}
# Threshold probabilities and product-specific statistics lack ECMWF parameters.
DATASET_ECMWF_SHORTNAME_EXEMPT = {
    (dataset.dataset_id, var.attrs.short_name)
    for dataset in _REFS_PRODUCTS_DATASETS
    for var in dataset.template_config.data_vars
    if var.name in _REFS_TEMPERATURE_STANDARD_DEVIATIONS
    or var.internal_attrs.source_families[0] in _REFS_DERIVED_FAMILIES
    or var.internal_attrs.grib_element in _REFS_LOCAL_QUANTITIES
}
DATASET_ECMWF_LONGNAME_EXEMPT = {
    (dataset.dataset_id, var.attrs.long_name)
    for dataset in _REFS_PRODUCTS_DATASETS
    for var in dataset.template_config.data_vars
    if var.name in _REFS_TEMPERATURE_STANDARD_DEVIATIONS
    or var.internal_attrs.source_families[0] in _REFS_DERIVED_FAMILIES
    or var.internal_attrs.grib_element in _REFS_LOCAL_QUANTITIES
}
# These derived ensemble quantities have no matching CF standard name.
DATASET_MISSING_STANDARD_NAME_EXEMPT = {
    (dataset.dataset_id, var.name)
    for dataset in _REFS_PRODUCTS_DATASETS
    for var in dataset.template_config.data_vars
    if var.name in _REFS_TEMPERATURE_STANDARD_DEVIATIONS
    or var.internal_attrs.source_families[0] in {"prob", "eas", "ffri"}
    or var.internal_attrs.grib_element in _REFS_LOCAL_QUANTITIES
    or (
        var.internal_attrs.source_families[0] == "pmmn"
        and var.internal_attrs.grib_element in {"MXUPHL", "RETOP"}
    )
}
# RRFS column soil water lacks a specified integration depth.
DATASET_MISSING_STANDARD_NAME_EXEMPT |= {
    (
        "noaa-rrfs-forecast-18-hour-virtual",
        "column_integrated_soil_moisture_0m_underground",
    ),
    (
        "noaa-rrfs-forecast-84-hour-virtual",
        "column_integrated_soil_moisture_0m_underground",
    ),
}
# Grid-relative component winds retain the projected-grid quantity.
CROSS_DATASET_CONSISTENCY_EXCEPTIONS |= {
    (key, "standard_name", dataset.dataset_id)
    for dataset in _REFS_PRODUCTS_DATASETS
    for var in dataset.template_config.data_vars
    if var.attrs.standard_name in {"x_wind", "y_wind"}
    for key in (var.name, var.attrs.short_name, var.attrs.long_name)
}

CROSS_DATASET_CONSISTENCY_EXCEPTIONS |= {
    (long_name, "short_name", dataset_id)
    for long_name in (
        "Probability-matched mean of total precipitation",
        "Localized probability-matched mean of total precipitation",
        "Average of the ensemble mean and probability-matched mean of total precipitation",
    )
    for dataset_id in _REFS_PRODUCTS_DATASET_IDS
}


_IFS_ENS_VIRTUAL_DATASET_IDS = {
    f"ecmwf-ifs-ens-forecast-{days}-day-{resolution}-degree-virtual"
    for days in (6, 15)
    for resolution in ("0-25", "0-1")
}
# IFS land-sea masks are fractional, and snow diagnostics are instantaneous rather
# than the daily materialized product's time averages.
CROSS_DATASET_CONSISTENCY_EXCEPTIONS |= {
    (name, attr, dataset_id)
    for dataset_id in _IFS_ENS_VIRTUAL_DATASET_IDS
    for names, attrs in (
        (
            ("land_sea_mask_surface", "lsm", "Land-sea mask"),
            ("standard_name", "flag_values", "flag_meanings"),
        ),
        (
            ("snow_density_surface", "rsn", "Snow density"),
            ("step_type",),
        ),
        (("snow_albedo_surface",), ("step_type",)),
    )
    for name in names
    for attr in attrs
}


def _format_conflict(
    var_name: str,
    attr_name: str,
    values_to_datasets: dict[MetadataValue, list[str]],
) -> str:
    """Format a conflict message showing which datasets use which values."""
    values_list = list(values_to_datasets.keys())
    values_str = " vs ".join(f"'{v}'" for v in values_list)
    header = f"{var_name} {attr_name} conflict: {values_str}"

    lines = [header]
    for value, dataset_ids in values_to_datasets.items():
        lines.append(f"  '{value}': {', '.join(dataset_ids)}")

    return "\n".join(lines)


def _check_consistency(
    metadata_by_name: dict[str, dict[str, dict[str, MetadataValue]]],
    attrs_to_check: list[str],
) -> list[str]:
    """
    Check that for each name, the given attributes are consistent across datasets.
    metadata_by_name: {name: {dataset_id: {attr: value}}}
    Returns list of conflict messages.
    """
    conflicts: list[str] = []
    for name, datasets_metadata in metadata_by_name.items():
        if len(datasets_metadata) < 2:
            continue

        for attr_name in attrs_to_check:
            values_to_datasets: dict[MetadataValue, list[str]] = {}
            for dataset_id, metadata in datasets_metadata.items():
                value = metadata.get(attr_name)
                values_to_datasets.setdefault(value, []).append(dataset_id)

            if len(values_to_datasets) <= 1:
                continue

            # Filter out allowed exceptions
            filtered_values: dict[MetadataValue, list[str]] = {}
            for value, dataset_ids in values_to_datasets.items():
                remaining = [
                    ds_id
                    for ds_id in dataset_ids
                    if (name, attr_name, ds_id)
                    not in CROSS_DATASET_CONSISTENCY_EXCEPTIONS
                ]
                if remaining:
                    filtered_values[value] = remaining

            if len(filtered_values) > 1:
                conflicts.append(_format_conflict(name, attr_name, filtered_values))

    return conflicts


def test_metadata_consistency_across_datasets() -> None:
    """
    Ensure metadata is consistent across all datasets. Checks:

    1. Same var_name → same (short_name, long_name, standard_name, units,
       step_type, flag_values, flag_meanings)
    2. Same short_name → same (long_name, standard_name, units)
    3. Same long_name → same (short_name, standard_name, units)
    4. Same coord_name → same (long_name, standard_name, units)
    """
    # Collect data variable metadata grouped by var_name, short_name, and long_name
    by_var_name: dict[str, dict[str, dict[str, MetadataValue]]] = {}
    by_short_name: dict[str, dict[str, dict[str, MetadataValue]]] = {}
    by_long_name: dict[str, dict[str, dict[str, MetadataValue]]] = {}

    for dataset in IMPLEMENTED_DATASETS:
        template_config = dataset.template_config
        for var_config in template_config.data_vars:
            attrs = {
                "short_name": var_config.attrs.short_name,
                "units": var_config.attrs.units,
                "standard_name": var_config.attrs.standard_name,
                "long_name": var_config.attrs.long_name,
                "step_type": var_config.attrs.step_type,
                "flag_values": var_config.attrs.flag_values,
                "flag_meanings": var_config.attrs.flag_meanings,
            }

            by_var_name.setdefault(var_config.name, {})[dataset.dataset_id] = attrs
            by_short_name.setdefault(var_config.attrs.short_name, {})[
                dataset.dataset_id
            ] = attrs
            by_long_name.setdefault(var_config.attrs.long_name, {})[
                dataset.dataset_id
            ] = attrs

    conflicts: list[str] = []

    # Same var_name → consistent metadata
    conflicts.extend(
        _check_consistency(
            by_var_name,
            [
                "short_name",
                "long_name",
                "standard_name",
                "units",
                "step_type",
                "flag_values",
                "flag_meanings",
            ],
        )
    )

    # Same short_name → consistent long_name, standard_name, units
    conflicts.extend(
        _check_consistency(by_short_name, ["long_name", "standard_name", "units"])
    )

    # Same long_name → consistent short_name, standard_name, units
    conflicts.extend(
        _check_consistency(by_long_name, ["short_name", "standard_name", "units"])
    )

    # Collect coordinate metadata and check consistency
    by_coord_name: dict[str, dict[str, dict[str, MetadataValue]]] = {}

    for dataset in IMPLEMENTED_DATASETS:
        template_config = dataset.template_config
        for coord_config in template_config.coords:
            if (
                coord_config.name in {"x", "y"}
                and dataset.dataset_id in GEOGRAPHIC_XY_DATASET_IDS
            ):
                continue
            by_coord_name.setdefault(coord_config.name, {})[dataset.dataset_id] = {
                "long_name": coord_config.attrs.long_name,
                "standard_name": coord_config.attrs.standard_name,
                "units": coord_config.attrs.units,
                "positive": coord_config.attrs.positive,
            }

    conflicts.extend(
        _check_consistency(
            by_coord_name, ["long_name", "standard_name", "units", "positive"]
        )
    )

    assert not conflicts, (
        "Metadata inconsistencies found across datasets:\n\n" + "\n\n".join(conflicts)
    )


# --- Declared units vs. decode filter chain ---

CELSIUS_UNITS = "degree_Celsius"
KELVIN_TO_CELSIUS_OFFSET = -273.15

# Placeholders emitted where the source could not name the parameter, left in place
# by configs that locate their messages by some other key. They are not element
# names: two genuinely different parameters can carry either string, so as a
# grouping key they identify nothing and would group unrelated variables together.
# Excluding a degenerate key is not an exception list -- it states that the key
# does not identify anything there.
DEGENERATE_GRIB_ELEMENT_KEYS = frozenset({"", "unknown"})


def _has_kelvin_to_celsius_filter(var_config: DataVar[Any]) -> bool:
    """Whether a variable's filter chain converts Kelvin to Celsius on read."""
    return any(
        codec.get("name") == "scale_offset"
        and codec.get("configuration", {}).get("offset") == KELVIN_TO_CELSIUS_OFFSET
        for codec in var_config.encoding.filters or ()
    )


def test_celsius_units_match_decode_filters() -> None:
    """
    One invariant: declaring degree_Celsius implies the Kelvin conversion happened.
    Each dataset family performs it somewhere else, so the invariant is stated per
    family rather than as two independent rules.

    - A virtual dataset references the source GRIB bytes unchanged, and those are
      Kelvin, so the conversion must be a decode-time ScaleOffset carrying
      offset=-273.15.
    - A materialized dataset converts in read_data before writing, so the stored
      bytes are already Celsius and must carry no such filter, which would
      subtract 273.15 a second time.

    The asymmetry is deliberate: filter equality across the two families is false
    by construction for every Celsius variable here, so do not "fix" it.

    A regression fence, not a bug report -- it holds with no exceptions today. It
    exists because the conversion cannot be read off a call site: the filter is
    supplied by default from a per-element set, an explicit filters= argument
    silently overrides that default, and an override omitting the offset publishes
    Kelvin values declaring degree_Celsius with nothing raising. Absence of a
    filters= argument likewise means "converted" for an element in that set and
    means nothing for any element outside it. Which variables exercise which path
    changes; the repo is the source of truth for that and this test does not
    name them.
    """
    problems: list[str] = []
    checked = 0

    for dataset in IMPLEMENTED_DATASETS:
        is_virtual = issubclass(dataset.region_job_class, VirtualRegionJob)
        for var_config in dataset.template_config.data_vars:
            if var_config.attrs.units != CELSIUS_UNITS:
                continue
            checked += 1
            has_filter = _has_kelvin_to_celsius_filter(var_config)
            if is_virtual and not has_filter:
                problems.append(
                    f"{dataset.dataset_id}/{var_config.path} declares "
                    f"{CELSIUS_UNITS} in a virtual dataset but no ScaleOffset "
                    f"applies offset={KELVIN_TO_CELSIUS_OFFSET}, so readers get "
                    f"Kelvin labelled Celsius. filters={var_config.encoding.filters}"
                )
            elif not is_virtual and has_filter:
                problems.append(
                    f"{dataset.dataset_id}/{var_config.path} declares "
                    f"{CELSIUS_UNITS} in a materialized dataset and also applies "
                    f"offset={KELVIN_TO_CELSIUS_OFFSET} on read, subtracting "
                    f"273.15 from values read_data already converted. "
                    f"filters={var_config.encoding.filters}"
                )

    # A rename of units or of the filter dict shape would leave every branch above
    # unreachable and this test passing on nothing, which is indistinguishable from
    # passing on real data. 235 variables qualify today.
    assert checked > 100, f"only {checked} {CELSIUS_UNITS} variables found to check"
    assert not problems, "Celsius unit/filter mismatches found:\n" + "\n".join(problems)


def test_same_grib_element_and_units_have_same_filters() -> None:
    """
    Within one dataset, two variables reading the same GRIB element and declaring
    the same units must decode those bytes identically. The source bytes and the
    declared destination units are the same on both sides, so any difference in
    the filter chain means one of the two is mislabelled.

    Same element with *different* declared units is legitimate and not checked
    here: GRIB reuses an element across meanings, and a config may publish one
    element as two variables in two units on purpose. Variables whose element is
    a degenerate key are excluded, since there the key names no parameter.

    A regression fence: it holds with no exceptions today. It has surface because
    these configs repeat an element widely across separately maintained blocks,
    per vertical level and per statistic, and the copies are never compared to
    each other. When written, 21 elements appeared more than once in the GEFS
    16 day virtual catalog and 35 did in the GFS forecast virtual catalog.
    """
    problems: list[str] = []
    checked_groups = 0

    for dataset in IMPLEMENTED_DATASETS:
        vars_by_element_and_units: dict[tuple[str, str], list[DataVar[Any]]] = {}
        for var_config in dataset.template_config.data_vars:
            # Non-GRIB sources have no such field and are not applicable.
            element = getattr(var_config.internal_attrs, "grib_element", None)
            if element is None or element.strip().lower() in (
                DEGENERATE_GRIB_ELEMENT_KEYS
            ):
                continue
            vars_by_element_and_units.setdefault(
                (element, var_config.attrs.units), []
            ).append(var_config)

        for (element, units), var_configs in vars_by_element_and_units.items():
            if len(var_configs) < 2:
                continue
            checked_groups += 1
            filters_to_vars: dict[str, list[str]] = {}
            for var_config in var_configs:
                key = repr(tuple(var_config.encoding.filters or ()))
                filters_to_vars.setdefault(key, []).append(var_config.path)
            if len(filters_to_vars) > 1:
                detail = "\n".join(
                    f"    {filters}: {', '.join(paths)}"
                    for filters, paths in filters_to_vars.items()
                )
                problems.append(
                    f"{dataset.dataset_id} reads GRIB element {element} as "
                    f"units='{units}' with differing filters, so at most one of "
                    f"these is correct:\n{detail}"
                )

    # Guards against the check silently covering nothing, e.g. if grib_element were
    # renamed and the getattr above began skipping every variable. 256 groups today.
    assert checked_groups > 100, f"only {checked_groups} groups found to check"
    assert not problems, "GRIB element/units filter mismatches found:\n" + "\n".join(
        problems
    )
