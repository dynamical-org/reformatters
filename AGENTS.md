This project contains code to reformat weather data into the Zarr v3 / Icechunk file format.

To add a new dataset/data product, or add variable(s) to an existing dataset, follow [docs/dataset_development_guide.md](docs/dataset_development_guide.md).

## Approach overview

Datasets are created in 3 phases:
1. A template of the dataset, in the form of zarr metadata that is checked into the repo, is created with `uv run main <dataset_id> update-template`. This template (not in-code config) is loaded by steps 2 and 3 and drives processing and output in those steps. This approach of checking in the metadata allow us to review diffs if the structure or metadata of the dataset changes.
2. A zarr backfill is run. A backfill validates the request against the existing store, then kicks off a kubernetes indexed job with each job index responsible for writing a portion of the zarr chunk data into the zarr archive.
3. Operational updates to the zarr are run using a kubernetes cronjob; the final update pod validates the result. Updates use the same parallel worker model as backfills. To ensure the archive is valid to readers throughout the update, zarr v3 metadata is written only after all workers finish, and icechunk backfills and materialized updates use a temporary branch that is atomically merged to main; virtual updates commit directly to main.

## Repository structure

```
src/reformatters/
├── __main__.py              # CLI entrypoint, merged global dataset registry
├── deployments/             # Per-cluster configured dataset/archiver registries and storage configs
├── common/                  # Shared utilities and base classes
│   ├── dynamical_dataset.py # DynamicalDataset base class
│   ├── template_config.py   # TemplateConfig base class
│   ├── region_job.py        # RegionJob base class
│   ├── materialized_region_job.py # MaterializedRegionJob base class
│   ├── virtual_region_job.py # VirtualRegionJob base class
│   ├── climatology/         # Statistics, TemplateConfig and RegionJob bases for climatology datasets
│   ├── config_models.py     # DataVar, Coordinate, etc.
│   ├── iterating.py         # Parallelization helpers (get_worker_jobs)
│   ├── kubernetes.py        # Job/CronJob definitions
│   ├── storage.py           # Storage config and store factories
│   ├── validation.py        # Dataset validators run operationally
│   └── ...                  # Other utilities
├── <provider>/              # e.g., noaa/, ecmwf/, dwd/
│   └── <model>/             # e.g., gfs/, hrrr/, ifs_ens/
│       └── <variant>/       # e.g., forecast/, analysis/
│           ├── __init__.py
│           ├── dynamical_dataset.py
│           ├── template_config.py
│           ├── region_job.py
│           └── templates/
│               └── latest.zarr/  # Checked-in zarr metadata
├── contrib/                 # Community-contributed datasets
├── example_materialized/    # Teaching template for a materialized (time-optimized) dataset
└── example_virtual/         # Teaching template for a virtual (spatial-optimized) dataset

tests/                       # Mirrors src/ structure; `<module>.py` is tested by `<module>_test.py`
docs/
├── dataset_development_guide.md      # explore→implement→backfill→validate→publish
├── implementation_guide.md           # Step-by-step new dataset implementation walkthrough
├── backfill.md                       # Populate a store: new-store, new-variable, and re-backfill operations
├── parallel_processing.md            # How parallel writes coordinate across workers
├── virtual_datasets.md               # Writing + reading virtual (chunk reference) Icechunk datasets
├── add_new_variable.md               # Add new variable to an existing dataset
├── validation.md                     # Run + read validation plots; data quality checklist
├── chunk_shard_layout_tool.md        # Zarr V3 chunk/shard layout optimizer
├── source_data_exploration_guide.md  # Explore/document source data structure before integration
├── operational_update_timing.md      # Rules for cron schedules, deadlines, and currency validation
├── ops_card.md                       # Operations: monitoring, troubleshooting, manual updates
└── staging.md                        # Run concurrent dataset versions for testing
deploy/                      # Docker and kubernetes configs
├── Dockerfile               # Container image for reformatter jobs
└── aws/                     # nodepool.yaml, create_new_aws_open_data_bucket.sh
```

- **Shared provider utilities** Check `src/reformatters/<provider>/` for shared modules (e.g., `ecmwf/ecmwf_grib_index.py`, `noaa/noaa_utils.py`).
- **Common utilities** Look for relevant utilities in `src/reformatters/common/` before implementing equivalent logic. An incomplete list: `download.py` (`http_download_to_disk`), `iterating.py` (`group_by`, `item`, `digest`), `logging.py` (`get_logger`), `pydantic.py` (`replace`, `FrozenBaseModel`), `retry.py`, `time_utils.py` (`whole_hours`).

## Core classes

Integrating a dataset requires subclassing three base classes. For a step by step implementation walkthrough see [docs/implementation_guide.md](docs/implementation_guide.md), and for complete details of what and how subclassers should implement see the commented templates in `src/reformatters/example_{materialized|virtual}/{dynamical_dataset|template_config|region_job}.py`.

### TemplateConfig
Base class: `src/reformatters/common/template_config.py`, commented example subclasses: `src/reformatters/example_{materialized|virtual}/template_config.py`.

Defines the **structure** of a dataset: dimensions, coordinates, data variables, and their attributes/encodings. Key responsibilities:
- Declare `dims`, `append_dim`, `append_dim_start`, `append_dim_frequency`. `dims` is keyed by group and annotated with the `Dims` alias: `dims: Dims = {ROOT: (...)}` for a single-level dataset, plus one entry per vertical group (e.g. `"pressure_level": (..., "pressure_level")`) or baseline group (e.g. `BaselineGroup("2000-2019"): (...)`). Keep the annotation — pydantic rejects an unannotated override of an inherited field, and it is what makes ty check dim and group names against their `Literal` types.
- Implement `dataset_attributes`, `coords`, `data_vars`, `dimension_coordinates()`, and optionally `derive_coordinates()`
- Override `append_dim_coordinates()` to return fixed labels only when the append dimension does not grow, such as `day_of_year`. Fixed labels must be unique and ascending; `time` and `init_time` labels are always datetimes.
- Generates and persists zarr metadata to `templates/latest.zarr` via `update_template()`. The template is an `xarray.DataTree` (one node per group; a single-level dataset is a one-node tree); `get_template()` returns that DataTree.

Always regenerate the template after any metadata changes with `uv run main <dataset-id> update-template`.

Run these tests after updating a template: `uv run pytest tests/common/common_template_config_subclasses_test.py tests/common/template_serialization_test.py tests/common/datasets_cf_compliance_test.py`.

#### Metadata conventions
Metadata attributes for variables and coordinates must follow CF Conventions.
The `standard_name` and `units` fields must match CF definitions if one exists for that variable; if one doesn't, use SI `units` and leave `standard_name` unset.
Use ECMWF variable name for `long_name` and ECMWF short name for `short_name`.  `long_name`, `short_name`, `standard_name` and `units` all describe the quantity as a reader of our archive sees it, after any transformation we apply (scaling, unit conversion, deaccumulation) — not the raw source quantity.  When adding a variable, search to see if another dataset already has an equivalent variable (e.g. `temperature_2m`), match those names and metadata exactly.
An accumulated or deaccumulated variable carries a `comment` naming its window: the reset frequency for a running total, or that it is an average since the previous forecast step for a rate. Match an existing equivalent variable's wording.

Categorical / flag variables set `flag_values` (the coded values) and `flag_meanings` (a blank separated label per value) per CF Conventions section 3.5. Verify the codes against the authoritative source table for that product (e.g. GRIB2 code table 4.201/4.222, the NSSL MRMS flag tables) rather than guessing.

Comment vs. review note. Put intrinsic, always-true variable facts (quirks, sentinel values, what the variable physically represents if not clear in the name/long_name) in the variable's `comment` attr so they travel with the data — these get no validation-report review note. Most common variables need no `comment` unless their interpretation is unusual. Put time-windowed characteristics of a specific archive (version-boundary behavior changes, historical low-quality windows, source outages) in the validation report's `### Review notes` (see [docs/validation.md](docs/validation.md) §3e) — these get no `comment`, since they would go stale in static template metadata as the archive grows. Each fact lives in exactly one place based on its kind.

Set each data variable's `keep_mantissa_bits` (float32 rounding for compression, or `"no-rounding"` to keep all 23) by convention: use 7 unless the variable is wind (6), a precipitation flux/rate (8), or a pressure variable with `units="Pa"` (11); match an existing equivalent variable rather than re-deriving.

#### Missing values

For floating-point data variables Zarr `fill_value` equals CF `_FillValue`. When read with a CF-aware library, the materialized and virtual products built from one source must return NaN at the same cells.

Whether a variable's missing values can be normalized is a test on real source messages: read them through the library materialized `read_data` uses (e.g. rasterio) and through the virtual codec (gribberish), and check whether each decoder represents the complete missing-cell set with one stable output — NaN or one exact value — across all supported source eras. The two may return different values — rasterio a sentinel where gribberish already returns NaN — but both must call the same cells missing.

Before applying either branch below, check that the marker is not also a valid value of the quantity elsewhere in the field, using a physical test such as a land/sea mask or a co-varying variable rather than the value distribution. If it is, neither `fill_value` nor a mask range applies and the `comment` states what the value means.

When one value covers every missing cell in both reads:

- Materialized either already receives NaN from rasterio or records rasterio's exact non-NaN value in `internal_attrs.source_fill_value` and replaces it with NaN. It writes physical NaN and uses NaN for both metadata fields.
- Virtual sets `fill_value` and `_FillValue` to gribberish's value, or leaves both NaN when gribberish already returns NaN.

When no single value does, neither product changes any value and the variable's `comment` records what the raw values mean and ends with the range to mask, such as "Mask values < -0.1." Never normalize part of a variable's invalid set — masking some invalid values claims the rest are good. Treat an equivalent variable the same way across models where you can, but the single-value test overrides.

A `comment` states what NaN means when the answer is not "data we do not have": that the quantity does not apply there, such as no cloud ceiling because there is no cloud, or percent frozen where there is no precipitation. Without it a reader takes those cells for an outage and reads the NaN fraction as an availability statistic. A variable whose NaN does mean missing data needs no `comment`. Where the marker is a declared `fill_value`, write the sentence about the NaN rather than the marker — a CF-aware reader only ever sees NaN, and the materialized and virtual products then describe the variable identically — and say nothing about masking, which `fill_value` already handles. Only an undeclared marker, the no-single-value case above, is named by its raw value and paired with the range to mask.

Materialized scaling is applied before values are written. Virtual scaling uses Zarr's `ScaleOffset` filter, which decodes as `encoded / scale + offset`.


### RegionJob
Base class: `src/reformatters/common/region_job.py`, commented example subclasses: `src/reformatters/example_{materialized|virtual}/region_job.py`.

Defines the **process** for reformatting a region — a slice of the append dim (e.g. one shard along `init_time` or `time`) for a group of data variables. `RegionJob` is the shared base for partitioning (`get_jobs()`) and `generate_source_file_coords()` (listing a region's source files). Update factories belong to the materialized and virtual base classes. Materialized `operational_update_jobs()` requires a `job_reference_time` in naive UTC and derives its window from that argument; virtual factories use `job_fire_time`. The rest is subclass-specific.

- **`MaterializedRegionJob`** rechunks and rewrites bytes. Implement `download_file()` (fetch a source file to disk) and `read_data()` (load one variable into a numpy array with exactly the shape of the region `out_loc()` selects; any other shape fails the job); the base runs the download → read → transform → write pipeline. The source coordinate's `out_loc()` supplies labels or inclusive label slices for writes and worker results. Optionally override `source_file_var_groups()` (vars sharing a source file, which may span vertical groups), `get_processing_region()` (buffer for deaccumulation/interpolation), `apply_data_transformations()`, `update_template_with_results()` (trim to processed data).
- **`VirtualRegionJob`** writes chunk references, not bytes. Implement `discover_available()` (which pending files are fetchable now) and `file_refs()` (the byte-range references one file contributes); the base owns the write loop and atomic commits. See [docs/virtual_datasets.md](docs/virtual_datasets.md).

### DynamicalDataset
Base class: `src/reformatters/common/dynamical_dataset.py`, commented example subclasses: `src/reformatters/example_{materialized|virtual}/dynamical_dataset.py`.

**Brings together** a `TemplateConfig` and `RegionJob` class, plus storage and operational configuration. Key responsibilities:
- Declare `template_config` and `region_job_class`
- Configure `primary_storage_config` and optional `replica_storage_configs`. Every new store is icechunk; zarr v3 is deprecated.
- Implement `operational_kubernetes_resources()` - define the update cron job, or a suspended `BackfillCronJob` for a dataset with no operational update
- Implement `validators()` - return the operational validation checks for the dataset

## Operational update timing

- **Publish as soon as the source has the data.**
  - Virtual datasets poll from just before the source's earliest normal arrival until the next scheduled run takes over, so each file lands within seconds, even when the source is late.
  - A materialized dataset runs the moment its virtual sibling (or archive job) sees a complete unit. Datasets with nothing to trigger them run as soon as they are reliably available when the source is publishing normally.

Follow [operational update timing](docs/operational_update_timing.md) when choosing cron schedules, deadlines, and validator `max_delay`, using `src/scripts/timing_profile/` for measurements. Values are hand-set in each dataset's code.

## Dataset structures

1. **Forecast dataset** Dimensions init_time, lead_time, latitude/y, longitude/x (or `cell`) [, ensemble_member].

2. **Analysis dataset** Dimensions time, latitude/y, longitude/x (or `cell`) [, ensemble_member]. When creating an analysis dataset from a forecast archive we take the shortest available lead time, flattening the init_time and lead_time dims into a single time dim.

3. **Climatology dataset** Dimensions statistic, day_of_year, hour, latitude/y, longitude/x (or `cell`). Statistics of a published analysis dataset, with every variable in a baseline group. Subclass the template config and region job in `src/reformatters/common/climatology/`. A baseline includes a variable if its source provides it for at least 50% of the baseline's times. NaN meaning "not applicable" counts as provided.

**Vertical levels:** Single-level and surface variables live at the dataset root with the level encoded in the variable name (e.g. `temperature_2m`, `pressure_surface`). A variable available on a dense, comparable set of vertical levels does not have a level suffix and instead lives in a zarr group named after its vertical dimension — the group name and dimension name are the same (`pressure_level`, `model_level`, `height_above_mean_sea_level`, `depth_below_ground`; others may be added as needed), e.g. `pressure_level/temperature` is a variable with dimensions (time, latitude, longitude, pressure_level). Dimension coordinates shared with the root (time, lead time, latitude/longitude, ensemble_member, spatial_ref) are duplicated into each vertical group so a group can be opened on its own. A vertical group with no variables is omitted. A variable's group is a per-variable property (it sets the variable's zarr path and dims), not a job boundary. Both materialized and virtual datasets support vertical groups; the write paths key variables by `DataVar.path` (`group/name`, or `name` at root), which is also the variable's zarr store path.

**Baseline groups:** Statistics over a fixed span of years live in a zarr group named for its first and last years (`YYYY-YYYY`, e.g. `2000-2019`). A baseline group adds no dimension to the root's dimensions, and shared coordinates are duplicated into it as they are for vertical groups.

**Variable naming:** A single-level or surface variable encodes its level in the name as `<var>_<level>` (e.g. `temperature_2m`); a variable carried on a vertical dimension is just `<var>` (the level lives in the dimension). Names also encode any aggregation; match an existing equivalent variable's name across datasets exactly (see Metadata conventions). Spell aggregation prefixes out in full — `maximum_`/`minimum_` (e.g. `maximum_wind_speed_10m`), not `max_`/`min_`. When a name spans a layer between two levels, order the two numbers to match the source GRIB level string (a `100-1000 mb` layer is `..._100_1000mb`; a `5000-2000 m` layer is `..._5000_2000m`). A layer whose GRIB level is a pressure difference above ground keeps that bare suffix rather than gaining an above-ground marker, and relies on `comment` to distinguish it from the isobaric layer of the same numbers.

**Dataset id and name:** For new products, a time-optimized dataset uses `dataset_id="<provider>-<model>-<variant>"` and `name="Provider Model variant"`. A map-optimized dataset carries a `-virtual` id suffix and a `, virtual` name suffix (`dataset_id="<provider>-<model>-<variant>-virtual"` and `name="Provider Model variant, virtual"`). A time-optimized dataset can use virtual storage. State in the description when a dataset uses virtual references.

**Spatial dimensions:** If the source data uses a geographic projection we use dimensions latitude and longitude, else y and x are used for projected datasets. A projected dataset's y/x carry CF's `projection_y_coordinate`/`projection_x_coordinate` in metres, except on a rotated pole grid, whose axes are `grid_latitude`/`grid_longitude` in degrees.

A grid that does not fit a 2-D array (e.g. triangular, reduced Gaussian, HEALPix) uses one `cell` dimension with `latitude(cell)`/`longitude(cell)` cell centers. `cell` is a zero-based index in source order, except on HEALPix, where it holds the HEALPix pixel ids. When the source defines cell polygons that cannot be computed from the cell ids and grid metadata alone, store them as UGRID topology in the static child group `mesh`; data variables point to it with `mesh="/mesh/mesh"` and `location="face"`. Otherwise omit `mesh`. Where CF defines the grid, add CF's grid attributes; HEALPix also follows the Zarr DGGS convention. Static groups are not yet implemented for virtual datasets. A different grid or cell order requires a new dataset.

## CLI commands

Run via `uv run main`.

### Global commands
- `uv run main --help` - Show all commands and registered datasets
- `uv run main initialize-new-integration <provider> <model> <variant> --kind <materialized|virtual>` - Scaffold new dataset
- `uv run main <dataset-id> update-template` - Regenerate `templates/latest.zarr`. Run this after any change to a `TemplateConfig` subclass's metadata.

## Parallelization model

Both backfills and operational updates distribute work across Kubernetes indexed jobs. Every worker independently computes the same ordered list of all jobs, then deterministically selects its subset. No coordinator or job queue is needed.

1. **Job generation**: `RegionJob.get_jobs()` creates all jobs by combining regions (shard slices along append dim) × subregions (slices along the non-append dims in the materialized-only `subregion_sizes`, in cells and a multiple of the shard size; none by default) × variable groups (controlled by `max_vars_per_job`), with optional filters.

2. **Worker assignment**: `get_worker_jobs(all_jobs, worker_index, workers_total, worker_assignment=...)` distributes the append-dim-ordered jobs per the region job class's `worker_assignment` classvar — `"spread"` (bit-reversal permute then round-robin, the default) or `"contiguous"` (append-dim blocks, used by virtual region jobs to bound icechunk manifest rewrites).

3. **Coordination**: Workers coordinate via files in `_internal/{job_name}/` in object store. Worker 0 does setup, all workers process, the last worker (by index) finalizes.

4. **Reader safety**: Zarr v3 stores defer metadata writes until finalization. Icechunk commits are atomic.

See [docs/parallel_processing.md](docs/parallel_processing.md) for details on coordination protocol, failure modes, and retry behavior.

## Tools
* `uv` to manage pythons and dependencies and run python code
* `ruff` for linting and formatting
* `ty` for type checking
* `pytest` for testing
* `prek` to automatically lint and format as you git commit
* `docker` to package the code and dependencies
* `kubernetes` indexed jobs to run work in parallel and cronjobs to run ongoing dataset updates

## Development commands
* `uv run prek install` to set up the git hooks that will ensure ruff check, ruff format and ty pass.
* Add dependency: `uv add <package> [--dev]`. Use `--dev` to add a development only dependency.
* Lint: `uv run ruff check [--fix]`
* Type check: `uv run ty check --output-format concise`. Remove the output format flag for more detailed errors. `uv run ty check [--flags] specific/dirs or/files.py`
* Format: `uv run ruff format`
* Test: `uv run pytest`
* Fast/unit tests: `uv run pytest -m "not slow"`
* Single test: `uv run pytest tests/path/to/module_test.py::test_function_name`
* Important: always run all of these checks before committing, do not skip them: `uv run ruff format && uv run ruff check --fix && uv run ty check`.
* Run the generate-manual-workflows prek step when adding or removing a dataset.
* Use `uv run ...` to run python commands in the environment, e.g. `uv run python -c "..."`, `uv run src/scripts/foo.py`. Do not call `python3` when working in this repo.

## Code Style

Leave the codebase easier to understand, operate, and change. Prefer the simplest approach that meets the actual need, judging simplicity across the resulting codebase rather than just the immediate change. Judge added code and architectural complexity by whether their lasting benefits justify the burden on future maintainers. When a modest change to the requirements would substantially improve the solution, propose the tradeoff to the user.

* Write code that explains itself rather than needs comments. See [Comments and docstrings](#comments-and-docstrings) below.
* Don't write error handing code unless I ask for it, nor smooth over exceptions/errors unless they are expected as part of control flow. In general, write code that will raise an exception early if something isn't expected. Enforce important expectations with asserts.
* Use Python 3.14+ features
* Follow ty type checking. If you need to add an ignore, ignore a specific check like `# ty: ignore[specific]`. Always annotate types on all function arguments and return types.
* Follow ruff format
* Test each module with pytest
* Log don't print: `from reformatters.common.logging import get_logger` and `log = get_logger(__name__)`
* Dataset-specific details never go in evergreen docs except to note an exception to a general rule; the code is the source of truth.
* Update documentation that a change makes inaccurate.
* CLAUDE.md is an alias for AGENTS.md

### Comments and docstrings

The code is the sole source of truth: it cannot get out of date with itself; every comment and docstring can, and with no test to catch the rot, most eventually do. Each one is a standing liability charged to every future maintainer. The bar for writing one is not "is this true and helpful right now?" but: **will this still be true, and still be needed, by someone reading only the current code, long after this change is forgotten?**

Write for that reader: they have the current code and nothing else — no diff, no PR, no session transcript, no memory that anything was ever different. Whole categories of comment address someone watching the change happen and are noise to everyone after:

* How the code used to be, or that it changed ("now", "previously", "no longer").
* The debugging that led here. If code can't be made self-evident, state the failure mode it prevents as a timeless fact, not the story of finding it. (Exception: a test exists to pin a specific failure case, so describing that case is the test's contract.)
* Code, datasets, or examples consulted as reference during development.
* PRs and issues. Context that must outlive the change goes in an evergreen doc (docs/*.md); it almost never qualifies — when in doubt, drop it.

A docstring, when warranted, states the contract: what any caller may rely on without reading the body. Not internals — they change while the contract holds, and the body is right below (a non-obvious internal fact gets a comment at the line where it matters). Not callers — a function that names its callers points its dependencies backwards and narrows itself to today's usage.

Mechanics, when a comment does earn its place:
* Default is none. Comment only for a gotcha, out-of-the-ordinary behavior, or clarity lost to a necessary optimization. Don't remove existing comments.
* In non-test code, most comments are one line stating the non-obvious fact the reader needs — not reasoning, not defense of correctness, not operational instructions. For a genuinely complex topic, point to a doc instead (e.g. "..., see docs/parallel_processing.md.") — use sparingly; a doc pointer is still a comment and carries the same liability.
* An assert or validator with a clear message documents itself; don't add a comment restating it.

The spirit outranks the letter: a rare exception that truly serves the year-later reader is fine — use judgement. What is never fine is accumulation: individually-reasonable "helpful" notes compounding across changes into a codebase readers must wade through and learn to distrust. An agent's in-the-moment helpfulness is precisely this failure mode. Before ending a turn and before committing, reread every comment and docstring you added or edited, apply the bolded test to each sentence, and delete what fails — expect that to be most of it.

## Public catalog and backward compatibility

Zarr datasets created by the canonical deployment of this repository are published by dynamical.org. The production catalog at `https://stac.dynamical.org/catalog.json` is the source of truth. The staging catalog at `https://stac-staging.dynamical.org/catalog.json` is a superset that includes datasets that may be published soon. Only datasets in the production catalog are subject to this backward-compatibility policy. Datasets under `contrib/` are not published in these catalogs.

We do not control downstream readers of published datasets. Do not make a potentially breaking change without extremely explicit user approval and discussion of a migration and communication plan.

Breaking changes include:

- Renaming or removing existing variables, coordinates, Zarr groups, or dimensions.
- Changing dimension names or lengths.
- Changing existing coordinate values, labels, ordering, dtype, or encoding. The only routine exception is appending new values to the end of the append dimension (`time` or `init_time`).
- Removing or changing dataset, group, variable, or coordinate attributes, including `dataset_id`, `standard_name`, and `units`.
- Changing dtype, chunk or shard layout, dimension metadata, compression codecs or settings, `fill_value`, or `_FillValue`. The only exception is adjusting lossy rounding while preserving the variable's meaning and maintaining a precision level explicitly accepted by the user.
- Changing the interpretation of retrieved values, including their units, scaling, aggregation, sign convention, missing-data behavior, or physical meaning.

Additions are allowed, including new variables, coordinates, Zarr groups, and attributes. Adding a coordinate must not change existing dimensions or coordinates.

Published data values are not immutable and may be updated to reflect source corrections. Demonstrably incorrect data, metadata, or encodings may also be corrected, including incorrect units or missing fill-value metadata. The error must be established by inspecting real data. These corrections remain subject to the approval, migration, and communication rule above. When in doubt about any aspect of the compatibility rules, discuss the change with the user.

## Inspecting a published dataset

Use the production STAC catalog to inspect a dataset's current metadata, values, and Icechunk snapshot ancestry:

```python
import httpx
import icechunk
import xarray as xr

catalog = httpx.get("https://stac.dynamical.org/catalog.json").json()
collection_url = next(
    link["href"]
    for link in catalog["links"]
    if link["rel"] == "child" and "/<dataset-id>/" in link["href"]
)
collection = httpx.get(collection_url).json()

asset = collection["assets"]["icechunk-https"]
repo = icechunk.Repository.open(icechunk.http_storage(asset["href"]))
session = repo.readonly_session("main")
ds = xr.open_zarr(session.store, chunks=None)

repo.ancestry(branch="main")  # Iterator[SnapshotInfo]
```

Virtual datasets also require `authorize_virtual_chunk_access`. Build it from the STAC asset and pass it to `Repository.open`:

```python
authorize = icechunk.containers_credentials(
    {
        container["url_prefix"]: icechunk.s3_anonymous_credentials()
        for container in asset["icechunk:virtual_chunk_containers"]
    }
)
repo = icechunk.Repository.open(
    icechunk.http_storage(asset["href"]),
    authorize_virtual_chunk_access=authorize,
)
```

For a dataset not yet in the production or staging catalog, run `uv run main <dataset-id> dataset-urls` and open an `s3://` URL with `icechunk.s3_storage(bucket="<bucket>", prefix="<prefix>", anonymous=True)` instead of `icechunk.http_storage`. For a virtual dataset without STAC metadata, get its container prefixes from its `dynamical_dataset.py` or from `icechunk.Repository.fetch_config(storage).virtual_chunk_containers` and authorize anonymous access as above.
