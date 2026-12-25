# Virtual Datasets

A virtual dataset is an Icechunk store whose stored Zarr objects are references — `(location, offset, length)` pointers into source files (e.g. GRIB messages) on the provider's object store — rather than copied bytes. Each reference covers a chunk for an unsharded array or a whole shard for a sharded array. The array's Zarr codecs decode the referenced bytes at read time. Virtual datasets are written by `VirtualRegionJob` subclasses (`src/reformatters/common/virtual_region_job.py`).

How virtual jobs plug into worker parallelism and coordination is covered in [parallel_processing.md](parallel_processing.md); this doc covers what is specific to writing and reading virtual datasets.

## Why virtual

A virtual dataset complements the materialized (rechunked) time-series dataset over the same source data:

- **Spatial / map-optimized chunking.** Chunks follow the native source-file layout — usually one time step over the full spatial grid — so a virtual `-spatial` dataset serves map and spatial queries efficiently, while the materialized dataset provides the complementary time-series chunking.
- **Every curated source variable, cheaply.** A variable costs only a handful of byte-range refs, not a rechunked copy, so a virtual dataset can include every variable we have metadata for rather than just the materialized subset.
- **Very low latency updates.** Writing refs records byte offsets without moving data, so a new source file's data can be visible within seconds of publication while an update is polling (target < 10 s end to end). See [Operational updates](#operational-updates).

## Scale

Virtual datasets are *metadata-heavy*, not storage-heavy. One GRIB message — one `(variable, …, lead/time)` field — becomes one virtual chunk, so ref counts track the full Cartesian product of the dataset's dimensions *including the variable axis*. A multi-year ensemble dataset reaches order 10⁹ refs and tens of millions of source index files. Two consequences shape the design:

- **Manifests must be split** (see [Manifest splitting](#manifest-splitting)) — a single per-array manifest at this ref count is too large to rewrite on every commit.
- **Backfills must run in parallel** — backfill is bounded by index-file *count*, not ref count, and tens of millions of index downloads is hours of work even at high concurrency. Operational updates touch a handful of files per fire and use one worker per Job.

## The write loop

`process_worker_jobs` gathers the not-already-present source files across all of a worker's region jobs (one readonly view, one filter pass) into `remaining`, then `VirtualRegionJob.process_virtual` runs the same write loop over that union for both backfills and operational updates; only the branch differs (a temp branch for backfill, `main` for operational):

1. `generate_source_file_coords` lists candidate source files for each of the worker's region jobs.
2. `filter_already_present` drops files whose refs are already in the manifest; the survivors across the worker's jobs are unioned into `remaining`. An `overwrite_chunks` backfill skips this step, so refs pointing at the wrong source file are rewritten rather than treated as done.
3. `process_virtual_refs(remaining)` — a concrete `VirtualRegionJob` generator — each tick asks `discover_available` which files are ready, builds their refs with `file_refs`, and yields batches of `(source file coord, its VirtualRefs)` pairs.
4. Each yield is committed atomically: open fresh writable sessions (a committed icechunk session is read-only), grow the append dim if needed (`sync_dims_to`), set the virtual references and any store-written coordinate values they carry, then commit.

**The yield is the commit unit.** The loop's batching policy: a backfill sweeps once and yields everything available across the worker's jobs, so the whole worker is **one commit** — this keeps the commit count at `workers_total` rather than one-per-init, relieving shared-branch CAS contention (`jobs_per_pod` sets the batch = inits per commit, mirroring `MaterializedRegionJob`). An operational update yields every file `discover_available` returns on a sweep that contributes refs, so a file's refs commit the tick it is found; `tick_interval` only lower-bounds sweep cadence. A yield contains *whole* source files — never split a file across yields — and is never empty (an empty icechunk commit raises). The default generator skips a file with an error log if its refs do not cover the representative cell `filter_already_present` probes, allowing other files in the tick to commit. Such a file remains eligible for the next update, or later sweeps when `retain_failed_files` is enabled. The write loop asserts this same coverage contract for custom generators.

`processing_mode` on the job selects the generator's stopping rule: `"backfill"` sweeps what exists once and exits; `"update"` polls until everything expected is ingested or its `poll_deadline` passes (see [Operational updates](#operational-updates)). `operational_update_jobs` implementations must construct jobs with `processing_mode="update"` (asserted by the driver).

A custom `process_virtual_refs` must preserve whole-file batches and any discovery gates that require files to commit together. The consumer closes a close-capable iterator on exit, including writer failure; ordinary iterators are supported.

The write loop returns a completion flag for operational dispatch before validation; backfills ignore it. See the [completion-trigger mechanism](parallel_processing.md#completion-triggers) and [completion conditions](operational_update_timing.md#completion-triggers).

## What a `VirtualRegionJob` implementer writes

`VirtualRegionJob` is **source-agnostic**: the base owns the tick loop (`process_virtual_refs`, working in coord space), the atomic-commit machinery, lazy append-dim expansion (`sync_dims_to`), central chunk-index resolution (`chunk_key`/`_emit_refs`), and unreadable-file skipping (`_file_refs_or_skip`). It assumes nothing about S3, object listing, or even that a source file *has* an index. A dataset fills in the seam.

**The core three.** Most of a virtual dataset is three methods, run in this order to drive an update:

1. `generate_source_file_coords(processing_region_ds, data_var_group) -> [coord]` — list every source file this job covers.
2. `discover_available(pending) -> [(coord, file_size)]` — given the source files not yet ingested, return those available to fetch right now, each with its data-file size. Obstore-listable backends one-line this via `discover_available_by_obstore_listing` (below); other sources implement it directly. Withholding a file that *is* available defers it — it stays pending and is offered again next tick — which is how a dataset keeps files that have to land together in one commit. `ingested_through`, the newest append-dim label the store covers, including what the run has committed so far, separates a file that fills in an existing position from one that extends the array. By convention a forecast dataset withholds nothing: the newest init time is normally partial. An analysis dataset built from several lead times holds leads beyond lead-time zero until that position's lead-time-zero file lands, so the leading edge is never ragged (`noaa/hrrr/analysis_virtual`). A forecast dataset virtual over a Zarr source is the exception: it waits for all of a position's source chunks.
3. `file_refs(coord, file_size) -> [VirtualRef]` — given one available file, return every pointer it contributes, or `[]` to skip the file. Resolve byte ranges however the source allows: parse a sidecar index, scan the data file, or point at the whole file. Each `VirtualRef` identifies the output reference by its origin labels and the writer resolves the stored Zarr key centrally.

Set `allow_shard_references = True` on a region job that emits complete Zarr shards. Set the shard size along the append dimension to 1. Each byte range must contain the encoded shard and its index, including for a padded edge shard. Use the template's shard boundary labels in `out_loc` and label every dimension that spans multiple shards. Set the template's inner chunk shape and codec pipeline to match the referenced shard data.

(Between 1 and 2 the base runs `filter_already_present` to drop files already in the manifest; steps 2–3 then repeat each tick until everything is ingested. See "The write loop" above.)

**Also required:** `operational_update_window` — the recent append-dim span each update fire re-sweeps. The base `operational_update_jobs` builds a single polling job over that window with `processing_mode="update"`; override the method itself only for an update shape a single windowed job can't express.

**On the `SourceFileCoord` subclass** (identifies one source file):

- `get_url() -> str` — the canonical data-file URL refs point at (must match the virtual chunk container prefix).
- `out_loc() -> {dim: label}` — the output region the file fills: a label per dim the file pins, omitting any dim it spans wholly. The inherited default works when the coord's fields are all dim names; override otherwise.
- `get_index_url() -> str` — *optional*, only if the files have a sidecar byte-range index; used by the obstore-listing discovery util and by index-based `file_refs`. Nothing on the base calls it.

**Optional overrides (working defaults):** `filter_already_present` (manifest probe), `representative_var` / `representative_probe_loc` (the variable and cell standing for the whole file — first instant var among the coord's own `data_vars`, at `out_loc` plus the first label of each dim it does not specify; only override for a packing those rules miss), the `tick_interval` (1s) / `download_concurrency` (64) class attrs, and `process_virtual_refs` itself (only for a fundamentally different batching policy).

**Discovery utilities** (opt-in, off the base, in `virtual_source_listing.py`): `discover_available_by_obstore_listing(pending, *, store, location_prefix, require_index)` works for any obstore backend (S3, GCS, Azure, local) — a file is ready once `store` lists its data object, plus its sidecar index when `require_index` is true; the caller passes the built store. A source obstore can't list (an HTTP file server whose directory index is HTML, a frontier that must be probed) gets its own discovery util and a custom `discover_available`. Keep source-specific adapters provider-local; put reusable discovery utilities in `virtual_source_listing.py`.

**NOAA GRIB sources** (`noaa/noaa_virtual_region_job.py`): `NoaaVirtualRegionJob` provides discovery and ref construction for GRIB files with `.idx` sidecars.

Ingest usable messages without requiring complete file coverage; retain checks that prevent invalid references. A source adapter may require the complete declared inventory when its representative probe relies on that contract. Raise file-scoped errors for malformed or incomplete source files so the default loop logs and skips them. When more than one message in a file claims the same cell, the default loop keeps the first, logs an error, and writes the rest of the file as usual. Programming assertions and source authentication failures propagate out of the write loop. Completeness belongs to operational validation. Once a file's representative chunk is committed, later-added messages require an `overwrite_chunks` backfill.

## Reader safety: whole files, atomic commits

Every ref from a source file, plus any append-dim expansion its positions require, lands in the same icechunk commit as the rest of that file — a reader on `main` sees either none or all of the available refs built from that file. A commit may hold one file (an operational tick) or many (a backfill worker's whole batch); atomicity is per *commit*, and each file is wholly inside one. Operational updates commit whole-file batches as the source becomes available.

This invariant is also what lets the filter probe a single representative cell per file: if its representative cell is present, all of the accepted refs from that file were committed together. This does not imply that the source contained every expected message.

Each batch commits to replicas before the primary. A conflicting transaction opens a fresh writable session on the same repository, filters out complete files, and recomputes any expansion before recommitting. Retries are bounded to five attempts per repository; a primary conflict does not replay an already committed replica. Explicit `overwrite_chunks` backfills bypass filtering.

## Operational updates

`operational_update_jobs()` returns **one** region job spanning the active window (the recent, still-incomplete span of the append dim). Each Kubernetes Job runs one worker, which commits whole files straight to `main` as they arrive — no temp branch, no coordination files (`DynamicalDataset.update` routes to `_run_virtual_operational_update`).

`operational_update_window` bounds automatic repair of recent append-dim positions; it need not span the forecast lead-time horizon. Already-ingested files are filtered before source discovery, so shortening the window reduces source requests only for unfinished older positions. Positions outside the window require backfill to repair.

`main` grows to the data ingested, without NaN-padding toward "now". Overlapping Jobs are safe: each commit attempt opens a fresh writable session, filters out files already ingested by another writer, and grows the append dim from that session's committed extent. Growing commits do not auto-rebase: any branch advance retries the batch against a fresh session, rechecking the resize invariant. Ordinary ticks within the existing extent keep automatic rebase for disjoint writes, except for rolling retention below. Both paths retain same-session retries for ordinary I/O errors. If an update falls far behind, run a backfill to catch up rather than scaling a Job to multiple workers.

Before committing a resize, the writer checks every append-dim array in the session, including arrays outside its template. This check aborts growth that would leave stored arrays short, including when the writer's template omits a newly added variable. A writer with the complete template can grow all arrays together.

Each update fire first refreshes metadata from the checked-in template, trimmed to the store's committed extent (`VirtualRegionJob.refresh_metadata`): template attrs and coordinate-value fixes deploy operationally — matching materialized updates, which rewrite metadata every fire — while the append dim is never sized past ingested data. Byte-identical metadata is skipped, so an in-sync store adds no commit. Structural changes are rejected by the same drift guard materialized updates use — changing structure still requires a backfill.

The refresh reads each store's extent from the same session it commits, without automatic rebase. Any branch advance retries with a fresh session, so concurrent growth cannot be overwritten with metadata trimmed to an older extent. Replicas retain their own extents.

Virtual stores carry no consolidated metadata in the root zarr.json — nothing updates it as the append dim grows, so readers list the live metadata instead. Every virtual metadata writer renders unconsolidated (`VirtualRegionJob.consolidated_metadata = False` covers backfill setup/finalize; appends and the refresh pass `consolidated=False` directly), so their outputs are byte-identical and the refresh only commits on real template drift. Appends write only variables spanning the append dim: overwriting the rest would delete chunks that equal their fill_value (e.g. `spatial_ref`), since appends write with `write_empty_chunks=False`.

If an update attempt raises an exception, the worker logs it and retries the whole attempt with exponential backoff and jitter. It raises the error if the next retry would reach or pass the poll deadline.

Crash recovery is automatic: committed refs are durable and the filter skips them on the next attempt or cron fire; uncommitted refs and expansions vanish and are re-discovered.

The write loop discovers at the region job's `tick_interval` and commits each tick's usable files. By default the loop skips an unreadable file for the rest of the attempt. Setting `retain_failed_files = True` keeps failed files pending for later sweeps until `poll_deadline`; the source adapter may suppress unchanged versions. Before opting in, discovery gates that depend on pending coordinates must allow retained files after their siblings commit. Files still uningested at the deadline remain eligible for a later update.

See [virtual polling](operational_update_timing.md#virtual-polling) for fire selection, polling and validation, [non-`Allow` CronJobs](operational_update_timing.md#non-allow-cronjobs) for their retry rule, and [currency and integrity validation](operational_update_timing.md#currency-and-integrity-validation) for validator timing.

Serialize manual updates and backfills with scheduled and retry writers, including terminating pods; a CronJob policy provides no store-wide lock.

Per-tick commit latency is dominated by the manifest read-modify-write of every array the tick's files touch (see [Manifest splitting](#manifest-splitting) for the cost model). Every icechunk repo sets `max_concurrent_manifest_fetches_during_commit` above its default so per-array manifest fetches overlap.

## Rolling retention

`rolling_positions=N` keeps the newest N append-dimension positions after each update. Ingestion or interrupted cleanup can temporarily leave more; this is a count, not a time limit. Before enabling it on an existing store, suspend scheduled updates and wait for all old writers to exit, then deploy the new writer and resume updates. After the first trim, do not disable `rolling_positions` or deploy a writer without rolling support: its metadata refresh can relabel the retained data.

[Backfills](backfill.md#rolling-virtual-stores) require an empty store. Rolling retention requires unsharded data variables. Unrepairable gaps alert until they roll off. Trimming does not delete source files or Icechunk history.

## Backfill: parallel on a pre-sized temp branch

Virtual backfills use the standard parallel temp-branch flow (see [parallel_processing.md](parallel_processing.md#icechunk-stores)). Worker 0 pre-sizes the full template on the branch, so every worker's `sync_dims_to` is a no-op and parallel workers write disjoint refs with no resize conflicts. Jobs partition along the append dim using the extent of one reference. Workers are assigned contiguous append-dim blocks of jobs (`worker_assignment = "contiguous"`), so each flush rewrites only the manifest windows its own block covers rather than most windows of every array (see [parallel_processing.md](parallel_processing.md#append-dim-region-spreading-and-worker-assignment)).

Commit latency ≈ `(1 + rebase_attempts) × flush cost`. A flush read-modify-writes every manifest window the session's refs touch (manifests are immutable), and every lost branch-HEAD CAS race re-runs the flush, so rebase attempts scale with parallelism. Keeping each worker's refs within its own few windows — contiguous append-dim assignment — is what bounds flush cost: measured on the HRRR-virtual backfill, commits held flat (~10–30s at parallelism 10) from empty to full archive, where scattered (spread) assignment touched most windows of every array per flush and commits grew ~40s → 1000s+ as windows filled. Icechunk stamps `rebase_attempts` into each snapshot's metadata (`repo.ancestry`) — read it to distinguish contention from flush cost when commits are slow.

Backfill parallelism has a low ceiling: measured on HRRR-virtual, throughput peaked by ~10 concurrent workers, and doubling to 20 added contention without adding throughput. The failure mode is gridlock, not a slow mean: once a worker's flush round takes longer than its competitors' inter-commit spacing, it almost never wins the branch-HEAD race and re-flushes indefinitely — most commits land within a few rebase attempts while a stuck few spiral until competitors drain. Watch the max `rebase_attempts`, not just the mean. Deleting a stuck worker's pod is safe: nothing it wrote is durable before its commit, and the replacement worker re-filters and resumes. If a backfill ever needs more parallelism than this ceiling allows, options to raise it (with spikes and tradeoffs) are evaluated in [docs/plans/virtual_commit_contention_options.md](plans/virtual_commit_contention_options.md).

Two operational rules when backfilling a live virtual dataset:

- **Run the backfill in between operational fires.** Finalize resets `main` to the temp branch only if `main` hasn't moved since setup; an operational fire committing to `main` mid-backfill makes finalize fail loudly and the backfill must be re-run.
- **`append_dim_end` defaults to the store's current end** — the last published position, which is what you want. Setting it past that (requires both overwrite flags) pre-sizes the branch further, so on finalize the extra positions appear as NaN-filled slots to readers until refs land.

## Manifest splitting

Icechunk stores each array's chunk references in one or more immutable manifest objects, split along a dimension via `IcechunkVirtualConfig.manifest_split` (built with `manifest_append_dim_split`). A commit rewrites only the split(s) whose refs changed: an operational append lands in the current (highest-index) split of each touched array while historical splits carry over unchanged, so operational commit cost is the active splits' size, not the archive's. Three costs pull against each other when sizing splits:

- **Operational commit latency** — rewriting a split is a full read-modify-write of every ref already in it, so cost tracks **refs per commit**: the refs in every manifest the commit rewrites. For an operational append, this is arrays touched × refs per active split, not the refs being added. Order 10⁷ refs per commit is the scale at which commit latency reaches a few seconds; fewer arrays tolerate more refs per split.
- **Manifest size (bytes)** — a reader downloads a whole manifest to resolve *any* chunk in it. Keep a full manifest within a reader-friendly size: rough budgets are ≤ 3 MiB per single-level variable (a small web app plotting one field pays one manifest + one chunk) and 5–8 MiB for vertical-group variables (those readers expect bulk downloads). Smaller splits mean a whole-history reader fetches more objects for the same total bytes — fine at reader concurrency, but don't shrink below ~1000 refs/manifest (see gotchas below).
- **Total manifest count `M`** — `M = array_count × ceil(appends / split_size)`. Every commit re-serializes the snapshot's manifest list (`O(M)`) and the snapshot object grows with `M`. Smaller split → more manifests → larger `M`. For a many-variable dataset `M` is dominated by `array_count`, so over-splitting the low-ref-count arrays is the biggest, least useful contributor.

Subject to the reader size budgets above, priority is operational latency, then avoiding many tiny manifest objects (they slow listings and multiply reader requests), then backfill CAS contention.

Changing `split_size` on an existing archive is safe and incremental: on each array's next commit, flush re-windows that array's existing manifests to the new boundaries (windows with no changes but partial overlap are rewritten). The first operational commit after a shrink therefore re-windows every touched array's manifests — including full historical ones — in one commit: bounded, one-time, minutes-scale for a large archive; plan for it on the first fire after deploy.

These two are set per array, so size them per array group: give low-ref-count arrays (e.g. single-level) a **coarse** split (few splits, each manifest still small) and high-ref-count arrays (e.g. vertical groups) a **finer** split (more splits, but each manifest stays within the reader budget). `manifest_append_dim_split` takes either one `split_size` for all arrays or a `{path_regex: size, None: catch_all_size}` mapping for this per-group policy.

To convert a size budget into a `split_size` you need **bytes per ref**. Expect roughly **16 bytes/ref**, but location compressibility varies with URL structure, so **check it on each new dataset** once some data is written: `repo.list_manifest_files(snapshot_id)` returns every live manifest's exact `size_bytes` and `num_chunk_refs`. Don't estimate from S3 object sizes (partially-filled splits skew low, and you can't tell fullness from the outside). Two gotchas: the ~1000-ref floor on a group's split is about not creating many tiny objects, not compression — icechunk trains its location dictionary only at ≥ `min_num_chunks` refs per manifest (default 1000), and a manifest below that is no larger per ref; and refs are only this small when a `VirtualChunkContainer` prefix covers the locations.

## Filtering: the manifest is the source of truth

What is already ingested is derived from ref existence in the icechunk manifest (`store.exists(key)`), never from a progress coordinate or a chunk value read:

- A manifest probe has no false-positives (skipping undone work would be a permanent miss); a false-negative just re-emits an identical ref, which is idempotent.
- Never read or decode a virtual chunk to check presence (e.g. `.isnull()`) — that triggers a source-file download + decode per chunk.
- `representative_var(coord)` must return a variable the candidate file actually contains; override it for one-variable-per-file packings.

## Chunk keys

`chunk_key` maps a ref's coordinate labels to its zarr chunk index, shared by the filter and the emitter so they cannot disagree. Geometry (dim order, chunk sizes) is read from the checked-in template, and the filter's string keys are built with zarr's own `chunk_key_encoding` — no hand-rolled formats that could drift. A label not yet present in the coords means "not yet ingested."

Arrays may use different ordered subsets of their group's dimensions through `TemplateConfig.data_var_dims`. Emit coordinate labels for the axes each referenced array actually has. Source-file coordinates must carry only the variables available for that file's family, statistic, lead and window; completeness and decode checks use this list to exclude structural holes such as a standard-deviation-only variable's absent mean.

A source message may supply multiple arrays. Declare each output in the source coordinate and retain completeness checks for each array. Deliberately empty statistic slices receive no references.

## Replicas

The loop opens sessions on all stores and commits replicas-then-primary. "Committed" is defined by the primary (the filter probes the primary's manifest), so a crash between replica and primary commits is replayed idempotently on the next attempt or fire; replicas may briefly be a commit ahead, never behind.

## Operational validation

The final update pod validates each operational update. A dataset lists every check — configured `validation.Validator` instances — in its `validators()`. `validate_dataset` runs each against a `ValidationContext` (the opened dataset, store, append dim, template variables). A check that probes the manifest sets `requires_virtual_dataset`, and the context additionally carries the operational-window region job, built once (via `operational_update_jobs`) and shared across primary + replica.

Three virtual checks ship in `validation.py`. Manifest completeness and decode health are bounded to a probe per file and a decode sample. Manifest completeness also lists the source when `source_has_permanent_gaps` is set. Cell completeness probes every expected reference in the window, so its cost grows with the window's reference count; enable it per dataset once a read-only run against the production store fits the pod's time and memory:

- **`CheckVirtualManifestCompleteness`** — the virtual analog of the materialized `CheckExpectedShards`. Re-runs the operational filter (`region_job.source_file_coords()` + `filter_already_present`) over the recent window and checks, per append-dim position, the fraction of expected source files present against `min_present_fraction` (a tuple indexed newest-first; older positions held to its last value). Positions past the store's append-dim extent are skipped, since the window runs ahead of what the source has published: a wholly un-ingested recent stretch is `CheckCurrentData`'s job, while this check covers interior gaps. `(1.0,)` requires every remaining append-dim position fully ingested; `(0.5, 1.0)` lets the newest be half-ingested (e.g. GEFS 35-day's slow long lead times) while older ones must be complete. The last tier must be 1.0 (asserted) since it holds for every older append-dim position; loosen only the leading tiers, which cover positions the source may still be filling in. Fails — never silently passes — if the window is shorter than the threshold tiers. Reusing the dataset's own coord generation means structural absences (e.g. hour-0 accumulated vars) are already excluded — no false positives. Cheap: one ref-existence probe per file, no decode. For sources with permanent gaps, set `source_has_permanent_gaps=True` when the region job's discovery reports all published files in the validation window. The same thresholds apply to the files already ingested or found by discovery. A position with no such files passes. `include_vars` / `exclude_vars` narrow the check to the source files carrying those variables, so variables publishing on different schedules can be checked separately, each held to a whole 1.0 from the position where its own files are expected; the split must fall on source-file boundaries (asserted), since presence is probed through each file's representative variable.
- **`CheckVirtualCellCompleteness`** — strict, cell-level completeness. A file's references commit together, so once every file sharing an `out_loc` is present, an expected cell without a reference is a gap rather than lateness. Usually the source file lacked that message and the update ingested the rest of the file; check the source before choosing a remedy. Files are grouped by `out_loc` (split products share one) and a group with any file still absent is deferred to `CheckVirtualManifestCompleteness`. Each file's expected cells are the variables its coordinate declares, at `variable_out_loc`'s labels, across every chunk of the variable's other multi-chunk dims, so declare coverage there when a source omits levels or members by design. An accepted gap, such as a variable the source stopped publishing, gets an `AllowedMissingCells` entry on the check (variable, first append-dim label, optional per-dim labels, reason); an entry that covers only present cells is logged as stale. A gap stays red until it is repaired (an `overwrite_chunks` backfill, where the dataset allows one), excused, or leaves the window.
- **`CheckVirtualDecodeHealth`** — where completeness checks references *exist*, this checks the ones that exist actually decode. It keeps only the source files present in the manifest (`filter_already_present`) — so a not-yet-published ref is never mistaken for a decode failure — and decodes a bounded sample (first + last + interior lead times across every ensemble member). `positions` (an int, default 1) targets that many of the newest positions *with data*, so a broken newest reference is caught at the very next validation rather than a cycle later; use more than 1 when the newest position does not carry every variable. `positions="all"` covers the whole window, optionally capped to `max_positions` evenly spaced positions for an offline sweep. A variable fails if any sampled chunk errors or all of its sampled chunks decode entirely NaN; the check fails — never silently passes — when no references are present. `allow_all_nan_vars` explicitly names exceptional variables whose sampled chunks may legitimately all be NaN; they still fail on decode errors or missing sampled references. The full-archive NaN/coverage scan stays offline (one full-message decode per chunk across all leads × members is hours).

Cell completeness probes whole references, and an `allowed_missing` entry must cover each excused reference in full. On a sharded array, set `sampled_inner_chunks` (minimum 2) to read up to that many full inner chunks per sampled source file and variable, including the first and last inner chunks in the selected shards. Each inner chunk is read separately and clipped to the array bounds. Operational and offline decode summaries report the limit. Omitting it keeps the regular decode selection.

Tuning (completeness's `min_present_fraction`; cell completeness's `allowed_missing` and `probe_threads`; decode health's `positions`, `sampled_leads`, `sampled_inner_chunks`, `max_workers`) is set where the check is listed in `validators()` — one place. Virtual stores use the manifest checks for reference completeness. `CheckReplicaMatchesPrimary` applies to any dataset declaring a replica, and on a virtual pair it reads both manifests' references back to catch a replica whose references diverge from the primary's.

## Storage and reading

A virtual dataset requires every storage config to use the `ICECHUNK` format and an `icechunk_virtual_config` (`IcechunkVirtualConfig` on the `DynamicalDataset`, validated at construction). It holds the real icechunk objects directly — the `VirtualChunkContainer`s registering each source bucket and a `ManifestSplittingConfig` — rather than plain fields, because plain fields would be a lossy subset (no Source Coop S3-compatible endpoint, no GCS mirror, no per-array / multi-dim manifest splits). Nothing serializes the config: workers rebuild the whole dataset from the in-code registry by `dataset_id`, and `StoreFactory` consumes the config directly to register containers and build the `authorize_virtual_chunk_access` map.

### Container prefixes

Icechunk routes virtual chunk reads by matching reference URLs to registered container prefixes. Changing a container registration leaves existing reference URLs intact.
Moving source objects to a different URL requires rewriting the references. Writing those references to a new store version preserves the existing reader path.

Container *definitions* are persisted into the repo's config (recovered by `Repository.fetch_config`), so a reader supplies only the credentials map via `authorize_virtual_chunk_access` at open. Credentials are never persisted — a read without them raises.

How manifests are split, and how to size the splits, is covered in [Manifest splitting](#manifest-splitting).

### Private sources

Map private container prefixes to Kubernetes Secrets with `IcechunkVirtualConfig.source_secret_names`;
output credentials remain separate in `StorageConfig`. See [storage.py](../src/reformatters/common/storage.py).

For direct reads, use `s3_store_from_secret` and wrap signed operations, including lazy iteration,
in `source_access()` so authentication failures propagate out of the write loop. Custom-endpoint containers need
`force_path_style=True` to match the client. Source credentials need list permission so missing
objects return 404 rather than 403. See [download.py](../src/reformatters/common/download.py).

URL-only validation tools use `REFORMATTERS_ICECHUNK_ACCESS`: a JSON map from repository URL to
optional `output_secret_name` and `source_secret_names` (source prefix → Secret name).
Local Secret loading requires `DYNAMICAL_ENV=prod`. Tokens must outlive the job; restart jobs
after rotating Secrets.
