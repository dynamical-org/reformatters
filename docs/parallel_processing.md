# Parallel Processing

How reformatters parallelizes work across Kubernetes indexed jobs while ensuring readers always see consistent data.

## Overview

Both backfills and operational updates distribute work across multiple workers using Kubernetes indexed jobs. Each worker independently computes the full list of jobs, then deterministically selects its subset per its region job class's `worker_assignment` policy — no coordinator or job queue needed.

Work is split along three axes:
- **Regions** — slices along the append dimension (typically one shard each)
- **Subregions** — slices along other dimensions, controlled by `subregion_sizes` (materialized only, none by default). Set it when one job per append-dim region would need too much memory or time. Each size is in cells and must be a multiple of the shard size, so no two jobs write the same shard.
- **Variable groups** — subsets of data variables, controlled by `max_vars_per_job`

The Cartesian product of regions, subregions and variable groups produces the full job list, in canonical append-dim order. `iterating.get_worker_jobs` partitions it per the region job class's `worker_assignment`, each mode owning its own ordering + selection: the default `"spread"` permutes the list with `spread_evenly` then gives each worker every Nth job; virtual region jobs use `"contiguous"` and each worker gets one contiguous block in list order.

### Append dim region spreading and worker assignment

**Materialized (`worker_assignment = "spread"`).** Worker assignment reorders the append-dim-ordered job list with a bit-reversal permutation (`iterating.spread_evenly`) before round-robin selection. Round-robin over the unpermuted list would make worker N's first job region N, so the workers running concurrently (a contiguous index window) would all hit the same narrow band of the append dim at once. For a multi-year archive that clusters source requests on a few object-store prefixes, hot-spotting partitions that throttle (e.g. S3 503 SlowDown). Spreading the jobs makes any contiguous worker window cover the whole append dim, so source load stays even across the run. The permutation is deterministic (every worker recomputes the same order) and concurrency-independent, so it needs nothing beyond the job count.

**Virtual (`worker_assignment = "contiguous"`).** Virtual worker assignment keeps the job list in append-dim order and gives each worker one contiguous block. Icechunk splits each array's manifest into windows along the append dim, and manifests are immutable — a commit read-modify-writes every window its refs touch. A worker whose regions are scattered across the whole append dim touches most windows of every array on every flush (thousands of manifest rewrites, with bytes growing as the archive fills); a contiguous block touches only 1-2 windows per array and rewrite bytes stay bounded by one window. Contiguous assignment concentrates .idx reads and prefix listings on adjacent source prefixes, which can still hot-spot; aligning workers with the manifest split structure matters more, since virtual workers fetch only small index files rather than the data files.

## The worker-processing seam

`RegionJob.process_worker_jobs(worker_jobs, store_factory, branch_name, worker_index, overwrite_chunks=...)` is the single polymorphic call the coordinator (`DynamicalDataset._process_region_jobs`) drives every dataset variant through. Each variant owns its store/session lifecycle and commit cadence behind it:

- **Materialized** — opens stores once and writes all of the worker's jobs in a single commit.
- **Virtual** — gathers the worker's source files across all its jobs, dropping the already-present ones unless `overwrite_chunks` asks for a rewrite, then commits each batch its generator yields (a backfill yields once → one commit per worker, like materialized; an operational update yields per poll tick), because a committed icechunk session is read-only (see [virtual_datasets.md](virtual_datasets.md#the-write-loop)).

The only fork outside this call is the coordination lifecycle: everything runs the parallel temp-branch flow below except virtual operational updates, which use one worker per Job (see below).

## Reader safety

Readers must always see a consistent view — either the old data or the fully updated data, never a partial state with some variables or time steps missing.

### Structure guard (operational updates)

Before any writes, worker 0 of an operational update asserts that the update template's structure still matches the already-published store — the first append-dimension coordinate must match in each nonempty stored group (rolling virtual stores compare the template from the stored origin), and every variable present in the store must still exist with unchanged dims, on-disk dtype, chunks, and shards (`template_utils.assert_no_structural_drift_from_existing_store`). A drifted template (a changed append origin, a removed/renamed variable, or a changed dtype/dims/chunks/shards) would corrupt the existing archive or break readers, so the guard rejects the attempt before any writes. A virtual update retries within its polling window. Changing structure requires a backfill.

### Retraction guard (operational updates)

`RegionJob.update_template_with_results` trims the update template to what the run actually processed, and when nothing was processed the default trims to the start of the trailing shard — inside data readers can already see. Before publishing that template, finalization asserts it is no shorter along the append dim than the published store (`template_utils.assert_no_append_dim_retraction`), so a source outage fails the update instead of dropping whole shards from the published extent. Shrinking a store on purpose requires a backfill, except for the separate atomic cleanup of [rolling virtual stores](virtual_datasets.md#rolling-retention).

This guards the published extent, not stored values: workers write their whole region before finalization, so an interior download failure can overwrite existing values with fill when a later success preserves the extent. Subregions add a second way: an append label is kept if any of its subregions succeeded, so unless `raise_source_errors` is set, a failed subregion is published as fill under it. A NaN-fraction validator detects this only when its window covers the affected position. Rereading the region fills data restored at the source; for regions outside the update window, use a targeted `--overwrite-chunks` backfill.

### Overwrite guard (backfills into an existing store)

A backfill into an existing store (`--overwrite-chunks` / `--overwrite-metadata`) runs `template_utils.assert_safe_overwrite` — in the `backfill-kubernetes` driver before submitting, and again on worker 0 before any writes (the deployed image's template can differ from the driver's). It rejects structural drift of arrays the store already has, append-dim labels that differ from the store's, any template shorter than the store along the append dim (trimming an existing store is never supported), new arrays unless `--overwrite-metadata` was passed, and a longer template unless an explicit `--append-dim-end` was given with both overwrite flags.

### Store-written coordinates

Every template metadata copy into a store, including backfill setup, backfill finalization, and metadata refresh, excludes coordinate value chunks the template renders entirely null (`template_utils.store_written_coords`) to preserve values written by jobs.

### Zarr v3 stores

Data chunks can be written directly because they occupy new shard regions that readers won't access until the metadata (which defines the dataset's dimensions) is updated. The metadata write is deferred until the last worker completes, making all new data visible atomically. A failed job leaves readers' data unchanged only if every target store is Icechunk: shards it already uploaded to a zarr v3 store stay there, including any that overwrote published ones.

For fresh-store backfills, metadata is written before workers start (the dataset is being created, not read). Specifically, `backfill_local` / `backfill_kubernetes` write metadata to final stores before spawning worker execution. `parallel_setup` writes metadata to local tmp storage and to temporary Icechunk branches, but not to final zarr v3 stores. For operational updates and overwrite backfills, metadata is deferred to finalization, so a metadata change (a new variable, an extension) appears only after all chunk data is written.

### Icechunk stores

By default, metadata and chunk writes happen on a temporary branch (`_job_{job_name}`). Readers on `main` are unaffected. The flow:

1. **Worker 0 setup** — creates a temp branch from main's current snapshot, copies expanded metadata from the local tmp store, commits on the branch
2. **All workers** — open sessions on the temp branch, write chunk data, commit with `ConflictDetector` rebase (uncooperative distributed writes)
3. **Last worker finalization** — writes final metadata on the branch, then atomically resets `main` to the branch tip using `reset_branch("main", snapshot, from_snapshot_id=original)`. This branch reset is what makes all writes visible to readers. The `from_snapshot_id` check ensures no concurrent process moved main.

With `--keep-branch`, a materialized backfill creates the named private branch from `main` instead of a generated temporary branch. With `--from-branch <existing branch name>`, it starts at that branch's tip and checks overwrites against its contents, leaving both that branch and `main` unchanged. See [private branch backfills](backfill.md#prepare-a-private-icechunk-branch).

### Virtual Icechunk operational updates (one worker per Job)

Virtual Icechunk datasets (`VirtualRegionJob`) are the one exception to the temp-branch coordinator. Their *operational* updates run **one worker per Job** and commit whole source files straight to `main` as each arrives, so readers see new data within seconds rather than at finalization. Jobs on `Allow` may overlap; conflicted commits re-filter against a fresh session before retrying. There is no temp branch, no `parallel_setup`, no coordination files, and no finalization step — `update()` routes virtual operational updates to `_run_virtual_operational_update` instead of `_process_region_jobs`.

This is safe because each commit contains a *whole* source file's references (all of its chunks), so a reader on `main` always sees either none or all of a file's data. Reader-visible atomicity comes from icechunk's per-commit transaction, not from a branch swap. See [virtual_datasets.md](virtual_datasets.md).

Virtual *backfills* are **not** an exception — they use the normal temp-branch coordinator above (parallel across workers, pre-sized branch, finalize resets `main`).

## Worker coordination

Workers coordinate via files in an object store directory at `{base_path}/{dataset_id}/_internal/{job_name}/`. Setup and result files are needed only for `workers_total > 1`. Materialized operational updates using the queue below also retain a `state.json`, including for single-worker Jobs.

### Materialized Job state and ordering

The [materialized queue and re-pass rules](operational_update_timing.md#materialized-queue-and-re-passes) define admission decisions, writer waits, reference-time windows, validation, and retries.

Every Job inherits the `dynamical.org/cronjob-name` label from its CronJob's `jobTemplate`. The update service account and deployer need `list` permission on Jobs. The shared listing helper selects that label and orders Jobs by `(creationTimestamp, name)`.

`state.json` contains the Job UID in `uid` and one of `run`, `skip`, or `finalized` in `state`. A `run` also holds `source_snapshot_id` when the job class resolves a source snapshot. Kubernetes can occasionally run two pods for index 0 at once, so pod 0 first creates `source_snapshot/{uid}` with a conditional write, and a pod that finds it already there uses the ID in it. Readers accept it only for the current Job UID; another UID counts as absent. Setup/results cleanup preserves this file for replacement pods. Backfills have no `state.json`; the launcher resolves the snapshot and passes it to every pod as `--source-snapshot-id`.

### Completion triggers

Producers list consumers in `materialized_update_triggers`, with `init_hours` filtering each consumer's cycles. `_run_virtual_operational_update` dispatches from the write loop's completion flag for the newest append position in the selected-fire window. See the [completion-trigger rules](operational_update_timing.md#completion-triggers) for eligibility, completion conditions, backstop timing, and trigger activation requirements.

`MaterializedUpdateTrigger` builds `<consumer>-t<YYYYmmddHHMM>z` names, shortening long prefixes with a digest. `create_job_from_cronjob(kind="trigger")` sets `RUN_KIND_ANNOTATION`.

Archive producers pass their selected complete initialization to `MaterializedUpdateTrigger.dispatch`, so trigger names are per init.

### Setup signal

Worker 0 writes `setup/ready.json` after completing setup (creating branches, writing metadata). Workers 1+ poll for this file before proceeding.

### Results

Each worker writes `results/worker-{N}.json` containing its `process_results` dict. The last worker (by index) polls until all result files are present, then aggregates them. For updates, the aggregated results drive `update_template_with_results` to trim the template based on what was actually processed.

### Cleanup

For queued materialized updates, finalization records `finalized` only after every store's publication CAS succeeds and the divergence check passes. This write precedes deletion of temporary branches and coordination files. A failed or interrupted publication leaves the existing state and temporary branches available for inspection or retry.

The last worker deletes the temporary Icechunk branches, then setup and result files; it retains the current Job's `state.json`. After validation and any re-pass backoff/submission, the last index deletes other Jobs' `state.json` files under this dataset's `_internal/` whose object modification time is more than `JOB_STATE_RETENTION` old. A registry-wide test requires queued materialized updates' Job and pod deadlines to be at most half this threshold. Other leftover files are untouched. The last index also performs this cleanup when exiting on `skip` or `finalized` state. See the [materialized lifecycle](operational_update_timing.md#materialized-queue-and-re-passes) for replacement-pod, validation, and backoff behavior.

## Failure modes

### Any worker dies mid-processing

The worker's pod is restarted by Kubernetes. On restart, it re-enters `_process_region_jobs` from the top:
- Reads the existing `setup/ready.json` (setup already done by worker 0)
- Opens stores on the same branch (deterministic name)
- Re-processes its jobs (chunk writes are idempotent — icechunk rebase handles conflicts, zarr v3 overwrites)
- Re-writes its results file

Other workers are unaffected.

### Worker 0 dies during setup, restarted

On restart, worker 0 retries setup:
- Branch creation catches "already exists" and reuses the existing branch
- Metadata write is idempotent
- `setup/ready.json` is written (or overwritten) when setup completes

Workers 1+ that were polling for setup will proceed once the file appears.

### Last worker dies during finalization

Finalization is not atomic. Possible partial states:
- **Died before any `reset_branch`** — main unchanged, all data is on the temp branch. Retry re-enters finalization and completes it.
- **Died after resetting some replicas but not primary** — replicas are ahead of primary. On retry, finalize detects a repo whose main is already on the temp branch (reset by the previous attempt) and skips it, then resets the remaining repos, primary last.
- **Died after resetting all stores but before branch cleanup** — data is fully committed. Orphan branch and coordination files remain but don't affect correctness. A fresh job uses a different job name.

In all cases, `main` either hasn't moved (safe) or has moved to the correct final state. Reader-visible data is never corrupted.

### Worker exhausts per-index retry limit

The entire Kubernetes job fails. The team is notified and can run a fresh job. Since the fresh job has a different job name, it gets a clean `_internal/` namespace and a new branch — no interference from the failed run.

### Concurrent jobs writing to the same dataset

The `from_snapshot_id` check in `reset_branch` prevents two concurrent jobs from both resetting main. Icechunk can rebase only uncommitted sessions, not a committed temp branch, so a job that finds main moved past its starting snapshot cannot merge — finalize raises, leaving its temp branch and coordination files in place for inspection, and the job that moved main wins. (A finalize retry after a crash is distinguished by checking whether main's snapshot is already on the temp branch.) The losing job's work must be re-run.

Because any operational update that publishes during an overwrite backfill makes the backfill lose this way, run overwrite backfills so they complete in between update runs (a long backfill can be run as several smaller, filtered backfills).

## Replica ordering

Replicas are always updated before the primary store. If a failure occurs between updating replicas and primary, the retry resumes from the primary's published state. Virtual updates also check each replica and skip files already committed there.

Finalization publishes in two passes by format — zarr v3 stores, then icechunk stores. Zarr v3 is deprecated: no new zarr v3 store is created, and a zarr v3 store is never the primary of an icechunk replica (a registry test in `tests/datasets_test.py` enforces this), so publishing that format first keeps the primary the last store to advance.
