# Operational update timing

Timing values are hand-set constants in each dataset's code. This document defines the rules for selecting those values. Dataset-specific exceptions to these rules are listed in [dataset exceptions](#dataset-exceptions).

## Latency and readiness units

Latency runs from source availability to readability in the primary store.

- **Publish as soon as the source has the data.**
  - Virtual datasets poll from just before the source's earliest normal arrival until the next scheduled run takes over, so each file lands within seconds, even when the source is late.
  - A materialized dataset runs the moment its virtual sibling (or archive job) sees a complete unit. Datasets with nothing to trigger them run as soon as they are reliably available when the source is publishing normally.

Measure the source inputs the dataset actually consumes:

- A virtual unit is one usable source file, including its index where required.
- A materialized forecast unit is the complete run, or an explicit tier when lead groups arrive far apart.
- An observational analysis unit is one append position. Its anchor is the end of its valid period.
- A forecast-derived analysis unit contains every position one source cycle contributes, including the accumulated boundary input required by its last position. Its anchor is the source cycle's initialization, rather than each position's label.

With the source on schedule, the latency targets are less than ten seconds for virtual files and less than ten minutes from the unit's last file for a materialized dataset with a completion trigger. An untriggered materialized dataset publishes within startup plus processing time of its scheduled fire, so it can miss the ten-minute target at typical source timing. Source lateness, failures, and dataset exceptions can miss targets and alert; report those misses.

Report an analysis dataset's latency as its mean step delay. A position's delay runs from when the last source file it needs, including any accumulated boundary input, is available on the earliest public mirror, to when every variable at that position has its final value in the primary store. Average these per-position delays over every position in a window, and report beside the mean its p95: the 95th percentile of the same per-position delays over the same window. Compare analysis timing before and after a change by this mean, not by the first or last position alone.

## Measure before setting constants

Run the advisory profiler locally:

```bash
uv run python -m scripts.timing_profile --days 365 --checkins-dir /path/to/checkins --output /tmp/values-table.md
```

Startup (`L`), processing (`R`), and validation (`V`) come only from Sentry check-ins. An operator exports each dataset's update monitor and its `-validate` monitor as `<monitor slug>.json` into one directory and passes it as `--checkins-dir`; alternatively, omit `--checkins-dir` to fetch fresh check-ins using a read-only `SENTRY_AUTH_TOKEN` supplied in the environment. See `--help` for the export format and measurement limitations. Without check-ins, virtual deadlines, validation grace, and runtime-based re-pass/page rates stay unmeasured and keep their constants, and virtual polling fires assume `L = 0`, the latest acceptable fire. The tool changes no dataset code and has no recurring schedule.

By default the profiler measures every registered dataset whose update CronJob is not suspended and lists the suspended ones it skipped. One run uses one `--as-of` for every dataset, defaulting to its start; give every process of a multi-process capture the same `--as-of`. Source requests retry throttling and disconnects.

The profiler prefers wxopticon’s anonymous per-artifact history for each readiness unit whose entire expected file/index set maps. Otherwise that whole unit uses anonymous listings. An unavailable day leaves other units usable; in-flight units stay censored. It reports the unit counts by source, timestamp provenance, active history, quantiles, and dated outliers. Use `--source listings` to cross-check, and a fresh `--cache-dir` for each frozen capture; concurrent runs of one capture may share it. Mirrors and representative batches do not replace exact file evidence.

For proxy-listed sources, size `--days` to the logged request estimate and pacing budget. Short histories still need hand values for p99-derived constants.

Use the longest single-regime history available, at least 180 days (`--days`, default 365). Source-reported timestamps keep observed versus reconstructed provenance; overwritten listing timestamps need not represent first publication. Anonymous proxies can expose upstream finalization timestamps even when the underlying bucket requires credentials; these reconstruct source availability, separately from first observed proxy visibility. A source without anonymous evidence keeps its hand-set constants. Cycle classes split at fifteen-minute median differences, using first visibility for virtuals and complete-unit arrival for materialized datasets. `E` is the earliest first visibility across all tiers and cycle classes in the full requested window, without exclusions or regime trimming. `--exclude-anchor` applies only to quantiles and re-pass/page estimates.

Both the untriggered schedule offset `S` and a triggered consumer’s backstop `T` use `ceil_minute(p99 + 3 min)` per class. For virtual currency, apply that same rule to first visibility. Choose the latest first-tier class for a single materialized cron. The provisional max-normal cut walks upward from the median to the first adjacent gap larger than `g = max(3 min, p90 − p50)`. Compare rounded `p99 + 3 min` with rounded `max normal + 3 min`. A class needs hand values if the former exceeds the latter by more than fifteen minutes, more than 1% of its units exceed max normal, or it has fewer than 100 samples (300 for daily classes). Hand values replace only the p99-derived constants (materialized S/T and virtual `max_delay`); virtual polling fires derive from first-visibility `E`. Flag histories shorter than 180 sampled days.

Choose a hand value for `S` or `T` by the following procedure; virtual `max_delay` and a triggered consumer's backstop derive from it as from a measured `T`. First compute a candidate:

- Where the source changed regime, use only its current-regime units: those after the profiler's regime restart, or, for a source change the provider confirms, a `--days` window that starts after it; use `--exclude-anchor` for verified anomalies. The candidate is `ceil_minute(p99 + 3 min)` of those units.
- Otherwise the candidate is `ceil_minute(max normal + 3 min)`.

Keep the existing constant unless observations contradict it. A constant earlier than the max normal of the units the candidate uses is contradicted. An untriggered `S` later than the candidate is also contradicted, because the wait costs latency; a later backstop `T` or virtual `T` is not, because it only delays an alert. If it is contradicted, use the candidate. A class with fewer than 30 complete units, outside a provider-confirmed source change, is unmeasured: keep its existing constants and flag it for a timing decision. A class whose history cannot reach 180 sampled days is flagged in the change and uses this procedure.

Search the whole sorted history for the two-segment split minimizing absolute deviations around the segment medians, with at least five samples on each side. Restart the class’s history there when the medians differ by at least fifteen minutes. A trailing cluster of at least two units and at least 1% of observations above the earlier max normal can also restart history. A retained segment must span more than 24 hours; otherwise keep the history and flag a suspected change for review. Repeat the fit on each retained segment until no further qualifying restart is found. Report the final retained history and recheck its sample count. Outliers within the retained regime stay in quantiles; a gap alone does not establish an outage.

The runtime report gives startup (`L`) p95 for polling, materialized processing (`R`) p95, and validation (`V`) p95/max, and their p50s for a read-model estimate. At the final single cron, estimate re-passes from units incomplete at `S + L50`, and pages from units still incomplete at `S + L50 + R50 + V50 + 5 min back-off + L50`, assuming a queued first re-pass makes the first failure quiet (the default `materialized_quiet_validation_failures`). Censor recent incomplete units. Count unresolved units with at least one observed file as incomplete. Exclude units with no observed files from the rate denominator and keep printing their count, since retention is indistinguishable from nonarrival. These are estimates rather than observed validation events: multi-position currency slack and trigger rescue can lower actual failure rates. Missing runtime components stay unmeasured.

## Schedules

Use one cron per dataset, with one minute offset across all its cycles:

- Virtual schedules use the lead defined under [virtual polling](#virtual-polling), using earliest first visibility across all tiers and cycle classes. Later classes spend the difference polling.
- Untriggered materialized schedules use the latest class's `S` for the first readiness tier. Earlier classes accept that wait as latency.
- Where a materialized dataset has a completion trigger, its cron is a backstop at the first readiness tier's `T`; where that `T` needs a hand value, the backstop cron and `max_delay` both come from the hand value. Change a consumer's cron and `max_delay` together with activation of its trigger.

Check every cycle class against the resulting single cron; the profiler flags a fire whose dataset-specific window override omits its anchor. Configure deadlines using measured startup, processing, and validation, leaving room for validation after polling. See [virtual operational updates](virtual_datasets.md#operational-updates) and [parallel processing](parallel_processing.md) for the mechanisms in use.

Arrivals beyond a fire's chosen offset alert when currency or integrity checks detect them. Choose offsets to make this rare under normal source operation.

## Virtual polling

For CronJobs on `Allow`, fire at `a + E − L − 15 min`, where `a` is the source anchor, `E` the earliest first visibility, and `L` the p95 startup duration. Use a 3-minute lead instead when the 15-minute fire’s poll cutoff (`fire + Δf + L + 1 min`) precedes any retained class’s complete-arrival p99. Round the fire down to a whole minute and clamp it to at least `a + 1 min`: the pod uses the fire as its exclusive template end, so a fire at or before the anchor omits the intended cycle. Poll until the next fire plus `L + 1 min`, so a file arriving at the next fire stays observable while its successor starts. Exit early when nothing in the selected window is pending. When the fire comes one or more append-dim steps after its target position and the next position cannot publish before the poll cutoff, end the update window that many steps before the fire (override `operational_update_jobs` to shift `job_fire_time`) so that position does not hold the poll open. The shift must stay shorter than the source's earliest arrival, so the shortened template still covers every position the store holds.

Set both pod and Job active deadlines to `Δf + L + 1 min + V + 30 s`, with `Δf` the fire interval and `V` the largest observed validation duration, read with judgement: leave out a lone run many times longer than every other, size from the next longest, and name the excluded run in the change. Repeated long runs are real cost and stay in. Set `virtual_poll_deadline_grace = V + 30 s`. The cutoff is the selected fire plus the pod deadline minus that grace. Round Sentry's `max_runtime` up to whole minutes so it does not expire before the pod deadline.

Select the fire once at execution start for initial job construction, the polling cutoff and end-of-run manifest/decode validation, including when startup crosses the successor fire. Currency checks use current time. A replacement starting after the successor fire may select its window and cutoff; the original Job deadline bounds lifetime even though the replacement's pod deadline restarts.

Validate once after polling ends. Validation failure exits 20 and fails the Job; virtual datasets on `Allow` create no validation re-pass Job, so source lateness can alert at poll end under the currency rule below. Virtual CronJobs not on `Allow` use the [single-retry lifecycle](#non-allow-cronjobs) instead. See [virtual operational updates](virtual_datasets.md#operational-updates) for writer coordination and recovery.

## Currency and integrity validation

`CheckCurrentData.max_delay` is measured from an append position's label. It must never require a position before the fire intended to publish it:

- For virtual datasets, `max_delay = T + 4 min + (a − label)`, where `T = ceil_minute(p99 + 3 min)` of first visibility for the latest class, or its hand value. First visibility is the arrival of the file that makes a new position visible. Where discovery gates each position on its own-cycle files, measure the maximum of those files per position, then the minimum across positions. Forecast virtuals use the earliest usable file. Polling start `E` uses this same first visibility across the full requested window.
- For materialized datasets, `max_delay = F + (a − earliest label) + max(0, Δf − anchor spacing)`, where `F` is the intended fire's offset (`S` for an untriggered run, `T` for a backstop), and `Δf` is the fire interval. The last term accounts for a fire covering several anchors.

Use one scalar per dataset. Later positions in a multi-position unit are detected later. Compute it against the final single cron, including minute rounding and every cycle class, rather than against processing completion. Use the profiler's recommendations to review the cron, deadlines, and `max_delay` together.

Currency does not replace integrity checks. Use `CheckVirtualManifestCompleteness` to require complete older positions and detect interior gaps, `CheckVirtualCellCompleteness` to require every expected cell of ingested files, and use recent NaNs, decode health, replica, and expected-shard checks as appropriate. Tune leading completeness tiers and NaN thresholds by hand when they false-alert. Integrity failures can page before the currency fire. Validation errors page except for a queued materialized run's quiet failures (below) when a re-pass is submitted; Sentry cron monitors also alert on missed and timeout check-ins. See [validation](validation.md) for configuring and inspecting checks.

## Materialized deadlines and monitoring

Materialized pod and Job active deadlines equal `min(Δf, 6h)`, where `Δf` is the interval between scheduled fires. Sentry's `max_runtime` matches the pod deadline, so a hung update alerts at that deadline. Virtual budgets follow [virtual polling](#virtual-polling).

The update check-in covers the start decision, queue wait, processing, and finalization. A skipping Job closes it successfully without validation. Validation has its own check-in after publication. End-of-run backoff is outside both check-ins. A replacement pod reporting success sends an extra successful check-in so the monitor can recover after an earlier error or timeout.

A queued materialized run's quiet validations send only a terminal check-in: `ok`, `error` when no re-pass is submitted, and none when a re-pass is submitted. Later re-passes send `in_progress` too. A failing chain's first validation check-in therefore waits for every quiet failure's backoff and re-pass. With no timeout check-in on quiet validations, an established monitor covers a lost quiet validation or re-pass, including off-schedule triggers, through a missed scheduled slot at the default margin, the fire plus the pod deadline plus 10 minutes, unless another run's validation check-in arrives first. Keep a failing chain's first expected check-in within that margin. A triggered consumer may give its validate monitor its own schedule and margin, so the window starts before the expected trigger and ends after the backstop's run and its quiet failures' re-passes, since a validation check-in before the slot does not count toward it.

## Materialized queue and re-passes

These rules apply to production materialized updates whose CronJobs use `Allow`. [Job state and ordering](parallel_processing.md#materialized-job-state-and-ordering) define the coordination files and Job identity. A Job is **writing** while Kubernetes reports neither a `Complete` nor a `Failed` condition and its matching-UID state is absent or `run`. Failed indices alone do not make a Job terminal; running siblings may still write. A stuck writer blocks newer Jobs until it finishes or its Job deadline expires.

Pod 0 decides once, before any index computes region jobs. Job annotations determine the kind:

- `dynamical.org/run-kind: trigger` identifies a trigger.
- Other Jobs annotated `cronjob.kubernetes.io/instantiate: manual` are manual, including operator clones and re-passes.
- Remaining Jobs are scheduled. Ownership does not determine the kind.

A scheduled Job takes the backstop check when a trigger for its CronJob was created within `Δf/2` before its own creation. It waits for older writers without recording a state, then checks only `CheckCurrentData` against the published store. It records `skip` if current, otherwise `run`. The comparison uses the scheduled Job's own creation time even when pod 0 is replaced later. Every other Job records `run`.

All indices, including replacement pods, reuse the matching-UID decision. On `skip`, every index exits 0 without processing or validation. On `finalized`, every index skips processing. The last index runs validation and follows the usual re-pass rules on failure. On `run`, each index waits until no older Job is writing, checking every 30 seconds, before reading the store and computing jobs. Waiting only on older Jobs prevents deadlock; a finalized Job does not block the queue while validating or sleeping. A Job deciding whether to skip never records `run` first, so it cannot suppress a re-pass and then skip.

Every materialized builder takes a required `job_reference_time`: the current Job's own `creationTimestamp` in naive UTC, which for a re-pass is the re-pass Job's. It anchors window and planning calculations, so all indices and replacements compute the same window across initialization boundaries. When the source is an Icechunk store that can update during a run, the job class overrides `resolve_source_snapshot` (see `storage.main_snapshot_at`). Pod 0 calls it with the reference time and records the result with its `run` decision, and every index plans from and reads that snapshot. The reference time is compared with the store's recorded operation times, which can slightly precede visibility to readers, so the result is shared rather than looked up by each index. Local runs and non-`Allow` CronJobs capture one UTC reference time at entry. Download, polling, and validation clocks use current time. A virtual update's selected `job_fire_time` is a separate contract.

The last index follows the [publication and cleanup order](parallel_processing.md#cleanup), then always validates, including when it had no region jobs. On successful validation, the run is done. A failure backs off as below. The first `materialized_quiet_validation_failures` failures of a chain (the scheduled or triggered run, then `-r1`, and so on; default 1) are quiet: each pages after its backoff only if no re-pass is submitted, and otherwise logs a warning with the failed checks. Every later re-pass failure pages before backing off. Raise the setting only for a source whose normal operation leaves gaps that re-passes fill:

- Sleep 5 minutes before `-r1`, 10 before `-r2`, 20 before `-r3`, and 30 before each later re-pass, through `-r16`.
- From 30 seconds into sleep, check every 30 seconds and immediately before submission for a newer nonterminal Job with matching-UID `run` state. Yield to one without submitting; absent, skipped, finalized, terminal, or stale-UID state does not suppress a re-pass.
- Otherwise, `create_job_from_cronjob` submits the next `-rN` as an ordinary manual update. It recomputes its repair work from store state. Re-passes use `retry_job_name(max_retries=16)` and are not suppressed near the next fire. Suspending the CronJob prevents submission.
- Exit 20 whether a re-pass was submitted or the pod yielded. A failing `-r16` reports and exits without sleeping or submitting another Job.

A replacement last pod restarts any interrupted backoff if validation fails again and a re-pass is due. If the next re-pass is already running and has recorded `run`, the replacement yields to it and reports the validation failure. If the replacement reaches submission, an existing Job with the same name and CronJob identity counts as submitted. Every persistent failure can start another chain at each fire, and sleeping pods keep their resources. See the [operations card](ops_card.md#troubleshooting) for first response steps.

Before exiting, the last index performs [expired state cleanup](parallel_processing.md#cleanup) outside the update check-in, after validation and any re-pass decision or when exiting on `skip`.

## Non-`Allow` CronJobs

Materialized datasets with a plain-Zarr primary store use `Replace`, because the queue requires an Icechunk primary. CronJobs on `Replace` or any other non-`Allow` policy, virtual or materialized, use neither the materialized queue nor overlapping polling. On a validation failure they submit one immediate `-r1`, only when the next scheduled fire is farther away than the pod deadline. A multi-worker materialized replacement pod after cleanup waits for the deleted setup files until its deadline; a single-worker replacement reruns the update. Inspect termination reasons before rerunning the full update as a new Job.

## Completion triggers

A virtual producer dispatches its configured materialized consumers when its window becomes complete: it started with pending files and every initially pending file was ingested before poll end. With `retain_failed_files` enabled, a file can fail on an earlier sweep and still count toward completion after recovery. Completion counts regardless of which overlapping pod committed the last file. A window complete at startup or incomplete at poll end produces no trigger; the consumer's backstop cron covers those cases. An archive producer dispatches once per complete initialization.

The write loop returns the completion flag. Dispatch happens after polling and before validation, outside the commit path. Producers list their consumers in `materialized_update_triggers`; each consumer accepts only units it publishes. Only consumers whose scheduled fire publishes one append position are eligible. A multi-producer consumer takes its trigger from the source that usually completes last; the backstop covers the others.

Trigger Job names are deterministic per consumer and unit, fit the indexed Job name budget, and never end in a numeric suffix. `create_job_from_cronjob` deduplicates a 409 only for the same CronJob name and UID and respects consumer suspension. Trigger Jobs carry `dynamical.org/run-kind: trigger` on Job metadata and enter the materialized queue. Admission permits that exact annotation value only on the Job; labels and pod templates stay pinned. Staging producers cannot trigger production consumers.

A triggered consumer's `max_delay` equals its backstop cron's actual offset from the position label, so the currency check cannot skip a missing unit at the fire. Submission failures are logged without preventing producer validation; the backstop covers lost triggers.

## Repair window

`operational_update_jobs` defines the repair window, usually starting inclusively at the latest stored position. A dataset that needs a wider window defines one. Gaps outside it page and require a [backfill](backfill.md). Forecast-derived analyses publish a non-ragged leading edge through result trimming or discovery gating.

When a materialized analysis has valid times ahead of the present, select its newest source cycle from the Job reference time and include that cycle's accumulated boundary input. Set the template's exclusive end one append step past the next cycle's boundary position. The final trim then removes only the boundary, preserving the target cycle's complete last position.

## Quiet re-pass window (not implemented)

If an untriggered materialized dataset with a high-variance source alerts more often than is acceptable, add a per-dataset quiet window: re-pass validation failures stay quiet until the fire plus that window, and page only if the unit is still missing after it. Late units still publish through re-passes as soon as they arrive; only the alert waits.

## Dataset exceptions

Each dataset's code defines the values and boundaries of its exception.

- **MRMS:** the hourly run fires at :03, near the radar-only p95 (radar-only QPE arrives at p50 2:50, p99 3:17), not at its `T`, because radar-only latency matters most to users; pod startup carries the first read past the radar-only p99. `max_delay` is the rule value for that fire. The newest hour's gauge passes and FLASH fill in on the following hour's run.
- **GEFS 35-day virtual:** one daily polling window covers the extension's member waves. It fires before the previous initialization's overnight extension finishes, and a hand-set deadline keeps it polling through the newest morning wave; intermediate waves can wait until the next fire.
- **GEFS 35-day materialized:** the extension tier has no completion trigger, because its source window does not normally complete during a producer run; an age gate lets a later init's trigger or backstop reprocess it.
- **WeatherNext 2 operational virtual:** its unit is all members and levels of one variable and lead, measured from the unit's last object; its window ends at the fire's six-hour floor, so an init is first eligible at init + 6h.
- **WeatherNext 3 virtual:** the six-hour eligibility gate makes init + 6h the earliest fire that can select the init. Map products require all statistics of one variable and lead, measured from the unit's last object. The time-series product requires the grid's success marker and every shard for the initialization. The profiler omits empty markers, so timing uses hand values.
- **PARDIG NRT materialized:** use the virtual producer's complete pending window to trigger an update after the six-hour batch. Early frames wait for the later frames and any outstanding positions in the producer's repair window. At the scheduled backstop fire, currency requires the batch's first label.
- **IFS ENS 15-day:** its fire balances the source mirrors: leads not yet on GCS fall back to S3, which throttles many concurrent pods. Its deprecated plain-Zarr copy's constants are frozen until it is removed.
- **HRDPS:** fires later than the hand-value procedure gives, keeping late-unit pages acceptable while its arrival tail is long.
- **RRFS sub-hourly virtual:** its window selects from one hour before the fire, so the fire's anchor clamp moves one hour later.
