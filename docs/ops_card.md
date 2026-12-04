# dynamical.org reformatters operations card

_Report issues to feedback@dynamical.org._

For each dataset an update (`-update`) CronJob runs processing in parallel across one or more pods and validation in its final pod. The pod deadline applies to update processing and validation together. Names may shorten the dataset ID to fit Kubernetes' length limit; use the generated choices in "Create job from cronjob" below.

## Sentry monitoring
_Requires sentry organization invitation._

`-update` alerts mean an update failed, timed out, or missed its run; `-validate` alerts mean checks failed or never ran; if both fire, start with `-update`. Materialized updates on the [re-pass lifecycle](operational_update_timing.md#materialized-queue-and-re-passes) suppress the first validation failure only when a re-pass is submitted; every re-pass failure alerts.
- [Crons overview](https://dynamical.sentry.io/insights/crons/) - Start here. If all green, we're good. If red, click in to see the issue and logs.
- [Issues](https://dynamical.sentry.io/issues/?statsPeriod=12h)
- [Logs](https://dynamical.sentry.io/explore/logs/) - You can filter these by `cron_job_name` / `job_name` / `pod_name` attributes.

Alerts route to Slack `#ops-reformatters` via each project's alert rule.

## Kubernetes cluster operations
Accessible via manually triggered github actions. Follow link and click "run workflow". _Requires repo write permisisons._
- [Get jobs](https://github.com/dynamical-org/reformatters/actions/workflows/manual-get-jobs.yml) - What's running now/recently and its status
- [Get pods](https://github.com/dynamical-org/reformatters/actions/workflows/manual-get-pods.yml) - Failed pods will be visible here. Jobs retry pods, but if multiple pods have failed we'll likely need a code change to fix the issue.
- [Create job from cronjob](https://github.com/dynamical-org/reformatters/actions/workflows/manual-create-job-from-cronjob.yml) - Use this to manually re-run any workflow. This is safe to do.

## Troubleshooting
- **Completion triggers**: Jobs ending in `-t<time>z` are completion triggers. The next scheduled update covers missed triggers; use "Create job from cronjob" to rerun sooner. Manual runs never skip.
- **Validation fails**: Missing source data is common. Check "Get jobs" for an active update. If none is running, rerun it with "Create job from cronjob".
- **Update times out**: Use "Get jobs" and "Get pods" to check status. A run whose logs end with `Received SIGTERM, exiting` was stopped by kubernetes (eviction, pod active deadline, or a replacing fire); one whose logs stop with no such line was killed outright (e.g. out of memory) or stopped making progress on its own.
- **Source file replaced**: A validation failure saying "the checksum of the object owning the virtual chunk has changed" means the provider replaced a file after we ingested it. Confirm the file's index describes the replacement data, rerun the affected inits with an overwrite backfill (`--overwrite-chunks --filter-contains <init>`), then check every variable at those inits reads: an overwrite rewrites only the cells the new index lists.
- **Update fails**: Look at issues and logs. Jobs that raise an error usually require a code change to fix (e.g. structural change to data at the source). If it appears a code change is needed, make a PR, merge it, wait for the deploy action to complete, then re-run the update. If it appears transient, re-run the update job.

_This card gives only the first steps for responding to an operational error. Keep noncritical details elsewhere so on-call operators can find what they need quickly. Agents: ask before adding to this file._
