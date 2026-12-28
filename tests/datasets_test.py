import json
import re
from collections.abc import Iterator
from typing import Any
from unittest.mock import patch

import pytest
import zarr
from typer.main import get_command
from typer.testing import CliRunner

from reformatters.__main__ import DYNAMICAL_DATASETS, app
from reformatters.common.dynamical_dataset import DynamicalDataset
from reformatters.common.kubernetes import ReformatCronJob
from reformatters.common.storage import DatasetFormat
from tests.dataset_helpers import IMPLEMENTED_DATASETS

runner = CliRunner()


DATASET_IDS = [d.dataset_id for d in DYNAMICAL_DATASETS]
IMPLEMENTED_DATASET_IDS = [d.dataset_id for d in IMPLEMENTED_DATASETS]


@pytest.fixture(scope="module", autouse=True)
def cached_cli_command() -> Iterator[None]:
    with patch("typer.testing._get_command", return_value=get_command(app)):
        yield


# --- Registry tests ---


def test_no_duplicate_dataset_ids() -> None:
    assert len(DATASET_IDS) == len(set(DATASET_IDS)), (
        f"Duplicate dataset IDs: {[d for d in DATASET_IDS if DATASET_IDS.count(d) > 1]}"
    )


def test_all_datasets_have_unique_versions() -> None:
    """Each dataset_id + version combination should be unique to avoid store path collisions."""
    id_version_pairs = [
        (d.dataset_id, d.template_config.version) for d in DYNAMICAL_DATASETS
    ]
    assert len(id_version_pairs) == len(set(id_version_pairs))


# --- CLI wiring tests ---


@pytest.mark.parametrize("dataset_id", DATASET_IDS)
def test_cli_help_works_for_dataset(dataset_id: str) -> None:
    """Verify the dataset subcommand is registered and --help doesn't crash."""
    result = runner.invoke(app, [dataset_id, "--help"])
    assert result.exit_code == 0, (
        f"{dataset_id} --help failed: {result.output}\n{result.exception}"
    )


@pytest.mark.parametrize("dataset_id", DATASET_IDS)
def test_cli_has_update_command(dataset_id: str) -> None:
    result = runner.invoke(app, [dataset_id, "update", "--help"])
    assert result.exit_code == 0, (
        f"{dataset_id} update --help failed: {result.output}\n{result.exception}"
    )


@pytest.mark.parametrize("dataset_id", DATASET_IDS)
def test_cli_has_validate_command(dataset_id: str) -> None:
    result = runner.invoke(app, [dataset_id, "validate", "--help"])
    assert result.exit_code == 0, (
        f"{dataset_id} validate --help failed: {result.output}\n{result.exception}"
    )


@pytest.mark.parametrize("dataset_id", DATASET_IDS)
def test_cli_has_update_template_command(dataset_id: str) -> None:
    result = runner.invoke(app, [dataset_id, "update-template", "--help"])
    assert result.exit_code == 0, (
        f"{dataset_id} update-template --help failed: {result.output}\n{result.exception}"
    )


@pytest.mark.parametrize("dataset_id", DATASET_IDS)
def test_cli_has_backfill_kubernetes_command(dataset_id: str) -> None:
    result = runner.invoke(app, [dataset_id, "backfill-kubernetes", "--help"])
    assert result.exit_code == 0, (
        f"{dataset_id} backfill-kubernetes --help failed: {result.output}\n{result.exception}"
    )


@pytest.mark.parametrize("dataset_id", DATASET_IDS)
def test_cli_has_backfill_command(dataset_id: str) -> None:
    result = runner.invoke(app, [dataset_id, "backfill", "--help"])
    assert result.exit_code == 0, (
        f"{dataset_id} backfill --help failed: {result.output}\n{result.exception}"
    )


@pytest.mark.parametrize(
    "dataset",
    DYNAMICAL_DATASETS,
    ids=DATASET_IDS,
)
def test_cli_dataset_urls_text_format(dataset: DynamicalDataset[Any, Any]) -> None:
    result = runner.invoke(app, [dataset.dataset_id, "dataset-urls"])
    assert result.exit_code == 0, (
        f"{dataset.dataset_id} dataset-urls failed: {result.output}\n{result.exception}"
    )
    expected_primary = dataset.store_factory.primary_url()
    assert "Primary:" in result.output
    assert expected_primary in result.output
    assert "Replicas:" in result.output
    replica_urls = dataset.store_factory.replica_urls()
    if replica_urls:
        for replica_url in replica_urls:
            assert replica_url in result.output
    else:
        assert "(none)" in result.output


@pytest.mark.parametrize(
    "dataset",
    DYNAMICAL_DATASETS,
    ids=DATASET_IDS,
)
def test_cli_dataset_urls_json_format(dataset: DynamicalDataset[Any, Any]) -> None:
    result = runner.invoke(
        app, [dataset.dataset_id, "dataset-urls", "--format", "json"]
    )
    assert result.exit_code == 0, (
        f"{dataset.dataset_id} dataset-urls --format json failed: "
        f"{result.output}\n{result.exception}"
    )
    parsed = json.loads(result.output)
    assert parsed == {
        "primary": dataset.store_factory.primary_url(),
        "replicas": dataset.store_factory.replica_urls(),
    }


def test_cli_has_deploy_command() -> None:
    result = runner.invoke(app, ["deploy", "--help"])
    assert result.exit_code == 0, f"deploy --help failed: {result.output}"


def test_cli_has_deploy_staging_command() -> None:
    result = runner.invoke(app, ["deploy-staging", "--help"])
    assert result.exit_code == 0, f"deploy-staging --help failed: {result.output}"


def test_cli_has_cleanup_staging_command() -> None:
    result = runner.invoke(app, ["cleanup-staging", "--help"])
    assert result.exit_code == 0, f"cleanup-staging --help failed: {result.output}"


def test_cli_has_initialize_new_integration_command() -> None:
    result = runner.invoke(app, ["initialize-new-integration", "--help"])
    assert result.exit_code == 0, (
        f"initialize-new-integration --help failed: {result.output}"
    )


# --- Operational configuration tests ---


@pytest.mark.parametrize(
    "dataset",
    IMPLEMENTED_DATASETS,
    ids=IMPLEMENTED_DATASET_IDS,
)
def test_operational_kubernetes_resources_are_valid(
    dataset: DynamicalDataset[Any, Any],
) -> None:
    cron_jobs = list(dataset.operational_kubernetes_resources("test-image"))

    if dataset.dataset_id in {
        "ecmwf-ifs-ens-forecast-46-day-daily-1-5-degree",
        "ecmwf-ifs-ens-forecast-46-day-6-hourly-1-5-degree",
    }:
        assert not cron_jobs, f"{dataset.dataset_id}: retired operational schedule"
        return

    reformat_jobs = [c for c in cron_jobs if isinstance(c, ReformatCronJob)]
    assert len(reformat_jobs) == 1, (
        f"{dataset.dataset_id}: expected one ReformatCronJob"
    )
    assert all(c.command != ["validate"] for c in cron_jobs)


@pytest.mark.parametrize(
    "dataset",
    DYNAMICAL_DATASETS,
    ids=DATASET_IDS,
)
def test_cronjob_commands_match_cli_commands(
    dataset: DynamicalDataset[Any, Any],
) -> None:
    """Every CronJob command must correspond to a real CLI command for that dataset."""
    cli = dataset.get_cli()
    # Typer stores registered commands in cli.registered_commands and groups in cli.registered_groups
    # Get the actual command names from the typer app
    registered_command_names = set()
    for command in cli.registered_commands:
        name = command.name or command.callback.__name__  # ty: ignore[missing-attribute]
        # typer converts underscores to hyphens
        registered_command_names.add(name.replace("_", "-"))

    cron_jobs = list(dataset.operational_kubernetes_resources("test-image"))
    for cron_job in cron_jobs:
        # The first element of the command list is the CLI command name
        command_name = cron_job.command[0]
        assert command_name in registered_command_names, (
            f"{dataset.dataset_id}: CronJob '{cron_job.name}' uses command "
            f"'{command_name}' which is not a registered CLI command. "
            f"Available commands: {registered_command_names}"
        )


@pytest.mark.parametrize(
    "dataset",
    DYNAMICAL_DATASETS,
    ids=DATASET_IDS,
)
def test_cronjob_names_are_consistent(
    dataset: DynamicalDataset[Any, Any],
) -> None:
    """CronJobs should be traceable to their dataset and fit kubernetes name limits."""
    cron_jobs = list(dataset.operational_kubernetes_resources("test-image"))
    for cron_job in cron_jobs:
        assert cron_job.dataset_id == dataset.dataset_id, (
            f"CronJob '{cron_job.name}' carries dataset_id '{cron_job.dataset_id}', "
            f"expected '{dataset.dataset_id}'"
        )
        # Kubernetes appends up to 11 characters when naming a cron job's jobs.
        assert len(cron_job.name) <= 63 - 11, (
            f"CronJob name '{cron_job.name}' is too long for kubernetes"
        )


@pytest.mark.parametrize(
    "dataset",
    DYNAMICAL_DATASETS,
    ids=DATASET_IDS,
)
def test_cronjob_kubernetes_manifests_are_valid(
    dataset: DynamicalDataset[Any, Any],
) -> None:
    """Every CronJob must produce a valid kubernetes manifest."""
    cron_jobs = list(dataset.operational_kubernetes_resources("test-image"))
    for cron_job in cron_jobs:
        manifest = cron_job.as_kubernetes_object()
        assert manifest["kind"] == "CronJob"
        assert manifest["metadata"]["name"] == cron_job.name

        job_spec = manifest["spec"]["jobTemplate"]["spec"]
        container = job_spec["template"]["spec"]["containers"][0]

        # The command should start with python, the entrypoint, and the dataset_id
        assert container["command"][:3] == [
            "python",
            "src/reformatters/__main__.py",
            dataset.dataset_id,
        ]

        # Verify env vars that cronjobs depend on
        env_names = {e["name"] for e in container["env"]}
        assert "DYNAMICAL_ENV" in env_names
        assert "JOB_NAME" in env_names
        assert "CRON_JOB_NAME" in env_names


@pytest.mark.parametrize(
    "dataset",
    IMPLEMENTED_DATASETS,
    ids=IMPLEMENTED_DATASET_IDS,
)
def test_validators_are_defined(dataset: DynamicalDataset[Any, Any]) -> None:
    """Every dataset must define validators."""
    validators = list(dataset.validators())
    assert len(validators) >= 1, f"{dataset.dataset_id}: no validators defined"


# Operational names of datasets that run over another dataset's published store id.
_OPERATIONAL_NAME_OVERRIDES = {
    "ecmwf-ifs-ens-15-day-deprecated-zarr-v3": "ecmwf-ifs-ens-forecast-15-day-0-25-degree"
}


@pytest.mark.parametrize(
    "dataset",
    DYNAMICAL_DATASETS,
    ids=DATASET_IDS,
)
def test_dataset_id_matches_template_config(
    dataset: DynamicalDataset[Any, Any],
) -> None:
    assert (
        _OPERATIONAL_NAME_OVERRIDES.get(dataset.dataset_id, dataset.dataset_id)
        == dataset.template_config.dataset_id
    )


@pytest.mark.parametrize(
    "dataset",
    DYNAMICAL_DATASETS,
    ids=DATASET_IDS,
)
def test_store_factory_k8s_secret_names_not_empty_for_datasets_with_replicas(
    dataset: DynamicalDataset[Any, Any],
) -> None:
    """Datasets with replica stores need k8s secrets configured."""
    if dataset.replica_storage_configs:
        secret_names = dataset.store_factory.k8s_secret_names()
        assert len(secret_names) >= 1, (
            f"{dataset.dataset_id}: has replicas but no k8s secret names"
        )


@pytest.mark.parametrize(
    "dataset",
    DYNAMICAL_DATASETS,
    ids=DATASET_IDS,
)
def test_no_zarr3_primary_with_icechunk_replica(
    dataset: DynamicalDataset[Any, Any],
) -> None:
    """Zarr v3 is deprecated: a zarr v3 primary may not have an icechunk replica.
    Finalize publishes zarr v3 stores before icechunk ones, so a zarr v3 primary would
    advance before its icechunk replica."""
    if dataset.primary_storage_config.format != DatasetFormat.ZARR3:
        return

    icechunk_replicas = [
        config.base_path
        for config in dataset.replica_storage_configs
        if config.format == DatasetFormat.ICECHUNK
    ]
    assert not icechunk_replicas, (
        f"{dataset.dataset_id}: zarr v3 primary with icechunk replica(s) "
        f"{icechunk_replicas}; make the icechunk store the primary and the zarr v3 "
        "store its replica"
    )


# google-weathernext2-forecast-historical-virtual applies one split to every array,
# including its pressure_level group, and its region job batches writes on that same
# constant (manifest_init_split), so the two must move together.
_UNSTATED_GROUP_SPLIT_EXEMPTIONS = {"google-weathernext2-forecast-historical-virtual"}


@pytest.mark.parametrize(
    "dataset",
    DYNAMICAL_DATASETS,
    ids=DATASET_IDS,
)
def test_virtual_group_manifest_splits_are_explicit(
    dataset: DynamicalDataset[Any, Any],
) -> None:
    """Every vertical group must have its own manifest split entry.

    A group's arrays carry their vertical dimension's length times the refs of a root
    array, so a split sized for root arrays leaves a group's manifests that factor
    oversized. Neither a missing map key nor a scalar `split_size` is an error at
    construction, so an unstated group split is inherited silently; the split each
    group gets must be written down and justified against the reader budget.
    """
    if dataset.dataset_id in _UNSTATED_GROUP_SPLIT_EXEMPTIONS:
        return
    virtual_config = dataset.icechunk_virtual_config
    if virtual_config is None:
        return

    patterns = [
        match.group(1)
        for condition, _ in virtual_config.manifest_split.split_sizes
        if (match := re.search(r'path_matches\("(.*?)"\)', repr(condition)))
    ]

    template = zarr.open_group(dataset.template_config.template_path(), mode="r")
    groups = list(template.group_keys())
    unmatched = [
        group
        for group in groups
        if not any(re.search(pattern, f"/{group}/") for pattern in patterns)
    ]
    assert not unmatched, (
        f"{dataset.dataset_id}: vertical group(s) {unmatched} have no entry in the "
        f"manifest split map {patterns}; they silently fall through to the catch-all, "
        "which is sized for root arrays"
    )
