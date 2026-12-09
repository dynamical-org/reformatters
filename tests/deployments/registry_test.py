import importlib.util
import json

import pytest
from typer.testing import CliRunner

from reformatters import __main__ as cli
from reformatters.common.kubernetes import ReformatCronJob
from reformatters.common.storage import DatasetFormat
from reformatters.deployments import aws_us_east_1, aws_us_west_2


def test_cluster_registry_merge_preserves_order_and_instances() -> None:
    expected_datasets = [
        *aws_us_west_2.CLUSTER_DYNAMICAL_DATASETS,
        *aws_us_east_1.CLUSTER_DYNAMICAL_DATASETS,
    ]
    expected_archivers = [
        *aws_us_west_2.CLUSTER_OPERATIONAL_ARCHIVERS,
        *aws_us_east_1.CLUSTER_OPERATIONAL_ARCHIVERS,
    ]
    assert all(
        actual is expected
        for actual, expected in zip(
            cli.DYNAMICAL_DATASETS, expected_datasets, strict=True
        )
    )
    assert all(
        actual is expected
        for actual, expected in zip(
            cli.OPERATIONAL_ARCHIVERS, expected_archivers, strict=True
        )
    )


def test_east_owns_only_ecmwf_fast_datasets() -> None:
    assert {d.dataset_id for d in aws_us_east_1.CLUSTER_DYNAMICAL_DATASETS} == {
        "ecmwf-ifs-ens-forecast-0-25-degree-fast",
        "ecmwf-aifs-ens-forecast-fast",
    }
    assert aws_us_east_1.CLUSTER_OPERATIONAL_ARCHIVERS == []
    assert aws_us_west_2.CLUSTER_DYNAMICAL_DATASETS
    assert aws_us_west_2.CLUSTER_OPERATIONAL_ARCHIVERS


def test_cli_registers_merged_resources_in_order() -> None:
    assert [group.name for group in cli.app.registered_groups] == [
        resource.dataset_id
        for resource in (*cli.DYNAMICAL_DATASETS, *cli.OPERATIONAL_ARCHIVERS)
    ]


@pytest.mark.parametrize(
    "dataset_id",
    ["google-pardig-lr-analysis-virtual", "google-pardig-nrt-analysis-virtual"],
)
def test_pardig_virtual_backfill_uses_r2_icechunk_storage(dataset_id: str) -> None:
    dataset = next(
        dataset
        for dataset in cli.DYNAMICAL_DATASETS
        if dataset.dataset_id == dataset_id
    )
    assert dataset.primary_storage_config.base_path == "s3://dynamical-google-pardig"
    assert dataset.primary_storage_config.format == DatasetFormat.ICECHUNK
    assert dataset.store_factory.replica_urls() == []

    update_cron_job = next(
        resource
        for resource in dataset.operational_kubernetes_resources("test-image")
        if isinstance(resource, ReformatCronJob)
    )
    assert update_cron_job.secret_names == ["google-pardig-storage-options-key"]


@pytest.mark.parametrize(
    "dataset_id", ["google-pardig-lr-analysis", "google-pardig-nrt-analysis"]
)
def test_pardig_materialized_cli_points_to_r2_without_replicas(
    dataset_id: str,
) -> None:
    result = CliRunner().invoke(
        app=cli.app, args=[dataset_id, "dataset-urls", "--format", "json"]
    )
    assert result.exit_code == 0, result.output
    urls = json.loads(result.output)
    assert (
        urls["primary"] == f"s3://dynamical-google-pardig/{dataset_id}/v0.1.0.icechunk"
    )
    assert urls["replicas"] == []

    dataset = next(
        d
        for d in aws_us_west_2.CLUSTER_DYNAMICAL_DATASETS
        if d.dataset_id == dataset_id
    )
    (cron,) = [
        resource
        for resource in dataset.operational_kubernetes_resources("test-image")
        if isinstance(resource, ReformatCronJob)
    ]
    assert cron.secret_names == ["google-pardig-storage-options-key"]


@pytest.mark.parametrize("collision", ["datasets", "archivers", "dataset-archiver"])
def test_merged_registry_rejects_duplicate_ids(
    monkeypatch: pytest.MonkeyPatch, collision: str
) -> None:
    if collision == "datasets":
        monkeypatch.setattr(
            aws_us_east_1,
            "CLUSTER_DYNAMICAL_DATASETS",
            [aws_us_west_2.CLUSTER_DYNAMICAL_DATASETS[0]],
        )
    else:
        resource = (
            aws_us_west_2.CLUSTER_OPERATIONAL_ARCHIVERS[0]
            if collision == "archivers"
            else aws_us_west_2.CLUSTER_DYNAMICAL_DATASETS[0]
        )
        monkeypatch.setattr(aws_us_east_1, "CLUSTER_OPERATIONAL_ARCHIVERS", [resource])

    spec = importlib.util.spec_from_file_location(
        "registry_duplicate_test", cli.__file__
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with pytest.raises(AssertionError, match="Dataset and archiver IDs must be unique"):
        spec.loader.exec_module(module)
