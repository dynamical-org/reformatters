import importlib.util
import json
import subprocess
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from reformatters import __main__ as cli
from reformatters.common import dynamical_dataset
from reformatters.common.config import DynamicalConfig, Env
from reformatters.deployments import aws_us_east_1, aws_us_west_2, targets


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


def test_pardig_lr_backfill_mounts_the_r2_storage_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_id = "google-pardig-lr-analysis-virtual"
    runner = CliRunner()
    urls = runner.invoke(
        cli.app,
        [dataset_id, "dataset-urls", "--format", "json"],
        catch_exceptions=False,
    )
    assert urls.exit_code == 0, urls.output
    destinations = json.loads(urls.output)
    assert destinations["primary"].startswith(
        f"s3://dynamical-google-pardig/{dataset_id}/"
    )
    assert destinations["primary"].endswith(".icechunk")
    assert destinations["replicas"] == []

    # Enable the Kubernetes command while keeping the store in the test filesystem.
    monkeypatch.setattr(dynamical_dataset, "Config", DynamicalConfig(env=Env.prod))
    monkeypatch.setattr(targets, "verify_cluster", Mock())
    submit_job = Mock()
    monkeypatch.setattr(subprocess, "run", submit_job)
    backfill = runner.invoke(
        cli.app,
        [
            dataset_id,
            "backfill-kubernetes",
            "--append-dim-end",
            "1999-01-01T01:00:00",
            "--docker-image",
            "test-image",
        ],
        catch_exceptions=False,
    )
    assert backfill.exit_code == 0, backfill.output
    submit_job.assert_called_once()
    pod = json.loads(submit_job.call_args.kwargs["input"])["spec"]["template"]["spec"]
    assert {
        volume["secret"]["secretName"]
        for volume in pod["volumes"]
        if "secret" in volume
    } == {"weathernext2-storage-options-key"}
    assert "/secrets/weathernext2-storage-options-key.json" in {
        mount["mountPath"] for mount in pod["containers"][0]["volumeMounts"]
    }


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
