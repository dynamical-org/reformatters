from pathlib import Path
from unittest.mock import Mock

import pytest

from reformatters.common.kubernetes import BackfillCronJob
from scripts import generate_manual_workflows
from scripts.generate_manual_workflows import (
    get_all_cronjob_names,
    get_backfill_dataset_ids,
    update_choice_options,
)


def test_backfill_only_dataset_can_be_backfilled_but_not_run_from_its_cron_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = Mock(dataset_id="example")
    dataset.operational_kubernetes_resources.return_value = [
        BackfillCronJob(
            name="example-backfill",
            image="image",
            dataset_id="example",
            cpu="1",
            memory="1G",
        )
    ]
    monkeypatch.setattr(generate_manual_workflows, "DYNAMICAL_DATASETS", [dataset])
    monkeypatch.setattr(generate_manual_workflows, "OPERATIONAL_ARCHIVERS", [])

    assert get_backfill_dataset_ids() == ["example"]
    assert get_all_cronjob_names() == []


def test_update_choice_options_preserves_workflow(tmp_path: Path) -> None:
    workflow_path = tmp_path / "workflow.yml"
    workflow_path.write_text(
        """name: Manual
'on':
  workflow_dispatch:
    inputs:
      dataset_id:
        type: choice
        options:
        - old-dataset
      operation:
        type: choice
        options:
        - create-new-store
jobs:
  run:
    steps:
    - uses: actions/checkout@updated-by-dependabot
"""
    )

    update_choice_options(workflow_path, "dataset_id", ["first", "second"])

    assert (
        workflow_path.read_text()
        == """name: Manual
'on':
  workflow_dispatch:
    inputs:
      dataset_id:
        type: choice
        options:
        - first
        - second
      operation:
        type: choice
        options:
        - create-new-store
jobs:
  run:
    steps:
    - uses: actions/checkout@updated-by-dependabot
"""
    )
