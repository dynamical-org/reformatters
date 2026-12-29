import pytest

from reformatters.common import validation
from reformatters.common.kubernetes import BackfillCronJob
from reformatters.noaa.gefs.climatology.dynamical_dataset import (
    NoaaGefsClimatologyDataset,
)
from tests.common.dynamical_dataset_test import NOOP_STORAGE_CONFIG


@pytest.fixture
def dataset() -> NoaaGefsClimatologyDataset:
    return NoaaGefsClimatologyDataset(primary_storage_config=NOOP_STORAGE_CONFIG)


def test_is_backfill_only(dataset: NoaaGefsClimatologyDataset) -> None:
    [cron_job] = dataset.operational_kubernetes_resources("test-image-tag")
    assert isinstance(cron_job, BackfillCronJob)
    assert cron_job.name == "noaa-gefs-climatology-backfill"
    assert cron_job.secret_names == dataset.store_factory.k8s_secret_names()


def test_nan_check_excludes_only_the_conditional_variable(
    dataset: NoaaGefsClimatologyDataset,
) -> None:
    [nans] = [
        validator
        for validator in dataset.validators()
        if isinstance(validator, validation.CheckRecentNans)
    ]
    assert nans.exclude_vars == ["2000-2019/geopotential_height_cloud_ceiling"]
