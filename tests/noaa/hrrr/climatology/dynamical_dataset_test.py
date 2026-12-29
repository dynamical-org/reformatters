import pytest

from reformatters.common import validation
from reformatters.common.kubernetes import BackfillCronJob
from reformatters.noaa.hrrr.climatology.dynamical_dataset import (
    NoaaHrrrClimatologyDataset,
)
from tests.common.dynamical_dataset_test import NOOP_STORAGE_CONFIG


@pytest.fixture
def dataset() -> NoaaHrrrClimatologyDataset:
    return NoaaHrrrClimatologyDataset(primary_storage_config=NOOP_STORAGE_CONFIG)


def test_is_backfill_only(dataset: NoaaHrrrClimatologyDataset) -> None:
    [cron_job] = dataset.operational_kubernetes_resources("test-image-tag")
    assert isinstance(cron_job, BackfillCronJob)
    assert cron_job.name == "noaa-hrrr-climatology-backfill"
    assert cron_job.secret_names == dataset.store_factory.k8s_secret_names()


def test_nan_check_excludes_only_the_conditional_variables(
    dataset: NoaaHrrrClimatologyDataset,
) -> None:
    [nans] = [
        validator
        for validator in dataset.validators()
        if isinstance(validator, validation.CheckRecentNans)
    ]
    assert set(nans.exclude_vars) == {
        "2015-2025/geopotential_height_cloud_ceiling",
        "2015-2025/percent_frozen_precipitation_surface",
    }
