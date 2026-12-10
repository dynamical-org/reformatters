import pytest
from kubernetes.utils import parse_quantity

from reformatters.__main__ import DYNAMICAL_DATASETS
from reformatters.common.iterating import item
from reformatters.common.kubernetes import ReformatCronJob


@pytest.mark.parametrize(
    ("dataset_id", "memory_request"),
    [("google-pardig-lr-analysis", "123G"), ("google-pardig-nrt-analysis", "128G")],
)
def test_materialized_update_requests_memory_for_its_dataset(
    dataset_id: str, memory_request: str
) -> None:
    dataset = item(d for d in DYNAMICAL_DATASETS if d.dataset_id == dataset_id)
    cron = item(
        resource
        for resource in dataset.operational_kubernetes_resources("test-image")
        if isinstance(resource, ReformatCronJob)
    )
    pod = cron.as_kubernetes_object()["spec"]["jobTemplate"]["spec"]["template"]["spec"]
    worker = item(
        container for container in pod["containers"] if container["name"] == "worker"
    )
    assert worker["resources"]["requests"]["memory"] == memory_request


@pytest.mark.parametrize(
    "dataset_id", ["google-pardig-lr-analysis", "google-pardig-nrt-analysis"]
)
def test_full_time_shard_fits_worker_shared_memory_budget(dataset_id: str) -> None:
    dataset = item(d for d in DYNAMICAL_DATASETS if d.dataset_id == dataset_id)
    config = dataset.template_config
    template = config.get_template(
        config.append_dim_start + config.append_dim_frequency
    )
    rate = template.to_dataset()["precipitation_rate_surface"]
    time_shard_depth = rate.encoding["shards"][rate.dims.index(config.append_dim)]
    slab_bytes = time_shard_depth * rate.isel({config.append_dim: 0}).nbytes

    worker = item(
        resource
        for resource in dataset.operational_kubernetes_resources("test-image")
        if isinstance(resource, ReformatCronJob)
    )
    assert worker.shared_memory is not None
    shared_memory_bytes = parse_quantity(worker.shared_memory)
    assert slab_bytes <= shared_memory_bytes
    assert shared_memory_bytes <= parse_quantity(worker.memory)
