import pytest
from kubernetes.utils import parse_quantity

from reformatters.__main__ import DYNAMICAL_DATASETS
from reformatters.common.iterating import item
from reformatters.common.kubernetes import ReformatCronJob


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
