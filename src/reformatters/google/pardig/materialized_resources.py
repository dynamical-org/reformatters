from datetime import timedelta
from typing import TypedDict


class _MaterializedWorkerResources(TypedDict):
    pod_active_deadline: timedelta
    cpu: str
    memory: str
    shared_memory: str
    ephemeral_storage: str


MATERIALIZED_WORKER_RESOURCES: _MaterializedWorkerResources = {
    "pod_active_deadline": timedelta(hours=6),
    "cpu": "14",
    "memory": "123G",
    "shared_memory": "64G",
    "ephemeral_storage": "20G",
}
