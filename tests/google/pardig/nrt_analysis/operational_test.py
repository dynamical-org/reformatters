from datetime import UTC, timedelta

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr

from reformatters.common.storage import commit_if_icechunk
from reformatters.common.validation import OperationalValidationError
from reformatters.deployments.aws_us_west_2 import (
    GooglePardigIcechunkR2DatasetStorageConfig,
)
from reformatters.google.pardig.nrt_analysis.dynamical_dataset import (
    GooglePardigNrtAnalysisDataset,
)


def test_backstop_currency_expires_for_the_first_batch_label_and_validation_catches_an_interior_gap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = GooglePardigNrtAnalysisDataset(
        primary_storage_config=GooglePardigIcechunkR2DatasetStorageConfig(),
    )
    (cron,) = dataset.operational_kubernetes_resources("test")
    anchor = pd.Timestamp("2026-11-11T00:00", tz=UTC)
    fire = cron.next_fire_time(anchor + timedelta(hours=6))
    labels = pd.date_range("2026-11-10T22:30", periods=4, freq="15min")
    variable = "precipitation_rate_surface"
    clock = fire - timedelta(minutes=1)
    monkeypatch.setattr(
        pd.Timestamp, "now", classmethod(lambda _cls, tz=None: clock.tz_convert(tz))
    )

    def publish(start: int, rates: list[float]) -> None:
        ds = xr.Dataset(
            {
                variable: (
                    ("time", "latitude", "longitude"),
                    np.asarray(rates, dtype="float32")[:, None, None],
                )
            },
            coords={
                "time": labels[start : start + len(rates)],
                "latitude": [0.0],
                "longitude": [0.0],
            },
        )
        store = dataset.store_factory.primary_store(writable=True)
        if start == 0:
            ds.to_zarr(
                store,
                mode="w",
                consolidated=False,
                encoding={
                    variable: {"chunks": (4, 1, 1), "shards": (4, 1, 1)},
                    "time": {"units": "minutes since 2026-11-10T22:30"},
                },
            )
        else:
            ds.to_zarr(store, append_dim="time", consolidated=False)
        commit_if_icechunk("Publish fixture frames", store, [])

    publish(0, [0.0])
    dataset.validate_dataset("before-backstop")
    clock = fire
    with pytest.raises(OperationalValidationError):
        dataset.validate_dataset("batch-missing")

    publish(1, [0.0])
    dataset.validate_dataset("first-label-current")
    publish(2, [np.nan, 0.0])
    with pytest.raises(OperationalValidationError):
        dataset.validate_dataset("interior-gap")

    repo, _ = dataset.store_factory.icechunk_primary_and_replica_repos()
    session = repo.writable_session("main")
    zarr.open_array(session.store, path=variable, mode="r+")[2, 0, 0] = 0.0
    session.commit("Repair fixture gap")
    dataset.validate_dataset("repaired-gap")
