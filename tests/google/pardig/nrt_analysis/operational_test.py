from collections.abc import Sequence
from datetime import UTC, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import typer
import xarray as xr
import zarr
from pydantic import computed_field

from reformatters.__main__ import DYNAMICAL_DATASETS
from reformatters.common import dynamical_dataset, kubernetes
from reformatters.common.config_models import BaseInternalAttrs, DataVar
from reformatters.common.pydantic import replace
from reformatters.common.storage import DatasetFormat, StorageConfig, commit_if_icechunk
from reformatters.common.types import ArrayFloat32
from reformatters.common.validation import OperationalValidationError
from reformatters.google.pardig import template_config
from reformatters.google.pardig.nrt_analysis.dynamical_dataset import (
    GooglePardigNrtAnalysisDataset,
)
from reformatters.google.pardig.nrt_analysis.region_job import (
    GooglePardigNrtAnalysisRegionJob,
)
from reformatters.google.pardig.nrt_analysis.template_config import (
    GooglePardigNrtAnalysisTemplateConfig,
)
from reformatters.google.pardig.nrt_source import GooglePardigNrtSourceFileCoord

_LABELS = pd.date_range("2026-01-01T00:00", periods=102, freq="15min")


def _materialized_tail(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    shard_size: int,
    published_frames: int,
) -> tuple[GooglePardigNrtAnalysisDataset, dict[pd.Timestamp, float]]:
    class BoundedTemplateConfig(GooglePardigNrtAnalysisTemplateConfig):
        def template_path(self) -> Path:
            return tmp_path / "template.zarr"

        @computed_field
        @property
        def data_vars(self) -> Sequence[DataVar[BaseInternalAttrs]]:
            (rate,) = super().data_vars
            return [
                replace(
                    rate,
                    encoding=replace(
                        rate.encoding,
                        chunks=(shard_size, 1, 1),
                        shards=(shard_size, 2, 2),
                    ),
                )
            ]

    frames = {label: float(i) for i, label in enumerate(_LABELS[:published_frames], 1)}

    def download_frame(
        _job: GooglePardigNrtAnalysisRegionJob, coord: GooglePardigNrtSourceFileCoord
    ) -> Path:
        if coord.time not in frames:
            raise FileNotFoundError(str(coord.time))
        path = tmp_path / f"{coord.time:%Y%m%dT%H%M}.bin"
        path.write_bytes(
            np.full((2, 2), frames[coord.time], dtype=np.float32).tobytes()
        )
        return path

    def read_frame(
        _job: GooglePardigNrtAnalysisRegionJob,
        coord: GooglePardigNrtSourceFileCoord,
        _var: DataVar[BaseInternalAttrs],
    ) -> ArrayFloat32:
        assert coord.downloaded_path is not None
        return np.fromfile(coord.downloaded_path, dtype=np.float32).reshape(2, 2)

    monkeypatch.setattr(template_config, "GRID_SHAPE", (2, 2))
    monkeypatch.setattr(
        dynamical_dataset, "get_local_tmp_store", lambda: tmp_path / "work-tmp.zarr"
    )
    monkeypatch.setattr(
        GooglePardigNrtAnalysisRegionJob, "download_file", download_frame
    )
    monkeypatch.setattr(GooglePardigNrtAnalysisRegionJob, "read_data", read_frame)
    monkeypatch.setattr("os.cpu_count", lambda: 2)
    config = BoundedTemplateConfig(append_dim_start=_LABELS[0])
    config.update_template()
    dataset = GooglePardigNrtAnalysisDataset(
        template_config=config,
        primary_storage_config=StorageConfig(
            base_path=str(tmp_path / "output"), format=DatasetFormat.ICECHUNK
        ),
    )
    dataset.backfill_local(_LABELS[published_frames])
    return dataset, frames


def _assert_published_rates(
    dataset: GooglePardigNrtAnalysisDataset, rates: Sequence[float]
) -> None:
    with xr.open_zarr(dataset.store_factory.primary_store(), chunks=None) as ds:
        np.testing.assert_array_equal(ds.time, _LABELS[: len(rates)])
        np.testing.assert_array_equal(
            ds.precipitation_rate_surface.isel(latitude=0, longitude=0), rates
        )


def test_update_extends_partial_shard_and_repairs_late_frame_on_rerun(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    dataset, frames = _materialized_tail(
        monkeypatch, tmp_path, shard_size=4, published_frames=2
    )
    _assert_published_rates(dataset, [1, 2])

    clock = _LABELS[3].tz_localize(UTC)
    monkeypatch.setattr(
        pd.Timestamp, "now", classmethod(lambda _cls, tz=None: clock.tz_convert(tz))
    )
    frames.update({_LABELS[2]: 3, _LABELS[3]: 4, _LABELS[4]: 5})
    dataset.update("extend-partial-shard")
    _assert_published_rates(dataset, [1, 2, 3])

    clock = _LABELS[8].tz_localize(UTC)
    frames.update({_LABELS[2]: 9, _LABELS[5]: 6, _LABELS[6]: 7})
    dataset.update("cross-shard-boundary")
    _assert_published_rates(dataset, [1, 2, 9, 4, 5, 6, 7])

    for label in _LABELS[:4]:
        del frames[label]
    frames[_LABELS[7]] = 8
    dataset.update("ingest-late-frame")
    _assert_published_rates(dataset, [1, 2, 9, 4, 5, 6, 7, 8])

    frames[_LABELS[7]] = 10
    dataset.update("rewrite-existing-tail")
    _assert_published_rates(dataset, [1, 2, 9, 4, 5, 6, 7, 10])


def test_update_fails_validation_when_a_withdrawn_frame_is_overwritten_in_the_previous_shard(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    dataset, frames = _materialized_tail(
        monkeypatch, tmp_path, shard_size=100, published_frames=100
    )
    _assert_published_rates(dataset, list(range(1, 101)))

    clock = _LABELS[101].tz_localize(UTC)
    monkeypatch.setattr(
        pd.Timestamp, "now", classmethod(lambda _cls, tz=None: clock.tz_convert(tz))
    )
    del frames[_LABELS[0]]
    frames[_LABELS[100]] = 101.0

    with pytest.raises(typer.Exit) as exc:
        dataset.update("rewrite-withdrawn-frame")
    assert exc.value.exit_code == kubernetes.VALIDATION_FAILURE_EXIT_CODE

    _assert_published_rates(dataset, [np.nan, *range(2, 102)])


def test_backstop_currency_expires_for_the_first_batch_label_and_validation_catches_an_interior_gap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = next(
        dataset
        for dataset in DYNAMICAL_DATASETS
        if dataset.dataset_id == "google-pardig-nrt-analysis"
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
