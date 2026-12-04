import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import eccodes
import icechunk
import numpy as np
import obstore
import pandas as pd
import pytest
import xarray as xr
import zarr.core.sync

from reformatters.common import validation
from reformatters.common.pydantic import replace
from reformatters.common.storage import (
    DatasetFormat,
    IcechunkVirtualConfig,
    StorageConfig,
)
from reformatters.common.types import DatetimeLike
from reformatters.ecmwf.aifs_ens.forecast_fast import EcmwfAifsEnsForecastFastDataset
from reformatters.ecmwf.ecmwf_config_models import EcmwfDataVar
from reformatters.ecmwf.fast import region_job
from reformatters.ecmwf.fast.dynamical_dataset import EcmwfFastDataset
from reformatters.ecmwf.fast.region_job import EcmwfFastRegionJob
from reformatters.ecmwf.fast.source import EcmwfFastSourceFileCoord
from reformatters.ecmwf.fast.template_config import EcmwfFastTemplateConfig, FastModel
from reformatters.ecmwf.ifs_ens.forecast_0_25_degree_fast import (
    EcmwfIfsEnsForecast025DegreeFastDataset,
)

FIXTURES = Path(__file__).parent / "fixtures"
VARIABLES = ("temperature_2m",)


def _fixture_rows(model: FastModel) -> list[dict[str, Any]]:
    return [
        row
        for row in json.loads((FIXTURES / "metadata.json").read_text())
        if row["model"] == model
    ]


@pytest.fixture
def local_fast_dataset(
    model: FastModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> EcmwfFastDataset:
    cls = (
        EcmwfIfsEnsForecast025DegreeFastDataset
        if model == "ifs"
        else EcmwfAifsEnsForecastFastDataset
    )
    source = tmp_path / "source"
    source.mkdir()
    for row in _fixture_rows(model):
        payload = (FIXTURES / row["key"]).read_bytes()
        if row["family"] == "pf":
            # Keep the native payload and add a member beyond the file's presence probe.
            message = eccodes.codes_new_from_message(payload)
            try:
                eccodes.codes_set(message, "perturbationNumber", 2)
                payload += eccodes.codes_get_message(message)
            finally:
                eccodes.codes_release(message)
        (source / row["key"]).write_bytes(payload)

    prefix = source.as_uri() + "/"
    dataset = cls(
        primary_storage_config=StorageConfig(
            base_path=str(tmp_path / "output"), format=DatasetFormat.ICECHUNK
        ),
    )
    dataset = replace(
        dataset,
        icechunk_virtual_config=IcechunkVirtualConfig(
            containers=(
                icechunk.VirtualChunkContainer(
                    prefix, icechunk.local_filesystem_store(str(source))
                ),
            ),
            manifest_split=dataset.icechunk_virtual_config.manifest_split,
        ),
    )
    variables = [v for v in dataset.template_config.data_vars if v.name in VARIABLES]
    get_template = dataset.template_config.get_template

    def template(self: EcmwfFastTemplateConfig, end_time: DatetimeLike) -> xr.DataTree:
        ds = (
            get_template(end_time)
            .sel(
                init_time=slice("2026-11-04", None),
                lead_time=pd.to_timedelta(
                    [0, 1] if model == "ifs" else [0, 6], unit="h"
                ),
                ensemble_member=[0, 1, 2],
            )
            .to_dataset()
        )
        return xr.DataTree(ds[list(VARIABLES)])

    monkeypatch.setattr(
        type(dataset.template_config), "data_vars", property(lambda self: variables)
    )
    monkeypatch.setattr(type(dataset.template_config), "get_template", template)
    generate = EcmwfFastRegionJob.generate_source_file_coords

    def fixture_coords(
        self: EcmwfFastRegionJob,
        processing_region_ds: xr.Dataset,
        data_var_group: Sequence[EcmwfDataVar],
    ) -> list[EcmwfFastSourceFileCoord]:
        return [
            c.model_copy(update={"source_params": frozenset({"2t"})})
            for c in generate(self, processing_region_ds, data_var_group)
        ]

    monkeypatch.setattr(
        EcmwfFastRegionJob, "generate_source_file_coords", fixture_coords
    )
    monkeypatch.setattr(EcmwfFastRegionJob, "download_concurrency", 2)
    monkeypatch.setattr(
        EcmwfFastSourceFileCoord, "get_url", lambda self: (source / self.key).as_uri()
    )
    local = obstore.store.LocalStore(str(source))
    monkeypatch.setattr(
        region_job, "s3_store_from_secret", lambda *args, **kwargs: local
    )

    def discover(
        self: EcmwfFastRegionJob, pending: list[EcmwfFastSourceFileCoord]
    ) -> list[tuple[EcmwfFastSourceFileCoord, int]]:
        self._listed_etags = self._listed_etags.copy()
        for coord in pending:
            meta = obstore.head(local, coord.key)
            self._listed_etags[coord.key] = (meta["size"], meta["e_tag"])
        return [(c, (source / c.key).stat().st_size) for c in pending]

    monkeypatch.setattr(EcmwfFastRegionJob, "discover_available", discover)
    return dataset


@pytest.mark.parametrize("model", ["ifs", "aifs"])
def test_fixture_backfill_and_update_detect_a_missing_perturbed_member(
    model: FastModel,
    local_fast_dataset: EcmwfFastDataset,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = local_fast_dataset
    expected = _fixture_rows(model)
    dataset.backfill_local(append_dim_end=pd.Timestamp("2026-11-04T01:00"))
    repo, _ = dataset.store_factory.icechunk_primary_and_replica_repos()
    initial_snapshot = repo.readonly_session("main").snapshot_id
    before = xr.open_zarr(
        repo.readonly_session(snapshot_id=initial_snapshot).store,
        chunks=None,
        decode_timedelta=True,
        consolidated=False,
    )
    assert before.sizes["init_time"] == 1

    def assert_values(ds: xr.Dataset) -> None:
        for row in expected:
            if pd.Timestamp(row["init_time"]) not in pd.to_datetime(
                ds.init_time.values
            ):
                continue
            cell = ds.sel(
                init_time=pd.Timestamp(row["init_time"]),
                lead_time=pd.Timedelta(hours=row["hours"]),
                ensemble_member=row["members"][0],
                latitude=0,
                longitude=0,
            )
            np.testing.assert_allclose(
                float(cell.temperature_2m.values),
                row["point_lat0_lon0"]["2t"],
                rtol=1e-12,
                atol=1e-12,
            )

    assert_values(before)
    fire = pd.Timestamp("2026-11-04T11:08" if model == "ifs" else "2026-11-04T11:34")
    monkeypatch.setattr(
        pd.Timestamp, "now", classmethod(lambda cls, *args, **kwargs: fire)
    )
    dataset.update("test-fixture-update")
    final = repo.readonly_session("main")
    assert final.snapshot_id != initial_snapshot
    after = xr.open_zarr(
        final.store, chunks=None, decode_timedelta=True, consolidated=False
    )
    assert after.sizes["init_time"] == 2
    assert all(
        manifest.num_chunk_refs <= 6
        for manifest in repo.list_manifest_files(final.snapshot_id)
    )
    assert_values(after)
    for name in VARIABLES:
        assert after[name].encoding["chunks"] == (1, 1, 1, 721, 1440)
    historical = xr.open_zarr(
        repo.readonly_session(snapshot_id=initial_snapshot).store,
        chunks=None,
        decode_timedelta=True,
        consolidated=False,
    )
    assert historical.sizes["init_time"] == 1
    assert_values(historical)

    session = repo.writable_session("main")
    zarr.core.sync.sync(session.store.delete("temperature_2m/c/1/1/2/0/0"))
    session.commit("Remove a perturbed member reference")
    with pytest.raises(
        validation.OperationalValidationError, match="CheckVirtualCellCompleteness"
    ) as error:
        dataset.validate_dataset("test-fixture-gap")
    message = str(error.value)
    lead_hours = 1 if model == "ifs" else 6
    assert "temperature_2m" in message
    assert "init_time=2026-11-04T06:00" in message
    assert f"lead_time=[{lead_hours}h]" in message
    assert "ensemble_member=[2]" in message
    assert "overwrite backfill" not in message
