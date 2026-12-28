from collections.abc import Iterator, Mapping, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import Any, ClassVar, cast

import icechunk
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr
import zarr.core.sync
from pydantic import ValidationError, computed_field
from zarr.codecs import ScaleOffset, ZstdCodec

from reformatters.__main__ import DYNAMICAL_DATASETS
from reformatters.common import template_utils, validation
from reformatters.common.config_models import (
    ROOT,
    Coordinate,
    CoordinateAttrs,
    DatasetAttributes,
    DataVar,
)
from reformatters.common.dynamical_dataset import DynamicalDataset
from reformatters.common.kubernetes import CronJob
from reformatters.common.pydantic import replace
from reformatters.common.region_job import CoordinateValue, SourceFileCoord
from reformatters.common.storage import (
    DatasetFormat,
    IcechunkVirtualConfig,
    StorageConfig,
    manifest_append_dim_split,
)
from reformatters.common.types import Dim, Dims, Timedelta, Timestamp
from reformatters.common.virtual_region_job import VirtualRef, VirtualRegionJob
from scripts.validation import decode_scan, manifest_scan
from tests.common.virtual_region_job_test import (
    VirtualTestDataset,
    VirtualTestDataVar,
    VirtualTestRegionJob,
    VirtualTestTemplateConfig,
    _encoding,
)
from tests.scripts.validation.decode_scan_test import _ctx

START = pd.Timestamp("2024-01-01")
STEP = pd.Timedelta("6h")
DIMS = ("init_time", "statistic", "latitude", "longitude")
SHAPE = (3, 1, 7, 9)
CHUNKS = (1, 1, 1, 2)
SHARDS = (1, 1, 6, 8)
OFFSET = -12.0
SCALE = 2.0
COMPRESSOR = ZstdCodec()
VAR = VirtualTestDataVar(
    name="temperature_2m",
    encoding=_encoding(
        chunks=CHUNKS,
        shards=SHARDS,
        filters=[ScaleOffset(offset=OFFSET, scale=SCALE).to_dict()],
        compressors=[COMPRESSOR.to_dict()],
    ),
)


class ShardTemplateConfig(VirtualTestTemplateConfig):
    path: Path
    dims: Dims = {ROOT: DIMS}
    append_dim_start: Timestamp = START
    append_dim_frequency: Timedelta = STEP

    def template_path(self) -> Path:
        return self.path

    @computed_field
    @property
    def dataset_attributes(self) -> DatasetAttributes:
        return DatasetAttributes(
            dataset_id=self.dataset_id,
            dataset_version=self.version,
            name="Sharded synthetic archive",
            description="Test data.",
            attribution="Synthetic test data.",
            license="CC-BY-4.0",
            spatial_domain="Test grid",
            spatial_resolution="0.25 degrees (~20km)",
            time_domain="Test period",
            time_resolution="6 hours",
        )

    @computed_field
    @property
    def data_vars(self) -> Sequence[VirtualTestDataVar]:
        return (VAR,)

    @computed_field
    @property
    def coords(self) -> Sequence[Coordinate]:
        return [
            Coordinate(
                name=dim,
                encoding=_encoding(
                    dtype="int64",
                    chunks=(size,),
                    fill_value=-1,
                    units=(
                        "seconds since 1970-01-01 00:00:00"
                        if dim == "init_time"
                        else None
                    ),
                ),
                attrs=CoordinateAttrs(units=None, statistics_approximate=None),
            )
            for dim, size in zip(DIMS, SHAPE, strict=True)
        ]

    def dimension_coordinates(self) -> dict[str, Any]:
        return {
            "init_time": pd.date_range(START, periods=1, freq=STEP),
            "statistic": [0],
            "latitude": np.arange(SHAPE[2]),
            "longitude": np.arange(SHAPE[3]),
        }

    def derive_coordinates(
        self,
        ds: xr.Dataset,  # noqa: ARG002
    ) -> dict[str, xr.DataArray | tuple[tuple[str, ...], np.ndarray[Any, Any]]]:
        return {}


class ShardCoord(SourceFileCoord):
    init_time: Timestamp
    longitude: int

    def get_url(self) -> str:
        return (
            f"{ShardJob.source_url}/{(self.init_time - START) // STEP}-{self.longitude}"
        )

    def out_loc(self) -> Mapping[Dim, CoordinateValue]:
        return {"init_time": self.init_time, "longitude": self.longitude}

    def variable_out_loc(
        self,
        var: DataVar[Any],  # noqa: ARG002
    ) -> Mapping[Dim, CoordinateValue | tuple[CoordinateValue, ...]]:
        if self.longitude == 0:
            return {**self.out_loc(), "latitude": (0, 6)}
        return self.out_loc()


class ShardJob(VirtualRegionJob[VirtualTestDataVar, ShardCoord]):
    allow_shard_references: ClassVar[bool] = True
    source_url: ClassVar[str]
    source_lengths: ClassVar[dict[str, tuple[int, int]]]
    operational_update_window: ClassVar[Timedelta] = 3 * STEP

    def generate_source_file_coords(
        self,
        processing_region_ds: xr.Dataset,
        data_var_group: Sequence[VirtualTestDataVar],  # noqa: ARG002
    ) -> Sequence[ShardCoord]:
        return [
            ShardCoord(init_time=time, longitude=longitude)
            for time in processing_region_ds.get_index("init_time")
            for longitude in (0, 8)
        ]

    def discover_available(
        self, pending: list[ShardCoord]
    ) -> list[tuple[ShardCoord, int]]:
        return [(coord, sum(self.source_lengths[coord.get_url()])) for coord in pending]

    def file_refs(self, coord: ShardCoord, file_size: int) -> list[VirtualRef]:
        first, second = self.source_lengths[coord.get_url()]
        assert first + second == file_size
        return [
            VirtualRef(
                VAR,
                {**coord.out_loc(), "latitude": latitude},
                coord.get_url(),
                offset,
                length,
            )
            for latitude, offset, length in ((0, 0, first), (6, first, second))
        ]


class ShardDataset(DynamicalDataset[VirtualTestDataVar, ShardCoord]):
    template_config: ShardTemplateConfig
    region_job_class: type[ShardJob] = ShardJob

    def operational_kubernetes_resources(
        self,
        image_tag: str,  # noqa: ARG002
    ) -> Sequence[CronJob]:
        return ()

    def validators(self) -> Sequence[validation.Validator]:
        return (validation.CheckVirtualDecodeHealth(sampled_inner_chunks=3),)


@pytest.fixture
def config(tmp_path: Path) -> ShardTemplateConfig:
    return ShardTemplateConfig(path=tmp_path / "template.zarr")


def test_virtual_shards_cannot_span_multiple_append_positions(
    tmp_path: Path,
) -> None:
    class MultiPositionConfig(ShardTemplateConfig):
        dims: Dims = {ROOT: ("statistic", "init_time", "latitude", "longitude")}

        @computed_field
        @property
        def data_vars(self) -> Sequence[VirtualTestDataVar]:
            return (replace(VAR, encoding=replace(VAR.encoding, shards=(1, 2, 6, 8))),)

    with pytest.raises(ValidationError, match="append dimension"):
        ShardDataset(
            template_config=MultiPositionConfig(path=tmp_path / "template.zarr"),
            primary_storage_config=StorageConfig(
                base_path=str(tmp_path), format=DatasetFormat.ICECHUNK
            ),
            icechunk_virtual_config=IcechunkVirtualConfig(
                containers=(
                    icechunk.VirtualChunkContainer(
                        tmp_path.as_uri() + "/",
                        icechunk.local_filesystem_store(str(tmp_path)),
                    ),
                ),
                manifest_split=manifest_append_dim_split(split_size=2, dim="init_time"),
            ),
        )


def test_virtual_shard_opt_in_still_rejects_rolling_retention(
    config: ShardTemplateConfig, tmp_path: Path
) -> None:
    class DefaultJobDataset(VirtualTestDataset):
        template_config: ShardTemplateConfig
        region_job_class: type[VirtualTestRegionJob] = VirtualTestRegionJob

    storage = StorageConfig(base_path=str(tmp_path), format=DatasetFormat.ICECHUNK)
    virtual = IcechunkVirtualConfig(
        containers=(
            icechunk.VirtualChunkContainer(
                tmp_path.as_uri() + "/", icechunk.local_filesystem_store(str(tmp_path))
            ),
        ),
        manifest_split=manifest_append_dim_split(split_size=2, dim="init_time"),
    )
    with pytest.raises(ValidationError, match="must not declare shards"):
        DefaultJobDataset(
            template_config=config,
            primary_storage_config=storage,
            icechunk_virtual_config=virtual,
        )

    ShardDataset(
        template_config=config,
        primary_storage_config=storage,
        icechunk_virtual_config=virtual,
    )
    with pytest.raises(ValidationError, match="rolling"):
        ShardDataset(
            template_config=config,
            primary_storage_config=storage,
            icechunk_virtual_config=virtual,
            rolling_positions=2,
        )


@pytest.mark.parametrize(
    "dataset",
    [
        dataset
        for dataset in DYNAMICAL_DATASETS
        if issubclass(dataset.region_job_class, VirtualRegionJob)
    ],
    ids=lambda dataset: dataset.dataset_id,
)
def test_virtual_template_keys_match_first_and_last_references(
    dataset: DynamicalDataset[Any, Any], tmp_path: Path
) -> None:
    config = dataset.template_config
    template = config.get_template(
        config.append_dim_start + 3 * config.append_dim_frequency
    )
    job = dataset.region_job_class(
        tmp_store=tmp_path,
        template_ds=template,
        data_vars=config.data_vars,
        append_dim=config.append_dim,
        region=slice(0, template.sizes[config.append_dim]),
        reformat_job_name="reference-key-compatibility",
    )
    assert isinstance(job, VirtualRegionJob)
    for var in config.data_vars:
        da = template[var.path]
        reference_shape = da.encoding.get("shards") or da.encoding["chunks"]
        for edge in (False, True):
            indices = tuple(
                (da.sizes[d] - 1) // size if edge else 0
                for d, size in zip(da.dims, reference_shape, strict=True)
            )
            labels = {
                cast("Dim", d): da.get_index(d)[i * size]
                for d, i, size in zip(da.dims, indices, reference_shape, strict=True)
            }
            assert job.chunk_key(labels, var) == indices, var.path


class RangeSource:
    def __init__(self, tmp_path: Path, raw: np.ndarray[Any, Any]) -> None:
        source = tmp_path / "source.zarr"
        self.raw = raw
        zarr.create_array(
            source,
            shape=SHAPE,
            chunks=CHUNKS,
            shards=SHARDS,
            dtype="float64",
            fill_value=np.nan,
            compressors=[COMPRESSOR],
            config={"write_empty_chunks": True},
        )[:] = self.raw
        self.objects: dict[str, bytes] = {}
        self.lengths: dict[str, tuple[int, int]] = {}
        for time_index in range(SHAPE[0]):
            for longitude in (0, 8):
                path = f"/{time_index}-{longitude}"
                column = longitude // SHARDS[3]
                first = (
                    source
                    / "c"
                    / str(time_index // SHARDS[0])
                    / "0"
                    / "0"
                    / str(column)
                ).read_bytes()
                second = (
                    source
                    / "c"
                    / str(time_index // SHARDS[0])
                    / "0"
                    / "1"
                    / str(column)
                ).read_bytes()
                self.objects[path] = first + second
                self.lengths[path] = (len(first), len(second))
        self.reads: list[tuple[str, int, int]] = []
        self.corrupt: tuple[str, int, int] | None = None


@pytest.fixture
def source_values() -> np.ndarray[Any, Any]:
    return np.arange(np.prod(SHAPE), dtype="float64").reshape(SHAPE)


@pytest.fixture
def archive(
    config: ShardTemplateConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source_values: np.ndarray[Any, Any],
) -> Iterator[tuple[ShardDataset, icechunk.Repository, RangeSource]]:
    source = RangeSource(tmp_path, source_values)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass

        def do_GET(self) -> None:
            data = source.objects[self.path]
            header = self.headers.get("Range")
            start, end = 0, len(data)
            if header is not None:
                first, last = header.removeprefix("bytes=").split("-")
                start, end = int(first), int(last) + 1
            read = (self.path, start, end)
            source.reads.append(read)
            payload = data[start:end]
            if source.corrupt is not None and self.path == source.corrupt[0]:
                lo = max(start, source.corrupt[1]) - start
                hi = min(end, source.corrupt[2]) - start
                if lo < hi:
                    payload = payload[:lo] + bytes(hi - lo) + payload[hi:]
            self.send_response(206 if header else 200)
            if header is not None:
                self.send_header(
                    "Content-Range", f"bytes {start}-{end - 1}/{len(data)}"
                )
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            endpoint = f"http://127.0.0.1:{server.server_port}"
            monkeypatch.setattr(ShardJob, "source_url", endpoint, raising=False)
            monkeypatch.setattr(
                ShardJob,
                "source_lengths",
                {endpoint + path: lengths for path, lengths in source.lengths.items()},
                raising=False,
            )
            prefix = endpoint + "/"
            container = icechunk.VirtualChunkContainer(
                prefix, icechunk.http_store(opts={"allow_http": "true"})
            )
            repo_config = icechunk.RepositoryConfig.default()
            repo_config.set_virtual_chunk_container(container)
            repo = icechunk.Repository.create(
                icechunk.local_filesystem_storage(str(tmp_path / "repository")),
                config=repo_config,
                authorize_virtual_chunk_access=icechunk.containers_credentials(
                    {prefix: icechunk.Credentials.HttpAccess()}
                ),
            )
            dataset = ShardDataset(
                template_config=config,
                primary_storage_config=StorageConfig(
                    base_path=str(tmp_path), format=DatasetFormat.ICECHUNK
                ),
                icechunk_virtual_config=IcechunkVirtualConfig(
                    containers=(container,),
                    manifest_split=manifest_append_dim_split(
                        split_size=2, dim="init_time"
                    ),
                ),
            )
            config.update_template()
            empty = config.get_template(START)
            template_utils.write_metadata(
                empty,
                repo.writable_session("main").store,
                mode="w-",
                consolidated=False,
            )
            yield dataset, repo, source
        finally:
            server.shutdown()
            thread.join()


def _jobs(dataset: ShardDataset, tmp_path: Path) -> list[ShardJob]:
    template = dataset.template_config.get_template(START + SHAPE[0] * STEP)
    jobs = list(
        ShardJob.get_jobs(
            tmp_store=tmp_path,
            template_ds=template,
            append_dim="init_time",
            all_data_vars=[VAR],
            reformat_job_name="synthetic",
        )
    )
    assert all(isinstance(job, ShardJob) for job in jobs)
    return jobs


def test_growth_resumes_by_shard_key_and_point_reads_only_inner_chunk_ranges(
    archive: tuple[ShardDataset, icechunk.Repository, RangeSource], tmp_path: Path
) -> None:
    dataset, repo, source = archive
    first, middle, edge = _jobs(dataset, tmp_path)
    assert (first.region, middle.region, edge.region) == (
        slice(0, 1),
        slice(1, 2),
        slice(2, 3),
    )
    later_tile = first.source_file_coords()[1]
    assert later_tile.longitude == 8
    first.process_virtual(repo, [], "main", [later_tile])
    store = repo.readonly_session("main").store
    assert first.filter_already_present(first.source_file_coords(), store) == [
        first.source_file_coords()[0]
    ]
    assert (
        edge.filter_already_present(edge.source_file_coords(), store)
        == edge.source_file_coords()
    )

    ds = validation.open_flattened_dataset(store, consolidated=False)
    assert ds.sizes["init_time"] == 1
    assert not source.reads
    assert ds[VAR.path].isel(
        init_time=0, statistic=0, latitude=4, longitude=8
    ).item() == (source.raw[0, 0, 4, 8] / SCALE + OFFSET)
    index_end = source.lengths["/0-8"][0]
    assert len(source.reads) == 2
    assert all(
        path == "/0-8" and 0 < end - start < index_end
        for path, start, end in source.reads
    )
    assert sum(end - start for _, start, end in source.reads) < index_end

    edge.process_virtual(repo, [], "main", edge.source_file_coords())
    store = repo.readonly_session("main").store
    assert edge.filter_already_present(edge.source_file_coords(), store) == []
    ds = validation.open_flattened_dataset(store, consolidated=False)
    assert ds.sizes["init_time"] == 3
    assert ds[VAR.path].isel(
        init_time=2, statistic=0, latitude=6, longitude=8
    ).item() == (source.raw[2, 0, 6, 8] / SCALE + OFFSET)

    for dim, label in (("latitude", 2), ("longitude", 2)):
        with pytest.raises(AssertionError, match="boundary"):
            first.chunk_key(
                cast(
                    "Mapping[Dim, CoordinateValue]",
                    {"init_time": START, "latitude": 0, "longitude": 0, dim: label},
                ),
                VAR,
            )


@pytest.fixture
def committed_archive(
    archive: tuple[ShardDataset, icechunk.Repository, RangeSource],
    tmp_path: Path,
) -> tuple[ShardDataset, icechunk.Repository, RangeSource]:
    dataset, repo, _ = archive
    for job in _jobs(dataset, tmp_path):
        job.process_virtual(repo, [], "main", job.source_file_coords())
    return archive


@pytest.fixture
def first_position(
    committed_archive: tuple[ShardDataset, icechunk.Repository, RangeSource],
    tmp_path: Path,
) -> validation.ValidationContext:
    dataset, repo, _ = committed_archive
    store = repo.readonly_session("main").store
    ds = validation.open_flattened_dataset(store, consolidated=False)
    return validation.ValidationContext(
        store, ds, "init_time", region_job=_jobs(dataset, tmp_path)[0]
    )


def test_completeness_checks_every_shard_once(
    first_position: validation.ValidationContext,
) -> None:
    complete = validation.CheckVirtualCellCompleteness().check(first_position)
    assert complete.passed
    assert complete.checked_count == 4


def test_allowed_missing_cells_must_cover_whole_shards_after_cutoff(
    committed_archive: tuple[ShardDataset, icechunk.Repository, RangeSource],
    first_position: validation.ValidationContext,
) -> None:
    with pytest.raises(ValueError, match="excused whole"):
        validation.CheckVirtualCellCompleteness(
            allowed_missing=[
                validation.AllowedMissingCells(
                    var=VAR.path,
                    since=START,
                    reason="Partial shard",
                    where={"latitude": (0,)},
                ),
            ]
        ).check(first_position)

    _, repo, _ = committed_archive
    incomplete_store = repo.writable_session("main").store
    for longitude in (0, 1):
        zarr.core.sync.sync(incomplete_store.delete(f"{VAR.path}/c/0/0/1/{longitude}"))
    incomplete_context = validation.ValidationContext(
        incomplete_store,
        first_position.ds,
        "init_time",
        region_job=first_position.virtual_region_job(),
    )
    for since, expected in ((START + STEP, False), (START, True)):
        result = validation.CheckVirtualCellCompleteness(
            allowed_missing=[
                validation.AllowedMissingCells(
                    var=VAR.path,
                    since=since,
                    reason="Source gaps",
                    where={"statistic": (0,)},
                )
            ]
        ).check(incomplete_context)
        assert result.checked_count == 4
        assert result.passed is expected


def test_manifest_scan_finds_shards_without_decoding_source_bytes(
    committed_archive: tuple[ShardDataset, icechunk.Repository, RangeSource],
) -> None:
    dataset, repo, source = committed_archive
    store = repo.readonly_session("main").store
    manifest = manifest_scan.scan_manifest(
        dataset, store, start=START, end=START + 3 * STEP
    )
    dates = pd.date_range(START, periods=SHAPE[0], freq=STEP)
    assert manifest.file_availability == dict.fromkeys(dates, (2, 2))
    assert manifest.var_availability[VAR.path] == dict.fromkeys(dates, True)
    assert not source.reads


def test_decode_sampling_detects_corruption_in_later_inner_chunks_with_bounded_reads(
    committed_archive: tuple[ShardDataset, icechunk.Repository, RangeSource],
    first_position: validation.ValidationContext,
) -> None:
    _, _, source = committed_archive
    # A point in a later inner chunk identifies the payload range to corrupt.
    first_position.ds[VAR.path].isel(
        init_time=0, statistic=0, latitude=6, longitude=6
    ).item()
    index_start = source.lengths["/0-0"][0]
    source.corrupt = min(source.reads, key=lambda read: read[1])
    assert source.corrupt[1] >= index_start
    assert validation.CheckVirtualDecodeHealth().check(first_position).passed
    source.reads.clear()
    checker = validation.CheckVirtualDecodeHealth(sampled_inner_chunks=3)
    assert not checker.check(first_position).passed
    path, lo, hi = source.corrupt
    assert any(
        read_path == path and start <= lo and end >= hi
        for read_path, start, end in source.reads
    )
    assert all(
        end - start < min(source.lengths[path]) for path, start, end in source.reads
    )


@pytest.mark.parametrize("source_values", [np.full(SHAPE, np.nan)], ids=["all-nan"])
@pytest.mark.parametrize("inner_chunk_limit", [None, 3], ids=["default", "sampled"])
def test_allowed_all_nan_requires_nonrepresentative_shard_references(
    committed_archive: tuple[ShardDataset, icechunk.Repository, RangeSource],
    first_position: validation.ValidationContext,
    inner_chunk_limit: int | None,
) -> None:
    checker = validation.CheckVirtualDecodeHealth(
        allow_all_nan_vars=(VAR.path,), sampled_inner_chunks=inner_chunk_limit
    )
    assert checker.check(first_position).passed

    _, repo, _ = committed_archive
    store = repo.writable_session("main").store
    zarr.core.sync.sync(store.delete(f"{VAR.path}/c/0/0/1/0"))
    ds = validation.open_flattened_dataset(store, consolidated=False)
    job = first_position.virtual_region_job()
    assert not job.filter_already_present(job.source_file_coords(), store)
    result = checker.check(
        validation.ValidationContext(store, ds, "init_time", region_job=job)
    )
    assert not result.passed


@pytest.mark.parametrize(
    "source_values",
    [
        np.broadcast_to(
            np.where(np.arange(SHAPE[-1]) % CHUNKS[-1] == 0, np.nan, 1.0), SHAPE
        )
    ],
    ids=["nan-origins"],
)
def test_decode_sampling_reads_valid_data_beyond_nan_inner_chunk_origins(
    first_position: validation.ValidationContext,
) -> None:
    assert (
        validation.CheckVirtualDecodeHealth(sampled_inner_chunks=3)
        .check(first_position)
        .passed
    )


def test_operational_decode_summary_reports_configured_inner_chunk_limit(
    first_position: validation.ValidationContext,
) -> None:
    result = validation.CheckVirtualDecodeHealth(sampled_inner_chunks=4).check(
        first_position
    )
    assert result.passed
    assert "up to 4 inner chunks" in result.message


def test_offline_decode_scan_reports_and_respects_configured_inner_chunk_limit(
    committed_archive: tuple[ShardDataset, icechunk.Repository, RangeSource],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset, repo, source = committed_archive
    store = repo.readonly_session("main").store
    monkeypatch.setattr(
        decode_scan,
        "resolve_scan_window",
        lambda ctx: (dataset, store, None, START + 3 * STEP),
    )
    ctx = _ctx(tmp_path)
    decode_scan.run_decode_scan(ctx)
    assert not ctx.decode_failures
    assert ctx.decode_checked_count
    assert source.reads
    assert all(
        end - start < min(source.lengths[path]) for path, start, end in source.reads
    )
    for path, lengths in source.lengths.items():
        inner_chunk_reads = [
            read
            for read in source.reads
            if read[0] == path and read[2] not in (lengths[0], sum(lengths))
        ]
        assert 0 < len(inner_chunk_reads) <= 3
    assert "up to 3 inner chunks" in " ".join(decode_scan.decode_summary_lines(ctx))
