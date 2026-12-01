"""Source ETag pins on virtual refs, end to end against local source files.

Each source file holds two equal-size "GRIB messages" (uint16 blocks whose bytes
start with b"GRIB") plus a JSON sidecar index of their offsets. Replacing a file with its
messages swapped reproduces a provider republishing a file after ingest: same size,
new order.
"""

import json
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar

import dask.array
import icechunk
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr
from obstore.store import LocalStore

from reformatters.common import template_utils, validation
from reformatters.common.config_models import (
    BaseInternalAttrs,
    DataVar,
    DataVarAttrs,
    Encoding,
)
from reformatters.common.region_job import SourceFileCoord
from reformatters.common.storage import (
    IcechunkVirtualConfig,
    _repository_config_and_credentials,
    manifest_append_dim_split,
)
from reformatters.common.types import Timedelta, Timestamp
from reformatters.common.virtual_region_job import VirtualRef, VirtualRegionJob
from reformatters.common.virtual_source_listing import (
    discover_available_by_obstore_listing,
)

N_LAT = 2
N_LON = 4
MESSAGE_NBYTES = N_LAT * N_LON * 2
INITS = pd.date_range("2024-01-01", periods=2, freq="6h")
VAR_NAMES = ("temperature_2m", "pressure_surface")


class EtagTestDataVar(DataVar[BaseInternalAttrs]):
    encoding: Encoding = Encoding(
        dtype="uint16",
        fill_value=0,
        chunks=(1, N_LAT, N_LON),
        shards=None,
        compressors=(),
        filters=None,
    )
    attrs: DataVarAttrs = DataVarAttrs(
        units="1", long_name="test", short_name="t", step_type="instant"
    )
    internal_attrs: BaseInternalAttrs = BaseInternalAttrs(
        keep_mantissa_bits="no-rounding"
    )


DATA_VARS = [EtagTestDataVar(name=name) for name in VAR_NAMES]


class EtagTestCoord(SourceFileCoord):
    init_time: Timestamp

    def get_url(self) -> str:
        return f"{EtagTestRegionJob.source_prefix}{_file_name(self.init_time)}"

    def get_index_url(self) -> str:
        return self.get_url() + ".index"


class EtagTestRegionJob(VirtualRegionJob[EtagTestDataVar, EtagTestCoord]):
    source_prefix: ClassVar[str] = ""
    operational_update_window: ClassVar[Timedelta] = pd.Timedelta("24h")

    def generate_source_file_coords(
        self,
        processing_region_ds: xr.Dataset,
        data_var_group: Sequence[EtagTestDataVar],  # noqa: ARG002
    ) -> Sequence[EtagTestCoord]:
        return [
            EtagTestCoord(init_time=pd.Timestamp(init))
            for init in processing_region_ds["init_time"].values
        ]

    def discover_available(
        self, pending: list[EtagTestCoord]
    ) -> list[tuple[EtagTestCoord, int]]:
        listed: dict[str, str | None] = {}
        ready = discover_available_by_obstore_listing(
            pending,
            store=LocalStore(self.source_prefix.removeprefix("file://")),
            location_prefix=self.source_prefix,
            require_index=True,
            listed_etags=listed,
        )
        # Icechunk's local-file container matches its own ETag only in a second pair
        # of quotes; object stores take the listed value as is.
        self._source_etags.update(
            {url: f'"{etag}"' for url, etag in listed.items() if etag is not None}
        )
        return ready

    def file_refs(self, coord: EtagTestCoord, file_size: int) -> list[VirtualRef]:  # noqa: ARG002
        offsets = json.loads(
            Path(coord.get_index_url().removeprefix("file://")).read_text()
        )
        return [
            VirtualRef(
                data_var=var,
                out_loc=coord.out_loc(),
                location=coord.get_url(),
                offset=offsets[var.name],
                length=MESSAGE_NBYTES,
            )
            for var in self.data_vars
        ]


def _message(init_idx: int, var_name: str) -> np.ndarray:
    field = VAR_NAMES.index(var_name)
    payload = bytes([10 * (field + 1), init_idx] * ((MESSAGE_NBYTES - 4) // 2))
    return np.frombuffer(b"GRIB" + payload, dtype="<u2").reshape(N_LAT, N_LON)


def _file_name(init_time: pd.Timestamp) -> str:
    return f"{init_time:%Y%m%d}/{init_time:%H}.grib2"


def _write_source(
    source_dir: Path, init_idx: int, order: Sequence[str], *, mtime_bump: int = 0
) -> Path:
    """Write one init's index then its data, as the provider publishes them."""
    data_path = source_dir / _file_name(INITS[init_idx])
    index_path = data_path.with_name(data_path.name + ".index")
    index_path.write_text(
        json.dumps({name: i * MESSAGE_NBYTES for i, name in enumerate(order)})
    )
    data_path.write_bytes(
        b"".join(_message(init_idx, name).tobytes() for name in order)
    )
    if mtime_bump:
        stat = data_path.stat()
        os.utime(
            data_path,
            ns=(stat.st_atime_ns, stat.st_mtime_ns + mtime_bump * 1_000_000_000),
        )
    return data_path


def _template() -> xr.DataTree:
    ds = xr.Dataset(
        {
            name: xr.Variable(
                ("init_time", "latitude", "longitude"),
                dask.array.zeros((len(INITS), N_LAT, N_LON), dtype="uint16", chunks=-1),
                encoding={
                    "dtype": "uint16",
                    "chunks": (1, N_LAT, N_LON),
                    "fill_value": 0,
                    "_FillValue": 0,
                    "compressors": None,
                    "filters": None,
                },
            )
            for name in VAR_NAMES
        },
        coords={
            "init_time": ("init_time", INITS),
            "latitude": ("latitude", np.arange(N_LAT, dtype="float64")),
            "longitude": ("longitude", np.arange(N_LON, dtype="float64")),
        },
        attrs={"dataset_id": "test-etag", "dataset_version": "v1"},
    )
    ds["init_time"].encoding.update(
        {
            "dtype": "int64",
            "fill_value": -1,
            "units": "seconds since 1970-01-01 00:00:00",
            "calendar": "proleptic_gregorian",
            "chunks": (8,),
        }
    )
    ds["latitude"].encoding["fill_value"] = np.nan
    ds["longitude"].encoding["fill_value"] = np.nan
    return xr.DataTree.from_dict({"/": ds})


def _repo(tmp_path: Path, name: str, source_prefix: str) -> icechunk.Repository:
    container = icechunk.VirtualChunkContainer(
        source_prefix,
        icechunk.local_filesystem_store(source_prefix.removeprefix("file://")),
    )
    config, credentials = _repository_config_and_credentials(
        IcechunkVirtualConfig(
            containers=(container,),
            manifest_split=manifest_append_dim_split(split_size=2, dim="init_time"),
        )
    )
    repo = icechunk.Repository.create(
        icechunk.local_filesystem_storage(str(tmp_path / name)),
        config=config,
        authorize_virtual_chunk_access=credentials,
    )
    session = repo.writable_session("main")
    template_utils.write_metadata(
        _template(),
        session.store,
        mode="w-",
        skip_icechunk_commit=True,
        consolidated=False,
    )
    session.commit("metadata")
    return repo


def _job(*, pinned: bool) -> EtagTestRegionJob:
    job_class = PinnedEtagTestRegionJob if pinned else EtagTestRegionJob
    return job_class(
        tmp_store=Path("unused-tmp.zarr"),
        template_ds=_template(),
        data_vars=DATA_VARS,
        append_dim="init_time",
        region=slice(0, len(INITS)),
        reformat_job_name="test",
    )


class PinnedEtagTestRegionJob(EtagTestRegionJob):
    pass


@pytest.fixture
def source_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    prefix = f"file://{source_dir}/"
    monkeypatch.setattr(EtagTestRegionJob, "source_prefix", prefix)
    monkeypatch.setattr(PinnedEtagTestRegionJob, "pin_source_etag_prefixes", (prefix,))
    for init_idx in range(len(INITS)):
        (source_dir / _file_name(INITS[init_idx])).parent.mkdir(exist_ok=True)
        _write_source(source_dir, init_idx, VAR_NAMES)
    return source_dir


def _ingest(
    job: EtagTestRegionJob, repo: icechunk.Repository, *, overwrite: bool = False
) -> None:
    job.process_virtual(
        repo, [], "main", job.source_file_coords(), overwrite_chunks=overwrite
    )


def _read(repo: icechunk.Repository, var_name: str, init_idx: int) -> np.ndarray:
    group = zarr.open_group(repo.readonly_session("main").store, mode="r")
    array = group[var_name]
    assert isinstance(array, zarr.Array)
    return np.asarray(array[init_idx])


def _context(repo: icechunk.Repository) -> validation.ValidationContext:
    store = repo.readonly_session("main").store
    return validation.ValidationContext(
        store=store,
        ds=validation.open_flattened_dataset(store, consolidated=False),
        append_dim="init_time",
        region_job=_job(pinned=False),
    )


def test_replaced_source_fails_pinned_reads_and_overwrite_repins(
    tmp_path: Path, source_dir: Path
) -> None:
    prefix = EtagTestRegionJob.source_prefix
    pinned_repo = _repo(tmp_path, "pinned", prefix)
    control_repo = _repo(tmp_path, "control", prefix)
    _ingest(_job(pinned=True), pinned_repo)
    _ingest(_job(pinned=False), control_repo)
    for repo in (pinned_repo, control_repo):
        np.testing.assert_array_equal(
            _read(repo, "temperature_2m", 0), _message(0, "temperature_2m")
        )

    replaced = _write_source(source_dir, 0, tuple(reversed(VAR_NAMES)), mtime_bump=10)
    assert replaced.stat().st_size == 2 * MESSAGE_NBYTES

    # Unpinned: the old byte range now holds the other field, read without error.
    np.testing.assert_array_equal(
        _read(control_repo, "temperature_2m", 0), _message(0, "pressure_surface")
    )
    # Pinned: every ref into the replaced object fails loudly; other files still read.
    for var_name in VAR_NAMES:
        with pytest.raises(
            icechunk.StorageError, match=validation.SOURCE_REPLACED_MESSAGE
        ):
            _read(pinned_repo, var_name, 0)
    np.testing.assert_array_equal(
        _read(pinned_repo, "temperature_2m", 1), _message(1, "temperature_2m")
    )

    # The existence checks and the newest-position decode sample miss it ...
    context = _context(pinned_repo)
    assert validation.CheckVirtualManifestCompleteness().check(context).passed
    assert validation.CheckVirtualDecodeHealth().check(context).passed
    # ... the source check names the replaced older-init file and the repair.
    result = validation.CheckVirtualSourceUnchanged().check(context)
    assert not result.passed
    assert result.checked_count == len(INITS)
    assert f"{prefix}{_file_name(INITS[0])}" in result.message
    assert _file_name(INITS[1]) not in result.message
    assert f"--filter-contains {INITS[0].isoformat()}" in result.message

    _ingest(_job(pinned=True), pinned_repo, overwrite=True)

    for var_name in VAR_NAMES:
        np.testing.assert_array_equal(
            _read(pinned_repo, var_name, 0), _message(0, var_name)
        )
    assert validation.CheckVirtualSourceUnchanged().check(_context(pinned_repo)).passed


def test_source_check_flags_an_unpinned_ref_that_no_longer_starts_a_message(
    tmp_path: Path, source_dir: Path
) -> None:
    repo = _repo(tmp_path, "control", EtagTestRegionJob.source_prefix)
    _ingest(_job(pinned=False), repo)
    assert validation.CheckVirtualSourceUnchanged().check(_context(repo)).passed

    data_path = source_dir / _file_name(INITS[1])
    data_path.write_bytes(b"xyz" + data_path.read_bytes()[:-3])

    result = validation.CheckVirtualSourceUnchanged().check(_context(repo))
    assert not result.passed
    assert _file_name(INITS[1]) in result.message
    assert _file_name(INITS[0]) not in result.message
    assert "--filter-contains" not in result.message


def test_decode_health_reports_a_replaced_source_without_retrying(
    tmp_path: Path, source_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path, "pinned", EtagTestRegionJob.source_prefix)
    _ingest(_job(pinned=True), repo)
    _write_source(source_dir, 1, tuple(reversed(VAR_NAMES)), mtime_bump=10)
    sleeps: list[float] = []
    monkeypatch.setattr("reformatters.common.retry.time.sleep", sleeps.append)

    result = validation.CheckVirtualDecodeHealth().check(_context(repo))

    assert not result.passed
    assert validation.SOURCE_REPLACED_MESSAGE in result.message
    assert sleeps == []


def _refs(job: EtagTestRegionJob, coord: EtagTestCoord) -> list[VirtualRef]:
    var = DATA_VARS[0]
    return [
        VirtualRef(var, coord.out_loc(), coord.get_url(), 0, MESSAGE_NBYTES),
        VirtualRef(DATA_VARS[1], coord.out_loc(), coord.get_url(), 8, 8, '"kept"'),
        VirtualRef(var, {"init_time": INITS[1]}, f"{job.source_prefix}other", 0, 8),
    ]


def test_stamps_the_listed_etag_only_on_unpinned_refs_to_the_coords_object(
    source_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job = _job(pinned=True)
    coord = job.source_file_coords()[0]
    monkeypatch.setattr(type(job), "file_refs", lambda self, c, size: _refs(self, c))
    job._source_etags[coord.get_url()] = '"listed"'

    refs = job._file_refs_or_skip(coord, 16)

    assert [ref.etag_checksum for ref in refs] == ['"listed"', '"kept"', None]


@pytest.mark.parametrize("etag", [None, 'W/"weak"', pytest.param("", id="empty")])
def test_skips_a_file_with_no_strong_listed_etag(
    source_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    etag: str | None,
) -> None:
    job = _job(pinned=True)
    coord = job.source_file_coords()[0]
    monkeypatch.setattr(type(job), "file_refs", lambda self, c, size: _refs(self, c))
    if etag is not None:
        job._source_etags[coord.get_url()] = etag

    with caplog.at_level(logging.ERROR):
        assert job._file_refs_or_skip(coord, 16) == []
    assert f"Skipping {coord.get_url()}: no strong ETag" in caplog.text


def test_refs_outside_the_pinned_prefixes_stay_unpinned(
    source_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job = _job(pinned=False)
    coord = job.source_file_coords()[0]
    monkeypatch.setattr(type(job), "file_refs", lambda self, c, size: _refs(self, c))
    job._source_etags[coord.get_url()] = '"listed"'

    refs = job._file_refs_or_skip(coord, 16)

    assert [ref.etag_checksum for ref in refs] == [None, '"kept"', None]
