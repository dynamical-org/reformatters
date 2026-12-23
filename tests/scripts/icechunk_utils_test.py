import sys
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import Mock

import icechunk
import pytest

from scripts import icechunk_utils


@pytest.fixture
def branch_repo(monkeypatch: pytest.MonkeyPatch) -> icechunk.Repository:
    repo = icechunk.Repository.create(icechunk.in_memory_storage())
    main = repo.lookup_branch("main")
    repo.create_branch("old", main)
    repo.create_branch("keep", main)
    session = repo.writable_session("old")
    session.commit("old branch snapshot", allow_empty=True)
    monkeypatch.setattr(icechunk_utils, "open_repo", lambda *args, **kwargs: repo)
    return repo


@pytest.mark.parametrize("force", [False, True])
def test_delete_branch_only_removes_requested_branch_when_forced(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    branch_repo: icechunk.Repository,
    force: bool,
) -> None:
    before = {
        name: branch_repo.lookup_branch(name) for name in branch_repo.list_branches()
    }
    tip = branch_repo.lookup_snapshot(before["old"])
    monkeypatch.setattr(
        sys,
        "argv",
        ["icechunk_utils.py", "--repo", "s3://bucket/repo", "delete-branch", "old"]
        + (["--force"] if force else []),
    )

    icechunk_utils.main()

    out = capsys.readouterr().out
    for name, snapshot in before.items():
        assert name in out
        assert snapshot in out
    assert tip.written_at.isoformat() in out
    assert tip.message in out
    remaining = {
        name: branch_repo.lookup_branch(name) for name in branch_repo.list_branches()
    }
    assert remaining == (
        {k: v for k, v in before.items() if k != "old"} if force else before
    )


@pytest.mark.parametrize("branch", ["main", "missing"])
def test_delete_branch_refuses_main_and_missing_branches(
    monkeypatch: pytest.MonkeyPatch, branch_repo: icechunk.Repository, branch: str
) -> None:
    before = {
        name: branch_repo.lookup_branch(name) for name in branch_repo.list_branches()
    }
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "icechunk_utils.py",
            "--repo",
            "s3://bucket/repo",
            "delete-branch",
            branch,
            "--force",
        ],
    )
    with pytest.raises((AssertionError, ValueError)):
        icechunk_utils.main()
    assert {
        name: branch_repo.lookup_branch(name) for name in branch_repo.list_branches()
    } == before


def test_delete_branch_requires_repo_without_discovering_catalog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    catalog = Mock(side_effect=AssertionError("catalog must not be queried"))
    monkeypatch.setattr(icechunk_utils, "load_icechunk_repos_from_stac", catalog)
    monkeypatch.setattr(sys, "argv", ["icechunk_utils.py", "delete-branch", "old"])
    with pytest.raises(AssertionError):
        icechunk_utils.main()
    catalog.assert_not_called()


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ([], {"dry_run": True}),
        (
            [
                "--max-snapshots-in-memory",
                "16",
                "--max-compressed-manifest-mem-bytes",
                "134217728",
                "--max-concurrent-manifest-fetches",
                "32",
            ],
            {
                "dry_run": True,
                "max_snapshots_in_memory": 16,
                "max_compressed_manifest_mem_bytes": 134217728,
                "max_concurrent_manifest_fetches": 32,
            },
        ),
    ],
)
def test_gc_passes_requested_limits(
    monkeypatch: pytest.MonkeyPatch, options: list[str], expected: dict[str, int | bool]
) -> None:
    gc = Mock(
        return_value=SimpleNamespace(
            chunks_deleted=0,
            manifests_deleted=0,
            snapshots_deleted=0,
            attributes_deleted=0,
            transaction_logs_deleted=0,
            bytes_deleted=0,
        )
    )
    monkeypatch.setattr(
        icechunk_utils,
        "open_repo",
        lambda *args, **kwargs: SimpleNamespace(garbage_collect=gc),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "icechunk_utils.py",
            "--repo",
            "s3://bucket/repo",
            "garbage-collect",
            "--older-than",
            "2026-09-20T14:30:00+00:00",
            *options,
        ],
    )

    icechunk_utils.main()

    gc.assert_called_once_with(datetime(2026, 9, 20, 14, 30, tzinfo=UTC), **expected)


def test_icechunk_utils_parses_k8s_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[list[str], icechunk_utils.AuthMode, str]] = []

    def fake_count_snapshots(
        repos: list[str], *, auth: icechunk_utils.AuthMode, k8s_secret: str
    ) -> None:
        calls.append((repos, auth, k8s_secret))

    monkeypatch.setattr(icechunk_utils, "count_snapshots", fake_count_snapshots)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "icechunk_utils.py",
            "--repo",
            "s3://bucket/repo.icechunk",
            "--k8s-secret",
            "weathernext2-storage-options-key",
            "count",
        ],
    )

    icechunk_utils.main()

    assert calls == [
        (
            ["s3://bucket/repo.icechunk"],
            "secret",
            "weathernext2-storage-options-key",
        )
    ]
