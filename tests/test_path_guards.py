"""Tests for INTERLOCK-01 shared path validation, containment, and loopback guards."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from interlock.adapters.base import AdapterError
from interlock.adapters.offrig_calibrate import plan_argv, scratch_project
from interlock.adapters.record_fixtures import RecordError, http_exchange, record_fixtures
from interlock.guards import GuardError
from interlock.harness import e4b, runner
from interlock.harness.spec import SpecError, validate_spec
from interlock.harness.storage import StorageError, hot_snapshot
from interlock.paths import guard_delete_target, require_within, safe_rmtree, validate_segment


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "   ",
        None,
        123,
        ".",
        "..",
        "a/b",
        "a\\b",
        "C:foo",
        "C:",
        "arm:1",
        "bad\x00name",
        "bad\nname",
        "bad\x1fname",
        "bad\x7fname",
    ],
)
def test_validate_segment_rejects_unsafe_identifiers(bad):
    with pytest.raises(ValueError):
        validate_segment(bad, label="id")


def test_validate_segment_accepts_normal_identifiers():
    for good in ("A", "run-1", "0.35.1", "qwen3emb-cpu-l128-b1", "main", "a.b_c-1"):
        assert validate_segment(good) == good


def test_require_within_checks_containment_and_strict_mode(tmp_path: Path):
    root = tmp_path / "root"
    child = root / "sub" / "item"
    child.mkdir(parents=True)
    assert require_within(root, root, strict=False) == root.resolve()
    with pytest.raises(ValueError, match="strictly inside"):
        require_within(root, root, strict=True)
    assert require_within(child, root, strict=True) == child.resolve()
    with pytest.raises(ValueError, match="escapes"):
        require_within(root / ".." / "outside", root)


def test_safe_rmtree_clears_readonly_and_refuses_escapes_and_symlinks(tmp_path: Path, monkeypatch):
    cache_root = tmp_path / "compile-cache"
    target = cache_root / "run-1" / "arm-1"
    target.mkdir(parents=True)
    blob = target / "model.blob"
    blob.write_bytes(b"blob")
    os.chmod(blob, stat.S_IREAD)

    safe_rmtree(target, root=cache_root)
    assert not target.exists()

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="escapes"):
        safe_rmtree(outside, root=cache_root)
    with pytest.raises(ValueError, match="strictly inside"):
        safe_rmtree(cache_root, root=cache_root)
    assert (outside / "keep.txt").is_file()

    # Refuses symlinked target or parent even when symlink creation is mocked (works without Windows admin).
    nested = cache_root / "run-2" / "arm-2"
    nested.mkdir(parents=True)
    (nested / "keep.blob").write_bytes(b"keep")
    monkeypatch.setattr(Path, "is_symlink", lambda self: self.name == "run-2")
    with pytest.raises(ValueError, match="symlink"):
        safe_rmtree(nested, root=cache_root)
    assert (nested / "keep.blob").is_file()

    monkeypatch.setattr(Path, "is_symlink", lambda self: self.name == "compile-cache")
    with pytest.raises(ValueError, match="symlink root"):
        guard_delete_target(nested, root=cache_root)


def test_safe_rmtree_refuses_real_symlink_if_supported(tmp_path: Path):
    cache_root = tmp_path / "compile-cache"
    cache_root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    marker = outside / "precious.txt"
    marker.write_text("do not delete", encoding="utf-8")
    link = cache_root / "run-link"
    try:
        os.symlink(outside, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks require elevated privileges on this host")
    with pytest.raises(ValueError, match="symlink"):
        safe_rmtree(link, root=cache_root)
    assert marker.is_file()


def _base_interleaved_spec(arm_id: str) -> dict:
    return {
        "id": "T",
        "procedure": "interleaved",
        "question": "q",
        "decision": "d",
        "needs": {"grant": False, "npu_session": False, "cpu_window": False},
        "stop_rules": ["stop"],
        "dataset": {"name": "ds"},
        "metrics": ["latency_ms"],
        "warmups": 0,
        "repeats": 1,
        "band": 0.1,
        "compile_cache": "fresh",
        "arms": [
            {
                "id": arm_id,
                "task": "embed",
                "device": "CPU",
                "engine": "openvino",
                "model": "BAAI/bge-base-en-v1.5",
                "revision_or_digest": "abc",
                "licence": "MIT",
            }
        ],
    }


@pytest.mark.parametrize("bad_id", ["../escape", "a/b", "a\\b", "C:arm", ".", "..", "bad\x00id"])
def test_validate_spec_rejects_unsafe_arm_ids(bad_id: str):
    with pytest.raises(SpecError, match="arm id"):
        validate_spec(_base_interleaved_spec(bad_id))


def test_runner_cache_guards_reject_traversal_and_symlinks(tmp_path: Path, monkeypatch):
    spec = {"compile_cache": "fresh"}
    with pytest.raises(runner.RunnerError, match="single name"):
        runner._check_run_id("C:run")
    with pytest.raises(runner.RunnerError, match="single name"):
        runner._check_run_id("run\n1")
    with pytest.raises(GuardError, match="REFUSED"):
        runner._cache_dirs(spec, tmp_path, "../escape", {"arm": {}})
    with pytest.raises(GuardError, match="REFUSED"):
        runner._cache_dirs(spec, tmp_path, "run-1", {"../escape": {}})
    with pytest.raises(GuardError, match="REFUSED"):
        runner._cache_dirs(spec, tmp_path, "run-1", {"C:arm": {}})

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("safe", encoding="utf-8")
    gone, failures = runner._drop_caches({"A": outside}, root=tmp_path / "compile-cache")
    assert gone == set()
    assert "A" in failures and "escapes" in failures["A"][0]
    assert (outside / "keep.txt").is_file()

    cache = tmp_path / "compile-cache" / "run-1" / "arm-1"
    cache.mkdir(parents=True)
    (cache / "blob").write_bytes(b"x")
    monkeypatch.setattr(Path, "is_symlink", lambda self: self.name == "arm-1")
    with pytest.raises(GuardError, match="symlink"):
        runner._rmtree_clearing_readonly(cache, root=tmp_path / "compile-cache")
    gone, failures = runner._drop_caches({"A": cache}, root=tmp_path / "compile-cache")
    assert gone == set()
    assert "symlink" in failures["A"][0]
    assert (cache / "blob").is_file()


def test_e4b_cache_guards_reject_traversal_and_symlinks(tmp_path: Path, monkeypatch):
    with pytest.raises(e4b.E4bError, match="single name"):
        e4b._check_run_id("C:run")
    with pytest.raises(e4b.E4bError, match="unsafe compile-cache"):
        e4b._make_cache(tmp_path, "../escape", "arm")
    with pytest.raises(e4b.E4bError, match="unsafe compile-cache"):
        e4b._make_cache(tmp_path, "run-1", "a/b")
    rel = e4b._make_cache(tmp_path, "run-1", "npu-alone")
    assert rel == "compile-cache/run-1/npu-alone"

    outside = tmp_path / "receipts" / "keep"
    outside.mkdir(parents=True)
    (outside / "row.jsonl").write_text("{}\n", encoding="utf-8")
    failed = e4b._delete_caches(tmp_path, ["../outside", "receipts/keep", "compile-cache"])
    assert len(failed) == 3
    assert (outside / "row.jsonl").is_file()

    target = tmp_path / rel
    (target / "blob").write_bytes(b"x")
    monkeypatch.setattr(Path, "is_symlink", lambda self: self.name == "npu-alone")
    failed = e4b._delete_caches(tmp_path, [rel])
    assert len(failed) == 1 and "symlink" in failed[0]
    assert (target / "blob").is_file()


def test_hot_snapshot_validates_revision_and_ref_targets(tmp_path: Path):
    root = tmp_path / "hot"
    repo = "org/model"
    folder = root / "models--org--model"
    snap = folder / "snapshots" / "deadbeef"
    snap.mkdir(parents=True)
    refs = folder / "refs"
    refs.mkdir(parents=True)
    (refs / "main").write_text("deadbeef\n", encoding="utf-8")
    assert hot_snapshot(root, repo, "main") == snap
    assert hot_snapshot(root, repo, "deadbeef") == snap

    for bad_rev in ("../other", "a/b", "a\\b", "C:rev", ".", "..", "rev\x00"):
        with pytest.raises(StorageError, match="unsafe hot snapshot"):
            hot_snapshot(root, repo, bad_rev)

    # Malicious ref pointing outside snapshots/
    (refs / "evil").write_text("../../outside\n", encoding="utf-8")
    with pytest.raises(StorageError, match="unsafe hot snapshot commit"):
        hot_snapshot(root, repo, "evil")

    (refs / "empty").write_text("   \n", encoding="utf-8")
    with pytest.raises(StorageError, match="no copy"):
        hot_snapshot(root, repo, "empty")


@pytest.mark.parametrize(
    "bad_gold",
    [
        "",
        "   ",
        "/etc/passwd",
        "\\windows\\system32\\gold.jsonl",
        "\\\\server\\share\\gold.jsonl",
        "C:\\gold.jsonl",
        "C:/gold.jsonl",
        "C:foo",
        "C:experiments/gold.jsonl",
        "../gold.jsonl",
        "experiments/../../gold.jsonl",
        "-flag",
        "--project",
        " --help",
        "experiments/gold\n.jsonl",
    ],
)
def test_plan_argv_rejects_unsafe_gold_paths(bad_gold: str):
    spec = {
        "id": "cal",
        "model": "qwen3:8b",
        "url": "http://127.0.0.1:11434",
        "gold": bad_gold,
    }
    with pytest.raises(AdapterError):
        plan_argv(spec)


def test_scratch_project_rejects_drive_and_control_chars():
    for bad in ("C:cal", "a/b", "cal\x00", "..", ".hidden"):
        with pytest.raises(AdapterError):
            scratch_project(bad)


@pytest.mark.parametrize(
    "bad_url",
    [
        "https://127.0.0.1:11434/api/version",
        "http://example.com:11434/api/version",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1:11434/api/version",
        "http://[::2]:11434/api/version",
        "http://localhost.evil.com:11434/api/version",
    ],
)
def test_http_exchange_rejects_non_loopback_hosts(bad_url: str):
    with pytest.raises(RecordError, match="local http"):
        http_exchange("GET", bad_url, None, 1.0)


@pytest.mark.parametrize("bad_version", ["../escape", "a/b", "a\\b", "..", ".", "C:v", "0.35.1\x00"])
def test_record_fixtures_rejects_unsafe_version_directory(tmp_path: Path, bad_version: str):
    hb = tmp_path / "hb"
    hb.write_text("ok", encoding="utf-8")
    out_dir = tmp_path / "fixtures"
    out_dir.mkdir()

    def transport(method, url, body, timeout):
        if url.endswith("/api/ps"):
            return {"models": []}
        if url.endswith("/api/version"):
            return {"version": bad_version}
        raise AssertionError(f"unexpected call {url}")

    with pytest.raises(RecordError, match="unsafe Ollama version"):
        record_fixtures(
            model="qwen3:8b",
            host="http://127.0.0.1:11434",
            out_dir=out_dir,
            timeout=5.0,
            ceiling=4096,
            today="2026-10-12",
            transport=transport,
            card_mib=lambda: 1000,
            grant="g1",
            heartbeat=hb,
            now=hb.stat().st_mtime,
        )
    assert list(out_dir.iterdir()) == []
