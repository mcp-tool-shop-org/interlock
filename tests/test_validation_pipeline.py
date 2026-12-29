"""Tests for INTERLOCK-07 single-pass validation, pre-filtering, and family caching."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from interlock import families, receipt
from interlock.cli import main
from interlock.receipt import ReceiptError, _reject_home_paths, check_tree_with_count, validate_row
from tests.support import row as make_row


def test_run_records_clean_prefilters_before_json_loads(tmp_path: Path, monkeypatch):
    receipts = tmp_path / "receipts"
    receipts.mkdir()
    lines = [json.dumps({"id": f"clean-{i}", "settings": {"batch": 1}}) for i in range(10)]
    lines.append("{malformed json with tree_clean inside")
    lines.append(json.dumps({"id": "dirty-1", "settings": {"tree_clean": False}}))
    (receipts / "run.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    real_loads = json.loads
    parse_calls = 0

    def counting_loads(text, *args, **kwargs):
        nonlocal parse_calls
        parse_calls += 1
        return real_loads(text, *args, **kwargs)

    monkeypatch.setattr(receipt.json, "loads", counting_loads)
    problems = receipt._check_run_records_clean(tmp_path)
    assert parse_calls == 2
    assert len(problems) == 1
    assert "dirty-1" in problems[0] and "tree_clean is false" in problems[0]


def test_validate_row_calls_remote_device_check_once_and_preserves_precedence(monkeypatch):
    real_check = receipt._check_remote_device
    calls: list[str] = []

    def spy(row, *, check_accounts=True):
        calls.append(str(row.get("id")))
        return real_check(row, check_accounts=check_accounts)

    monkeypatch.setattr(receipt, "_check_remote_device", spy)

    # Local rig row: called once.
    validate_row(make_row(id="rig-1"))
    assert calls == ["rig-1"]

    # Remote colab row: called once (pre-schema only, not repeated post-schema).
    calls.clear()
    remote = make_row(
        id="remote-1",
        task="generate",
        engine={"name": "ollama", "version": "0.35.1"},
        device="colab:L4",
        remote_device={
            "provider": "colab",
            "card": "L4",
            "vram_mib": 23034,
            "driver_version": "550.54.15",
            "cuda_version": "12.4",
            "pool": "us-central1-a",
        },
        provenance={"experiment_spec": "experiments/c2-generate/spec.yaml", "run_id": "w1"},
    )
    validate_row(remote)
    assert calls == ["remote-1"]

    # Pre-schema precedence: unhashed account inside non-integer vram_mib raises unhashed account error, not schema.
    calls.clear()
    bad_remote = dict(remote)
    bad_remote["remote_device"] = {**remote["remote_device"], "vram_mib": "user:alice"}
    with pytest.raises(ReceiptError, match="unhashed account id"):
        validate_row(bad_remote)
    assert calls == ["remote-1"]


def test_iterative_scan_handles_large_numeric_vectors_and_non_string_account_keys():
    big = make_row(
        id="big-vec",
        artifacts={"slots": [{"phase": "repeat", "latency_ms": 1.0, "output": [0.125] * 2048}]},
    )
    validate_row(big)

    # Non-string value under _ACCOUNT_KEY is still rejected.
    bad_account = make_row(settings={**make_row()["settings"], "account_id": 12345})
    with pytest.raises(ReceiptError, match="unhashed account id"):
        validate_row(bad_account)

    # Direct _reject_home_paths caller remains backward-compatible.
    _reject_home_paths({"nested": [1, 2.5, True, None, {"ok": "hello"}]}, "$.settings")
    with pytest.raises(ReceiptError, match="home-directory"):
        _reject_home_paths({"nested": [1, None, {"p": "/" + "home/" + "alice/f"}]}, "$.settings")


def test_load_families_caches_by_path_and_stat_metadata(tmp_path: Path, monkeypatch):
    table_file = tmp_path / "model-families.json"
    table_file.write_text(json.dumps({"m1:1b": "fam-a"}), encoding="utf-8")
    monkeypatch.setattr(families, "_FAMILIES_SOURCE_PATH", table_file)
    monkeypatch.setattr(families.resources, "files", lambda _pkg: tmp_path / "no-packaged")
    monkeypatch.setattr(families, "_FAMILIES_CACHE", None)

    real_loads = json.loads
    parse_calls = 0

    def counting_loads(text, *args, **kwargs):
        nonlocal parse_calls
        parse_calls += 1
        return real_loads(text, *args, **kwargs)

    monkeypatch.setattr(families.json, "loads", counting_loads)

    first = families.load_families()
    assert first == {"m1:1b": "fam-a"}
    assert families.family_of("m1:1b") == "fam-a"
    assert families.load_families() == {"m1:1b": "fam-a"}
    assert parse_calls == 1

    # Mutating returned dict does not poison the cache.
    first["m1:1b"] = "tampered"
    assert families.family_of("m1:1b") == "fam-a"
    assert parse_calls == 1

    # Updating the file (size changes) invalidates the cache.
    table_file.write_text(json.dumps({"m1:1b": "fam-a", "m2:2b": "fam-b"}), encoding="utf-8")
    assert families.family_of("m2:2b") == "fam-b"
    assert parse_calls == 2


def test_cmd_check_loads_routing_table_in_a_single_pass(tmp_path: Path, monkeypatch, capsys):
    repo = tmp_path / "repo"
    (repo / "table").mkdir(parents=True)
    (repo / "table" / "routing.jsonl").write_text(
        json.dumps(make_row(id="r/1")) + "\n" + json.dumps(make_row(id="r/2")) + "\n",
        encoding="utf-8",
    )

    real_load_jsonl = receipt.load_jsonl
    loaded_paths: list[Path] = []

    def spy_load_jsonl(path: Path):
        loaded_paths.append(path)
        return real_load_jsonl(path)

    monkeypatch.setattr(receipt, "load_jsonl", spy_load_jsonl)

    rc = main(["check", "--root", str(repo)])
    assert rc == 0
    assert "2 receipt(s), ok" in capsys.readouterr().out
    assert loaded_paths == [repo.resolve() / "table" / "routing.jsonl"]

    loaded_paths.clear()
    problems, count = check_tree_with_count(repo)
    assert problems == [] and count == 2
    assert len(loaded_paths) == 1
