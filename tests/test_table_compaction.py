"""Tests for INTERLOCK-05 routing-table slot output stripping and compaction."""

from __future__ import annotations

import copy
import datetime
import json
from pathlib import Path

from interlock.harness.receipts import for_table, import_receipt, write_run
from interlock.receipt import check_tree, check_tree_with_count, load_jsonl, table_reference_slot_index
from interlock.router.policy import Request, decide
from interlock.tasks import TASKS
from tests.support import row as make_row

ROOT = Path(__file__).resolve().parents[1]


def _speed_row(
    *,
    row_id: str,
    device: str,
    batch: int | None = 1,
    static_shape: str | None = "1x128",
    slots: list[dict],
    **overrides,
) -> dict:
    settings = {
        "thinking_level": "off",
        "num_predict": None,
        "num_ctx": None,
        "batch": batch,
        "static_shape": static_shape,
        "precision": "fp16",
    }
    base = make_row(
        id=row_id,
        device=device,
        quality=[],
        settings=settings,
        provenance={"experiment_spec": "experiments/e2/spec.yaml", "run_id": "r1"},
        artifacts={"slots": slots},
    )
    base.update(overrides)
    return base


def test_for_table_keeps_only_first_repeat_vector_on_cpu_batch1_speed_rows():
    slots = [
        {"phase": "cold", "latency_ms": 20.0, "throughput": 50.0, "output": [0.1, 0.2]},
        {"phase": "warmup", "latency_ms": 10.0, "throughput": 100.0, "output": [0.3, 0.4]},
        {"phase": "repeat", "latency_ms": 9.0, "throughput": 111.0, "ttft_ms": 1.5, "output": [1.0, 0.0]},
        {"phase": "repeat", "latency_ms": 9.2, "throughput": 108.0, "ttft_ms": 1.6, "output": [1.0, 0.0]},
    ]
    cpu = _speed_row(row_id="E2/cpu-b1/r1", device="CPU", batch=1, static_shape="1x128", slots=slots)
    original = copy.deepcopy(cpu)

    projected = for_table(cpu)
    # Input row is never mutated.
    assert cpu == original
    p_slots = projected["artifacts"]["slots"]
    assert len(p_slots) == 4
    assert "output" not in p_slots[0]
    assert "output" not in p_slots[1]
    assert p_slots[2]["output"] == [1.0, 0.0]
    assert p_slots[2]["latency_ms"] == 9.0
    assert p_slots[2]["throughput"] == 111.0
    assert p_slots[2]["ttft_ms"] == 1.5
    assert "output" not in p_slots[3]
    assert p_slots[3]["latency_ms"] == 9.2


def test_for_table_strips_all_outputs_from_non_reference_rows():
    vec_slots = [
        {"phase": "cold", "latency_ms": 15.0, "output": [1.0, 0.0]},
        {"phase": "repeat", "latency_ms": 5.0, "throughput": 200.0, "output": [1.0, 0.0]},
    ]
    str_slots = [
        {"phase": "repeat", "latency_ms": 100.0, "throughput": 50.0, "output": "generated text"},
    ]
    cases = [
        _speed_row(row_id="E2/npu-b1/r1", device="NPU", batch=1, static_shape="1x128", slots=vec_slots),
        _speed_row(row_id="E2/igpu-b1/r1", device="iGPU", batch=1, static_shape="1x128", slots=vec_slots),
        _speed_row(row_id="E2/cpu-b8/r1", device="CPU", batch=8, static_shape="8x128", slots=vec_slots),
        _speed_row(row_id="E3/cpu-gen/r1", device="CPU", batch=1, static_shape=None, task="generate", slots=str_slots),
        _speed_row(
            row_id="E2/cpu-bad-parity/r1",
            device="CPU",
            batch=1,
            static_shape="1x128",
            slots=vec_slots,
            parity_valid=False,
        ),
        _speed_row(
            row_id="E2/cpu-desc/r1",
            device="CPU",
            batch=1,
            static_shape="1x128",
            slots=vec_slots,
            descriptive=True,
        ),
    ]
    for candidate in cases:
        projected = for_table(candidate)
        assert all("output" not in slot for slot in projected["artifacts"]["slots"]), candidate["id"]
        assert projected["artifacts"]["slots"][-1]["throughput"] == candidate["artifacts"]["slots"][-1]["throughput"]


def test_import_receipt_and_write_run_keep_raw_receipts_and_compact_table(tmp_path: Path):
    repo = tmp_path / "repo"
    (repo / "table").mkdir(parents=True)
    (repo / "receipts").mkdir(parents=True)

    cpu = _speed_row(
        row_id="E2/cpu/run-1",
        device="CPU",
        batch=1,
        static_shape="1x128",
        slots=[
            {"phase": "cold", "latency_ms": 20.0, "output": [0.5, 0.5]},
            {"phase": "repeat", "latency_ms": 10.0, "throughput": 100.0, "output": [1.0, 0.0]},
            {"phase": "repeat", "latency_ms": 11.0, "throughput": 90.0, "output": [1.0, 0.0]},
        ],
    )
    npu = _speed_row(
        row_id="E2/npu/run-1",
        device="NPU",
        batch=1,
        static_shape="1x128",
        slots=[
            {"phase": "cold", "latency_ms": 30.0, "output": [0.0, 1.0]},
            {"phase": "repeat", "latency_ms": 4.0, "throughput": 250.0, "output": [1.0, 0.0]},
        ],
    )

    write_run(repo, "run-1", [cpu, npu])

    # Receipt retains full raw slot outputs for auditing.
    persisted = {r["id"]: r for r in load_jsonl(repo / "receipts" / "run-1.jsonl")}
    assert persisted["E2/cpu/run-1"]["artifacts"]["slots"][0]["output"] == [0.5, 0.5]
    assert persisted["E2/cpu/run-1"]["artifacts"]["slots"][2]["output"] == [1.0, 0.0]
    assert persisted["E2/npu/run-1"]["artifacts"]["slots"][1]["output"] == [1.0, 0.0]

    # Table copy strips non-reference slot outputs while keeping CPU batch-1 first repeat vector.
    table = {r["id"]: r for r in load_jsonl(repo / "table" / "routing.jsonl")}
    cpu_table_slots = table["E2/cpu/run-1"]["artifacts"]["slots"]
    assert "output" not in cpu_table_slots[0]
    assert cpu_table_slots[1]["output"] == [1.0, 0.0]
    assert "output" not in cpu_table_slots[2]
    assert all("output" not in slot for slot in table["E2/npu/run-1"]["artifacts"]["slots"])
    assert check_tree(repo) == []

    # A later receipt imported via import_receipt still validates parity against the compacted CPU row.
    later = _speed_row(
        row_id="E2/igpu/run-2",
        device="iGPU",
        batch=1,
        static_shape="1x128",
        slots=[
            {"phase": "cold", "latency_ms": 12.0, "output": [0.0, 1.0]},
            {"phase": "repeat", "latency_ms": 6.0, "throughput": 160.0, "output": [0.0, 1.0]},
        ],
    )
    (repo / "receipts" / "run-2.jsonl").write_text(json.dumps(later) + "\n", encoding="utf-8")
    imported = import_receipt(repo, "run-2")
    assert imported[0]["parity_valid"] is False
    assert all("output" not in slot for slot in imported[0]["artifacts"]["slots"])
    # run-2 receipt preserves raw slot output for auditing while carrying parity_valid.
    r2_persisted = load_jsonl(repo / "receipts" / "run-2.jsonl")[0]
    assert r2_persisted["parity_valid"] is False
    assert r2_persisted["artifacts"]["slots"][1]["output"] == [0.0, 1.0]
    assert check_tree(repo) == []


def test_check_tree_rejects_non_reference_slot_outputs_in_table(tmp_path: Path):
    repo = tmp_path / "repo"
    (repo / "table").mkdir(parents=True)
    table_file = repo / "table" / "routing.jsonl"

    # Non-CPU row with slot output -> rejected.
    bad_npu = _speed_row(
        row_id="E2/npu/r1",
        device="NPU",
        batch=1,
        static_shape="1x128",
        slots=[{"phase": "repeat", "latency_ms": 5.0, "output": [1.0, 0.0]}],
    )
    table_file.write_text(json.dumps(bad_npu) + "\n", encoding="utf-8")
    problems = check_tree(repo)
    assert len(problems) == 1 and "non-reference artifacts.slots[0].output" in problems[0]

    # CPU batch-1 row with output on cold slot or second repeat -> rejected.
    bad_cpu = _speed_row(
        row_id="E2/cpu/r1",
        device="CPU",
        batch=1,
        static_shape="1x128",
        slots=[
            {"phase": "repeat", "latency_ms": 5.0, "output": [1.0, 0.0]},
            {"phase": "repeat", "latency_ms": 5.1, "output": [1.0, 0.0]},
        ],
    )
    table_file.write_text(json.dumps(bad_cpu) + "\n", encoding="utf-8")
    problems = check_tree(repo)
    assert len(problems) == 1 and "non-reference artifacts.slots[1].output" in problems[0]

    # Compacted CPU batch-1 row -> accepted.
    table_file.write_text(json.dumps(for_table(bad_cpu)) + "\n", encoding="utf-8")
    problems, count = check_tree_with_count(repo)
    assert problems == [] and count == 1


def test_committed_routing_table_is_compacted_and_valid():
    table_path = ROOT / "table" / "routing.jsonl"
    assert table_path.stat().st_size < 2_000_000
    rows = load_jsonl(table_path)
    kept = []
    for row in rows:
        keep_idx = table_reference_slot_index(row)
        slots = (row.get("artifacts") or {}).get("slots") or []
        for idx, slot in enumerate(slots):
            if isinstance(slot, dict) and "output" in slot:
                assert idx == keep_idx, f"unexpected output on {row['id']} slot {idx}"
                kept.append(row["id"])
    assert len(kept) == 3
    assert all("cpu" in row_id and "-b1/" in row_id for row_id in kept)
    # Policy still decides cleanly for every task.
    as_of = datetime.date(2026, 10, 28)
    for task in sorted(TASKS):
        outcome = decide(rows, Request(task=task, as_of=as_of))
        assert isinstance(outcome.document, dict)
    assert check_tree(ROOT) == []
