"""The dirty-checkout guard for ``interlock run`` (issue #73).

Every test builds a real temporary git repository with ``git init`` in a
subprocess and drives the guard against it. No device, adapter, or server is
touched: the run path uses fake adapters, exactly like ``test_run_path.py``.

Coverage of the sub-behaviors:

- (a) a modification to a tracked path (``src/``, ``experiments/``,
  ``pyproject.toml``, ``uv.lock``) refuses, and the message names the files;
- (b) untracked files, and any change outside those paths, are not dirty;
- (c) the run records HEAD and ``tree_clean`` on the marker and on every row;
- (d) ``--allow-dirty`` runs while dirty and records that it was used
  (``tree_clean`` false, ``allow_dirty`` true);
- (e) ``interlock check`` refuses any run record with ``tree_clean`` false;
- (f) a warning (never a refusal) when ``origin/main`` is ahead of HEAD.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import yaml

from interlock.adapters.base import StepResult
from interlock.cli import main
from interlock.harness.marker import marker_path
from interlock.harness.runner import run_spec
from interlock.harness.tree_guard import (
    TRACKED_PATHS,
    TreeGuardError,
    guard_run_tree,
    origin_main_ahead,
    origin_main_ahead_warning,
    read_tree_state,
    tree_clean_of,
)
from interlock.receipt import check_tree, load_jsonl

# --- fixtures: a real temporary repo, committed clean ------------------------


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", repo.as_posix(), *args], check=True, capture_output=True)


def _init(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init")
    _git(repo, "config", "user.email", "dev@example.com")
    _git(repo, "config", "user.name", "dev")
    _git(repo, "config", "core.autocrlf", "false")


def _commit_all(repo: Path, message: str = "fixture") -> None:
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", message)


def _arm(arm_id: str, device: str) -> dict:
    return {
        "id": arm_id,
        "task": "generate",
        "prompt": "The switchyard counts the same cars on every pass.",
        "device": device,
        "engine": "fake",
        "model": "qwen3:8b",
        "revision_or_digest": "abc",
        "quant": "unrecorded",
        "licence": "unrecorded",
        "engine_version": "0.35.1",
        "thinking_level": "off",
        "num_predict": 8,
        "num_ctx": None,
        "batch": None,
        "static_shape": None,
        "precision": None,
    }


def _spec(arms: list[dict]) -> dict:
    return {
        "id": "T",
        "procedure": "interleaved",
        "question": "Does the run refuse a dirty tree?",
        "decision": "A test verdict.",
        "needs": {"grant": False, "npu_session": False, "cpu_window": False},
        "stop_rules": ["a failed step stops the sequence"],
        "dataset": {"name": "fixture"},
        "metrics": ["latency_ms"],
        "warmups": 0,
        "repeats": 2,
        "band": 0.1,
        "compile_cache": "reuse",
        "rest_s": 900,
        "arms": arms,
    }


def _repo(tmp_path: Path, *, with_table: bool = False) -> tuple[Path, Path]:
    """A committed repo with a src/ file, a pyproject.toml, and a committed spec."""

    repo = tmp_path / "repo"
    _init(repo)
    (repo / "src").mkdir()
    (repo / "src" / "code.py").write_text("print('x')\n", encoding="utf-8", newline="\n")
    (repo / "pyproject.toml").write_text("[project]\nname='t'\n", encoding="utf-8", newline="\n")
    (repo / "uv.lock").write_text("version = 1\n", encoding="utf-8", newline="\n")
    if with_table:
        (repo / "table").mkdir()
        (repo / "table" / "routing.jsonl").write_text("", encoding="utf-8", newline="\n")
    spec_path = repo / "experiments" / "t" / "spec.yaml"
    spec_path.parent.mkdir(parents=True)
    spec_path.write_text(yaml.safe_dump(_spec([_arm("A", "CPU")]), sort_keys=False), encoding="utf-8", newline="\n")
    _commit_all(repo)
    return repo, spec_path


class Fake:
    """A run/unload adapter; three samples feed one cold and two repeats."""

    def __init__(self) -> None:
        self.samples = [StepResult(ok=True, latency_ms=10), StepResult(ok=True, latency_ms=11),
                        StepResult(ok=True, latency_ms=12)]
        self.calls: list[str] = []
        self.unloaded: list[tuple] = []

    def run(self, request):
        self.calls.append(request.step_id)
        return self.samples.pop(0)

    def unload(self, model, device=None):
        self.unloaded.append((model, device))


def _run(repo: Path, spec_path: Path, *, run_id: str, allow_dirty: bool = False, on_warning=None):
    return run_spec(
        spec_path,
        root=repo,
        adapters={"fake": Fake()},
        date="2026-10-10",
        run_id=run_id,
        allow_dirty=allow_dirty,
        on_warning=on_warning,
    )


# --- (a) a dirty tracked path refuses and names the files --------------------


@pytest.mark.parametrize(
    "path, text",
    [
        ("src/code.py", "print('x')\nchanged\n"),
        ("pyproject.toml", "[project]\nname='t'\nchanged=1\n"),
        ("uv.lock", "version = 1\n# changed\n"),
    ],
)
def test_a_modified_tracked_path_refuses(tmp_path: Path, path: str, text):
    repo, spec_path = _repo(tmp_path)
    (repo / path).write_text(text, encoding="utf-8", newline="\n")
    fake = Fake()
    with pytest.raises(TreeGuardError) as excinfo:
        run_spec(spec_path, root=repo, adapters={"fake": fake}, date="2026-10-10", run_id="r", allow_dirty=False)
    assert path in str(excinfo.value)  # the dirty file is named
    assert fake.calls == []  # refused before any adapter call


def test_a_dirty_tree_refusal_names_every_dirty_file(tmp_path: Path):
    repo, spec_path = _repo(tmp_path)
    (repo / "src" / "code.py").write_text("print('x')\nY\n", encoding="utf-8", newline="\n")
    (repo / "pyproject.toml").write_text("[project]\nname='t'\nZ=1\n", encoding="utf-8", newline="\n")
    fake = Fake()
    with pytest.raises(TreeGuardError) as excinfo:
        run_spec(spec_path, root=repo, adapters={"fake": fake}, date="2026-10-10", run_id="r")
    message = str(excinfo.value)
    assert "src/code.py" in message and "pyproject.toml" in message
    assert "--allow-dirty" in message
    assert fake.calls == []
    # No receipt and no marker for a run refused before it started.
    assert not (repo / "receipts" / "r.jsonl").exists()
    assert not marker_path(repo, "r").exists()


def test_a_staged_tracked_change_is_dirty(tmp_path: Path):
    repo, spec_path = _repo(tmp_path)
    (repo / "src" / "code.py").write_text("print('x')\nstaged\n", encoding="utf-8", newline="\n")
    _git(repo, "add", "src/code.py")  # staged, not committed
    state = read_tree_state(repo)
    assert state["tree_clean"] is False
    assert state["dirty_files"] == ["src/code.py"]


def test_a_deleted_tracked_file_is_dirty(tmp_path: Path):
    repo, spec_path = _repo(tmp_path)
    (repo / "uv.lock").unlink()
    state = read_tree_state(repo)
    assert state["tree_clean"] is False
    assert "uv.lock" in state["dirty_files"]


# --- (b) untracked and out-of-scope changes are not dirty --------------------


def test_b_untracked_files_are_not_dirty(tmp_path: Path):
    repo, spec_path = _repo(tmp_path)
    (repo / "src" / "scratch.py").write_text("temp\n", encoding="utf-8", newline="\n")  # untracked, in scope
    (repo / "experiments" / "t" / "notes.txt").write_text("n\n", encoding="utf-8", newline="\n")  # untracked, in scope
    state = read_tree_state(repo)
    assert state["tree_clean"] is True
    assert state["dirty_files"] == []
    # The run proceeds and records a clean tree.
    rows = _run(repo, spec_path, run_id="ok")
    assert rows[0]["settings"]["tree_clean"] is True


def test_b_changes_outside_the_tracked_paths_are_not_dirty(tmp_path: Path):
    repo, spec_path = _repo(tmp_path)
    (repo / "README.md").write_text("# readme\n", encoding="utf-8", newline="\n")
    _commit_all(repo, "add readme")
    (repo / "README.md").write_text("# readme changed\n", encoding="utf-8", newline="\n")  # tracked, OUT of scope
    (repo / "docs").mkdir()
    (repo / "docs" / "x.md").write_text("doc\n", encoding="utf-8", newline="\n")  # untracked, out of scope
    state = read_tree_state(repo)
    assert state["tree_clean"] is True, state
    rows = _run(repo, spec_path, run_id="ok")
    assert rows[0]["settings"]["tree_clean"] is True


def test_b_tracked_paths_is_the_documented_set():
    assert TRACKED_PATHS == ("src", "experiments", "pyproject.toml", "uv.lock")


# --- (c) the run records HEAD and tree_clean ---------------------------------


def test_c_a_clean_run_records_head_and_tree_clean(tmp_path: Path):
    repo, spec_path = _repo(tmp_path)
    head = subprocess.run(
        ["git", "-C", repo.as_posix(), "rev-parse", "HEAD"], check=True, capture_output=True
    ).stdout.decode().strip()
    rows = _run(repo, spec_path, run_id="clean")
    assert len(rows) == 1
    settings = rows[0]["settings"]
    assert settings["head_commit"] == head
    assert settings["tree_clean"] is True
    # The marker (the run record) carries the same, plus allow_dirty false.
    marker = json.loads(marker_path(repo, "clean").read_text(encoding="utf-8"))
    assert marker["head_commit"] == head
    assert marker["tree_clean"] is True
    assert marker["allow_dirty"] is False
    # A clean run's receipt passes check.
    assert check_tree(repo) == []


def test_c_the_persisted_receipt_carries_the_fields(tmp_path: Path):
    repo, spec_path = _repo(tmp_path)
    _run(repo, spec_path, run_id="persisted")
    rows = load_jsonl(repo / "receipts" / "persisted.jsonl")
    assert rows and rows[0]["settings"]["tree_clean"] is True
    assert len(rows[0]["settings"]["head_commit"]) == 40


# --- (d) --allow-dirty runs and records that it was used ---------------------


def test_d_allow_dirty_runs_and_records_it(tmp_path: Path):
    repo, spec_path = _repo(tmp_path)
    (repo / "src" / "code.py").write_text("print('x')\ndirty\n", encoding="utf-8", newline="\n")
    rows = _run(repo, spec_path, run_id="ad", allow_dirty=True)
    assert len(rows) == 1
    assert rows[0]["settings"]["tree_clean"] is False
    marker = json.loads(marker_path(repo, "ad").read_text(encoding="utf-8"))
    assert marker["allow_dirty"] is True
    assert marker["tree_clean"] is False
    assert len(marker["head_commit"]) == 40


def test_d_guard_run_tree_returns_the_run_record_fields(tmp_path: Path):
    repo, spec_path = _repo(tmp_path)
    # Clean: a record with tree_clean true and allow_dirty false.
    clean = guard_run_tree(repo, allow_dirty=False)
    assert clean["tree_clean"] is True and clean["allow_dirty"] is False and len(clean["head_commit"]) == 40
    # Dirty + allow_dirty: a record that says both.
    (repo / "pyproject.toml").write_text("[project]\nname='t'\nx=1\n", encoding="utf-8", newline="\n")
    dirty = guard_run_tree(repo, allow_dirty=True)
    assert dirty["tree_clean"] is False and dirty["allow_dirty"] is True
    # Dirty + not allowed: refuses.
    with pytest.raises(TreeGuardError):
        guard_run_tree(repo, allow_dirty=False)


# --- (e) check refuses any run record with tree_clean false ------------------


def test_e_check_refuses_a_dirty_run_receipt(tmp_path: Path):
    repo, spec_path = _repo(tmp_path)
    (repo / "pyproject.toml").write_text("[project]\nname='t'\ndirty=1\n", encoding="utf-8", newline="\n")
    _run(repo, spec_path, run_id="dirtyrun", allow_dirty=True)
    problems = check_tree(repo)
    assert problems, "check should refuse a dirty run record"
    assert any("tree_clean is false" in p for p in problems)
    assert any("dirtyrun.jsonl" in p for p in problems)
    # The CLI check exits non-zero and prints the problem.
    assert main(["check", "--root", str(repo)]) == 1


def test_e_a_dirty_row_never_enters_the_routing_table(tmp_path: Path):
    repo, spec_path = _repo(tmp_path, with_table=True)  # the empty table is committed by _repo, tree clean
    (repo / "src" / "code.py").write_text("print('x')\ndirty\n", encoding="utf-8", newline="\n")
    _run(repo, spec_path, run_id="adt", allow_dirty=True)
    table = (repo / "table" / "routing.jsonl").read_text(encoding="utf-8")
    assert "adt" not in table  # route never sees a dirty measurement
    # check still refuses it via the run-record scan.
    assert any("tree_clean is false" in p for p in check_tree(repo))


def test_e_check_refuses_a_dirty_row_written_directly_to_the_table(tmp_path: Path):
    # A row carrying tree_clean false in the table itself (however it got there) is refused by check.
    from tests.support import row as make_row

    repo = tmp_path / "repo"
    (repo / "table").mkdir(parents=True)
    dirty = make_row()
    dirty["settings"]["tree_clean"] = False
    (repo / "table" / "routing.jsonl").write_text(json.dumps(dirty) + "\n", encoding="utf-8", newline="\n")
    problems = check_tree(repo)
    assert any("tree_clean is false" in p for p in problems), problems


def test_e_a_clean_run_record_passes_check(tmp_path: Path):
    repo, spec_path = _repo(tmp_path)
    _run(repo, spec_path, run_id="cleanrun")
    assert check_tree(repo) == []


def test_e_a_malformed_run_receipt_is_not_a_tree_clean_problem(tmp_path: Path):
    # The tree_clean pass reads only run receipts that parse; a partial or non-JSON .jsonl (a half-written
    # file, or a leftover temp) is not schema-validated by check and must not become a new failure.
    repo = tmp_path / "repo"
    (repo / "receipts").mkdir(parents=True)
    (repo / "receipts" / "partial.jsonl").write_text("not json at all\n", encoding="utf-8", newline="\n")
    assert check_tree(repo) == []


# --- (f) origin/main ahead of HEAD warns, never refuses ----------------------


def _make_origin_ahead(repo: Path, by: int = 1) -> None:
    """Point refs/remotes/origin/main ``by`` commits ahead of HEAD, with no push."""

    for index in range(by):
        _git(repo, "commit", "--allow-empty", "-m", f"ahead-{index}")
    _git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    _git(repo, "reset", "--hard", f"HEAD~{by}")


def test_f_origin_main_ahead_warns_but_runs(tmp_path: Path):
    repo, spec_path = _repo(tmp_path)
    _make_origin_ahead(repo, by=2)
    assert origin_main_ahead(repo) == 2
    warnings: list[str] = []
    rows = _run(repo, spec_path, run_id="ahead", on_warning=warnings.append)
    assert len(rows) == 1  # the run proceeds: a warning, not a refusal
    assert len(warnings) == 1
    assert "origin/main is 2 commits ahead of HEAD" in warnings[0]


def test_f_no_origin_main_ref_is_silent(tmp_path: Path):
    repo, spec_path = _repo(tmp_path)
    assert origin_main_ahead(repo) is None
    assert origin_main_ahead_warning(repo) is None
    warnings: list[str] = []
    _run(repo, spec_path, run_id="noorigin", on_warning=warnings.append)
    assert warnings == []


def test_f_origin_main_not_ahead_is_silent(tmp_path: Path):
    repo, spec_path = _repo(tmp_path)
    _git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")  # equal to HEAD
    assert origin_main_ahead(repo) == 0
    assert origin_main_ahead_warning(repo) is None


def test_f_the_warning_is_printed_to_stderr_without_a_handler(tmp_path: Path, capsys):
    repo, spec_path = _repo(tmp_path)
    _make_origin_ahead(repo, by=1)
    _run(repo, spec_path, run_id="stderr")  # no on_warning: falls back to stderr
    err = capsys.readouterr().err
    assert "origin/main is 1 commit ahead of HEAD" in err


# --- the read helpers --------------------------------------------------------


def test_read_tree_state_refuses_a_non_sha_head(tmp_path: Path, monkeypatch):
    repo, _ = _repo(tmp_path)
    import interlock.harness.tree_guard as tg

    monkeypatch.setattr(tg, "_git", lambda repo, *args: "not-a-sha" if args[0] == "rev-parse" else "")
    with pytest.raises(TreeGuardError, match="40-hex"):
        read_tree_state(repo)


def test_tree_clean_of_reads_both_shapes():
    assert tree_clean_of({"settings": {"tree_clean": False}}) is False
    assert tree_clean_of({"settings": {"tree_clean": True}}) is True
    assert tree_clean_of({"tree_clean": False}) is False  # the marker shape
    assert tree_clean_of({"settings": {}}) is None
    assert tree_clean_of({}) is None
    assert tree_clean_of("not a dict") is None


def test_a_rename_in_scope_reports_the_new_path(tmp_path: Path):
    repo, _ = _repo(tmp_path)
    _git(repo, "mv", "src/code.py", "src/renamed.py")
    state = read_tree_state(repo)
    assert state["tree_clean"] is False
    assert "src/renamed.py" in state["dirty_files"]
