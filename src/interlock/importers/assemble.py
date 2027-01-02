"""Build the routing table from pinned receipts.

Reads rnd, npu-buildout and aspire-si with `git show <pin>:<path>`. The pin
must be a commit in that repo. The worktree is not read. Ladder runs are in
the rnd pin. Offer rows are optional and come only from a version-1 snapshot
file. aspire-si is read at the B pin only: the 3b judge-control receipts are
a later commit, and this assembler does not import them.

When ``local_root`` is set, the #25 E1 rerun in that tree is copied in.
The receipt files stay as measured. The table copy drops embedding artifacts.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Sequence
from pathlib import Path

from interlock.importers.aspire_judges import b_rows
from interlock.importers.calibration import calibration_rows
from interlock.importers.common import ImportError_, sha256_bytes
from interlock.importers.ladder import ladder_rows
from interlock.importers.nli import nli_rows, prereg_names_intel_igpu
from interlock.importers.offers import offer_rows
from interlock.importers.pins import (
    ASPIRE_COMMIT,
    LADDER_RUNS,
    NPU_BUILDOUT_COMMIT,
    RND_COMMIT,
)
from interlock.importers.probe import probe_rows
from interlock.receipt import ReceiptError, validate_row

_CHAIN = "experiments/verifier-gold/calibration/results/2026-10-09-chain"
_TIERS = "experiments/verifier-gold/calibration/tiers.json"
_GOLD = "experiments/verifier-gold/math-ladder/ladder.jsonl"
_LADDER = "experiments/verifier-gold/math-ladder/results/2026-10-09-ladder"
_PROBES = (
    "experiments/npu-probe/results/2026-10-09-probe.json",
    "experiments/npu-probe/results/2026-10-09-mac.json",
    "experiments/npu-probe/results/2026-10-09-mac-chain.json",
)
_NLI = "experiments/verifier-gold/calibration/results/2026-10-09-nli-floor.json"
_PREREG = "experiments/verifier-gold/calibration/nli-floor.md"
# B's four files at aspire-si #78. judge-control-selection.json is in the same
# tree and is not a receipt. Do not call judge_control_rows from this pin.
_AUDITOR = "docs/runs/receipts/2026-10-08-auditor"
_B_READOUT = f"{_AUDITOR}/B-readout.json"
_B_MANIFEST = f"{_AUDITOR}/B-manifest.json"
_B_VERDICTS = f"{_AUDITOR}/verdicts-error-B-mistral-small_24b.json"
_B_SELECTION = f"{_AUDITOR}/B-selection.json"
# #25's re-run only. The earlier rerun files measured a 13-token seed.
_E1_RERUN2 = (
    "receipts/e1-intel-2026-10-09-rerun2.jsonl",
    "receipts/e1-intel-2026-10-09-rerun2-b8tail.jsonl",
    "receipts/e1-intel-2026-10-09-rerun2-nomic-diag.jsonl",
)


def import_receipts(
    *,
    rnd_repo: Path | None = None,
    npu_repo: Path | None = None,
    aspire_repo: Path | None = None,
    offers_path: Path | None = None,
    remote_windows: Sequence[Path] | None = None,
    rnd_pin: str = RND_COMMIT,
    npu_pin: str = NPU_BUILDOUT_COMMIT,
    aspire_pin: str = ASPIRE_COMMIT,
    local_root: Path | None = None,
) -> tuple[list[dict], list[str]]:
    missing = [name for name, repo in (("rnd", rnd_repo), ("npu", npu_repo), ("aspire", aspire_repo)) if repo is None]
    if missing:
        raise ImportError_(f"import_receipts needs a clone for each source; not given: {', '.join(missing)}")
    rnd, npu, aspire = Path(rnd_repo), Path(npu_repo), Path(aspire_repo)  # type: ignore[arg-type]
    require_pin(rnd, rnd_pin)
    require_pin(npu, npu_pin)
    require_pin(aspire, aspire_pin)
    rows: list[dict] = []
    skipped: list[str] = []
    rows.extend(_calibration(rnd, rnd_pin))
    rows.extend(_ladder(rnd, rnd_pin))
    if _PROBES:
        probe_blobs = _show_many(rnd, rnd_pin, _PROBES)
        for path in _PROBES:
            raw_probe = probe_blobs[path]
            assert raw_probe is not None  # noqa: S101
            document = _json(raw_probe)
            probe, skipped_here = probe_rows(
                document,
                source_path=path,
                commit_sha=rnd_pin,
                file_date="2026-10-09",
            )
            rows.extend(probe)
            skipped.extend(skipped_here)
    rows.extend(_nli(npu, npu_pin))
    rows.extend(_aspire_b(aspire, aspire_pin))
    if offers_path is not None:
        content = offers_path.read_bytes()
        rows.extend(offer_rows(_json(content), source_path=_offer_source(offers_path), content=content))
    if remote_windows:
        from interlock.importers.remote import import_remote_window

        for window_path in remote_windows:
            wpath = Path(window_path)
            content = wpath.read_bytes()
            rows.extend(import_remote_window(content, source_path=_offer_source(wpath)))
    if local_root is not None:
        rows.extend(e1_rerun2_rows(Path(local_root)))
    _unique(rows)
    rows.sort(key=lambda row: row["id"])
    return rows, skipped


def e1_rerun2_rows(root: Path) -> list[dict]:
    """Table copies of the #25 rerun.

    The receipt files are not rewritten and parity is not recomputed.
    A pass or a miss keeps its timing, without artifacts. ``device_lost``
    and ``hang`` land as untimed capability rows. Anything else is refused.
    """

    rows: list[dict] = []
    for rel in _E1_RERUN2:
        path = root / rel
        if not path.is_file():
            raise ImportError_(f"missing local receipt {rel}")
        for row in _jsonl(path.read_bytes()):
            rows.append(_e1_table_copy(row))
    return rows


def _e1_table_copy(row: dict) -> dict:
    from interlock.harness.receipts import for_table

    outcome = row.get("outcome")
    try:
        if outcome in ("device_lost", "hang"):
            return for_table(row)
        if row.get("parity_valid") not in (True, False):
            raise ImportError_(
                f"{row.get('id', '?')}: an E1 row must be parity-stamped or an untimed capability row"
            )
        copied = dict(row)
        copied.pop("artifacts", None)
        validate_row(copied)
    except ReceiptError as exc:
        raise ImportError_(str(exc)) from exc
    return copied


def _offer_source(path: Path) -> str:
    """A receipt path that can be committed. A home directory is never one."""

    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.name


def require_pin(repo: Path, pin: str) -> None:
    try:
        kind = _git(repo, "cat-file", "-t", pin).decode("utf-8").strip()
    except ImportError_ as exc:
        raise ImportError_(f"REFUSED: {repo.as_posix()} does not hold the pinned commit {pin}: {exc}") from exc
    if kind != "commit":
        raise ImportError_(f"{pin} in {repo.as_posix()} is {kind}, not a commit")


def show(repo: Path, pin: str, path: str) -> bytes:
    try:
        return _git(repo, "show", f"{pin}:{path}")
    except subprocess.CalledProcessError as exc:
        raise ImportError_(f"missing {pin[:12]}:{path}") from exc


def _parse_batch_stream(
    raw: bytes, pin: str, paths: Sequence[str], *, allow_missing: bool
) -> dict[str, bytes | None]:
    out: dict[str, bytes | None] = {}
    pos = 0
    total = len(raw)
    for path in paths:
        nl = raw.find(b"\n", pos)
        if nl < 0:
            raise ImportError_(f"truncated git cat-file --batch output for {pin[:12]}:{path}")
        header = raw[pos:nl].decode("utf-8", errors="replace")
        pos = nl + 1
        if header.endswith(" missing"):
            if allow_missing:
                out[path] = None
                continue
            raise ImportError_(f"missing {pin[:12]}:{path}")
        parts = header.rsplit(" ", 2)
        if len(parts) != 3 or parts[1] != "blob" or not parts[2].isdigit():
            raise ImportError_(f"unexpected git object for {pin[:12]}:{path}: {header}")
        size = int(parts[2])
        end = pos + size
        if end > total:
            raise ImportError_(f"truncated git blob for {pin[:12]}:{path}")
        out[path] = raw[pos:end]
        pos = end + 1 if end < total and raw[end : end + 1] == b"\n" else end
    return out


def _show_many(
    repo: Path, pin: str, paths: Sequence[str], *, allow_missing: bool = False
) -> dict[str, bytes | None]:
    """Read multiple pinned blobs from ``repo`` in a single ``git cat-file --batch`` call."""

    if not paths:
        return {}
    unique = list(dict.fromkeys(paths))
    queries = "".join(f"{pin}:{path}\n" for path in unique).encode("utf-8")
    try:
        completed = subprocess.run(
            ["git", "-C", str(repo), "cat-file", "--batch"],
            input=queries,
            capture_output=True,
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.decode("utf-8", errors="replace").strip()
        raise ImportError_(detail or f"git cat-file --batch failed in {repo.as_posix()}") from exc
    return _parse_batch_stream(completed.stdout, pin, unique, allow_missing=allow_missing)


def _calibration(rnd: Path, pin: str) -> list[dict]:
    listing = _git(rnd, "ls-tree", "--name-only", pin, f"{_CHAIN}/").decode("utf-8")
    runs = sorted(
        line.rstrip("/")
        for line in listing.splitlines()
        if line.rstrip("/").rsplit("/", 1)[-1].startswith("cal-")
    )
    if len(runs) != 12:
        raise ImportError_(f"expected 12 calibration runs at the pin, found {len(runs)}")
    wanted = [_TIERS]
    for run in runs:
        wanted.extend((f"{run}/manifest.json", f"{run}/metrics.json", f"{run}/verdicts.jsonl"))
    blobs = _show_many(rnd, pin, wanted)
    tiers_raw = blobs[_TIERS]
    assert tiers_raw is not None  # noqa: S101
    tiers = _json(tiers_raw)
    rows: list[dict] = []
    for run in runs:
        manifest_raw = blobs[f"{run}/manifest.json"]
        metrics_raw = blobs[f"{run}/metrics.json"]
        verdicts_raw = blobs[f"{run}/verdicts.jsonl"]
        assert manifest_raw is not None and metrics_raw is not None and verdicts_raw is not None  # noqa: S101
        rows.extend(
            calibration_rows(
                _json(manifest_raw),
                _json(metrics_raw),
                _jsonl(verdicts_raw),
                tiers,
                source_dir=run,
                commit_sha=pin,
            )
        )
    return rows


def _ladder(rnd: Path, pin: str) -> list[dict]:
    wanted = [_GOLD]
    for name in LADDER_RUNS:
        base = f"{_LADDER}/{name}"
        wanted.extend((f"{base}/manifest.json", f"{base}/verdicts.jsonl"))
    blobs = _show_many(rnd, pin, wanted, allow_missing=True)
    gold_bytes = blobs[_GOLD]
    if gold_bytes is None:
        raise ImportError_(f"missing {pin[:12]}:{_GOLD}")
    gold_sha256 = sha256_bytes(gold_bytes)
    gold_lines = _jsonl(gold_bytes)
    rows: list[dict] = []
    for name in LADDER_RUNS:
        base = f"{_LADDER}/{name}"
        manifest_bytes = blobs[f"{base}/manifest.json"]
        verdict_bytes = blobs[f"{base}/verdicts.jsonl"]
        if manifest_bytes is None or verdict_bytes is None:
            raise ImportError_(f"missing ladder run {base}")
        manifest = _json(manifest_bytes)
        _check_gold(manifest, gold_bytes, name, gold_sha256=gold_sha256)
        rows.extend(
            ladder_rows(
                gold_lines,
                manifest,
                _jsonl(verdict_bytes),
                source_dir=base,
                gold_bytes=gold_bytes,
                verdict_bytes=verdict_bytes,
                commit_sha=pin,
                gold_sha256=gold_sha256,
            )
        )
    return rows


def _check_gold(manifest: dict, gold_bytes: bytes, name: str, *, gold_sha256: str | None = None) -> None:
    wanted = [item["sha256"] for item in manifest.get("gold", []) if item.get("file") == "ladder.jsonl"]
    digest = gold_sha256 if gold_sha256 is not None else sha256_bytes(gold_bytes)
    if wanted != [digest]:
        raise ImportError_(f"{name} gold sha does not match ladder.jsonl at the rnd pin")


def _aspire_b(repo: Path, pin: str) -> list[dict]:
    blobs = _show_many(repo, pin, (_B_READOUT, _B_MANIFEST, _B_VERDICTS, _B_SELECTION))
    readout = blobs[_B_READOUT]
    manifest = blobs[_B_MANIFEST]
    verdicts = blobs[_B_VERDICTS]
    selection = blobs[_B_SELECTION]
    assert readout is not None and manifest is not None and verdicts is not None and selection is not None  # noqa: S101
    return b_rows(
        readout=readout,
        manifest=manifest,
        verdicts=verdicts,
        selection=selection,
        source_dir=_AUDITOR,
        date=_written_date(selection),
        commit_sha=pin,
    )


def _written_date(selection: bytes) -> str:
    written = _json(selection).get("written")
    if not isinstance(written, str) or len(written) < 10:
        raise ImportError_("B's selection has no written date")
    parts = written[:10].split("-")
    if len(parts) != 3:
        raise ImportError_("B's selection has no written date")
    year, month, day = parts
    dated = (
        len(year) == 4
        and len(month) == 2
        and len(day) == 2
        and year.isdigit()
        and month.isdigit()
        and day.isdigit()
    )
    if not dated:
        raise ImportError_("B's selection has no written date")
    return written[:10]


def _nli(npu: Path, pin: str) -> list[dict]:
    blobs = _show_many(npu, pin, (_PREREG, _NLI))
    prereg_raw = blobs[_PREREG]
    nli_raw = blobs[_NLI]
    assert prereg_raw is not None and nli_raw is not None  # noqa: S101
    prereg = prereg_raw.decode("utf-8")
    document = _json(nli_raw)
    return nli_rows(
        document,
        source_path=_NLI,
        commit_sha=pin,
        prereg_says_intel_igpu=prereg_names_intel_igpu(prereg),
    )


def _unique(rows: list[dict]) -> None:
    seen: set[str] = set()
    for row in rows:
        if row["id"] in seen:
            raise ImportError_(f"duplicate row id {row['id']}")
        seen.add(row["id"])


def _git(repo: Path, *args: str) -> bytes:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo), *args],
            stderr=subprocess.PIPE,
        )
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.decode("utf-8", errors="replace").strip()
        raise ImportError_(detail or f"git {' '.join(args)} failed in {repo.as_posix()}") from exc


def _json(data: bytes) -> dict:
    return json.loads(data.decode("utf-8"))


def _jsonl(data: bytes) -> list[dict]:
    rows = []
    for line in data.decode("utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows
