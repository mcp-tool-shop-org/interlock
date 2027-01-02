"""Scheduling, CPU burn probe, dry-run output, cache cleanup, and receipt headers for E4b."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import time
from pathlib import Path

from interlock.guards import NO_WATCHDOG, NO_WATCHDOG_NOTE
from interlock.harness.e4b_probes import (
    CLOCK_STEP_MHZ,
    PILOT_CALLS,
    E4bError,
    _flash_flag,
    _load_facts,
    _log_text,
    _public_status_line,
    _stop_burn,
    note_vram,
    round_up_mhz,
)
from interlock.harness.lifecycle import move_aside, utc_now
from interlock.harness.ollama_serve import receipt_environment
from interlock.harness.timing import percentile
from interlock.paths import guard_delete_target, safe_rmtree, validate_segment


def parse_pairs(text: str | None) -> list[str] | None:
    """Comma-separated pair ids. None means every pair in the spec."""

    if text is None:
        return None
    names = [part.strip() for part in str(text).split(",")]
    if not names or any(not name for name in names):
        raise E4bError("--pairs names at least one pair")
    return names


def resolve_pairs(spec: dict, pairs: list[str] | None) -> tuple[list[dict], list[str] | None]:
    """The pairs this run schedules, in spec order. None records no subset."""

    listed = [pair for pair in spec.get("pairs") or [] if isinstance(pair, dict)]
    if pairs is None:
        return listed, None
    if not isinstance(pairs, (list, tuple)) or not pairs:
        raise E4bError("--pairs names at least one pair")
    known = [pair.get("id") for pair in listed]
    unknown = [name for name in pairs if name not in known]
    if unknown:
        raise E4bError(f"unknown pair: {unknown[0]}")
    if len(list(pairs)) != len(set(pairs)):
        raise E4bError("a pair is named more than once")
    chosen = [pair for pair in listed if pair.get("id") in set(pairs)]
    return chosen, [pair["id"] for pair in chosen]


def schedule_e4b(spec: dict, repeats: int) -> list[dict]:
    """Cold once, then rotated A-B-A triplets. The burn probe follows the igpu-5090 triplet."""

    pairs = list(spec["pairs"])
    if repeats < 1:
        raise E4bError("E4b needs at least one repeat")
    if not pairs:
        raise E4bError("E4b needs pairs")
    seen: list[str] = []
    items: list[dict] = []
    for pair in pairs:
        for key in ("alone", "paired"):
            arm_id = pair[key]
            if arm_id not in seen:
                seen.append(arm_id)
                items.append({"kind": "cold", "arm": arm_id})
    for index in range(repeats):
        offset = index % len(pairs)
        for pair in pairs[offset:] + pairs[:offset]:
            items.append(
                {
                    "kind": "triplet",
                    "pair": pair["id"],
                    "repeat": index,
                    "alone": pair["alone"],
                    "paired": pair["paired"],
                }
            )
            if pair["id"] == "igpu-5090":
                items.append({"kind": "probe", "probe": "igpu-after-cpu-burn", "repeat": index})
    return items


def run_burn(
    *,
    target_utility: float,
    duration_s: float,
    sample_utility,
    sample_performance,
    sleep,
    start_threads,
) -> dict:
    """Busy threads matched to a utility target. No GPU work is available here.

    The threads stop when this returns, and when it raises.
    """

    try:
        threads = 0
        if target_utility < 0 or duration_s < 0:
            raise E4bError("the burn target and duration cannot be negative")
        while threads < 64:
            if sample_utility() >= target_utility:
                break
            threads += 1
            start_threads(1)
        matched = sample_utility() >= target_utility
        samples = []
        elapsed = 0.0
        while elapsed + 1e-12 < duration_s:
            samples.append(
                {"t_s": elapsed, "utility": sample_utility(), "performance": sample_performance()}
            )
            step = min(1.0, duration_s - elapsed)
            sleep(step)
            elapsed += step
        return {
            "threads": threads,
            "matched": matched,
            "duration_s": duration_s,
            "utility_target": target_utility,
            "samples": samples,
            "gpu_calls": 0,
        }
    finally:
        _stop_burn(start_threads)


def pilot_summary(ranges: list[float], full_flags: list[bool], *, step: float = CLOCK_STEP_MHZ) -> dict:
    """The 95th percentile within-call range, rounded up, and whether every decode was full."""

    if not ranges:
        raise E4bError("the pilot has no clock ranges")
    if len(full_flags) != len(ranges):
        raise E4bError("the pilot pairs each clock range with a full-length flag")
    p95 = percentile(ranges, 95)
    rounded = round_up_mhz(p95, step=step)
    return {
        "calls": len(ranges),
        "p95_clock_range_mhz": p95,
        "clock_tolerance_mhz": rounded,
        "steady_band_mhz": rounded,
        "every_decode_full_length": all(full_flags),
    }


def pilot_destination(root: Path, run_id: str) -> Path:
    """Pilot rows stay out of receipts/ and out of the table."""

    _check_run_id(run_id)
    path = (root / "pilot-e4b" / f"{run_id}.json").resolve()
    banned = {"receipts", "table"}
    if any(part.lower() in banned for part in path.parts):
        raise E4bError("pilot rows never go to receipts/ or the table")
    return path


def _prompt_line(spec: dict) -> str:
    dataset = spec.get("dataset") if isinstance(spec.get("dataset"), dict) else {}
    target = dataset.get("target_tokens") if isinstance(dataset, dict) else None
    if isinstance(target, bool) or not isinstance(target, int):
        return "prompt: counting sequence, shortest prefix at or above the token target"
    return f"prompt: counting sequence, shortest prefix at or above {target} tokens"


def dry_text(spec: dict, blob: str, *, pilot: bool, pairs: list[str] | None = None) -> str:
    """What ``interlock run --dry-run`` prints for E4b. No device is contacted."""

    measurement = spec.get("measurement") or {}
    prompt_line = _prompt_line(spec)
    if pilot:
        lines = [
            "interlock dry-run: E4b",
            f"spec blob: {blob}",
            prompt_line,
            "pilot: 5090-alone only",
            f"measured calls: {PILOT_CALLS}",
            "num_predict: 1024",
            "warm-up: 768 tokens, at least 3 s, unmeasured, steady gate off",
            "95th percentile within-call clocks.sm range, rounded up to 7.5 MHz",
            "full-length: eval_count against num_predict",
            "rows: pilot-e4b/, not receipts/, not the table",
            "11434 and 11490 not used",
            "heartbeat not read; adapters not called",
            "devices not started (--dry-run)",
        ]
        return "\n".join(lines) + "\n"
    tolerance = measurement.get("clock_tolerance_mhz")
    band = measurement.get("steady_band_mhz")
    tolerance_line = (
        "clock_tolerance_mhz null until the pilot amendment"
        if tolerance is None
        else f"clock_tolerance_mhz: {tolerance}"
    )
    band_line = (
        "steady_band_mhz null until the pilot amendment" if band is None else f"steady_band_mhz: {band}"
    )
    lines = [
        "interlock dry-run: E4b",
        f"spec blob: {blob}",
        prompt_line,
        "own Ollama 127.0.0.1:11441 pinned to the 11434 install",
        "11434 and 11490 not used",
        "probes GET /api/version and GET /api/ps only",
        "session end is keep_alive 0 unload",
        "warm-up: NPU and iGPU one unmeasured call; 5090 768 tokens at least 3 s until steady",
        "until-steady: 10 samples at 200 ms, 2 attempts, else clock_not_steady",
        "5090 companion is sustained before the Intel warm-up: 768 tokens, at least 3 s, steady, next decode underway, "
        "else clock_not_steady",
        "refusals re-run once in place; two refusals in a pair are inconclusive",
        "Hodges-Lehmann, exact Wilcoxon at least 90%, TOST +/-0.10",
        "extension to 15 when the 10-triplet interval straddles",
        "bootstrap footnote: 50000 resamples, seed 20261012, never decides",
        "burn probe igpu-after-cpu-burn recorded, not a gate",
        tolerance_line,
        band_line,
        "pilot: interlock run experiments/e4b/spec.yaml --pilot",
        "heartbeat not read; adapters not called",
        "devices not started (--dry-run)",
    ]
    if pairs:
        lines.insert(-1, "pairs: " + ", ".join(pairs))
    return "\n".join(lines) + "\n"


def _require_amended(spec: dict) -> None:
    measurement = spec.get("measurement") or {}
    if measurement.get("clock_tolerance_mhz") is None or measurement.get("steady_band_mhz") is None:
        raise E4bError("clock_tolerance_mhz and steady_band_mhz are null until the pilot amendment")


def _check_run_id(run_id: str) -> None:
    try:
        validate_segment(run_id, label="run_id")
    except ValueError as exc:
        raise E4bError("run_id must be a single name") from exc


def _measurement(spec: dict) -> dict:
    measurement = spec.get("measurement")
    if not isinstance(measurement, dict):
        raise E4bError("E4b needs measurement")
    return measurement


def _clock_range(samples: list | None) -> float | None:
    if not isinstance(samples, list) or not samples or any(item is None for item in samples):
        return None
    return float(max(samples) - min(samples))


def _make_cache(root: Path, run_id: str, arm_id: str) -> str:
    try:
        validate_segment(run_id, label="run_id")
        validate_segment(arm_id, label="arm_id")
        cache_root = root / "compile-cache"
        path = cache_root / run_id / arm_id
        guard_delete_target(path, root=cache_root)
    except ValueError as exc:
        raise E4bError(f"unsafe compile-cache path: {exc}") from exc
    path.mkdir(parents=True, exist_ok=True)
    return path.relative_to(root).as_posix()


def _clear_readonly(function, path, _exc) -> None:
    # OpenVINO writes compiled blobs read-only; on Windows rmtree then fails with WinError 5.
    os.chmod(path, stat.S_IWRITE)
    function(path)


def _delete_caches(root: Path, relative: list[str]) -> list[str]:
    """Remove the run's compile caches. A cache that won't go is reported, never raised:
    a cleanup failure must not cost the receipt."""

    cache_root = root / "compile-cache"
    failed = []
    for rel in relative:
        path = root / rel
        try:
            guard_delete_target(path, root=cache_root)
            if not path.exists():
                continue
            safe_rmtree(path, root=cache_root, onexc=_clear_readonly, rmtree=shutil.rmtree)
        except (OSError, ValueError) as exc:
            failed.append(f"{rel}: {exc}")
    return failed


def _safe_caches(root: Path, relative: list[str]) -> list[str]:
    """Cleanup never raises. A failure is a note on the receipt, not a lost receipt."""

    try:
        return _delete_caches(root, relative)
    except Exception as exc:
        return [f"compile-cache: {exc}"]


def _note_cleanup(path: Path, failures: list[str]) -> None:
    if not failures or not path.is_file():
        return
    try:
        lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        if not lines:
            return
        lines[0]["compile_cache_cleanup_failed"] = failures
        _write_jsonl(path, lines)
    except (OSError, json.JSONDecodeError):
        return


def _write_series(path: Path, clocks: list, power: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for index, clock in enumerate(clocks):
        watts = power[index] if index < len(power) else None
        lines.append(json.dumps({"i": index, "sm_clock_mhz": clock, "power_w": watts}))
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _probe(seams, method: str, path: str) -> dict:
    if method != "GET" or path not in {"/api/version", "/api/ps"}:
        raise E4bError("probes only GET /api/version and GET /api/ps")
    payload = seams.probe(method, path)
    if not isinstance(payload, dict):
        raise E4bError(f"GET {path} did not return an object")
    return payload


def _clock_now(seams) -> float:
    now = getattr(seams, "now", None)
    if now is None:
        return time.perf_counter()
    return float(now())


def _trace(seams, item) -> None:
    trace = getattr(seams, "trace", None)
    if trace is not None:
        trace.append(item)


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _probe_arm(spec: dict) -> dict | None:
    for probe in spec.get("probes") or []:
        if isinstance(probe, dict) and probe.get("id") == "igpu-after-cpu-burn":
            return probe
    return None


_UNSAFE_SERVER_CONFIG_KEYS = frozenset(
    {"OLLAMA_ORIGINS", "OLLAMA_REMOTES", "OLLAMA_MAX_QUEUE", "OLLAMA_EDITOR"}
)
_PORT_LIKE_VALUE = re.compile(r"^\d{2,5}$")


def _sanitize_server_config_line(line: str | None) -> str | None:
    """Strip non-loopback hosts, proxy values, home paths, and host:port-shaped keys from Ollama's config line."""

    if line is None:
        return None
    mark = 'env="map['
    start = line.find(mark)
    end = line.rfind(']"') if start >= 0 else -1
    if start < 0 or end < start + len(mark):
        return _public_status_line(line)
    from interlock.ollama_supervisor import server_config_env

    parsed = server_config_env(line)
    kept: list[str] = []
    for key in sorted(parsed):
        if key in _UNSAFE_SERVER_CONFIG_KEYS:
            continue
        value = _public_status_line(parsed[key])
        if _PORT_LIKE_VALUE.fullmatch(value):
            kept.append(f"{key}={value}")
        else:
            kept.append(f"{key}:{value}")
    prefix = line[:start]
    suffix = line[end + 2 :]
    return f'{prefix}env="map[{" ".join(kept)}]"{suffix}'


def _server_config_line(segment: str) -> str | None:
    last = None
    for line in segment.splitlines():
        if 'msg="server config"' in line:
            last = line
    return _sanitize_server_config_line(last)


def _sample_note(seams) -> dict:
    """The probe that answered, and the mean gap between its samples."""

    record = getattr(seams, "sample_record", None)
    intervals = [] if record is None else list(getattr(record, "intervals", []) or [])
    return {
        "gpu_probe": None if record is None else getattr(record, "probe", None),
        "sample_interval_s": _mean(intervals),
    }


def _clocks_missing(clocks) -> bool:
    return not isinstance(clocks, list) or not clocks or any(item is None for item in clocks)


def _git_at_start(seams, repo: Path, git: dict | None) -> dict:
    """The sha and clean flag from before this run writes. A passed dict is not read again."""

    if git is not None:
        return git
    read = getattr(seams, "git", None)
    if read:
        return read(repo)
    return {"git_sha": None, "clean_tree": None}


def _header(
    spec,
    seams,
    repo,
    running,
    caches,
    prompt,
    *,
    aborted: bool,
    git: dict | None = None,
    pairs: list[str] | None = None,
) -> dict:
    from interlock.ollama_supervisor import server_config_env

    recorded = git if git is not None else {"git_sha": None, "clean_tree": None}
    vram = note_vram(getattr(seams, "vram", None))
    segment = _log_text(seams, running)
    config = server_config_env(segment)
    facts = getattr(seams, "load_facts", None)
    if not isinstance(facts, dict):
        facts = _load_facts(segment)
    usable = isinstance(facts, dict) and not facts.get("reason")
    header = {
        "kind": "e4b-header",
        "id": spec["id"],
        "git_sha": recorded.get("git_sha"),
        "clean_tree": recorded.get("clean_tree"),
        "argv": list(getattr(running, "argv", []) or []),
        "environment": receipt_environment(dict(getattr(running, "environment", {}) or {})),
        "version_start": getattr(running, "version_start", None),
        "version_stop": getattr(running, "version_stop", None),
        "caches": caches,
        "prompt_sha256": _sha256(prompt),
        "aborted": aborted,
        "server_config_line": _server_config_line(segment),
        "flash_attention": _flash_flag(facts.get("flash_attention")) if usable else None,
        "kv_cache_type": facts.get("kv_cache_type") if usable else None,
        "config_flash_attention": config.get("OLLAMA_FLASH_ATTENTION"),
    }
    header.update(vram)
    header.update(_sample_note(seams))
    if pairs is not None:
        header["pairs"] = list(pairs)
    if getattr(seams, "heartbeat", None) is NO_WATCHDOG:
        header["watchdog"] = NO_WATCHDOG_NOTE
    return header


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    path.write_text(body, encoding="utf-8")


def _park(
    root: Path,
    run_id: str,
    *,
    sha: str | None,
    started: str,
    exc: BaseException | None,
    trace: str | None,
    quarantine: Path | None,
) -> None:
    """Move the receipt and the partial outputs aside. A failure here does not replace the stop."""

    try:
        move_aside(
            root,
            run_id,
            sha=sha,
            started=started,
            ended=utc_now(),
            exc_type=type(exc).__name__ if exc is not None else None,
            message=str(exc) if exc is not None else "",
            traceback_text=trace,
            include_receipt=True,
            setting=quarantine,
        )
    except Exception:
        return


def _rows_of(body: dict) -> list[dict]:
    rows = []
    for slot in body["cold"]:
        slot = dict(slot)
        slot["kind"] = "e4b-cold"
        slot["analysis"] = False
        rows.append(slot)
    rows.extend(body["pairs"])
    rows.extend(body["probes"])
    return rows
