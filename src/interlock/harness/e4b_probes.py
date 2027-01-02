"""GPU/CPU probing, refusal checks, prompts, git checks, and server proofs for E4b."""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from interlock.guards import (
    NO_WATCHDOG,
    require_card_empty,
    require_heartbeat,
)
from interlock.harness.ollama_serve import HOST, PORT, read_log_segment


def _e4b_attr(name: str, default: Any) -> Any:
    """Resolve an attribute through ``interlock.harness.e4b`` so monkeypatches on the facade take effect."""

    mod = sys.modules.get("interlock.harness.e4b")
    return getattr(mod, name, default) if mod is not None else default


class E4bError(Exception):
    """E4b cannot run this spec, or a slot broke a rule the receipt must show."""


class RepeatLimit(E4bError):
    """Ollama HTTP 500 said token repeat limit. A short decode, not a dead run."""

    def __init__(self, message: str, time_spent: dict | None = None):
        super().__init__(message)
        self.time_spent = time_spent


PILOT_CALLS = 20
PILOT_MIN_GOOD = 18
PILOT_CLOCK_RULE = (
    "A measured call with no within-call clock range is missing and does not abort the pilot. "
    "The pilot needs at least 18 good calls; fewer is a refusal."
)
PROBE_TIMEOUT_S = 10
GENERATE_TIMEOUT_S = 300
CPU_UTILITY = r"\Processor Information(_Total)\% Processor Utility"
CPU_PERFORMANCE = r"\Processor Information(_Total)\% Processor Performance"
LOAD_REFUSE_S = 1.0
CLOCK_STEP_MHZ = 7.5
OWNED = f"http://{HOST}:{PORT}"


def round_up_mhz(mhz: float, *, step: float = CLOCK_STEP_MHZ) -> float:
    """Smallest multiple of ``step`` that is still at least ``mhz``."""

    if mhz < 0:
        raise E4bError("a clock range cannot be negative")
    if step <= 0:
        raise E4bError("the clock step must be positive")
    return math.ceil(mhz / step - 1e-12) * step


def is_steady(samples: list[float] | None, *, band: float | None, count: int) -> bool:
    """True when the last ``count`` samples all sit within ``band`` of the maximum."""

    if band is None or band < 0 or not samples or len(samples) < count:
        return False
    if any(sample is None for sample in samples):
        return False
    peak = max(samples)
    return all(abs(peak - sample) <= band + 1e-9 for sample in samples[-count:])


def parse_nvidia_smi(text: str) -> tuple[float | None, float | None]:
    """``clocks.sm, power.draw`` from one csv row. ``[N/A]`` is a missing reading."""

    line = ""
    for raw in text.splitlines():
        if raw.strip():
            line = raw.strip()
    if not line or "," not in line:
        return None, None
    left, right = line.split(",", 1)
    return _first_number(left), _first_number(right)


def parse_typeperf(text: str) -> float | None:
    """The last numeric field of a typeperf CSV. The header line is skipped."""

    found = None
    for raw in text.splitlines():
        raw = raw.strip()
        if not raw or raw.startswith("("):
            continue
        for cell in reversed(raw.split(",")):
            cell = cell.strip().strip('"')
            try:
                found = float(cell)
                break
            except ValueError:
                continue
    return found


def _first_number(token: str) -> float | None:
    token = token.strip()
    if not token or "N/A" in token.upper():
        return None
    number = []
    started = False
    for char in token:
        if char.isdigit() or char == "." or (char == "-" and not started):
            number.append(char)
            started = True
        elif started:
            break
    if not number or number == ["-"] or number == ["."]:
        return None
    try:
        return float("".join(number))
    except ValueError:
        return None


def _record_probe_error(record: object, source: str, exc: BaseException) -> None:
    if record is None:
        return
    note = getattr(record, "note_error", None)
    if callable(note):
        note(source, exc)
        return
    errors = getattr(record, "errors", None)
    if isinstance(errors, list):
        detail = str(exc).strip() or type(exc).__name__
        errors.append(f"{source}: {type(exc).__name__}: {detail}")


def sample_gpu(*, nvml=None, smi=None, record: object = None) -> tuple[float | None, float | None]:
    """NVML first. A failure falls through to nvidia-smi. Neither tool is imported here."""

    if nvml is not None:
        try:
            clock, power = nvml()
            return clock, power
        except Exception as exc:  # NVML failure falls through to nvidia-smi
            _record_probe_error(record, "nvml", exc)
    if smi is None:
        return None, None
    try:
        text = smi()
    except Exception as exc:
        _record_probe_error(record, "smi", exc)
        return None, None
    return parse_nvidia_smi(text if isinstance(text, str) else "")


def read_nvml(library) -> tuple[float, float]:
    """SM clock in MHz and power in watts. NVML reports power in milliwatts."""

    library.nvmlInit()
    try:
        handle = library.nvmlDeviceGetHandleByIndex(0)
        clock = library.nvmlDeviceGetClockInfo(handle, library.NVML_CLOCK_SM)
        power_mw = library.nvmlDeviceGetPowerUsage(handle)
        return float(clock), float(power_mw) / 1000.0
    finally:
        library.nvmlShutdown()


def smi_query(run) -> str:
    """The csv query the spec names. ``run`` returns a completed process or the text."""

    try:
        completed = run(["nvidia-smi", "--query-gpu=clocks.sm,power.draw", "--format=csv,noheader"])
    except (subprocess.TimeoutExpired, OSError):
        return ""
    if isinstance(completed, str):
        return completed
    stdout = getattr(completed, "stdout", "")
    if isinstance(stdout, bytes):
        stdout = stdout.decode("utf-8", errors="replace")
    return stdout or ""


def typeperf_once(counter: str, run) -> float | None:
    try:
        completed = run(["typeperf", counter, "-sc", "1"])
    except (subprocess.TimeoutExpired, OSError):
        return None
    if isinstance(completed, str):
        return parse_typeperf(completed)
    stdout = getattr(completed, "stdout", "")
    if isinstance(stdout, bytes):
        stdout = stdout.decode("utf-8", errors="replace")
    return parse_typeperf(stdout or "")


class SampleRecord:
    """Which GPU probe answered, the gaps between samples, and any probe errors in this run."""

    def __init__(self) -> None:
        self.probe: str | None = None
        self.intervals: list[float] = []
        self.errors: list[str] = []

    def note_error(self, source: str, exc: BaseException) -> None:
        detail = str(exc).strip() or type(exc).__name__
        self.errors.append(f"{source}: {type(exc).__name__}: {detail}")


def live_sample_gpu(record: SampleRecord | None = None) -> tuple[float | None, float | None]:
    """NVML first, then nvidia-smi. The record keeps whichever probe returned."""

    nvml_reader = _e4b_attr("read_nvml", read_nvml)
    smi_runner = _e4b_attr("smi_query", smi_query)
    cap_run = _e4b_attr("capture_run", capture_run)

    def nvml():
        import pynvml

        clock, power = nvml_reader(pynvml)
        if record is not None:
            record.probe = "nvml"
        return clock, power

    def _run_smi(args: list[str]):
        try:
            return cap_run(args)
        except (subprocess.TimeoutExpired, OSError) as exc:
            _record_probe_error(record, "smi", exc)
            raise

    def smi():
        text = smi_runner(_run_smi)
        if record is not None and isinstance(text, str) and text.strip():
            record.probe = "smi"
        return text

    return sample_gpu(nvml=nvml, smi=smi, record=record)


class LiveGpuSample:
    """The live ``sample_gpu`` seam. Calling it is a real probe, so tests do not."""

    live = True

    def __init__(self, record: SampleRecord) -> None:
        self.record = record

    def __call__(self) -> tuple[float | None, float | None]:
        return live_sample_gpu(self.record)


class _LiveCpuSample:
    """typeperf for % Processor Utility and % Processor Performance."""

    live = True

    def __call__(self, name: str) -> float | None:
        if name == "utility":
            counter = CPU_UTILITY
        elif name == "performance":
            counter = CPU_PERFORMANCE
        else:
            return None
        return typeperf_once(counter, _e4b_attr("capture_run", capture_run))


live_sample_cpu = _LiveCpuSample()


class CpuBurn:
    """Busy threads. ``stop`` joins them, including when the burn raises."""

    def __init__(self) -> None:
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    def start(self, count: int) -> None:
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            return
        for _ in range(count):
            thread = threading.Thread(target=self._spin, name="interlock-e4b-burn", daemon=True)
            thread.start()
            self._threads.append(thread)

    def stop(self) -> None:
        self._stop.set()
        threads = list(self._threads)
        self._threads.clear()
        for thread in threads:
            thread.join(timeout=2)
        self._stop.clear()

    def _spin(self) -> None:
        while not self._stop.is_set():
            for _ in range(1000):
                if self._stop.is_set():
                    return


def _stop_burn(start_threads) -> None:
    """Stop a burn that published ``stop``, or a bound :meth:`CpuBurn.start`."""

    stop = getattr(start_threads, "stop", None)
    if not callable(stop):
        owner = getattr(start_threads, "__self__", None)
        stop = getattr(owner, "stop", None) if owner is not None else None
    if callable(stop):
        stop()


def collect_series(*, sample, sleep, every_s: float, duration_s: float) -> list[tuple]:
    """Sample at the start and every ``every_s`` until ``duration_s`` has elapsed."""

    if every_s <= 0:
        raise E4bError("the sample interval must be positive")
    if duration_s < 0:
        raise E4bError("a call duration cannot be negative")
    series = []
    elapsed = 0.0
    while True:
        series.append(sample())
        if elapsed + 1e-12 >= duration_s:
            break
        step = min(every_s, duration_s - elapsed)
        sleep(step)
        elapsed += step
    return series


def refusal_reason(
    device: str,
    result: dict,
    *,
    num_predict: int | None,
    clock_tolerance: float | None,
    steady_ok: bool | None,
) -> str | None:
    """The slot's refusal, or None when the call may enter the estimate."""

    load = result.get("load_duration_s")
    if load is not None and load > LOAD_REFUSE_S:
        return "load_duration_s"
    if device == "5090":
        return _refusal_reason_5090(
            result, num_predict=num_predict, clock_tolerance=clock_tolerance, steady_ok=steady_ok
        )
    if device in {"NPU", "iGPU"} and result.get("truncated_tokens") not in (0, 1):
        return "truncated_tokens"
    return None


def _refusal_reason_5090(
    result: dict,
    *,
    num_predict: int | None,
    clock_tolerance: float | None,
    steady_ok: bool | None,
) -> str | None:
    if steady_ok is False:
        return "clock_not_steady"
    clocks = result.get("clocks_mhz")
    power = result.get("power_w")
    if not isinstance(clocks, list) or not clocks or any(item is None for item in clocks):
        return "missing_clock"
    if not isinstance(power, list) or not power or any(item is None for item in power):
        return "missing_power"
    if clock_tolerance is not None and (max(clocks) - min(clocks)) > clock_tolerance:
        return "clock_range"
    count = result.get("eval_count")
    if num_predict is not None and (isinstance(count, bool) or not isinstance(count, int) or count < num_predict):
        return "short_decode"
    return None


def slot_refusal(
    arm: dict,
    result: dict,
    *,
    companion_arm: dict | None,
    companion: dict | None,
    tolerance,
    steady_ok,
    num_predict,
) -> str | None:
    """Measured call first, then the companion under the same rules."""

    reason = refusal_reason(
        arm["device"],
        result,
        num_predict=num_predict,
        clock_tolerance=tolerance,
        steady_ok=steady_ok,
    )
    if reason or companion_arm is None or companion is None:
        return reason
    companion_reason = refusal_reason(
        companion_arm["device"],
        companion,
        num_predict=companion_arm.get("num_predict"),
        clock_tolerance=tolerance,
        steady_ok=None,
    )
    if companion_reason:
        return "companion_" + companion_reason
    return None


def _number(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def call_time_spent(result: dict | None, *, kind: str, reason: str | None = None) -> dict:
    """Where one call spent its time, in seconds.

    Ollama reports nanoseconds. A result that already converted them keeps the
    seconds. A missing slice stays null. ``kind`` is warm, measure, or
    companion, so a warm-up that dies is not mistaken for the measured decode.
    """

    result = result if isinstance(result, dict) else {}
    raw_nested = result.get("time_spent")
    nested: dict[str, Any] = raw_nested if isinstance(raw_nested, dict) else {}

    def seconds(second_keys: tuple[str, ...], nanosecond_key: str) -> float | None:
        for key in second_keys:
            number = _number(result.get(key))
            if number is not None:
                return number
        nanoseconds = _number(result.get(nanosecond_key))
        if nanoseconds is not None:
            return nanoseconds / 1e9
        for key in second_keys:
            number = _number(nested.get(key))
            if number is not None:
                return number
        return None

    eval_count = result.get("eval_count")
    prompt_count = result.get("prompt_eval_count")
    spent = {
        "kind": kind,
        "load_s": seconds(("load_s", "load_duration_s"), "load_duration"),
        "prompt_eval_s": seconds(("prompt_eval_s",), "prompt_eval_duration"),
        "eval_s": seconds(("eval_s", "elapsed_s"), "eval_duration"),
        "total_s": seconds(("total_s",), "total_duration"),
        "eval_count": eval_count if isinstance(eval_count, int) and not isinstance(eval_count, bool) else None,
        "prompt_eval_count": (
            prompt_count if isinstance(prompt_count, int) and not isinstance(prompt_count, bool) else None
        ),
    }
    if reason:
        spent["reason"] = reason
    return spent


def _is_repeat_limit(exc: BaseException) -> bool:
    if isinstance(exc, RepeatLimit):
        return True
    return "token repeat limit" in str(exc).lower()


def _repeat_spent(exc: BaseException, kind: str) -> dict:
    spent = None
    if isinstance(exc, RepeatLimit) and isinstance(exc.time_spent, dict):
        spent = dict(exc.time_spent)
    if spent is None:
        spent = call_time_spent({}, kind=kind, reason="token repeat limit")
    spent["kind"] = kind
    spent["reason"] = "token repeat limit"
    return spent


def _json_object(text: str) -> dict:
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def counting_prompt(target_tokens: int, count_tokens) -> str:
    """Shortest line-prefix of ``1\\n2\\n3\\n...`` whose count is at least the target.

    The prefix one line shorter counts below the target. The cut is a whole
    line, not a repeated seed.
    """

    if isinstance(target_tokens, bool) or not isinstance(target_tokens, int) or target_tokens < 1:
        raise E4bError("E4b fits its prompt from the dataset seed and target")
    if count_tokens is None:
        raise E4bError("E4b fits the prompt with the model tokenizer")
    text = ""
    number = 1
    limit = max(target_tokens * 100, 10_000)
    while number <= limit:
        text = f"{text}{number}\n"
        count = count_tokens(text)
        if isinstance(count, bool) or not isinstance(count, int):
            raise E4bError("the token count must be an integer")
        if count >= target_tokens:
            return text
        number += 1
    raise E4bError("the counting prompt never reaches the token target")


def prepare_prompt(spec: dict, count_tokens) -> str:
    """One counting prefix for every arm. The counter is the model tokenizer."""

    dataset = spec.get("dataset") or {}
    target = dataset.get("target_tokens")
    if isinstance(target, bool) or not isinstance(target, int) or target < 1:
        raise E4bError("E4b fits its prompt from the dataset seed and target")
    if count_tokens is None:
        raise E4bError("E4b fits the prompt with the model tokenizer")
    return counting_prompt(target, count_tokens)


def capture_run(args: list[str], *, timeout: float | None = PROBE_TIMEOUT_S):
    """The live runner: a bare ``subprocess.run`` returns no stdout, so the pin and git reads saw ""."""

    return subprocess.run(args, capture_output=True, text=True, check=False, timeout=timeout)


def read_git(repo: Path, run) -> dict:
    """HEAD and whether the worktree is clean. The receipt stores the sha, not a path.

    Fails closed: both git calls must succeed and HEAD must be a 40-hex sha, and the
    tree is clean only on a successful, empty porcelain read. A runner that captured
    nothing used to give ``git_sha ""`` and ``clean_tree True``.
    """

    def _out(args: list[str]) -> str:
        completed = run(args)
        if isinstance(completed, str):
            return completed
        code = getattr(completed, "returncode", 0)
        if code != 0:
            raise E4bError(f"git {args[3]} failed with exit code {code}")
        stdout = getattr(completed, "stdout", None)
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", errors="replace")
        if stdout is None:
            raise E4bError(f"git {args[3]} returned no output (the runner captured nothing)")
        return stdout

    sha = _out(["git", "-C", repo.as_posix(), "rev-parse", "HEAD"]).strip()
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise E4bError(f"git rev-parse HEAD did not return a 40-hex sha ({sha!r})")
    porcelain = _out(["git", "-C", repo.as_posix(), "status", "--porcelain"])
    lines = [line for line in porcelain.splitlines() if line.strip()]
    return {"git_sha": sha, "clean_tree": not lines, "porcelain": lines}


# A home directory, not a particular account. The reason must not carry one.
_HOME_PREFIX = re.compile(
    r"(?i)(?:[A-Za-z]:[\\/]+Users[\\/]+[^\\/]+|[\\/]Users[\\/]+[^\\/]+|[\\/]home[\\/]+[^\\/]+)"
)


def _public_status_line(line: str) -> str:
    return _HOME_PREFIX.sub("~", line)


def refuse_dirty_worktree(recorded: dict | None) -> None:
    """A dirty tree at the start is a refusal. A clean tree, or no read, is not."""

    if not isinstance(recorded, dict) or recorded.get("clean_tree") is not False:
        return
    raw = recorded.get("porcelain")
    lines = [line for line in raw if isinstance(line, str) and line.strip()] if isinstance(raw, list) else []
    shown = [_public_status_line(line) for line in lines[:3]]
    if len(lines) > 3:
        shown.append(f"and {len(lines) - 3} more")
    detail = "; ".join(shown) if shown else "git status --porcelain was not empty"
    raise E4bError(f"REFUSED: the worktree is dirty at the start ({detail})")


def _flash_flag(state: str | None) -> str | None:
    """The load line says enabled or disabled. The header keeps true or false."""

    if state == "enabled":
        return "true"
    if state == "disabled":
        return "false"
    return None


def _load_facts(segment: str) -> dict:
    from interlock.harness.fill import load_line_facts

    return load_line_facts(segment)


def _require_load_lines(seams, running) -> dict:
    """The same first-load reader E5 uses. A missing line refuses the slot."""

    facts = _load_facts(_log_text(seams, running))
    reason = facts.get("reason") if isinstance(facts, dict) else "the first load did not record flash attention"
    if reason:
        raise E4bError("REFUSED: " + str(reason))
    return facts


def card_models_at_ceiling(read_mib, *, ceiling: int) -> list:
    """A one-item list when the card is above the idle ceiling or cannot be read.

    The list is what :func:`require_card_empty` refuses. Nothing here opens
    11434 or 11490. ``vram_mib_at_start`` stays a recording, not this gate.
    """

    reading = read_mib()
    if isinstance(reading, bool) or not isinstance(reading, int) or reading > ceiling:
        return [reading]
    return []


def ollama_pin(spec: dict) -> tuple[str, str]:
    """The 5090 model's name and the spec's digest pin."""

    chosen = None
    for arm in spec.get("arms") or []:
        if not isinstance(arm, dict) or arm.get("device") != "5090":
            continue
        if arm.get("id") == "5090-alone":
            chosen = arm
            break
        if chosen is None:
            chosen = arm
    if chosen is None:
        raise E4bError("E4b has no 5090 arm to pin")
    model = chosen.get("model")
    digest = chosen.get("revision_or_digest")
    if not isinstance(model, str) or not model:
        raise E4bError("the 5090 arm has no model")
    if not isinstance(digest, str) or not digest.strip() or digest.strip() == "unrecorded":
        raise E4bError("the 5090 arm has no digest pin")
    return model, digest.strip()


def _digest_hex(value) -> str:
    if not isinstance(value, str):
        return ""
    token = value.strip().lower()
    prefix = "sha256:"
    if token.startswith(prefix):
        token = token[len(prefix) :]
    return token


def segment_names_cuda_v13(segment: str) -> bool:
    """True when a ``load_backend`` line in this start's segment names ``cuda_v13``."""

    for line in segment.splitlines():
        if "load_backend" in line and "cuda_v13" in line:
            return True
    return False


def _ps_entry(ps: dict, model: str) -> dict | None:
    models = ps.get("models") if isinstance(ps, dict) else None
    if not isinstance(models, list):
        return None
    for entry in models:
        if isinstance(entry, dict) and (entry.get("name") == model or entry.get("model") == model):
            return entry
    return None


def prove_owned_server(spec: dict, *, segment: str, ps: dict) -> None:
    """Refuse unless this start is cuda_v13, fully resident, and the pinned digest."""

    if not segment_names_cuda_v13(segment):
        raise E4bError("REFUSED: the server log does not show cuda_v13 in its load_backend line")
    model, pin = ollama_pin(spec)
    entry = _ps_entry(ps, model)
    size = None if entry is None else entry.get("size")
    vram = None if entry is None else entry.get("size_vram")
    if (
        isinstance(size, bool)
        or isinstance(vram, bool)
        or not isinstance(size, int)
        or not isinstance(vram, int)
        or vram != size
    ):
        raise E4bError("REFUSED: the first load is not fully resident; size_vram must equal size")
    if entry is None or _digest_hex(entry.get("digest")) != _digest_hex(pin):
        raise E4bError("REFUSED: the model digest does not match the spec pin")


def _require_ready(seams) -> None:
    """Heartbeat, then an empty card. Both run before the server is spawned."""

    path = getattr(seams, "heartbeat", None)
    if path is None:
        from interlock.harness.runner import heartbeat_path

        path = heartbeat_path()
    wall = getattr(seams, "wall", None)
    now = wall() if callable(wall) else time.time()
    hb = path if path is None or path is NO_WATCHDOG else Path(str(path))
    require_heartbeat(hb, now)
    card = getattr(seams, "card_models", None)
    models = card() if callable(card) else ["unreadable"]
    if not isinstance(models, list):
        models = ["unreadable"]
    require_card_empty(models)


def _log_text(seams, running) -> str:
    reader = getattr(seams, "log_segment", None)
    if callable(reader):
        return str(reader())
    path = getattr(running, "log_path", None)
    if path is None:
        path = getattr(seams, "log_path", None)
    if path is None:
        return ""
    return read_log_segment(Path(path), int(getattr(running, "log_offset", 0) or 0))


def _require_owned_server(spec: dict, seams, running) -> None:
    prove_owned_server(spec, segment=_log_text(seams, running), ps=seams.probe("GET", "/api/ps"))


def note_vram(read) -> dict:
    """The spec names a desktop idle band and does not give its MiB. Recorded, not gated."""

    try:
        value = None if read is None else read()
    except Exception:
        value = None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        value = None
    return {
        "vram_mib_at_start": value,
        "vram_note": "recorded, not gated; the spec names a desktop idle band and does not give its MiB",
    }
