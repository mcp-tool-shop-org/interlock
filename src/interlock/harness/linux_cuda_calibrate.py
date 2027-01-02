"""Prompt sizing, residency verification, failure classification, and calibration for Linux CUDA generate ladders."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any

from interlock.harness.linux_cuda_env import (
    _CELL_COUNTER,
    _LADDER_INSTRUCTION,
    _LADDER_WORDS,
    CALIBRATION_TIMEOUT_S,
    LADDER_CTX_MARGIN,
    LADDER_PROBE_WORDS,
    LADDER_TOKEN_TOLERANCE,
    LinuxShapeFailure,
    _lc_attr,
)
from interlock.harness.linux_cuda_server import (
    LinuxOllamaServer,
    _load_report,
    _phase,
    _post,
    _query_ps_entry,
    classify_linux_error,
)


def ladder_window(prompt_tokens: int, num_predict: int) -> int:
    """The ``num_ctx`` a cell sends: room for the largest prompt the 2% tolerance accepts, the reply and a margin."""

    tolerance = max(1, int(prompt_tokens * LADDER_TOKEN_TOLERANCE))
    return prompt_tokens + tolerance + num_predict + LADDER_CTX_MARGIN


def ladder_prefix(nonce: str, call: int) -> str:
    """A fixed-width prefix that is unique to one call and differs from the first character."""

    return f"{call:04d}{nonce} "


def _cell_nonce(model: str, prompt_tokens: int, concurrency: int) -> str:
    seed = f"{model}|{prompt_tokens}|{concurrency}|{next(_CELL_COUNTER)}"
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()[:8]


def ladder_prompt(prompt_tokens: int, prefix: str = "") -> str:
    """``prefix``, then varied, deterministic text of ``prompt_tokens`` words, ending in an instruction."""

    count = max(1, prompt_tokens)
    size = len(_LADDER_WORDS)
    words = [_LADDER_WORDS[(i * 7 + (i // size) * 13 + i // (size * size)) % size] for i in range(count)]
    return prefix + " ".join(words) + "\n\n" + _LADDER_INSTRUCTION


def _evaluated_tokens(
    server: LinuxOllamaServer, model: str, prompt: str, num_ctx: int
) -> tuple[int, float | None]:
    """Ollama's ``prompt_eval_count`` for ``prompt`` and the request's own seconds (``total - load``), if reported."""

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"num_ctx": num_ctx, "num_predict": 1, "temperature": 0.0},
    }
    resp = _post(server, "/api/generate", payload, CALIBRATION_TIMEOUT_S)
    if isinstance(resp, Mapping) and resp.get("error"):
        raise RuntimeError(str(resp["error"]))
    evaluated = int(resp.get("prompt_eval_count") or 0) if isinstance(resp, Mapping) else 0
    if evaluated <= 0:
        raise LinuxShapeFailure("unmeasured", "Ollama reported no prompt_eval_count; the prompt length is unknown")
    total = int(resp.get("total_duration") or 0)
    seconds = (total - int(resp.get("load_duration") or 0)) / 1e9 if total > 0 else None
    return evaluated, seconds


def _evaluated_or_requested(measured: Mapping[str, Any], requested: int) -> tuple[int, str]:
    """The prompt length a ladder cell can vouch for, and how it knows."""

    reported = measured.get("prompt_tokens_evaluated")
    if isinstance(reported, int) and not isinstance(reported, bool):
        return reported, "ollama_prompt_eval_count"
    return requested, "requested_not_verified"


def _check_fully_resident(
    server: LinuxOllamaServer, model: str, num_ctx: int, concurrency: int, peak_mib: int | None
) -> None:
    """Right after the first probe has loaded the model at the cell's window and slots, it must be fully on the GPU."""

    size: int | None
    size_vram: int | None
    try:
        size, size_vram = _query_ps_entry(server, model)
    except LinuxShapeFailure:
        size = size_vram = None
    report = _load_report(server)
    layers, total = report.get("layers_on_gpu"), report.get("layers_total")
    cpu_kv = report.get("cpu_kv_mib")
    by_layers = layers is not None and total is not None and layers < total
    by_kv = cpu_kv is not None and cpu_kv > 0
    by_ps = size is not None and size_vram is not None and size_vram < size
    if not (by_layers or by_kv or by_ps):
        return
    parts = []
    if by_layers:
        parts.append(f"{layers}/{total} layers on the GPU")
    if by_kv:
        parts.append(f"{cpu_kv:.0f} MiB of KV in host RAM")
    if by_ps:
        parts.append(f"size_vram {size_vram} < size {size}")
    offload = {
        "layers_on_gpu": layers,
        "layers_total": total,
        "cpu_kv_mib": cpu_kv,
        "size": size,
        "size_vram": size_vram,
        "source": " and ".join(
            name for name, hit in (("llama-server log", by_layers or by_kv), ("/api/ps", by_ps)) if hit
        ),
    }
    raise LinuxShapeFailure(
        "oom",
        f"partial offload at num_ctx {num_ctx} x {concurrency} slots: " + ", ".join(parts),
        peak_mib=peak_mib,
        evidence={"offload": offload, "request_timeout_s": CALIBRATION_TIMEOUT_S},
    )


def _failure_for(
    server: Any, exc: BaseException, peak_mib: int | None, evidence: dict[str, Any] | None = None
) -> LinuxShapeFailure:
    """A failure for ``exc``. A SIGKILL during a load is host RAM only when the log's numbers say so."""

    if isinstance(exc, LinuxShapeFailure):
        failure = exc
        if failure.peak_mib is None and peak_mib is not None:
            failure.peak_mib = peak_mib
    elif "signal: killed" in str(exc).lower():
        report = _load_report(server)
        cpu_kv, mapped = report.get("cpu_kv_mib"), report.get("cpu_mapped_mib")
        system = report.get("system_total_mib")
        margin = float(report.get("system_total_margin_mib") or 0.0)
        missing = [
            name
            for name, value in (("CPU KV", cpu_kv), ("mapped weights", mapped), ("system memory", system))
            if value is None
        ]
        if cpu_kv is not None and mapped is not None and system is not None and cpu_kv + mapped > system + margin:
            failure = LinuxShapeFailure(
                "oom",
                f"host RAM: the load needed {cpu_kv + mapped:.0f} MiB in host RAM (CPU KV {cpu_kv:.0f} + mapped "
                f"weights {mapped:.0f}); the VM has {system:.0f} MiB (Ollama system memory"
                + (f", to 0.1 GiB: a margin of {margin:.1f} MiB was required)" if margin > 0 else ")"),
                peak_mib=peak_mib,
                evidence={"offload": {**report, "source": "llama-server log"}},
            )
        else:
            why = (
                f"the server log lacks {', '.join(missing)}"
                if missing
                else "the host buffers fit the VM's RAM within the rounding of its total"
            )
            failure = LinuxShapeFailure("unmeasured", f"{exc} ({why})", peak_mib=peak_mib)
    else:
        failure = classify_linux_error(exc, peak_mib=peak_mib)
    if evidence:
        failure.evidence = {**evidence, **(failure.evidence or {})}
    return failure


def _calibrate_ladder_prompt(
    server: LinuxOllamaServer, model: str, target: int, num_ctx: int, nonce: str, concurrency: int = 1
) -> tuple[int, int, float]:
    """The word count whose prompt (prefix included) Ollama evaluates to ``target`` tokens, the count it evaluated,
    and the seconds the accepted verify request took."""

    prefix_fn = _lc_attr("ladder_prefix", ladder_prefix)
    small, large = LADDER_PROBE_WORDS
    _phase(f"probe 9001 sent (num_ctx {num_ctx}, {small} words)")
    low, _ = _evaluated_tokens(server, model, ladder_prompt(small, prefix_fn(nonce, 9001)), num_ctx)
    _phase("probe 9001 answered; checking residency")
    _check_fully_resident(server, model, num_ctx, concurrency, None)
    _phase(f"probe 9002 sent ({large} words)")
    high, _ = _evaluated_tokens(server, model, ladder_prompt(large, prefix_fn(nonce, 9002)), num_ctx)
    ratio = (high - low) / (large - small)
    if ratio <= 0 or high >= num_ctx * 0.9:
        raise LinuxShapeFailure(
            "unmeasured",
            f"could not size the prompt: {low} tokens for {small} words and {high} for {large} (num_ctx {num_ctx})",
        )
    fixed = max(0.0, low - ratio * small)
    tolerance = max(1, int(target * LADDER_TOKEN_TOLERANCE))
    estimate = max(1, round((target - fixed) / ratio))
    words = estimate
    evaluated = 0
    for attempt in range(4):
        prompt = ladder_prompt(words, prefix_fn(nonce, 9100 + attempt))
        _phase(f"verify {attempt + 1} sent ({words} words)")
        evaluated, verify_s = _evaluated_tokens(server, model, prompt, num_ctx)
        expected = fixed + ratio * words
        if evaluated < expected * 0.9:
            if words > estimate:
                words = estimate
                continue
            raise LinuxShapeFailure(
                "unmeasured",
                f"the prompt was truncated: {words} words should evaluate to about {round(expected)} tokens "
                f"and evaluated to {evaluated} (num_ctx {num_ctx})",
            )
        if abs(evaluated - target) <= tolerance:
            if verify_s is None or verify_s <= 0:
                raise LinuxShapeFailure("unmeasured", "Ollama reported no total_duration for the verify call")
            return words, evaluated, verify_s
        words = max(1, round(words + (target - evaluated) / ratio))
    raise LinuxShapeFailure(
        "unmeasured",
        f"the prompt evaluated to {evaluated} tokens, not the target {target} (num_ctx {num_ctx}); "
        "the cell would time a different length than it records",
    )
