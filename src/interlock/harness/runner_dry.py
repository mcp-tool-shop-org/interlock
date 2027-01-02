"""Dry-run formatting and model/quant subset resolution for the experiment runner."""

from __future__ import annotations

from pathlib import Path

from interlock.adapters.offrig_calibrate import plan_argv
from interlock.harness.lock import require_unmodified
from interlock.harness.spec import SpecError, load_spec
from interlock.harness.steady import warmup_policy
from interlock.harness.watch import (
    BUILD_GUARD_PCT,
    COMPILE_CEILING_S,
    RAM_STOP_PCT,
    RELEASE_TOLERANCE_BYTES,
    RELEASE_WAIT_S,
)
from interlock.ollama_supervisor import restart_policy_lines


class RunnerError(Exception):
    """A step failed. Later steps do not run."""


def _compile_ceiling(spec: dict) -> float:
    """The bound on one native compile (R&D ruling 2026-10-10): 15 minutes unless the spec says."""

    value = spec.get("compile_ceiling_s")
    return COMPILE_CEILING_S if value is None else float(value)


def _storage_lines(spec: dict) -> list[str]:
    """Dry-run lines for the cache, the cold copy and ENABLE_MMAP. Absent options add nothing."""

    lines = []
    for arm in spec.get("arms") or []:
        cache = arm.get("hf_cache")
        if cache == "hot":
            lines.append(
                f"{arm['id']}: hf_cache hot (INTERLOCK_WEIGHTS_HOT, [paths] weights_hot, or hot/ under HF_HOME); "
                "a missing copy is a refusal"
            )
        elif cache == "archive":
            lines.append(f"{arm['id']}: hf_cache archive")
        if arm.get("cold_copy") is True:
            lines.append(
                f"{arm['id']}: cold copy on the snapshot drive before the first load, deleted after unload"
            )
        config = arm.get("compile_config") if isinstance(arm.get("compile_config"), dict) else {}
        if "ENABLE_MMAP" in config:
            lines.append(f"{arm['id']}: ENABLE_MMAP {str(bool(config['ENABLE_MMAP'])).lower()}")
    return lines


def parse_models(text: str | None) -> list[str] | None:
    """Comma-separated fill-card model names. None means the whole roster."""

    if text is None:
        return None
    names = [part.strip() for part in str(text).split(",")]
    if not names or any(not name for name in names):
        raise RunnerError("--models names at least one model")
    return names


def parse_quants(text: str | None) -> list[str] | None:
    """The ``--quants`` names, or None when the flag is absent."""

    if text is None:
        return None
    names = [part.strip() for part in str(text).split(",")]
    if not names or any(not name for name in names):
        raise RunnerError("--quants names at least one quant")
    return names


def resolve_quants(roster: list[dict], quants: list[str] | None) -> list[dict]:
    """The roster entries whose quant is named. An unknown quant lists the spec's own."""

    if quants is None:
        return roster
    known = list(dict.fromkeys(str(entry.get("quant")) for entry in roster if entry.get("quant") is not None))
    unknown = [name for name in quants if name not in known]
    if unknown:
        raise SpecError(f"unknown quant: {unknown[0]}; this spec's quants are {', '.join(known)}")
    if len(quants) != len(set(quants)):
        raise RunnerError("a quant is named more than once")
    chosen = [entry for entry in roster if str(entry.get("quant")) in set(quants)]
    if not chosen:
        raise RunnerError("--models and --quants together name no roster entry")
    return chosen


def resolve_models(spec: dict, models: list[str] | None) -> tuple[list[dict], list[str] | None]:
    """The roster entries this run measures, in spec order. None records no subset."""

    roster = [entry for entry in spec.get("models") or [] if isinstance(entry, dict)]
    if models is None:
        return roster, None
    if not isinstance(models, (list, tuple)) or not models:
        raise RunnerError("--models names at least one model")
    known = [entry.get("model") for entry in roster]
    unknown = [name for name in models if name not in known]
    if unknown:
        raise RunnerError(f"unknown model: {unknown[0]}")
    if len(list(models)) != len(set(models)):
        raise RunnerError("a model is named more than once")
    chosen = [entry for entry in roster if entry.get("model") in set(models)]
    return chosen, [entry["model"] for entry in chosen]


def devices_not_started() -> str:
    """The dry-run's closing line. The real run path is :func:`run_spec`."""

    return "devices not started (--dry-run)"


def _prompt_built_at_runtime(spec: dict) -> bool:
    """True when an Ollama arm's prefix is counted on the device during the run."""

    dataset = spec.get("dataset")
    if not isinstance(dataset, dict):
        return False
    target = dataset.get("target_tokens")
    if isinstance(target, bool) or not isinstance(target, int):
        return False
    arms = spec.get("arms")
    if not isinstance(arms, list):
        return False
    return any(isinstance(arm, dict) and arm.get("engine") == "ollama" for arm in arms)


def _dry_run_interleaved_lines(spec: dict, slots_fn) -> list[str]:
    lines: list[str] = []
    policy = warmup_policy(spec)
    if policy is None:
        lines.append(f"slots: {len(slots_fn(spec))}")
    else:
        lines.append(
            f"warmups: until two consecutive calls agree within {policy['tolerance']} "
            f"on {spec['decision_metric']}, at most {policy['max']}; "
            "warm-up calls stay out of the percentiles"
        )
    lines.append(f"order: {spec.get('order', 'interleaved')}")
    if spec.get("order") == "blocked":
        lines.append("blocks: " + ", ".join(f"{block['id']} ({len(block['arms'])} arms)" for block in spec["blocks"]))
        lines.append(
            f"between blocks: unload, then used RAM within {RELEASE_TOLERANCE_BYTES // 2**30} GiB of the "
            f"run's start (waits up to {RELEASE_WAIT_S:g} s, else the run stops)"
        )
        lines.append(f"a build is refused when used RAM plus its build step would pass {BUILD_GUARD_PCT}% of total")
        drift = spec.get("drift_block")
        if drift:
            lines.append(
                f"drift block {drift['id']}: {len(drift['arms'])} arms of {drift['repeat_of']} repeated "
                f"{drift['repeats']} times, descriptive rows kept out of the table"
            )
    lines.append(f"compile_cache: {spec['compile_cache']}")
    lines.append(f"compile ceiling: {_compile_ceiling(spec):g} s; the run stops at {RAM_STOP_PCT:g}% system RAM")
    lines.append("cold is measured once per arm and kept out of the warm percentiles")
    lines.append(f"band: {spec['band']}")
    lines.extend(_storage_lines(spec))
    return lines


def _dry_run_linux_cuda_lines(
    spec: dict, recorded_models: list[str] | None, recorded_quants: list[str] | None
) -> list[str]:
    lines = [
        f"platform: {spec['platform']}",
        f"abort_fraction: {spec['abort_fraction']}",
        f"models: {len(spec['models'])}",
    ]
    if recorded_models is not None:
        lines.append("models measured: " + ", ".join(recorded_models))
    if recorded_quants is not None:
        lines.append("quants measured: " + ", ".join(recorded_quants))
    if spec["procedure"] == "fill-card":
        lines.append(f"grain: {spec['grain']}")
        lines.append(f"spill_prompt_ratio: {spec['spill_prompt_ratio']}")
    elif spec["procedure"] == "generate-ladder":
        lines.append("prompt_lengths: " + ", ".join(str(x) for x in spec["prompt_lengths"]))
        lines.append("concurrencies: " + ", ".join(str(x) for x in spec["concurrencies"]))
    elif spec["procedure"] == "batch-ladder":
        lines.append("tasks: " + ", ".join(str(x) for x in spec["tasks"]))
        lines.append("token_lengths: " + ", ".join(str(x) for x in spec["token_lengths"]))
        lines.append("batch_sizes: " + ", ".join(str(x) for x in spec["batch_sizes"]))
    return lines


def _dry_run_fill_card_lines(spec: dict, recorded_models: list[str] | None) -> list[str]:
    lines = [
        f"abort_mib: {spec['abort_mib']}",
        f"ceiling_mib: {spec['ceiling_mib']}",
        f"models: {len(spec['models'])}",
    ]
    if recorded_models is not None:
        lines.append("models measured: " + ", ".join(recorded_models))
    lines.extend(
        [
            f"spill_shared_mib: {spec['spill_shared_mib']}",
            f"spill_prompt_ratio: {spec['spill_prompt_ratio']}",
            "the sampler aborts at abort_mib and does not wait for the watchdog",
            "quant is read from /api/show at run time",
            "the search cap is the trained context length; no window above it is loaded",
            "a trained window that is not resident is halved to one grain, then bisected upward",
            "the reference is the floor window, one grain, loaded and confirmed first for every model",
            "the lowest resident window is superseded",
            f"adapter_match_tolerance_mib: {spec['adapter_match_tolerance_mib']}",
            "the tolerance is a matching allowance and is not the spill threshold",
            "the 5090 adapter is pinned once at run start within that tolerance of nvidia-smi memory.used",
            "zero or several instances within tolerance refuses before any load",
            "later shared and dedicated reads use the pinned instance",
            "that floor confirm is the reference for the shared gate and the prompt-rate gate",
            "a window spills when its shared reading exceeds that floor confirm by more than spill_shared_mib",
            "that sentence is superseded when the peak dedicated is below shared_gate_from_mib",
            f"shared_gate_from_mib: {spec['shared_gate_from_mib']}",
            "the shared gate counts only under capacity pressure",
            "the shared gate applies at or above shared_gate_from_mib",
            "below shared_gate_from_mib, shared growth is recorded and is not a spill",
            "the prompt-rate gate is a cliff against the next lower confirmed window",
            "a confirm spills when its prompt rate is under spill_prompt_ratio times that neighbour",
            "the floor confirm stays the reference for the CUDA_Host check",
            "a missing shared reading during a window is still a spill",
            "the floor confirm is checked against the idle shared reading and the CUDA_Host buffer sum",
            "a baseline that exceeds that sum by more than 256 MiB is inconclusive and is not confirmed",
            "CUDA_Host model, compute, and output sizes come from the first-load lines",
            "a missing CUDA_Host line refuses after the first load",
            "the dedicated delta is recorded and is not a gate",
            "preflight samples nvidia-smi, both counters, the server log, the ggml-cuda sha, git, and driver CUDA "
            "before any load",
            "driver CUDA accepts CUDA Version and CUDA UMD Version",
            "a missing log or dll refuses at preflight",
            "the log is INTERLOCK_OLLAMA_LOG, else the 11434 listener parent's redirect",
            "the tray app log is never a fallback",
            "an unresolved log refuses at preflight",
            "the latest server-config line must name OLLAMA_HOST 127.0.0.1:11434",
            "the exe is INTERLOCK_OLLAMA_EXE, else the 11434 listener",
            "the server-config line is recorded as it is, and an empty KV cache type is unset",
            "flash attention and the KV cache type are gated on the first-load lines",
            "a missing load line refuses before any measured window",
            "the runner pid is llama-server.exe and stays record-only",
            "default context and the backend library come from the server log",
            "driver CUDA is the nvidia-smi header",
            "confirmation prefix counted at run time with prompt_eval_count",
            "the final prefix is counted again from a cold load",
            "an abort closes the request, then unloads, then reads the card again",
            "the next load waits until the abort has finished",
            "an unload that does not finish within 60 seconds stops the run; the model may still be resident",
            "closing the request does not return the memory a load already allocated",
            "a window predicted to reach abort_mib is predicted_over and is not loaded",
            "one measured window bounds the next context from that window's share",
            "after two resident loads the next peak is predicted from their measured slope",
            "predicted_over applies when that slope reaches abort_mib",
            "limit is predicted when predicted_over stopped the search",
            "a measured abort on the confirm walk is margin",
            f"settle_tolerance_mib: {spec['settle_tolerance_mib']}",
            f"settle_timeout_s: {spec['settle_timeout_s']}",
            "before a measured load or confirm, the pinned adapter's dedicated reading "
            "settles within settle_tolerance_mib of the expected pre-call level",
            "between models and after an unload that level is the idle baseline",
            "the resident floor applies only where no count comes before the call",
            "the wait follows any count, whoever unloads the runner (keep_alive 0 included)",
            "that settled reading is the pre-call reading, and the reading before the count is the pre-count reading",
            "a num_ctx change unloads first and settles to the idle baseline, then the call loads at the new num_ctx",
            "a card that does not settle makes the model inconclusive and is not a margin ceiling",
            "a second window with no bound stops the row",
            "one model at a time; unloaded between models; rest is not taken here",
            "the ceiling is never loaded",
        ]
    )
    return lines


def _resolve_dry_run_filters(
    spec: dict, models: list[str] | None, quants: list[str] | None
) -> tuple[list[str] | None, list[str] | None]:
    if models is not None and spec.get("procedure") != "fill-card" and spec.get("platform") != "linux-cuda":
        raise RunnerError("--models is for a fill-card spec")
    if quants is not None:
        if spec.get("platform") != "linux-cuda":
            raise RunnerError("--quants is for a linux-cuda spec")
        by_model, recorded_models = resolve_models(spec, models)
        recorded_quants = list(dict.fromkeys(str(e.get("quant")) for e in resolve_quants(by_model, quants)))
        return recorded_models, recorded_quants
    if models is not None:
        _chosen, recorded_models = resolve_models(spec, models)
        return recorded_models, None
    return None, None


def dry_run(
    spec_path: Path,
    repo: Path,
    pilot: bool = False,
    pairs: list[str] | None = None,
    models: list[str] | None = None,
    quants: list[str] | None = None,
) -> str:
    from interlock.harness.runner_helpers import _slots

    spec = load_spec(spec_path)
    recorded_models, recorded_quants = _resolve_dry_run_filters(spec, models, quants)
    if pilot and spec.get("id") != "E4b":
        from interlock.harness.e4b import E4bError

        raise E4bError("--pilot is only for E4b")
    blob = require_unmodified(repo, spec_path)
    if spec.get("id") == "E4b":
        from interlock.harness.e4b import E4bError, dry_text, resolve_pairs

        recorded = None
        if pairs is not None:
            if pilot:
                raise E4bError("--pairs is for the block, not the pilot")
            _chosen, recorded = resolve_pairs(spec, pairs)
        return dry_text(spec, blob, pilot=pilot, pairs=recorded)
    lines = [
        f"interlock dry-run: {spec['id']}",
        f"spec blob: {blob}",
        f"procedure: {spec['procedure']}",
    ]
    if spec["procedure"] == "interleaved":
        lines.extend(_dry_run_interleaved_lines(spec, _slots))
    elif spec.get("platform") == "linux-cuda":
        lines.extend(_dry_run_linux_cuda_lines(spec, recorded_models, recorded_quants))
    elif spec["procedure"] == "fill-card":
        lines.extend(_dry_run_fill_card_lines(spec, recorded_models))
    else:
        lines.append("argv: " + " ".join(plan_argv(spec)))
        lines.append("not launched")
    needs = spec["needs"]
    flag_map = (("grant", "--grant"), ("npu_session", "--npu-session"), ("cpu_window", "--cpu-window"))
    flags = [flag for key, flag in flag_map if needs[key]]
    if _prompt_built_at_runtime(spec):
        lines.append(
            "prompt built at run time by prompt_eval_count; the final prefix is counted again from a cold load"
        )
    lines.append("a device run would require: " + (", ".join(flags) if flags else "no extra flag"))
    lines.extend(restart_policy_lines())
    lines.append("heartbeat not read; adapters not called")
    lines.append(devices_not_started())
    return "\n".join(lines) + "\n"
