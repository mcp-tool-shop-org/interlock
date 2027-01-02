"""Fast pure-Python structural validator for ``routing-row.schema.json``.

Mirrors every constraint in ``interlock/schema/routing-row.schema.json`` so
valid rows skip ``jsonschema``'s generic interpreter (and avoid importing
``jsonschema`` altogether during green ``interlock check`` runs). Any row that
fails this fast check falls back to ``Draft202012Validator`` so error paths and
messages remain bit-for-bit identical.
"""

from __future__ import annotations

import math
import re
from typing import Any

_TASKS = frozenset(
    {
        "embed",
        "rerank",
        "nli",
        "generate",
        "engine",
        "offer",
        "verify:grounded",
        "verify:reasoning",
        "verify:math-ladder",
        "judge:planted-error",
        "judge:same-meaning-rewrite",
    }
)
_EXACT_DEVICES = frozenset(
    {
        "NPU",
        "CPU",
        "iGPU",
        "5090",
        "colab:A100-40",
        "colab:A100-80",
        "colab:L4",
        "colab:T4",
        "colab:G4",
    }
)
_COLAB_CARDS = frozenset({"A100-40", "A100-80", "L4", "T4", "G4"})
_OUTCOMES = frozenset(
    {
        "device_lost",
        "hang",
        "native_binary_rejected",
        "compile_rejected",
        "compile_timeout",
        "oom",
        "load_refused",
        "timeout",
        "ctx_exceeded",
        "sampler_error",
        "generation_aborted",
        "unmeasured",
        "load_failed",
    }
)
_ROOT_REQUIRED = frozenset(
    {
        "id",
        "task",
        "model",
        "engine",
        "device",
        "settings",
        "quality",
        "latency",
        "date",
        "repeats",
        "provisional",
        "provenance",
    }
)
_ROOT_ALLOWED = _ROOT_REQUIRED | frozenset(
    {
        "not_for_import",
        "remote_device",
        "artifacts",
        "outcome",
        "cold_load_s",
        "warm",
        "size",
        "size_vram",
        "offload_fraction",
        "reloaded",
        "load_signal",
        "expires_at",
        "parity_valid",
        "partial",
        "aborted",
        "descriptive",
        "model_family",
        "gpu_resident",
        "cost",
        "per_type",
        "notes",
    }
)
_MODEL_REQUIRED = frozenset({"repo_or_tag", "revision_or_digest", "quant", "licence"})
_MODEL_ALLOWED = _MODEL_REQUIRED | frozenset(
    {"size", "size_vram", "offload_fraction", "cold_load_s", "warm", "reloaded"}
)
_ENGINE_KEYS = frozenset({"name", "version"})
_REMOTE_KEYS = frozenset({"provider", "card", "vram_mib", "driver_version", "cuda_version", "pool"})
_SETTINGS_REQUIRED = frozenset({"thinking_level", "num_predict", "num_ctx", "batch", "static_shape", "precision"})
_LATENCY_REQUIRED = frozenset({"cold_ms", "warm_p50_ms", "warm_p95_ms", "throughput", "compile_ms"})
_METRIC_KEYS = frozenset({"name", "value", "n", "interval", "dataset_hash"})
_INTERVAL_KEYS = frozenset({"low", "high", "method"})
_COST_KEYS = frozenset({"seconds", "tokens"})
_PROV_SOURCE_REQUIRED = frozenset({"source_receipt_path", "commit_sha"})
_PROV_SOURCE_ALLOWED = _PROV_SOURCE_REQUIRED | frozenset({"content_sha256"})
_PROV_RUN_REQUIRED = frozenset({"experiment_spec", "run_id"})
_PROV_RUN_ALLOWED = _PROV_RUN_REQUIRED | frozenset({"git_sha", "clean_tree"})

_RUNPOD_RE = re.compile(r"\Arunpod:[A-Za-z0-9][A-Za-z0-9 ._+()-]{0,80}\Z")
_RIG_RE = re.compile(r"\Arig:[A-Za-z0-9][A-Za-z0-9._+()-]{0,40}\Z")
_CARD_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9 ._+()-]{0,40}\Z")
_VERSION_RE = re.compile(r"\A[0-9]+(?:\.[0-9]+)+\Z")
_DATE_RE = re.compile(r"\A[0-9]{4}-[0-9]{2}-[0-9]{2}\Z")
_SHA40_RE = re.compile(r"\A[0-9a-f]{40}\Z")


def _nonempty_str(val: Any) -> bool:
    return isinstance(val, str) and len(val) >= 1


def _opt_str(val: Any) -> bool:
    return val is None or isinstance(val, str)


def _opt_bool(val: Any) -> bool:
    return val is None or isinstance(val, bool)


def _is_int(val: Any, *, minimum: int = 0) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= minimum


def _opt_int(val: Any, *, minimum: int = 0) -> bool:
    return val is None or _is_int(val, minimum=minimum)


def _is_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _opt_num(val: Any, *, minimum: float | None = None, maximum: float | None = None) -> bool:
    if val is None:
        return True
    if not _is_num(val):
        return False
    if minimum is not None and val < minimum:
        return False
    return maximum is None or val <= maximum


def _matches(val: Any, pattern: re.Pattern[str]) -> bool:
    return isinstance(val, str) and "\n" not in val and pattern.fullmatch(val) is not None


def _valid_device(val: Any) -> bool:
    if not isinstance(val, str):
        return False
    if val in _EXACT_DEVICES:
        return True
    return _matches(val, _RUNPOD_RE) or _matches(val, _RIG_RE)


def _valid_model(model: Any) -> bool:
    if not isinstance(model, dict):
        return False
    keys = model.keys()
    if not (_MODEL_REQUIRED <= keys <= _MODEL_ALLOWED):
        return False
    if not all(_nonempty_str(model[k]) for k in _MODEL_REQUIRED):
        return False
    return (
        _opt_int(model.get("size"), minimum=0)
        and _opt_int(model.get("size_vram"), minimum=0)
        and _opt_num(model.get("offload_fraction"), minimum=0.0, maximum=1.0)
        and _opt_num(model.get("cold_load_s"), minimum=0.0)
        and _opt_bool(model.get("warm"))
        and _opt_bool(model.get("reloaded"))
    )


def _valid_engine(engine: Any) -> bool:
    if not isinstance(engine, dict) or engine.keys() != _ENGINE_KEYS:
        return False
    return _nonempty_str(engine["name"]) and _nonempty_str(engine["version"])


def _valid_remote_device(remote: Any) -> bool:
    if remote is None:
        return True
    if not isinstance(remote, dict) or remote.keys() != _REMOTE_KEYS:
        return False
    card = remote["card"]
    return (
        remote["provider"] in ("colab", "rig")
        and (card in _COLAB_CARDS or _matches(card, _CARD_RE))
        and _is_int(remote["vram_mib"], minimum=1)
        and _matches(remote["driver_version"], _VERSION_RE)
        and _matches(remote["cuda_version"], _VERSION_RE)
        and _nonempty_str(remote["pool"])
    )


_SETTINGS_OPT_STR = (
    "thinking_level",
    "static_shape",
    "precision",
    "quote_rule_source",
    "offrig_version",
    "prompt_token_method",
    "load_signal",
    "expires_at",
    "last_engine_status",
)
_SETTINGS_OPT_INT0 = (
    "num_predict",
    "num_ctx",
    "prompt_tokens",
    "prompt_tokens_target",
    "prompt_token_search",
    "prompt_token_cold",
    "truncated_tokens",
    "size",
    "size_vram",
)
_SETTINGS_OPT_INT1 = ("batch", "quote_rule", "ladder_version")


def _valid_settings(settings: Any) -> bool:
    if not isinstance(settings, dict) or not (_SETTINGS_REQUIRED <= settings.keys()):
        return False
    if not all(_opt_str(settings.get(k)) for k in _SETTINGS_OPT_STR):
        return False
    if not all(_opt_int(settings.get(k), minimum=0) for k in _SETTINGS_OPT_INT0):
        return False
    if not all(_opt_int(settings.get(k), minimum=1) for k in _SETTINGS_OPT_INT1):
        return False
    snap = settings.get("price_snapshot")
    if snap is not None and not _matches(snap, _DATE_RE):
        return False
    return (
        _opt_num(settings.get("cold_load_s"), minimum=0.0)
        and _opt_bool(settings.get("warm"))
        and _opt_num(settings.get("offload_fraction"), minimum=0.0, maximum=1.0)
        and _opt_bool(settings.get("reloaded"))
        and _opt_num(settings.get("load_cap_s"), minimum=0.0)
    )


def _valid_metric(item: Any) -> bool:
    if not isinstance(item, dict) or item.keys() != _METRIC_KEYS:
        return False
    interval = item["interval"]
    if not isinstance(interval, dict) or interval.keys() != _INTERVAL_KEYS:
        return False
    return (
        _nonempty_str(item["name"])
        and _opt_num(item["value"])
        and _is_int(item["n"], minimum=0)
        and _nonempty_str(item["dataset_hash"])
        and _is_num(interval["low"])
        and _is_num(interval["high"])
        and _nonempty_str(interval["method"])
    )


def _valid_latency(latency: Any) -> bool:
    if not isinstance(latency, dict) or not (_LATENCY_REQUIRED <= latency.keys()):
        return False
    for k in ("cold_ms", "warm_p50_ms", "warm_p95_ms", "compile_ms", "first_call_ms", "compile_warm_reload_ms"):
        if not _opt_num(latency.get(k), minimum=0.0):
            return False
    return _opt_num(latency.get("throughput")) and _opt_str(latency.get("throughput_unit"))


def _valid_provenance(prov: Any) -> bool:
    if not isinstance(prov, dict):
        return False
    keys = prov.keys()
    if _PROV_SOURCE_REQUIRED <= keys <= _PROV_SOURCE_ALLOWED:
        return (
            _nonempty_str(prov["source_receipt_path"])
            and _opt_str(prov["commit_sha"])
            and ("content_sha256" not in prov or _nonempty_str(prov["content_sha256"]))
        )
    if _PROV_RUN_REQUIRED <= keys <= _PROV_RUN_ALLOWED:
        return (
            _nonempty_str(prov["experiment_spec"])
            and _nonempty_str(prov["run_id"])
            and ("git_sha" not in prov or _matches(prov["git_sha"], _SHA40_RE))
            and ("clean_tree" not in prov or isinstance(prov["clean_tree"], bool))
        )
    return False


def _valid_optional_containers(row: dict[str, Any]) -> bool:
    if "remote_device" in row and not _valid_remote_device(row["remote_device"]):
        return False
    if "artifacts" in row and not isinstance(row["artifacts"], dict):
        return False
    if "cost" in row:
        cost = row["cost"]
        if not isinstance(cost, dict) or cost.keys() != _COST_KEYS:
            return False
        if not (_opt_num(cost["seconds"], minimum=0.0) and _opt_int(cost["tokens"], minimum=0)):
            return False
    if "per_type" in row:
        per_type = row["per_type"]
        if not isinstance(per_type, dict) or not all(_valid_metric(v) for v in per_type.values()):
            return False
    return True


def _valid_optional_root_fields(row: dict[str, Any]) -> bool:
    if "not_for_import" in row and row["not_for_import"] is not True:
        return False
    if "outcome" in row and row["outcome"] not in _OUTCOMES:
        return False
    if "notes" in row and not isinstance(row["notes"], str):
        return False
    if any(k in row and not isinstance(row[k], bool) for k in ("parity_valid", "partial", "aborted", "descriptive")):
        return False
    if not _valid_optional_containers(row):
        return False
    return (
        _opt_num(row.get("cold_load_s"), minimum=0.0)
        and _opt_bool(row.get("warm"))
        and _opt_int(row.get("size"), minimum=0)
        and _opt_int(row.get("size_vram"), minimum=0)
        and _opt_num(row.get("offload_fraction"), minimum=0.0, maximum=1.0)
        and _opt_bool(row.get("reloaded"))
        and _opt_str(row.get("load_signal"))
        and _opt_str(row.get("expires_at"))
        and _opt_str(row.get("model_family"))
        and _opt_bool(row.get("gpu_resident"))
    )


def is_valid_routing_row(row: Any) -> bool:
    """Return True iff ``row`` satisfies every constraint in ``routing-row.schema.json``."""

    if not isinstance(row, dict):
        return False
    keys = row.keys()
    if not (_ROOT_REQUIRED <= keys <= _ROOT_ALLOWED):
        return False
    device = row["device"]
    if not (_nonempty_str(row["id"]) and row["task"] in _TASKS and _valid_device(device)):
        return False
    if device.startswith("rig:") and "not_for_import" not in row:
        return False
    quality = row["quality"]
    if not isinstance(quality, list) or not all(_valid_metric(item) for item in quality):
        return False
    return (
        _valid_model(row["model"])
        and _valid_engine(row["engine"])
        and _valid_settings(row["settings"])
        and _valid_latency(row["latency"])
        and _matches(row["date"], _DATE_RE)
        and _is_int(row["repeats"], minimum=1)
        and isinstance(row["provisional"], bool)
        and _valid_provenance(row["provenance"])
        and _valid_optional_root_fields(row)
    )
