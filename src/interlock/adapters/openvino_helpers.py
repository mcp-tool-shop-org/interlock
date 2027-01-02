"""Pure helpers, pooling, padding, settings, and storage utilities for the OpenVINO adapter."""

from __future__ import annotations

import contextlib
import math
import os
import sys
import threading
from pathlib import Path
from typing import Any

from interlock.adapters.base import AdapterError, StepRequest
from interlock.harness.storage import (
    StorageError,
    default_snapshot_download,
    describe_drive,
    drive_letter,
    hot_snapshot,
)

EMBED_UNIT = "items/s"
GENERATE_UNIT = "tok/s"
_SESSION_NEW_TOKENS = 8
_QUANTS = ("int4", "int8", "fp16", "fp32")

# Level Zero device-loss signature, seen live: nomic NPU 8x1024 reset the
# device mid-run (driver 32.0.100.5540; no Windows event-log entry — the L0
# result code was the only witness).
_LOST_MARKERS = ("ze_result_error_device_lost", "device_lost", "device lost")

# Level Zero native-binary rejection, seen live: E2's Qwen3-Embedding l512
# compile wrote a complete blob and the NPU refused the binary at execute.
_REJECTED_MARKERS = ("ze_result_error_invalid_native_binary", "0x7800000f")

_NO_OPENVINO_WHEELS = (3, 15)  # OpenVINO 2026.4.1 publishes cp313 and cp314 wheels, none for 3.15
_INTEL_RANGE_MESSAGE = "the Intel extra needs Python 3.13 or 3.14 (OpenVINO has no 3.15 wheels yet)"

RECORDED_OUTPUT = {
    "embed": "positions",
    "nli": "labels",
    "rerank": "labels",
}

_POOLING = {
    "BAAI/bge-base-en-v1.5": "cls",
    "BAAI/bge-small-en-v1.5": "cls",
    "nomic-ai/nomic-embed-text-v1.5": "mean",
    "OpenVINO/Qwen3-Embedding-0.6B-fp16-ov": "last",
}

PREFIX_UNCONTROLLED = "library default (uncontrolled)"


def _is_native_binary_rejected(exc: BaseException) -> bool:
    return any(marker in str(exc).lower() for marker in _REJECTED_MARKERS)


def _is_device_lost(exc: BaseException) -> bool:
    text = str(exc).lower()
    if text.startswith("hang:"):  # the same precedence the runner applies
        return False
    return any(marker in text for marker in _LOST_MARKERS)


def _intel_missing(package: str, why: str, suffix: str = "", version: tuple | None = None) -> str:
    """The message for a missing OpenVINO package. On a Python the extra skips (an environment marker), say so."""

    if tuple((sys.version_info if version is None else version)[:2]) >= _NO_OPENVINO_WHEELS:
        return _INTEL_RANGE_MESSAGE
    return f"the '{package}' package {why}; install the intel extra{suffix}"


def parse_model_ref(model: str) -> tuple[str, str | None]:
    """Split "repo@revision" (hub style). Local paths never carry a pin."""
    if "@" in model and not Path(model).exists():
        repo, _, ref = model.rpartition("@")
        if repo and ref:
            return repo, ref
    return model, None


def parse_static_shape(text: object) -> tuple[int, int] | None:
    if text in (None, ""):
        return None
    if isinstance(text, (list, tuple)) and len(text) == 2:
        return int(text[0]), int(text[1])
    parts = str(text).lower().split("x")
    if len(parts) != 2:
        raise AdapterError(f"static_shape {text!r} is not BxL")
    try:
        batch, length = int(parts[0]), int(parts[1])
    except ValueError as exc:
        raise AdapterError(f"static_shape {text!r} is not BxL") from exc
    if batch < 1 or length < 1:
        raise AdapterError(f"static_shape {text!r} needs positive dims")
    return batch, length


def quant_of(model: str, setting: object) -> str:
    for source in (str(setting or ""), model):
        low = source.lower()
        for q in _QUANTS:
            if q in low:
                return q
    return "unrecorded"


def pad_truncate(
    ids: list[int], length: int, pad_id: int, *, allow_truncate: bool = True
) -> tuple[list[int], list[int], int]:
    """Right-pad/truncate to ``length``. Returns (ids, mask, dropped)."""
    dropped = max(0, len(ids) - length)
    if dropped and not allow_truncate:
        raise AdapterError(
            f"the input is {len(ids)} tokens over a static length {length} and the arm sets truncate: false"
        )
    out = list(ids[:length])
    mask = [1] * len(out)
    while len(out) < length:
        out.append(pad_id)
        mask.append(0)
    return out, mask, dropped


def pad_like(values: list[int], length: int, fill: int = 0) -> list[int]:
    """Pad/truncate a parallel field in lockstep with :func:`pad_truncate` (token_type_ids)."""
    return list(values[:length]) + [fill] * max(0, length - len(values))


def pool(matrix, mask, how: str) -> list[float]:
    """how cls|mean over unmasked rows; 'none' takes one logit row.

    Pure Python on purpose: the harness CI has no numpy, and the row count here
    is the sequence length, never large.
    """
    if how == "none" and matrix and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in matrix):
        return [float(x) for x in matrix]
    rows = [[float(x) for x in row] for row in matrix]
    if not rows:
        raise AdapterError("the model returned no rows")
    if how == "none":
        if len(rows) != 1:
            raise AdapterError("pooling none expects one logit row, not a row per position")
        return rows[0]
    if how == "cls":
        return rows[0]
    if how in ("last", "mean") and len(mask) != len(rows):
        raise AdapterError(
            f"the attention mask has {len(mask)} entries but the matrix has {len(rows)} rows"
        )
    if how == "last":  # Qwen3-Embedding's recipe: the last unmasked row
        keep = [i for i, m in enumerate(mask) if m]
        if not keep:
            raise AdapterError("the attention mask is all zeros")
        return rows[keep[-1]]
    total = float(sum(mask))
    if total <= 0:
        raise AdapterError("the attention mask is all zeros")
    acc = [0.0] * len(rows[0])
    for row, keep in zip(rows, mask, strict=True):
        if keep:
            for j, x in enumerate(row):
                acc[j] += x
    return [x / total for x in acc]


def first_batch(exported: list):
    """Drop the batch axis of a real OpenVINO export."""

    if isinstance(exported, list) and exported and isinstance(exported[0], list):
        return exported[0]
    raise AdapterError("the model output has no batch axis")


def normalize(vec) -> list[float]:
    v = [float(x) for x in vec]
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v] if n > 0 else v


def _default_tokenizer_loader(model: str, revision: str | None):
    if not Path(model).is_dir():
        if not isinstance(revision, str) or not revision.strip() or revision.strip().lower() == "unrecorded":
            raise AdapterError(f"refusing unpinned Hugging Face tokenizer download for {model!r}; pin a revision")
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise AdapterError("the 'transformers' package is needed for tokenizers; install the intel extra") from exc
    kwargs = {"revision": revision.strip()} if isinstance(revision, str) and revision.strip() else {}
    return AutoTokenizer.from_pretrained(model, **kwargs)


def _directory_tokenizer_loader(model: str, revision: str | None):
    """``model`` is a resolved snapshot directory. ``local_files_only`` blocks a hub fetch."""

    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise AdapterError("the 'transformers' package is needed for tokenizers; install the intel extra") from exc
    try:
        return AutoTokenizer.from_pretrained(model, local_files_only=True)
    except Exception as exc:
        raise AdapterError(
            "tokenizer is missing under the resolved directory; refusing instead of fetching it"
        ) from exc


class _Settings:
    """request.settings with the harness-added keys split out and Nones gone."""

    def __init__(self, request: StepRequest) -> None:
        raw = dict(request.settings or {})
        self.spec_path = raw.pop("spec", None)
        self.compile_cache = raw.pop("compile_cache", None)
        v = raw.pop("compile_cache_dir", None)
        self.compile_cache_dir = None if v is None else str(v)
        v = raw.pop("call_timeout_s", None)
        self.call_timeout_s = None if v is None else float(v)
        self.values = {k: v for k, v in raw.items() if v is not None}

    def get(self, key: str, default: Any = None) -> Any:
        return self.values.get(key, default)


@contextlib.contextmanager
def _offline_when_hot(s: _Settings):
    """A hot arm must not reach the hub. The directory load is the rule; this is the backstop."""

    if s.get("hf_cache") != "hot":
        yield
        return
    previous = os.environ.get("HF_HUB_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = previous


def _ov_attr(name: str, default: Any) -> Any:
    mod = sys.modules.get("interlock.adapters.openvino")
    return getattr(mod, name, default) if mod is not None else default


def _tell_probe(adapter_obj: Any, path: Path) -> None:
    """Tell the slot probe which drive this load reads, once that directory exists."""

    probe = getattr(adapter_obj, "_slot_probe", None)
    setter = getattr(probe, "set_drive", None)
    if callable(setter):
        setter(_ov_attr("drive_letter", drive_letter)(path))


def _bound(adapter_obj: Any, s: _Settings) -> float:
    """The per-call bound for this request: the run loop's per-arm value when present, else adapter default."""

    return s.call_timeout_s if s.call_timeout_s is not None else adapter_obj.call_timeout_s


def _bounded_call(fn, timeout_s: float):
    """Run one measured call with a hard bound. A hang returns ("hang", None);
    the worker is a daemon and cannot outlive the process.
    """
    box: dict[str, Any] = {}

    def work() -> None:
        try:
            box["value"] = fn()
        except Exception as exc:  # re-raised by the caller
            box["fault"] = exc

    worker = threading.Thread(target=work, name="interlock-ov-call", daemon=True)
    worker.start()
    worker.join(timeout=timeout_s)
    if worker.is_alive():
        return "hang", None
    if "fault" in box:
        raise box["fault"]
    return "ok", box.get("value")


def _compile_config(s: _Settings) -> dict[str, Any]:
    config: dict[str, Any] = {}
    extra = s.get("compile_config")
    if isinstance(extra, dict):
        config.update(extra)
    if s.compile_cache == "fresh" and s.compile_cache_dir:
        config["CACHE_DIR"] = s.compile_cache_dir
    precision = s.get("precision")
    if precision:
        config["INFERENCE_PRECISION_HINT"] = str(precision)
    return config


def _pooling_for(task: str, repo: str) -> str:
    if task != "embed":
        return "none"
    recipe = _POOLING.get(repo)
    if recipe is None:
        raise AdapterError(
            f"no pooling recipe on record for {repo!r}; pooling is per model, "
            "so the recipe (cls|mean) belongs in _POOLING before that arm runs"
        )
    return recipe


def _dynamic_opt_in(settings: _Settings) -> bool:
    return settings.get("dynamic_shape") is True


def _require_static_shape(ov_id: str, static: tuple[int, int] | None, settings: _Settings) -> None:
    """Refuse a dynamic compile on the NPU, and on the iGPU unless the spec opts in."""

    if static is not None:
        return
    if ov_id == "NPU":
        raise AdapterError("the NPU needs a static_shape BxL; dynamic shapes are not supported there")
    if ov_id.upper().startswith("GPU."):
        if _dynamic_opt_in(settings):
            return
        raise AdapterError("the iGPU needs a static_shape BxL; dynamic shapes are not supported there")


def _npu_genai_config(prompt_tokens: int, num_predict: int) -> dict[str, int]:
    """NPU LLM pipeline sizing (openvino-genai 2026.4.1 static KV cache)."""
    return {
        "MAX_PROMPT_LEN": int(prompt_tokens) + 64,
        "MIN_RESPONSE_LEN": int(num_predict) + 32,
    }


def _resolve_snapshot_dir(adapter_obj: Any, model: str, s: _Settings) -> Path:
    repo, revision = parse_model_ref(model)
    local = Path(repo)
    hf_cache = s.get("hf_cache") or "archive"
    if hf_cache == "hot":
        if local.is_dir() or not revision:
            raise AdapterError(
                "hot cache resolves a repo@revision and does not fall back to a local path or the archive"
            )
        try:
            return _ov_attr("hot_snapshot", hot_snapshot)(adapter_obj._hot_root, repo, revision)
        except StorageError as exc:
            raise AdapterError(
                f"hot cache has no copy of {model} under {adapter_obj._hot_root}; refusing instead of downloading"
            ) from exc
    if local.is_dir():
        return local
    download = adapter_obj._snapshot_download or _ov_attr("default_snapshot_download", default_snapshot_download)
    try:
        return Path(download(repo, revision))
    except AdapterError:
        raise
    except Exception as exc:
        raise AdapterError(f"the model {model} could not be fetched: {exc}") from exc


def _note_storage(adapter_obj: Any, s: _Settings, resolved: dict, snapshot: Path, load_dir: Path) -> None:
    """Drive, bus and media, plus the cold-copy drive. No path is recorded."""

    if s.get("hf_cache") is None and s.get("cold_copy") is not True:
        return
    facts = adapter_obj._disk_facts or _ov_attr("describe_drive", describe_drive)
    drive_fn = _ov_attr("drive_letter", drive_letter)
    resolved["storage"] = facts(drive_fn(snapshot))
    resolved["hf_cache"] = s.get("hf_cache") or "archive"
    resolved["cold_copy"] = s.get("cold_copy") is True
    if s.get("cold_copy") is True:
        resolved["cold_copy_drive"] = drive_fn(load_dir)


def _model_dir(model: str) -> Path:
    """openvino-genai loads a whole export directory, not a single file."""
    repo, ref = parse_model_ref(model)
    path = Path(repo)
    if path.is_dir():
        return path
    if not isinstance(ref, str) or not ref.strip() or ref.strip().lower() == "unrecorded":
        raise AdapterError(f"refusing unpinned Hugging Face snapshot download for {model!r}; pin a revision")
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise AdapterError("huggingface_hub is needed for hub model ids") from exc
    try:
        return Path(snapshot_download(repo, revision=ref.strip()))
    except Exception as exc:
        raise AdapterError(f"the model {model} could not be fetched: {exc}") from exc


def _mean(value) -> float:
    """A genai timing as a float. PerfMetrics getters return a MeanStdPair or plain number."""

    return float(getattr(value, "mean", value))


def _pipeline_key(
    model: str,
    ov_id: str,
    compile_config: dict | None,
    prefix_caching: str = "default",
    hf_cache: str | None = None,
    cold_copy: bool = False,
    directory: Path | str | None = None,
) -> tuple:
    """One pipeline per model, device, compile config and where the weights were read."""

    key = (
        model,
        ov_id,
        tuple(sorted((compile_config or {}).items())),
        hf_cache or "archive",
        bool(cold_copy),
        None if directory is None else str(directory),
    )
    return key if prefix_caching == "default" else key + (prefix_caching,)


def _prefix_mode(s: _Settings) -> str:
    """``prefix_caching`` for a generate step: on, off, or default (the library's own)."""

    mode = str(s.get("prefix_caching", "default")).lower()
    return mode if mode in {"on", "off"} else "default"


def _prefix_recorded(mode: str) -> str:
    """The effective value recorded on the row."""

    if mode == "default":
        return PREFIX_UNCONTROLLED
    return f"{mode} (continuous-batching scheduler_config)"
