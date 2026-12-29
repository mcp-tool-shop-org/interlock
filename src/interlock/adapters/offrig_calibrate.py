"""Plan an ``offrig verify calibrate`` invocation.

The command is the one at offrig ``751fb1d`` (``crates/offrig-cli/src/verify_cmd.rs``,
``CalibrateArgs``). ``--project`` is a scratch directory, because opening a project
migrates its store. The URL stays on loopback. ``gpu_cost_hr`` stays 0.

Nothing here launches offrig. A caller that wants a real run passes an executor.
Dry-run and the tests do not.
"""

from __future__ import annotations

import tempfile
from pathlib import Path, PurePosixPath, PureWindowsPath

from interlock.adapters.base import AdapterError, StepRequest, StepResult
from interlock.paths import configured, validate_segment

LOOPBACK = frozenset({"http://127.0.0.1:11434", "http://127.0.0.1:11490"})
THINKING = frozenset({"off", "on", "low", "medium", "high"})


def scratch_root() -> str:
    """The scratch directory offrig opens as its project: ``INTERLOCK_SCRATCH_ROOT``, else ``[paths] scratch_root`` in
    ``interlock.toml``, else ``interlock-scratch`` under the system temp directory."""

    found = configured("INTERLOCK_SCRATCH_ROOT", "scratch_root")
    return found or (Path(tempfile.gettempdir()) / "interlock-scratch").as_posix()


def scratch_project(experiment_id: str) -> str:
    if not isinstance(experiment_id, str) or not experiment_id.strip():
        raise AdapterError("a scratch project needs an experiment id")
    name = experiment_id.strip()
    if name.startswith("."):
        raise AdapterError(f"{experiment_id} is not a single scratch name")
    try:
        validate_segment(name, label="experiment_id")
    except ValueError as exc:
        raise AdapterError(f"{experiment_id} is not a single scratch name") from exc
    return f"{scratch_root()}/{name}"


def _validate_gold_path(gold: object) -> str:
    if not isinstance(gold, str) or not gold or not gold.strip():
        raise AdapterError("calibrate needs a gold path inside the repo")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in gold):
        raise AdapterError("calibrate needs a gold path inside the repo")
    if gold.startswith("-") or gold.lstrip().startswith("-"):
        raise AdapterError("calibrate gold path must not start with '-'")
    if (
        gold.startswith(("/", "\\"))
        or ":" in gold
        or Path(gold).is_absolute()
        or PurePosixPath(gold).is_absolute()
        or PureWindowsPath(gold).is_absolute()
        or bool(PureWindowsPath(gold).drive)
    ):
        raise AdapterError("calibrate needs a gold path inside the repo")
    if ".." in gold.replace("\\", "/").split("/"):
        raise AdapterError("calibrate needs a gold path inside the repo")
    return gold


def plan_argv(spec: dict) -> list[str]:
    """Argv for ``offrig verify calibrate``. This does not run it."""

    model = spec.get("model")
    if not isinstance(model, str) or not model:
        raise AdapterError("calibrate needs a model")
    lowered = model.lower()
    if ":cloud" in lowered or lowered.endswith("-cloud"):
        raise AdapterError(f"cloud model tags are refused ({model})")
    url = spec.get("url", "http://127.0.0.1:11434")
    if url not in LOOPBACK:
        raise AdapterError("calibrate stays on loopback Ollama")
    if spec.get("gpu_cost_hr", 0) != 0:
        raise AdapterError("gpu_cost_hr must be 0; this adapter does not price a rental")
    gold = _validate_gold_path(spec.get("gold"))
    think = spec.get("think", "off")
    if think not in THINKING:
        raise AdapterError(f"think {think!r} is not one offrig accepts")
    num_predict = spec.get("num_predict", 128)
    if not isinstance(num_predict, int) or num_predict < 1:
        raise AdapterError("num_predict must be a positive integer")
    return [
        "offrig",
        "verify",
        "calibrate",
        "--project",
        scratch_project(spec["id"]),
        "--model",
        model,
        "--url",
        url,
        "--think",
        think,
        "--gpu-cost-hr",
        "0",
        "--num-predict",
        str(num_predict),
        gold,
    ]


class OffrigCalibrateAdapter:
    """Builds the argv. Launches only when an executor was passed in."""

    def __init__(self, *, executor=None):
        self.executor = executor

    def run(self, request: StepRequest) -> StepResult:
        spec = dict(request.settings)
        spec.setdefault("id", request.step_id)
        spec.setdefault("model", request.model)
        argv = plan_argv(spec)
        if self.executor is None:
            raise AdapterError("offrig verify calibrate is not launched without an executor")
        code = self.executor(argv)
        if code != 0:
            return StepResult(ok=False, error=f"offrig exited {code}")
        return StepResult(ok=True)

    def unload(self, model: str, device: str | None = None) -> None:
        return None
