"""Constants, errors, GPU probing, loopback validation, and host-RAM projection for Linux CUDA."""

from __future__ import annotations

import contextvars
import ipaddress
import itertools
import json
import math
import re
import socket
import subprocess
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from interlock.devices import COLAB_CARDS, RemoteDeviceIdentity


def _lc_attr(name: str, default: Any) -> Any:
    """Resolve an attribute through ``interlock.harness.linux_cuda`` so monkeypatches on the facade take effect."""

    mod = sys.modules.get("interlock.harness.linux_cuda")
    return getattr(mod, name, default) if mod is not None else default


UNRECORDED = "unrecorded"
FAILURE_CLASSES = ("oom", "load_refused", "timeout", "ctx_exceeded")
# A cell that was not measured. It says nothing about what the card can load, so it is not a capability outcome and
# a spec cannot pre-register it (spec.py checks FAILURE_CLASSES, which stays the capability set).
MEASUREMENT_FAILURE_CLASSES = ("sampler_error", "generation_aborted", "unmeasured", "load_failed")
ROW_FAILURE_CLASSES = FAILURE_CLASSES + MEASUREMENT_FAILURE_CLASSES
GENERATE_PROMPT_LENGTHS = (512, 1024, 2048, 4096, 8192, 16384, 32768)
GENERATE_CONCURRENCIES = (1, 4, 8)
GENERATE_LADDER_VERSION = 4
HOST_RAM_PROJECTION_SAFETY = 1.05
CGROUP_MEMORY_MAX = Path("/sys/fs/cgroup/memory.max")
THROUGHPUT_TASKS = ("embed", "rerank", "nli")
THROUGHPUT_BATCH_SIZES = (1, 8, 32)
THROUGHPUT_TOKEN_LENGTHS = (128, 510)
THROUGHPUT_SEED = "The switchyard parity check measures every batch on the same text. "
THROUGHPUT_INPUTS_REL = "experiments/c2-throughput/inputs.json"
THROUGHPUT_INPUTS_SHA256 = "48f5905ddcb24f66d9a6cd59ff2376e8766db3f8ebd4aa1e141f2fb290332966"
THROUGHPUT_INPUTS_RESOURCE = "data/c2-throughput-inputs.json"
_THROUGHPUT_MODEL_ALIASES: dict[str, str] = {
    "nomic-ai/nomic-embed-text-v1.5": "nomic-ai/nomic-embed-text-v1.5",
    "nomic-embed-text:137m-v1.5-fp16": "nomic-ai/nomic-embed-text-v1.5",
    "nomic-ai-nomic-embed-text-v1.5-fp16": "nomic-ai/nomic-embed-text-v1.5",
    "BAAI/bge-base-en-v1.5": "BAAI/bge-base-en-v1.5",
    "baai-bge-base-en-v1.5-fp16": "BAAI/bge-base-en-v1.5",
    "baai-bge-base-en-v1.5": "BAAI/bge-base-en-v1.5",
    "Qwen/Qwen3-Embedding-0.6B": "Qwen/Qwen3-Embedding-0.6B",
    "qwen3-embedding:0.6b-fp16": "Qwen/Qwen3-Embedding-0.6B",
    "qwen-qwen3-embedding-0.6b-fp16": "Qwen/Qwen3-Embedding-0.6B",
    "BAAI/bge-reranker-v2-m3": "BAAI/bge-reranker-v2-m3",
    "baai-bge-reranker-v2-m3-fp16": "BAAI/bge-reranker-v2-m3",
    "cross-encoder/nli-deberta-v3-base": "cross-encoder/nli-deberta-v3-base",
    "cross-encoder-nli-deberta-v3-base-fp16": "cross-encoder/nli-deberta-v3-base",
}
FORBIDDEN_SHARED_PORTS = frozenset({11434, 11490})
COLAB_CARD_VRAM_MIB_RANGES: dict[str, tuple[int, int]] = {
    "T4": (14000, 17000),
    "L4": (21000, 26000),
    "A100-40": (38000, 44000),
    "A100-80": (76000, 86000),
    "G4": (90000, 104000),
}
_CANONICAL_CARD_VRAM_MIB: dict[str, int] = {
    "colab:T4": 15360,
    "colab:L4": 23034,
    "colab:A100-40": 40960,
    "colab:A100-80": 81920,
    "colab:G4": 98304,
}
_CUDA_HEADER = re.compile(r"CUDA\s+(?:UMD\s+)?Version\s*:\s*([0-9]+\.[0-9]+)")
READY_POLL_TIMEOUT_S = 2.0  # one readiness poll; the whole wait is ``ready_timeout_s``

_LADDER_WORDS = (
    "river stone market lantern copper garden window harbor bridge forest letter engine ribbon valley candle "
    "mirror anchor meadow thread summit orchard compass velvet harvest signal marble island kettle pepper "
    "falcon ladder quartz pasture saddle timber violet walnut yarrow zephyr amber basket cobalt dune ember "
    "fjord glacier hollow indigo jasper kiln lagoon mosaic nectar opal prairie quiver reef sparrow tundra"
).split()
LADDER_CTX_MARGIN = 64
LADDER_PROBE_WORDS = (64, 192)  # small enough never to overflow a window
LADDER_TOKEN_TOLERANCE = 0.02  # the evaluated prompt must be within 2% of the target
PREFILL_TOK_S_CEILING = 250_000.0
CALIBRATION_TIMEOUT_S = 300
REQUEST_TIMEOUT_FACTOR = 3
REQUEST_TIMEOUT_DECODE_ALLOWANCE_S = 60
REQUEST_TIMEOUT_FLOOR_S = 120
REQUEST_TIMEOUT_CEILING_S = 900
CELL_WALL_S = 1800
CELL_DEADLINE_S = 2 * CELL_WALL_S
SAMPLER_TIMEOUT_S = 30.0
NVIDIA_SMI_TIMEOUT_S = 10.0
NVIDIA_SMI_ARGV = ("nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits")
_LADDER_INSTRUCTION = "In two or three sentences, describe a quiet town by a river."
_CELL_COUNTER = itertools.count(1)


class LinuxCudaError(Exception):
    """Refusal or probe error in the Linux CUDA measuring path."""


# The cell a call belongs to. A cell's thread and its pass workers set it to the server's epoch when the cell begins; a
# call that carries an old epoch is refused. When a cell's outer deadline fires its thread is abandoned, not stopped, so
# without this its next request would land in the following cell.
_CELL_EPOCH: contextvars.ContextVar[int | None] = contextvars.ContextVar("interlock_cell_epoch", default=None)
_ACTIVE_LADDER_STEP: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "interlock_active_ladder_step", default=None
)


class StaleCell(Exception):
    """A call from a cell that has ended reached the server. It is refused and never recorded as a row."""


def _check_epoch(current: int) -> None:
    bound = _CELL_EPOCH.get()
    if bound is not None and bound != current:
        raise StaleCell(f"a call from cell epoch {bound} reached the server in epoch {current}")


class LinuxShapeFailure(Exception):
    """A measured shape failed on the remote card and must be recorded as a failure row."""

    def __init__(
        self,
        failure_class: str,
        reason: str,
        *,
        peak_mib: int | None = None,
        evidence: dict[str, Any] | None = None,
    ) -> None:
        if failure_class not in ROW_FAILURE_CLASSES:
            raise LinuxCudaError(
                f"unknown Linux CUDA failure class {failure_class!r}; expected one of {ROW_FAILURE_CLASSES}"
            )
        if not isinstance(reason, str) or not reason.strip():
            raise LinuxCudaError("LinuxShapeFailure requires a non-empty reason")
        super().__init__(f"{failure_class}: {reason.strip()}")
        self.failure_class = failure_class
        self.reason = reason.strip()
        self.peak_mib = peak_mib
        self.evidence = evidence  # what the failure was read from, put in the row (offload, request_timeout_s)


@dataclass(frozen=True)
class LinuxGpuReading:
    card: str
    used_mib: int
    total_mib: int
    driver_version: str
    cuda_version: str
    pool: str

    def to_remote_identity(self) -> RemoteDeviceIdentity:
        return RemoteDeviceIdentity(
            provider="colab",
            card=self.card,
            vram_mib=self.total_mib,
            driver_version=self.driver_version,
            cuda_version=self.cuda_version,
            pool=self.pool,
        )


def map_card_name(raw_name: str, total_mib: int) -> str:
    """Map an NVML or ``nvidia-smi`` GPU name and VRAM total to a canonical Colab card token."""

    upper = raw_name.strip().upper()
    card: str | None = None
    if upper in COLAB_CARDS:
        card = upper
    elif "A100" in upper:
        if "40GB" in upper:
            card = "A100-40"
        elif "80GB" in upper:
            card = "A100-80"
        else:
            card = "A100-80" if total_mib >= 60000 else "A100-40"
    elif "L4" in upper and "L40" not in upper:
        card = "L4"
    elif "T4" in upper:
        card = "T4"
    elif "G4" in upper or "RTX PRO 6000" in upper or "BLACKWELL" in upper:
        card = "G4"
    if card is None:
        raise LinuxCudaError(f"unrecognized Colab GPU name {raw_name!r} ({total_mib} MiB)")
    low_mib, high_mib = COLAB_CARD_VRAM_MIB_RANGES[card]
    if isinstance(total_mib, bool) or not isinstance(total_mib, int) or not (low_mib <= total_mib <= high_mib):
        raise LinuxCudaError(
            f"VRAM {total_mib} MiB for {raw_name!r} does not match {card} range [{low_mib}, {high_mib}] MiB"
        )
    return card


def compute_abort_mib(total_vram_mib: int, abort_fraction: float) -> int:
    """Compute the card-specific abort line as ``floor(total_vram_mib * abort_fraction)``."""

    if isinstance(total_vram_mib, bool) or not isinstance(total_vram_mib, int) or total_vram_mib <= 0:
        raise LinuxCudaError("total_vram_mib must be a positive integer")
    if (
        isinstance(abort_fraction, bool)
        or not isinstance(abort_fraction, (int, float))
        or not (0.50 <= float(abort_fraction) < 1.0)
    ):
        raise LinuxCudaError("abort_fraction must be in [0.50, 1.0)")
    return int(math.floor(total_vram_mib * float(abort_fraction)))


def probe_nvidia_smi(
    *,
    runner: Callable[[list[str]], str],
    pool: str = "us-central1-a",
) -> LinuxGpuReading:
    """Read GPU identity, residency/used MiB, total MiB, driver and CUDA version via ``nvidia-smi``."""

    def _run(argv: list[str]) -> str:
        try:
            return runner(argv)
        except (OSError, subprocess.SubprocessError) as exc:
            detail = (getattr(exc, "stderr", None) or "").strip() or str(exc)
            raise LinuxCudaError(f"REFUSED: no NVIDIA GPU available via nvidia-smi: {detail}") from exc

    query_out = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.used,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ]
    )
    lines = [line.strip() for line in query_out.splitlines() if line.strip()]
    if len(lines) != 1:
        raise LinuxCudaError(f"expected 1 GPU row from nvidia-smi, got {len(lines)}")
    parts = [part.strip() for part in lines[0].split(",")]
    if len(parts) != 4:
        raise LinuxCudaError(f"malformed nvidia-smi CSV row: {lines[0]!r}")
    raw_name, used_str, total_str, driver_version = parts
    try:
        used_mib = int(float(used_str))
        total_mib = int(float(total_str))
    except ValueError as exc:
        raise LinuxCudaError(f"non-numeric VRAM reading in {lines[0]!r}") from exc

    header_out = _run(["nvidia-smi"])
    match = _CUDA_HEADER.search(header_out)
    if match is None:
        raise LinuxCudaError("nvidia-smi header did not report CUDA Version")
    cuda_version = match.group(1)
    card = map_card_name(raw_name, total_mib)
    return LinuxGpuReading(
        card=card,
        used_mib=used_mib,
        total_mib=total_mib,
        driver_version=driver_version,
        cuda_version=cuda_version,
        pool=pool,
    )


def probe_nvml(*, nvml: Any, pool: str = "us-central1-a", index: int = 0) -> LinuxGpuReading:
    """Read GPU identity, used/total MiB, driver and CUDA version from an NVML module."""

    nvml.nvmlInit()
    try:
        handle = nvml.nvmlDeviceGetHandleByIndex(index)
        raw_name = nvml.nvmlDeviceGetName(handle)
        if isinstance(raw_name, bytes):
            raw_name = raw_name.decode("utf-8")
        mem = nvml.nvmlDeviceGetMemoryInfo(handle)
        used_mib = int(mem.used) // (1024 * 1024)
        total_mib = int(mem.total) // (1024 * 1024)
        driver = nvml.nvmlSystemGetDriverVersion()
        if isinstance(driver, bytes):
            driver = driver.decode("utf-8")
        cuda_raw = int(nvml.nvmlSystemGetCudaDriverVersion_v2())
        cuda_major = cuda_raw // 1000
        cuda_minor = (cuda_raw % 1000) // 10
        cuda_version = f"{cuda_major}.{cuda_minor}"
    finally:
        nvml.nvmlShutdown()
    card = map_card_name(str(raw_name), total_mib)
    return LinuxGpuReading(
        card=card,
        used_mib=used_mib,
        total_mib=total_mib,
        driver_version=str(driver),
        cuda_version=cuda_version,
        pool=pool,
    )


def _default_nvidia_smi_runner(argv: list[str]) -> str:
    timeout_s = float(_lc_attr("NVIDIA_SMI_TIMEOUT_S", NVIDIA_SMI_TIMEOUT_S))
    proc = subprocess.run(argv, check=True, capture_output=True, text=True, timeout=timeout_s)  # noqa: S603
    return proc.stdout


def _probe_with_timeout(call: Callable[[], LinuxGpuReading], timeout_s: float) -> LinuxGpuReading:
    """Run a GPU probe on a daemon thread so a hung driver/NVML call cannot stall the run forever."""

    outcome: dict[str, Any] = {}

    def _worker() -> None:
        try:
            outcome["value"] = call()
        except BaseException as exc:  # noqa: BLE001
            outcome["error"] = exc

    thread = threading.Thread(target=_worker, name="interlock-gpu-probe", daemon=True)
    thread.start()
    thread.join(timeout_s)
    if thread.is_alive():
        raise LinuxCudaError(f"GPU probe timed out after {timeout_s:g}s")
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]


def probe_linux_gpu(
    *,
    nvml_module: Any | None = None,
    runner: Callable[[list[str]], str] | None = None,
    pool: str | None = None,
) -> tuple[RemoteDeviceIdentity, Callable[[], tuple[int, int]]]:
    """Probe the active Linux CUDA GPU via NVML or ``nvidia-smi`` and return ``(identity, sample_fn)``."""

    resolved_pool = pool or "us-central1-a"
    probe_timeout_s = float(_lc_attr("NVIDIA_SMI_TIMEOUT_S", NVIDIA_SMI_TIMEOUT_S))

    def tagged(sampler: Callable[[], tuple[int, int]], kind: str) -> Callable[[], tuple[int, int]]:
        sampler.sampler_kind = kind  # type: ignore[attr-defined]
        return sampler

    if nvml_module is not None:
        reading = _probe_with_timeout(lambda: probe_nvml(nvml=nvml_module, pool=resolved_pool), probe_timeout_s)
        return reading.to_remote_identity(), tagged(
            lambda: (
                probe_nvml(nvml=nvml_module, pool=resolved_pool).used_mib,
                reading.total_mib,
            ),
            "nvml",
        )
    try:
        import pynvml

        reading = _probe_with_timeout(lambda: probe_nvml(nvml=pynvml, pool=resolved_pool), probe_timeout_s)
        return reading.to_remote_identity(), tagged(
            lambda: (
                probe_nvml(nvml=pynvml, pool=resolved_pool).used_mib,
                reading.total_mib,
            ),
            "nvml",
        )
    except Exception:
        active_runner = runner or _lc_attr("_default_nvidia_smi_runner", _default_nvidia_smi_runner)
        reading = probe_nvidia_smi(runner=active_runner, pool=resolved_pool)
        return reading.to_remote_identity(), tagged(
            lambda: (
                probe_nvidia_smi(runner=active_runner, pool=resolved_pool).used_mib,
                reading.total_mib,
            ),
            "nvidia-smi",
        )


def _localhost_resolves_only_to_loopback() -> bool:
    try:
        infos = socket.getaddrinfo("localhost", None)
    except OSError:
        return False
    if not infos:
        return False
    for info in infos:
        sockaddr = info[4]
        raw_ip = str(sockaddr[0]).split("%", 1)[0]
        try:
            addr = ipaddress.ip_address(raw_ip)
        except ValueError:
            return False
        if addr not in (ipaddress.IPv4Address("127.0.0.1"), ipaddress.IPv6Address("::1")):
            return False
    return True


def _split_loopback_host(host: str) -> tuple[str, str, bool]:
    if host.startswith("["):
        if "]:" not in host:
            raise LinuxCudaError(f"host must include port: {host!r}")
        bracket_host, port_text = host.rsplit(":", 1)
        if not (bracket_host.startswith("[") and bracket_host.endswith("]")):
            raise LinuxCudaError(f"refusing non-loopback Ollama host {host!r}")
        return bracket_host[1:-1], port_text, True
    if ":" not in host:
        raise LinuxCudaError(f"host must include port: {host!r}")
    if host.count(":") != 1 or "[" in host or "]" in host:
        raise LinuxCudaError(
            f"refusing non-loopback Ollama host {host!r}; only 127.0.0.1, [::1], or loopback localhost is allowed"
        )
    hostname, port_text = host.rsplit(":", 1)
    return hostname, port_text, False


def validate_loopback_ollama_host(host: str) -> tuple[str, int]:
    """Validate that ``host`` is ``127.0.0.1:<port>``, ``[::1]:<port>``, or loopback ``localhost:<port>``."""

    if (
        not isinstance(host, str)
        or not host
        or host != host.strip()
        or any(ch in host for ch in ("/", "\\", "@", "?", "#", " ", "\t", "\r", "\n"))
    ):
        raise LinuxCudaError(f"refusing non-loopback Ollama host {host!r}")
    hostname, port_text, is_bracketed_v6 = _split_loopback_host(host)
    if not (port_text.isascii() and port_text.isdigit()):
        raise LinuxCudaError(f"invalid port in Ollama host {host!r}")
    port = int(port_text)
    if port < 1 or port > 65535:
        raise LinuxCudaError(f"invalid port in Ollama host {host!r}")
    if port in FORBIDDEN_SHARED_PORTS:
        raise LinuxCudaError(
            f"refusing shared port {port}; Linux harness must launch its own Ollama on a dedicated port"
        )
    if is_bracketed_v6:
        if hostname != "::1":
            raise LinuxCudaError(
                f"refusing non-loopback Ollama host {host!r}; only [::1] is allowed for IPv6 loopback"
            )
        return hostname, port
    if hostname == "127.0.0.1":
        return hostname, port
    if hostname == "localhost":
        if not _localhost_resolves_only_to_loopback():
            raise LinuxCudaError(
                f"refusing non-loopback Ollama host {host!r}; localhost did not resolve exclusively to loopback"
            )
        return hostname, port
    raise LinuxCudaError(
        f"refusing non-loopback Ollama host {host!r}; only 127.0.0.1, [::1], or loopback localhost is allowed"
    )


def _validate_loopback_ollama_url(url: str) -> None:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "http" or parsed.username is not None or parsed.password is not None or not parsed.netloc:
        raise LinuxCudaError(f"refusing non-loopback Ollama URL {url!r}")
    try:
        validate_loopback_ollama_host(parsed.netloc)
    except LinuxCudaError as exc:
        raise LinuxCudaError(f"refusing non-loopback Ollama URL {url!r}: {exc}") from exc


def _default_http_get(url: str, timeout: float = 30.0) -> dict[str, Any]:
    _validate_loopback_ollama_url(url)
    req = urllib.request.Request(url, method="GET")  # noqa: S310
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return json.loads(resp.read().decode("utf-8"))


def _default_http_post(url: str, payload: dict[str, Any], timeout: float = 120.0) -> dict[str, Any]:
    _validate_loopback_ollama_url(url)
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(  # noqa: S310
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict) and parsed.get("error"):
                return parsed
        except json.JSONDecodeError:
            pass
        return {"error": f"HTTP {exc.code}: {raw.strip() or exc.reason}"}


_OFFLOADED = re.compile(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers")
_CPU_KV = re.compile(r"CPU KV buffer size\s*=\s*([\d.]+)\s*MiB")
_CPU_MAPPED = re.compile(r"CPU_Mapped model buffer size\s*=\s*([\d.]+)\s*MiB")
_SYSTEM_MEMORY = re.compile(r'msg="system memory"[^\n]*?total="([\d.]+)\s*(GiB|MiB)"')
_N_CTX = re.compile(r"llama_context:\s*n_ctx\s*=\s*(\d+)")
_KV_SIZE = re.compile(r"llama_kv_cache:\s*size\s*=\s*([\d.]+)\s*MiB")
_GPU_KV = re.compile(r"CUDA\d+ KV buffer size\s*=\s*([\d.]+)\s*MiB")


def parse_load_report(text: str) -> dict[str, Any]:
    """The latest model load in an Ollama server log: layers on the GPU, host KV and mapped weights, system memory."""

    starts = [m.start() for m in re.finditer(r"load_tensors: loading model tensors", text)] or [
        m.start() for m in _OFFLOADED.finditer(text)
    ]
    system_all = list(_SYSTEM_MEMORY.finditer(text))
    start = starts[-1] if starts else len(text)
    if system_all and system_all[-1].start() > start:
        start = len(text)  # the latest load logged its system memory and no block: an empty block
        system = [system_all[-1].groups()]
    else:
        before = [m for m in system_all if m.start() < start] if starts else system_all
        system = [before[-1].groups()] if before else []
    block = text[start:]
    layers = _OFFLOADED.findall(block)
    cpu_kv = [float(v) for v in _CPU_KV.findall(block)]
    mapped = [float(v) for v in _CPU_MAPPED.findall(block)]
    n_ctx = _N_CTX.search(block)
    kv_size = _KV_SIZE.search(block)
    gpu_kv = [float(v) for v in _GPU_KV.findall(block)]
    system_mib, margin = None, 0.0
    if system:
        amount, unit = system[-1]
        system_mib = float(amount) * (1024.0 if unit == "GiB" else 1.0)
        margin = 51.2 if unit == "GiB" else 0.0
    return {
        "layers_on_gpu": int(layers[-1][0]) if layers else None,
        "layers_total": int(layers[-1][1]) if layers else None,
        "cpu_kv_mib": sum(cpu_kv) if cpu_kv else None,
        "cpu_mapped_mib": sum(mapped) if mapped else None,
        "system_total_mib": system_mib,
        "system_total_margin_mib": margin,
        "n_ctx": int(n_ctx.group(1)) if n_ctx else None,
        "kv_total_mib": float(kv_size.group(1)) if kv_size else None,
        "gpu_kv_mib": sum(gpu_kv) if gpu_kv else (0.0 if kv_size else None),
    }


class HostRamSafetyError(LinuxCudaError):
    """The host-RAM safety factor is not a finite number above 0. It carries the repo's code, message and hint."""

    def __init__(self, message: str, hint: str, code: str = "host_ram_safety_invalid") -> None:
        super().__init__(f"{code}: {message}\nhint: {hint}")
        self.code = code
        self.message = message
        self.hint = hint


def parse_host_ram_safety(value: Any) -> float:
    """The factor, ``HOST_RAM_PROJECTION_SAFETY`` when none is given; a finite number greater than 0 otherwise."""

    if value is None:
        return HOST_RAM_PROJECTION_SAFETY
    hint = "pass a factor such as 1.05; 1.0 projects without a margin, a larger one refuses earlier"
    if isinstance(value, bool):
        raise HostRamSafetyError(f"the host-RAM safety factor must be a number greater than 0, got {value!r}", hint)
    try:
        factor = float(value)
    except (TypeError, ValueError):
        raise HostRamSafetyError(
            f"the host-RAM safety factor must be a number greater than 0, got {value!r}", hint
        ) from None
    if not math.isfinite(factor) or factor <= 0:
        raise HostRamSafetyError(
            f"the host-RAM safety factor must be a finite number greater than 0, got {value!r}", hint
        )
    return factor


def cgroup_memory_limit_mib(path: Path | None = None) -> float | None:
    """The cgroup's ``memory.max`` in MiB, or None when it is unreadable, ``max`` or not a positive whole number."""

    target = path if path is not None else _lc_attr("CGROUP_MEMORY_MAX", CGROUP_MEMORY_MAX)
    try:
        text = target.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return None
    if not text.isdigit() or int(text) <= 0:
        return None
    return int(text) / (1024.0 * 1024.0)


def load_record(
    report: Mapping[str, Any], *, cell: str, num_ctx_req: int, slots_req: int
) -> dict[str, Any] | None:
    """Last load a cell made, for scaling the next cell's projection; None if no size line."""

    kv_total, system = report.get("kv_total_mib"), report.get("system_total_mib")
    if kv_total is None or system is None:
        return None
    return {
        "cell": cell,
        "num_ctx_req": num_ctx_req,
        "slots_req": slots_req,
        "req_total": num_ctx_req * slots_req,
        "n_ctx": report.get("n_ctx"),
        "kv_total_mib": float(kv_total),
        "kv_gpu_mib": float(report.get("gpu_kv_mib") or 0.0),
        "mapped_mib": float(report.get("cpu_mapped_mib") or 0.0),
        "system_total_mib": float(system),
        "margin_mib": float(report.get("system_total_margin_mib") or 0.0),
    }


@dataclass
class HostRamState:
    """The host-RAM projection's state for one ladder run (one model and quant), across its concurrency changes."""

    mode: str = "on"
    factor: float = HOST_RAM_PROJECTION_SAFETY
    prev_load: dict[str, Any] | None = None
    cells: int = 0

    def __post_init__(self) -> None:
        if self.mode not in ("on", "off"):
            raise LinuxCudaError(f"--host-ram-projection is on or off, got {self.mode!r}")
        self.factor = parse_host_ram_safety(self.factor)

    def skipped(self, why: str) -> dict[str, Any]:
        """What a row records for a cell that was not projected."""

        if self.mode == "off":
            return {"mode": "off"}
        return {"mode": "on", "decision": "skipped", "skipped": why, "factor": self.factor}


def project_host_ram(
    prev: Mapping[str, Any],
    *,
    num_ctx_next: int,
    slots_next: int,
    factor: float,
    cgroup_max_mib: float | None = None,
) -> tuple[dict[str, Any], str | None]:
    """Project the anonymous KV the next cell would put in host RAM; refuse it when over the limit."""

    req_next = num_ctx_next * slots_next
    kv_total_next = prev["kv_total_mib"] * req_next / prev["req_total"]
    projkv = max(0.0, kv_total_next - prev["kv_gpu_mib"])
    ollama_limit = float(prev["system_total_mib"] - prev["margin_mib"])
    if cgroup_max_mib is not None and cgroup_max_mib < ollama_limit:
        binds = True
        limit = float(cgroup_max_mib)
    else:
        binds = False
        limit = ollama_limit
    host_projected = projkv * factor
    refuse = host_projected > limit
    row = {
        "mode": "on",
        "decision": "refuse" if refuse else "allow",
        "source_load": prev["cell"],
        "num_ctx_req_prev": prev["num_ctx_req"],
        "slots_req_prev": prev["slots_req"],
        "req_total_prev": prev["req_total"],
        "n_ctx_prev": prev.get("n_ctx"),
        "num_ctx_req_next": num_ctx_next,
        "slots_req_next": slots_next,
        "req_total_next": req_next,
        "kv_total_prev": prev["kv_total_mib"],
        "kv_gpu_prev": prev["kv_gpu_mib"],
        "mapped_prev": prev["mapped_mib"],  # information only: file-backed, evictable
        "kv_total_next": round(kv_total_next, 1),
        "projkv_mib": round(projkv, 1),
        "proj_mapped_mib": round(projkv + prev["mapped_mib"], 1),  # information only
        "factor": factor,
        "host_projected_mib": round(host_projected, 1),
        "system_total_mib": prev["system_total_mib"],
        "margin_mib": prev["margin_mib"],
        "cgroup_max_mib": cgroup_max_mib,
        "limit_mib": round(limit, 1),
        "bound_by": "cgroup_memory_max" if binds else "ollama_system_memory",
    }
    if not refuse:
        return row, None
    where = (
        f"cgroup memory.max {cgroup_max_mib:.0f} MiB; Ollama system memory {prev['system_total_mib']:.0f} MiB less "
        f"{prev['margin_mib']:.1f} MiB margin would allow {ollama_limit:.0f}"
        if binds
        else f"Ollama system memory {prev['system_total_mib']:.0f} MiB less {prev['margin_mib']:.1f} MiB margin"
    )
    reason = (
        f"projected host RAM: {host_projected:.0f} MiB (CPU KV {projkv:.0f} MiB x {factor:g}, from {prev['cell']} KV "
        f"{prev['kv_total_mib']:.0f} MiB at {prev['req_total']} -> {req_next} requested tokens less "
        f"{prev['kv_gpu_mib']:.0f} MiB GPU KV) > limit {limit:.0f} MiB ({where})"
    )
    return row, reason
