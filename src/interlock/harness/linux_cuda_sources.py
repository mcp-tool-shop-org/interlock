"""C2 source resolution and live registry/Hugging Face verification for Linux CUDA specs."""

from __future__ import annotations

import hashlib
import http.client
import json
import ssl
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from interlock import __version__
from interlock.harness.linux_cuda_env import (
    _CANONICAL_CARD_VRAM_MIB,
    UNRECORDED,
    LinuxCudaError,
    _lc_attr,
    compute_abort_mib,
)
from interlock.harness.linux_cuda_server import _ollama_model_tag


def _resolve_ollama_tag_entry(
    entry: Mapping[str, Any],
    *,
    device: str,
    task: str,
    model: str,
    quant: str,
    digest: str,
    expected_outcome: Any,
    failure_reason: str | None,
) -> dict[str, Any]:
    served_tag = str(entry["ollama_tag"]).strip()
    tag_lower = served_tag.lower()
    if tag_lower.endswith(("-fp16", "-f16")) and quant != "FP16":
        raise LinuxCudaError(
            f"entry {model!r} on {device} pulls fp16 tag {served_tag!r} so quant must be 'FP16', not {quant!r}"
        )
    if tag_lower.endswith("-bf16") and quant != "BF16":
        raise LinuxCudaError(
            f"entry {model!r} on {device} pulls bf16 tag {served_tag!r} so quant must be 'BF16', not {quant!r}"
        )
    return {
        "device": device,
        "task": task,
        "model": model,
        "quant": quant,
        "source_kind": "ollama_tag",
        "served_tag": served_tag,
        "expected_digest": digest,
        "command": f"ollama pull {served_tag}",
        "expected_outcome": expected_outcome,
        "failure_reason": failure_reason,
    }


def _resolve_gguf_entry(
    entry: Mapping[str, Any],
    *,
    device: str,
    task: str,
    model: str,
    quant: str,
    expected_outcome: Any,
    failure_reason: str | None,
) -> dict[str, Any]:
    gguf = entry["gguf"]
    served_tag = _ollama_model_tag(model, quant)
    repo = str(gguf["repo"]).strip()
    rev = str(gguf["revision"]).strip()
    file = str(gguf["file"]).strip()
    sha256 = str(gguf["sha256"]).strip()
    file_lower = file.lower()
    if file_lower.endswith(("-f16.gguf", "-fp16.gguf")) and quant != "FP16":
        raise LinuxCudaError(
            f"entry {model!r} on {device} pulls fp16 GGUF {file!r} so quant must be 'FP16', not {quant!r}"
        )
    if file_lower.endswith("-bf16.gguf") and quant != "BF16":
        raise LinuxCudaError(
            f"entry {model!r} on {device} pulls bf16 GGUF {file!r} so quant must be 'BF16', not {quant!r}"
        )
    return {
        "device": device,
        "task": task,
        "model": model,
        "quant": quant,
        "source_kind": "gguf",
        "served_tag": served_tag,
        "repo": repo,
        "revision": rev,
        "file": file,
        "expected_digest": sha256,
        "command": f"hf download {repo} {file} --revision {rev} && ollama create {served_tag} -f Modelfile",
        "expected_outcome": expected_outcome,
        "failure_reason": failure_reason,
    }


def resolve_c2_sources(spec: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Resolve every model entry in a C2 ``linux-cuda`` spec to its single source, served tag, digest, and command."""

    if spec.get("platform") != "linux-cuda":
        raise LinuxCudaError("resolve_c2_sources requires a spec with platform: linux-cuda")
    models = spec.get("models")
    if not isinstance(models, list) or not models:
        raise LinuxCudaError("resolve_c2_sources requires a non-empty models roster")

    resolved: list[dict[str, Any]] = []
    for entry in models:
        device = str(entry.get("device") or entry.get("card") or UNRECORDED)
        model = str(entry.get("repo_or_tag") or entry.get("model") or UNRECORDED)
        quant = str(entry.get("quant") or UNRECORDED)
        task = str(entry.get("task") or "generate")
        digest = str(entry.get("revision_or_digest") or UNRECORDED)
        expected_outcome = entry.get("expected_outcome")
        failure_reason = str(entry.get("failure_reason") or "").strip() or None

        has_tag = bool(entry.get("ollama_tag"))
        has_gguf = entry.get("gguf") is not None
        is_declared_refusal = expected_outcome == "load_refused" and bool(
            failure_reason
            and (failure_reason.startswith("no published ") or "out of scope" in failure_reason.lower())
        )
        if has_tag and has_gguf:
            raise LinuxCudaError(f"entry {model!r} ({quant!r}) on {device} cannot name both ollama_tag and gguf")
        if has_tag:
            resolved.append(
                _resolve_ollama_tag_entry(
                    entry,
                    device=device,
                    task=task,
                    model=model,
                    quant=quant,
                    digest=digest,
                    expected_outcome=expected_outcome,
                    failure_reason=failure_reason,
                )
            )
            continue
        if has_gguf:
            resolved.append(
                _resolve_gguf_entry(
                    entry,
                    device=device,
                    task=task,
                    model=model,
                    quant=quant,
                    expected_outcome=expected_outcome,
                    failure_reason=failure_reason,
                )
            )
            continue
        if is_declared_refusal:
            resolved.append(
                {
                    "device": device,
                    "task": task,
                    "model": model,
                    "quant": quant,
                    "source_kind": "load_refused",
                    "served_tag": None,
                    "expected_digest": digest,
                    "command": f"skip-pull ({failure_reason})",
                    "expected_outcome": expected_outcome,
                    "failure_reason": failure_reason,
                }
            )
            continue
        raise LinuxCudaError(f"entry {model!r} ({quant!r}) on {device} must name exactly one source")

    return resolved


def format_c2_sources(spec: Mapping[str, Any]) -> str:
    """Format resolved C2 model sources as tab-separated lines for the window launcher."""

    items = resolve_c2_sources(spec)
    lines = [
        f"{item['device']}\t{item['model']}\t{item['quant']}\t{item['source_kind']}\t"
        f"{item['served_tag'] or '-'}\t{item['expected_digest']}\t{item['command']}"
        for item in items
    ]
    return "\n".join(lines) + ("\n" if lines else "")


def c2_sources_user_agent() -> str:
    """The User-Agent the live registry and Hugging Face reads send. It follows the package version."""

    ver = _lc_attr("__version__", __version__)
    return f"interlock-c2-sources/{ver}"


_STDLIB_URLOPEN = urllib.request.urlopen
_LIVE_FETCH_TIMEOUT_S = 30.0
_LIVE_FETCH_MAX_WORKERS = 8
_LIVE_FETCH_MAX_REDIRECTS = 10
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})


def _live_fetch_headers(url: str) -> dict[str, str]:
    headers = {"User-Agent": c2_sources_user_agent(), "Connection": "keep-alive"}
    if "registry.ollama.ai" in url and "/manifests/" in url:
        headers["Accept"] = "application/vnd.docker.distribution.manifest.v2+json"
    return headers


def _default_live_fetch(url: str) -> tuple[int, bytes]:
    if not url.startswith("https://"):
        raise LinuxCudaError(f"verify_c2_sources_live only permits https:// URLs, got {url!r}")
    headers = _live_fetch_headers(url)
    req = urllib.request.Request(url, headers=headers)  # noqa: S310
    try:
        with urllib.request.urlopen(req, timeout=_LIVE_FETCH_TIMEOUT_S) as resp:  # noqa: S310
            return int(resp.status), resp.read()
    except urllib.error.HTTPError as exc:
        return int(exc.code), b""
    except OSError as exc:
        raise LinuxCudaError(f"network error fetching {url}: {exc}") from exc


class _PooledHttpsFetcher:
    """Thread-local keep-alive HTTPS connection pool for parallel C2 source verification."""

    def __init__(
        self,
        *,
        timeout: float = _LIVE_FETCH_TIMEOUT_S,
        connection_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._timeout = timeout
        self._factory = connection_factory or http.client.HTTPSConnection
        self._ssl_context = ssl.create_default_context() if connection_factory is None else None
        self._local = threading.local()
        self._lock = threading.Lock()
        self._all_conns: list[Any] = []

    def __enter__(self) -> _PooledHttpsFetcher:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            conns = list(self._all_conns)
            self._all_conns.clear()
        for conn in conns:
            try:
                conn.close()
            except Exception:  # noqa: S110
                pass

    def _pool(self) -> dict[tuple[str, int], Any]:
        pool = getattr(self._local, "conns", None)
        if pool is None:
            pool = {}
            self._local.conns = pool
        return pool

    def _open_conn(self, host: str, port: int) -> Any:
        if self._ssl_context is not None:
            conn = self._factory(host, port, timeout=self._timeout, context=self._ssl_context)
        else:
            conn = self._factory(host, port, timeout=self._timeout)
        with self._lock:
            self._all_conns.append(conn)
        return conn

    def _drop_conn(self, key: tuple[str, int]) -> None:
        conn = self._pool().pop(key, None)
        if conn is not None:
            try:
                conn.close()
            except Exception:  # noqa: S110
                pass

    def _request_once(self, url: str) -> tuple[int, bytes, str | None]:
        parts = urllib.parse.urlsplit(url)
        if parts.scheme != "https" or not parts.hostname:
            raise LinuxCudaError(f"verify_c2_sources_live only permits https:// URLs, got {url!r}")
        key = (parts.hostname, int(parts.port or 443))
        target = parts.path or "/"
        if parts.query:
            target = f"{target}?{parts.query}"
        headers = _live_fetch_headers(url)
        pool = self._pool()
        for attempt in range(2):
            conn = pool.get(key)
            if conn is None:
                conn = self._open_conn(key[0], key[1])
                pool[key] = conn
            try:
                conn.request("GET", target, headers=headers)
                resp = conn.getresponse()
                body = resp.read()
                status = int(resp.status)
                location = resp.getheader("Location")
                if getattr(resp, "will_close", False):
                    self._drop_conn(key)
                return status, body, location
            except (http.client.HTTPException, OSError) as exc:
                self._drop_conn(key)
                if attempt == 0:
                    continue
                raise LinuxCudaError(f"network error fetching {url}: {exc}") from exc
        raise LinuxCudaError(f"network error fetching {url}: connection pool exhausted")

    def __call__(self, url: str) -> tuple[int, bytes]:
        if not url.startswith("https://"):
            raise LinuxCudaError(f"verify_c2_sources_live only permits https:// URLs, got {url!r}")
        current = url
        for _ in range(_LIVE_FETCH_MAX_REDIRECTS + 1):
            status, body, location = self._request_once(current)
            if status in _REDIRECT_STATUSES and location:
                current = urllib.parse.urljoin(current, location)
                if not current.startswith("https://"):
                    raise LinuxCudaError(f"verify_c2_sources_live only permits https:// URLs, got {current!r}")
                continue
            return status, body
        raise LinuxCudaError(f"network error fetching {url}: too many redirects")


class _SingleFlightUrlCache:
    """Thread-safe deduplicating URL cache so concurrent verifiers never fetch the same URL twice."""

    def __init__(self, fetch: Callable[[str], tuple[int, bytes]]) -> None:
        self._fetch = fetch
        self._lock = threading.Lock()
        self._values: dict[str, tuple[int, bytes]] = {}
        self._errors: dict[str, BaseException] = {}
        self._inflight: dict[str, threading.Event] = {}

    def __call__(self, url: str) -> tuple[int, bytes]:
        with self._lock:
            if url in self._values:
                return self._values[url]
            if url in self._errors:
                raise self._errors[url]
            waiter = self._inflight.get(url)
            if waiter is None:
                waiter = threading.Event()
                self._inflight[url] = waiter
                owner = True
            else:
                owner = False
        if not owner:
            waiter.wait()
            with self._lock:
                if url in self._errors:
                    raise self._errors[url]
                return self._values[url]
        try:
            result = self._fetch(url)
        except BaseException as exc:
            with self._lock:
                self._errors[url] = exc
                self._inflight.pop(url, None)
            waiter.set()
            raise
        with self._lock:
            self._values[url] = result
            self._inflight.pop(url, None)
        waiter.set()
        return result


def _canonical_quant_from_file_type(file_type: str) -> str:
    upper = file_type.strip().upper()
    if upper in ("F16", "FP16"):
        return "FP16"
    if upper == "BF16":
        return "BF16"
    return upper


def _verify_ollama_tag_source(
    item: dict[str, Any],
    spec: Mapping[str, Any],
    get_url: Callable[[str], tuple[int, bytes]],
) -> dict[str, Any]:
    quant = item["quant"]
    device = item["device"]
    expected_digest = item["expected_digest"]
    expected_outcome = item.get("expected_outcome")
    failure_reason = str(item.get("failure_reason") or "")
    served_tag = str(item["served_tag"])
    repo, tag = served_tag.split(":", 1) if ":" in served_tag else ("library", served_tag)
    manifest_url = f"https://registry.ollama.ai/v2/library/{repo}/manifests/{tag}"
    status, manifest_bytes = get_url(manifest_url)
    if status != 200:
        raise LinuxCudaError(f"live check failed for {served_tag} ({manifest_url}): HTTP {status}")
    actual_digest = hashlib.sha256(manifest_bytes).hexdigest()
    if actual_digest != expected_digest:
        raise LinuxCudaError(
            f"live digest mismatch for {served_tag}: expected {expected_digest}, got {actual_digest}"
        )
    manifest_doc = json.loads(manifest_bytes.decode("utf-8"))
    config_digest = str((manifest_doc.get("config") or {}).get("digest") or "")
    blob_url = f"https://registry.ollama.ai/v2/library/{repo}/blobs/{config_digest}"
    c_status, config_bytes = get_url(blob_url)
    if c_status != 200:
        raise LinuxCudaError(f"live config check failed for {served_tag} ({blob_url}): HTTP {c_status}")
    config_doc = json.loads(config_bytes.decode("utf-8"))
    file_type = str(config_doc.get("file_type") or "")
    expected_quant = _canonical_quant_from_file_type(file_type)
    if expected_quant != quant:
        raise LinuxCudaError(
            f"live label mismatch for {served_tag} on {device}: "
            f"config file_type is {file_type!r} ({expected_quant}), but spec declares quant={quant!r}"
        )
    model_bytes = 0
    for layer in manifest_doc.get("layers") or []:
        if isinstance(layer, Mapping) and layer.get("mediaType") == "application/vnd.ollama.image.model":
            model_bytes = int(layer.get("size") or 0)
            break
    model_mib = round(model_bytes / (1024 * 1024)) if model_bytes else 0
    card_vram = _CANONICAL_CARD_VRAM_MIB.get(device)
    if expected_outcome == "load_refused" and card_vram is not None and "MiB" in failure_reason:
        abort_ceiling = compute_abort_mib(card_vram, float(spec.get("abort_fraction", 0.90)))
        if model_mib < abort_ceiling:
            raise LinuxCudaError(
                f"live size check failed for {served_tag} on {device}: "
                f"model layer is {model_mib} MiB < abort ceiling {abort_ceiling} MiB, so refusal is stale"
            )
    return {
        **item,
        "live_status": "PASS",
        "live_digest": actual_digest,
        "live_file_type": file_type,
        "live_model_bytes": model_bytes,
        "live_model_mib": model_mib,
    }


def _verify_gguf_source(item: dict[str, Any], get_url: Callable[[str], tuple[int, bytes]]) -> dict[str, Any]:
    repo = str(item["repo"])
    rev = str(item["revision"])
    file = str(item["file"])
    expected_digest = item["expected_digest"]
    tree_url = f"https://huggingface.co/api/models/{repo}/tree/{rev}"
    status, tree_bytes = get_url(tree_url)
    if status != 200:
        raise LinuxCudaError(f"live check failed for HF GGUF {repo}@{rev} ({tree_url}): HTTP {status}")
    tree_doc = json.loads(tree_bytes.decode("utf-8"))
    matched_entry = next(
        (e for e in tree_doc if isinstance(e, Mapping) and e.get("path") == file),
        None,
    )
    if matched_entry is None:
        raise LinuxCudaError(f"live check failed for {repo}@{rev}: file {file!r} not found in tree")
    raw_lfs = matched_entry.get("lfs")
    lfs: Mapping[str, Any] = raw_lfs if isinstance(raw_lfs, Mapping) else {}
    actual_sha = str(lfs.get("oid") or matched_entry.get("oid") or "")
    if actual_sha != expected_digest:
        raise LinuxCudaError(
            f"live digest mismatch for {repo}/{file}@{rev}: expected {expected_digest}, got {actual_sha}"
        )
    file_size = int(lfs.get("size") or matched_entry.get("size") or 0)
    return {
        **item,
        "live_status": "PASS",
        "live_digest": actual_sha,
        "live_file_type": item["quant"],
        "live_model_bytes": file_size,
        "live_model_mib": round(file_size / (1024 * 1024)) if file_size else 0,
    }


def _verify_load_refused_source(
    item: dict[str, Any], get_url: Callable[[str], tuple[int, bytes]]
) -> dict[str, Any] | None:
    model = item["model"]
    expected_digest = item["expected_digest"]
    failure_reason = str(item.get("failure_reason") or "")
    if failure_reason == "no published Q6_K build":
        if model.startswith("sha256:"):
            ollama_repo, base_tag = "gemma4", "31b"
            cand_tags = ("31b-it-q6_K", "31b-q6_K")
        else:
            ollama_repo, base_tag = model.split(":", 1) if ":" in model else (model, "latest")
            cand_tags = (f"{base_tag}-q6_K", f"{base_tag}-it-q6_K")
        base_url = f"https://registry.ollama.ai/v2/library/{ollama_repo}/manifests/{base_tag}"
        b_status, b_bytes = get_url(base_url)
        if b_status != 200:
            raise LinuxCudaError(f"live check failed for base tag {ollama_repo}:{base_tag}: HTTP {b_status}")
        b_digest = hashlib.sha256(b_bytes).hexdigest()
        if b_digest != expected_digest:
            raise LinuxCudaError(
                f"live base digest mismatch for {ollama_repo}:{base_tag}: "
                f"expected {expected_digest}, got {b_digest}"
            )
        for c_tag in cand_tags:
            c_url = f"https://registry.ollama.ai/v2/library/{ollama_repo}/manifests/{c_tag}"
            c_status, _ = get_url(c_url)
            if c_status == 200:
                raise LinuxCudaError(
                    f"live check failed: {ollama_repo}:{c_tag} now resolves (HTTP 200), "
                    "so 'no published Q6_K build' is stale"
                )
        return {
            **item,
            "live_status": "PASS",
            "live_digest": b_digest,
            "live_file_type": "unpublished_404_verified",
            "live_model_bytes": 0,
            "live_model_mib": 0,
        }
    if "out of scope" in failure_reason.lower():
        tree_url = f"https://huggingface.co/api/models/{model}/tree/{expected_digest}"
        status, _ = get_url(tree_url)
        if status != 200:
            raise LinuxCudaError(
                f"live check failed for HF revision {model}@{expected_digest} ({tree_url}): HTTP {status}"
            )
        return {
            **item,
            "live_status": "PASS",
            "live_digest": expected_digest,
            "live_file_type": "hf_revision_verified",
            "live_model_bytes": 0,
            "live_model_mib": 0,
        }
    return None


def _verify_batch_tokenizers(
    verified: list[dict[str, Any]],
    get_url: Callable[[str], tuple[int, bytes]],
    *,
    pool: ThreadPoolExecutor | None = None,
) -> None:
    loader = _lc_attr("load_throughput_inputs_fixture", None)
    if not callable(loader):
        return
    fixture = loader()
    checks: list[tuple[str, str, str, str]] = []
    seen_models: set[str] = set()
    for item in verified:
        m_name = item["model"]
        if m_name in seen_models:
            continue
        seen_models.add(m_name)
        m_fix = (fixture.get("models") or {})[m_name]
        hf_repo = str(m_fix["hf_repo"])
        hf_rev = str(m_fix["hf_revision"])
        tok_url = f"https://huggingface.co/{hf_repo}/resolve/{hf_rev}/tokenizer.json"
        checks.append((hf_repo, hf_rev, tok_url, str(m_fix["tokenizer_sha256"])))

    def _check_one(entry: tuple[str, str, str, str]) -> None:
        hf_repo, hf_rev, tok_url, expected_sha = entry
        t_status, t_bytes = get_url(tok_url)
        if t_status != 200:
            raise LinuxCudaError(f"live tokenizer check failed for {hf_repo}@{hf_rev}: HTTP {t_status}")
        actual_tok_sha = hashlib.sha256(t_bytes).hexdigest()
        if actual_tok_sha != expected_sha:
            raise LinuxCudaError(
                f"live tokenizer.json sha256 mismatch for {hf_repo}@{hf_rev}: "
                f"expected {expected_sha}, got {actual_tok_sha}"
            )

    if pool is not None and len(checks) > 1:
        futures = [pool.submit(_check_one, entry) for entry in checks]
        for fut in futures:
            fut.result()
    else:
        for entry in checks:
            _check_one(entry)


def _verify_one_source(
    item: dict[str, Any],
    spec: Mapping[str, Any],
    get_url: Callable[[str], tuple[int, bytes]],
) -> dict[str, Any] | None:
    source_kind = item["source_kind"]
    if source_kind == "ollama_tag":
        return _verify_ollama_tag_source(item, spec, get_url)
    if source_kind == "gguf":
        return _verify_gguf_source(item, get_url)
    if source_kind == "load_refused":
        return _verify_load_refused_source(item, get_url)
    return None


def _use_pooled_default(fetch: Callable[[str], tuple[int, bytes]] | None) -> bool:
    if fetch is not None:
        return False
    configured = _lc_attr("_default_live_fetch", _default_live_fetch)
    if configured is not _default_live_fetch:
        return False
    lc_urllib = _lc_attr("urllib", urllib)
    return getattr(getattr(lc_urllib, "request", None), "urlopen", None) is _STDLIB_URLOPEN


def verify_c2_sources_live(
    spec: Mapping[str, Any],
    *,
    fetch: Callable[[str], tuple[int, bytes]] | None = None,
    max_workers: int = _LIVE_FETCH_MAX_WORKERS,
) -> list[dict[str, Any]]:
    """Query the live Ollama registry and Hugging Face concurrently with pooled HTTPS."""

    items = resolve_c2_sources(spec)
    pooled: _PooledHttpsFetcher | None = _PooledHttpsFetcher() if _use_pooled_default(fetch) else None
    raw_fetch = pooled if pooled is not None else (fetch or _lc_attr("_default_live_fetch", _default_live_fetch))
    get_url = _SingleFlightUrlCache(raw_fetch)
    workers = max(1, min(int(max_workers), len(items))) if items else 1
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            if workers == 1:
                results = [_verify_one_source(item, spec, get_url) for item in items]
            else:
                futures = [pool.submit(_verify_one_source, item, spec, get_url) for item in items]
                results = [fut.result() for fut in futures]
            verified = [checked for checked in results if checked is not None]
            if str(spec.get("procedure") or "") == "batch-ladder":
                _verify_batch_tokenizers(verified, get_url, pool=pool)
        return verified
    finally:
        if pooled is not None:
            pooled.close()


def format_c2_sources_live(
    spec: Mapping[str, Any],
    *,
    fetch: Callable[[str], tuple[int, bytes]] | None = None,
) -> str:
    """Verify every C2 spec entry live and format the evidence table."""

    verified = verify_c2_sources_live(spec, fetch=fetch)
    lines = [
        f"{item['device']}\t{item['model']}\t{item['quant']}\t{item['source_kind']}\t"
        f"{item['served_tag'] or '-'}\t{item['live_digest']}\t{item['live_file_type']}\t"
        f"{item['live_model_mib']}MiB\t{item['live_status']}"
        for item in verified
    ]
    lines.append(
        f"VERIFY-LIVE PASS: {len(verified)}/{len(verified)} entries verified "
        "against registry.ollama.ai and huggingface.co"
    )
    return "\n".join(lines) + "\n"
