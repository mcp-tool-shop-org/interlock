"""Targeted regression tests for Wave G7 P2 fixes:

- [db368ba9] Ollama supervisor restart port wait, SIGKILL escalation, kill error checks, child cleanup
- [13918a21] Harness KeyboardInterrupt propagation, Linux CUDA marker close, GPU probe timeout,
             continue-on-error arm unload, OpenVINO safe_rmtree & robocopy timeout
- [2fb7c9d5] C2 live verification pooled HTTPS, single-flight URL cache, parallel fetching
- [78c5c521] Batched git cat-file --batch receipt import & single SHA-256 per ladder run
- [6dcb2ea8] Lazy jsonschema import, fast routing-row validator parity, single-pass privacy scan
"""

from __future__ import annotations

import copy
import http.client
import json
import os
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from interlock.adapters.openvino import (
    ROBOCOPY_TIMEOUT_S,
    OpenvinoAdapter,
    _cold_copy,
    _remove_cold_copy,
    _run_robocopy,
)
from interlock.devices import RemoteDeviceIdentity
from interlock.harness import linux_cuda as lc
from interlock.harness.linux_cuda_env import (
    LinuxCudaError,
    _default_nvidia_smi_runner,
    probe_linux_gpu,
)
from interlock.harness.linux_cuda_generate import measure_linux_ollama_generate, run_linux_generate_ladder
from interlock.harness.linux_cuda_server import (
    LinuxOllamaServer,
    measure_linux_ollama_batch,
    measure_linux_ollama_window,
)
from interlock.harness.linux_cuda_sources import (
    _PooledHttpsFetcher,
    _SingleFlightUrlCache,
    _use_pooled_default,
    verify_c2_sources_live,
)
from interlock.harness.model_manager import OllamaModelManager
from interlock.harness.runner import run_spec
from interlock.harness.runner_helpers import _unload
from interlock.importers import assemble
from interlock.importers.common import ImportError_, sha256_bytes
from interlock.importers.ladder import ladder_rows
from interlock.ollama_probe import (
    URL_5090,
    SupervisorConfig,
    SupervisorStop,
    spawn_detached,
    stop_pid,
    terminate_process_handle,
)
from interlock.ollama_supervisor import real_seams
from interlock.receipt import (
    _check_run_records,
    check_tree,
    check_tree_with_count,
    validator,
)
from interlock.receipt_fast import is_valid_routing_row
from tests.support import row as make_row
from tests.test_ollama_supervisor import World, _supervisor

# ---------------------------------------------------------------------------
# [db368ba9] Ollama supervisor port-clear wait, escalation, kill checks, child cleanup
# ---------------------------------------------------------------------------


def test_stop_pid_checks_errors_handles_already_gone_and_escalates():
    seen: list[list[str]] = []

    def ok_runner(argv, **_kw):
        seen.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    stop_pid(42, run=ok_runner, platform="linux", force=True)
    assert seen[-1] == ["kill", "-9", "42"]
    stop_pid(42, run=ok_runner, platform="win32", force=True)
    assert seen[-1] == ["taskkill", "/PID", "42", "/F", "/T"]

    def gone_runner(argv, **_kw):
        return subprocess.CompletedProcess(argv, 1, stdout="", stderr="kill: (42) - No such process\n")

    stop_pid(42, run=gone_runner, platform="linux")

    def denied_runner(argv, **_kw):
        return subprocess.CompletedProcess(argv, 1, stdout="", stderr="Operation not permitted\n")

    with pytest.raises(SupervisorStop, match="Operation not permitted"):
        stop_pid(42, run=denied_runner, platform="linux")

    def timeout_runner(_argv, **_kw):
        raise subprocess.TimeoutExpired(["kill", "42"], 10)

    with pytest.raises(SupervisorStop, match="timed out or could not run"):
        stop_pid(42, run=timeout_runner, platform="linux")


def test_supervisor_waits_for_async_port_clear_and_escalates_on_stubborn_pid():
    # Case 1: Delayed exit — pid 10 stays listening for 2 polls after stop(10), then exits.
    world = World()
    world.config = SupervisorConfig(stop_timeout_s=2.0, stop_poll_s=0.25)
    polls_after_stop = {"n": 0}
    events: list[str] = []

    def delayed_stop(pid: int) -> None:
        world.stopped.append(pid)
        events.append(f"stop:{pid}")

    def delayed_listening(port: int) -> list[int]:
        if world.stopped and not world.spawned:
            polls_after_stop["n"] += 1
            if polls_after_stop["n"] >= 3:
                world.processes = [r for r in world.processes if r.pid != 10]
        return [r.pid for r in world.processes if r.listening and r.port == port]

    orig_spawn = world.spawn

    def tracked_spawn(argv, env, log_path=None):
        events.append(f"spawn_with_listeners:{delayed_listening(11434)}")
        return orig_spawn(argv, env, log_path)

    world.stop = delayed_stop
    world.listening = delayed_listening
    world.spawn = tracked_spawn
    sup = _supervisor(world)
    decision = sup.after_failure(URL_5090, model="qwen3:8b", kind="transport")
    assert decision.action == "restarted"
    assert "spawn_with_listeners:[]" in events

    # Case 2: Stubborn process ignores SIGTERM -> supervisor escalates to force_stop -> port clears.
    stubborn = World()
    stubborn.config = SupervisorConfig(stop_timeout_s=2.0, stop_poll_s=0.5)
    force_stopped: list[int] = []

    def ignore_stop(pid: int) -> None:
        stubborn.stopped.append(pid)

    def force_kill(pid: int) -> None:
        force_stopped.append(pid)
        stubborn.processes = [r for r in stubborn.processes if r.pid != pid]

    stubborn.stop = ignore_stop
    sup2 = _supervisor(stubborn)
    sup2.seams.force_stop = force_kill
    decision2 = sup2.after_failure(URL_5090, model="qwen3:8b", kind="transport")
    assert decision2.action == "restarted"
    assert stubborn.stopped == [10]
    assert force_stopped == [10]

    # Case 3: Port NEVER clears -> raises SupervisorStop and never spawns replacement.
    stuck = World()
    stuck.config = SupervisorConfig(stop_timeout_s=1.0, stop_poll_s=0.5)
    stuck_forced: list[int] = []
    stuck.stop = lambda pid: stuck.stopped.append(pid)
    sup3 = _supervisor(stuck)
    sup3.seams.force_stop = lambda pid: stuck_forced.append(pid)
    with pytest.raises(SupervisorStop, match="port 11434 did not clear"):
        sup3.after_failure(URL_5090, model="qwen3:8b", kind="transport")
    assert stuck_forced == [10]
    assert stuck.spawned == []


def test_spawn_detached_and_real_seams_cleanup_child_handles(tmp_path: Path):
    calls: list[str] = []

    class _StubbornBadPidProc:
        pid = 0

        def poll(self):
            return None

        def terminate(self):
            calls.append("terminate")

        def kill(self):
            calls.append("kill")

        def wait(self, timeout=None):
            calls.append(f"wait:{len(calls)}")
            if "kill" not in calls:
                raise subprocess.TimeoutExpired(["ollama"], timeout or 1)
            return -9

    with pytest.raises(SupervisorStop, match="did not return a pid"):
        spawn_detached(
            ["ollama", "serve"],
            {},
            str(tmp_path / "bad.log"),
            popen=lambda *_a, **_kw: _StubbornBadPidProc(),
            platform="linux",
        )
    assert "terminate" in calls and "kill" in calls

    # Already-exited process handle is simply reaped.
    reaped: list[str] = []

    class _ExitedProc:
        def poll(self):
            return 0

        def wait(self, timeout=None):
            reaped.append("waited")
            return 0

    terminate_process_handle(_ExitedProc())
    assert reaped == ["waited"]

    # real_seams().cleanup_child reaps the tracked Popen handle when present, else falls back to force stop_pid.
    handle_events: list[str] = []
    kill_cmds: list[list[str]] = []

    class _LiveProc:
        pid = 777
        _exited = False

        def poll(self):
            return 0 if self._exited else None

        def terminate(self):
            handle_events.append("terminate")
            self._exited = True

        def wait(self, timeout=None):
            handle_events.append("wait")
            return 0

    def fake_run(argv, **_kw):
        kill_cmds.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    seams = real_seams(run=fake_run, platform="linux", popen=lambda *_a, **_kw: _LiveProc())
    log_file = tmp_path / "real.log"
    pid = seams.spawn(["ollama", "serve"], {"OLLAMA_HOST": "127.0.0.1:11434"}, str(log_file))
    assert pid == 777
    assert seams.cleanup_child is not None
    seams.cleanup_child(777)
    assert handle_events == ["terminate", "wait"]
    assert kill_cmds == []
    # Unknown pid falls back to force stop_pid (kill -9).
    seams.cleanup_child(888)
    assert kill_cmds == [["kill", "-9", "888"]]

    # Failed post-spawn check invokes cleanup_child on the supervisor.
    cleaned: list[int] = []
    world = World()
    world.card_after_spawn = 9000
    sup = _supervisor(world)
    sup.seams.cleanup_child = lambda child_pid: cleaned.append(child_pid)
    with pytest.raises(SupervisorStop, match="did not return to its baseline"):
        sup.after_failure(URL_5090, model="qwen3:8b", kind="transport")
    assert cleaned == [100]


# ---------------------------------------------------------------------------
# [13918a21] Harness interrupt propagation, marker close, probe timeout, cleanup
# ---------------------------------------------------------------------------


def test_linux_cuda_measurement_paths_propagate_keyboard_interrupt():
    class _InterruptServer(LinuxOllamaServer):
        def __init__(self):
            super().__init__(host="127.0.0.1:11449")

        def get(self, path: str) -> dict[str, Any]:
            if path == "/api/ps":
                return {"models": []}
            return {"version": "0.40.9"}

        def post(self, path: str, payload: dict[str, Any], timeout: float | None = None) -> dict[str, Any]:
            raise KeyboardInterrupt("operator ctrl-c")

    srv = _InterruptServer()
    sampler = lambda: (100, 23034)  # noqa: E731

    with pytest.raises(KeyboardInterrupt):
        measure_linux_ollama_window(srv, sampler, model="qwen3:8b", num_ctx=2048)

    with pytest.raises(KeyboardInterrupt):
        measure_linux_ollama_batch(srv, sampler, model="nomic-embed-text:137m-v1.5-fp16", task="embed", batch=1)

    with pytest.raises(KeyboardInterrupt):
        measure_linux_ollama_generate(srv, sampler, model="qwen3:8b", prompt_tokens=512, concurrency=1)

    mgr = OllamaModelManager(srv)
    with pytest.raises(KeyboardInterrupt):
        mgr.ensure_loaded("qwen3:8b", "Q4_K_M", 2048)

    calls: list[tuple[int, int]] = []

    def abort_first_cell(plen: int, conc: int):
        calls.append((plen, conc))
        raise KeyboardInterrupt("ctrl-c")

    ident = RemoteDeviceIdentity(
        provider="colab",
        card="L4",
        vram_mib=23034,
        driver_version="550.90.07",
        cuda_version="12.4",
        pool="us-central1-a",
    )
    with pytest.raises(KeyboardInterrupt):
        run_linux_generate_ladder(
            spec_id="C2",
            spec_rel="experiments/c2-generate/spec.yaml",
            run_id="kb-test",
            date="2026-10-12",
            remote_device=ident,
            model="qwen3:8b",
            revision_or_digest="a" * 64,
            measure_shape=abort_first_cell,
            prompt_lengths=(512, 1024),
            concurrencies=(1, 4),
        )
    # Must abort immediately on the first cell, not continue to subsequent cells.
    assert calls == [(512, 1)]


def test_dispatch_linux_cuda_closes_marker_on_exception(tmp_path: Path, monkeypatch):
    # Prepare a minimal git repo with the real committed c2-generate linux-cuda spec.
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)  # noqa: S603, S607
    subprocess.run(["git", "config", "user.email", "dev@example.com"], cwd=tmp_path, check=True)  # noqa: S603, S607
    subprocess.run(["git", "config", "user.name", "dev"], cwd=tmp_path, check=True)  # noqa: S603, S607
    real_spec = Path(__file__).resolve().parents[1] / "experiments" / "c2-generate" / "spec.yaml"
    spec_dir = tmp_path / "experiments" / "c2-generate"
    spec_dir.mkdir(parents=True)
    spec_path = spec_dir / "spec.yaml"
    spec_path.write_text(real_spec.read_text(encoding="utf-8"), encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)  # noqa: S603, S607
    subprocess.run(["git", "commit", "-m", "init"], cwd=tmp_path, check=True, capture_output=True)  # noqa: S603, S607

    ident = RemoteDeviceIdentity(
        provider="colab",
        card="L4",
        vram_mib=23034,
        driver_version="550.90.07",
        cuda_version="12.4",
        pool="us-central1-a",
    )
    stopped: list[bool] = []

    class _FakeServer:
        version = "0.40.9"

        def stop(self) -> None:
            stopped.append(True)

    def boom(*_args, **_kwargs):
        raise RuntimeError("simulated linux-cuda crash")

    monkeypatch.setattr(lc, "run_linux_spec", boom)
    with pytest.raises(RuntimeError, match="simulated linux-cuda crash"):
        run_spec(
            spec_path,
            root=tmp_path,
            run_id="lc-crash-1",
            date="2026-10-12",
            python_path=sys.executable,
            seams={
                "remote_device": ident,
                "sample_vram_mib": lambda: (100, 23034),
                "server": _FakeServer(),
            },
        )
    marker_file = tmp_path / "receipts" / "lc-crash-1.run.json"
    assert marker_file.is_file()
    marker_data = json.loads(marker_file.read_text(encoding="utf-8"))
    assert marker_data["closed"] is True
    assert "simulated linux-cuda crash" in marker_data["reason"]


def test_gpu_probe_enforces_timeouts(monkeypatch):
    seen_timeout: dict[str, Any] = {}

    def fake_run(argv, **kwargs):
        seen_timeout["timeout"] = kwargs.get("timeout")
        return subprocess.CompletedProcess(argv, 0, stdout="ok\n", stderr="")

    monkeypatch.setattr("interlock.harness.linux_cuda_env.subprocess.run", fake_run)
    assert _default_nvidia_smi_runner(["nvidia-smi"]) == "ok\n"
    assert seen_timeout["timeout"] == lc.NVIDIA_SMI_TIMEOUT_S

    release = threading.Event()

    class _HungNvml:
        @staticmethod
        def nvmlInit():
            release.wait(timeout=2.0)

        @staticmethod
        def nvmlShutdown():
            return None

    monkeypatch.setattr(lc, "NVIDIA_SMI_TIMEOUT_S", 0.05)
    try:
        with pytest.raises(LinuxCudaError, match="GPU probe timed out"):
            probe_linux_gpu(nvml_module=_HungNvml)
    finally:
        release.set()


def test_unload_continues_after_arm_failure_and_openvino_clears_readonly_cold_copy(tmp_path: Path, monkeypatch):
    unloaded: list[tuple[str, str]] = []

    class _FlakyAdapter:
        def unload(self, model: str, device: str) -> None:
            unloaded.append((model, device))
            if model == "m1":
                raise RuntimeError("arm 1 unload failed")

    adapters = {"e": _FlakyAdapter()}
    arms = {
        "a1": {"engine": "e", "model": "m1", "device": "CPU"},
        "a2": {"engine": "e", "model": "m2", "device": "NPU"},
        "a3": {"engine": "e", "model": "m3", "device": "iGPU"},
    }
    with pytest.raises(RuntimeError, match="arm 1 unload failed"):
        _unload(adapters, arms)
    assert unloaded == [("m1", "CPU"), ("m2", "NPU"), ("m3", "iGPU")]

    # OpenVINO cold copy removal clears read-only files cleanly via safe_rmtree.
    cold_dir = tmp_path / "copy-ro"
    cold_dir.mkdir()
    blob = cold_dir / "model.bin"
    blob.write_bytes(b"weights")
    os.chmod(blob, stat.S_IREAD)
    assert _remove_cold_copy(cold_dir) is True
    assert not cold_dir.exists()

    # _clear_model removes read-only cold copies belonging to the unloaded model.
    adapter = OpenvinoAdapter()
    copy_dir = tmp_path / "copy-clear"
    copy_dir.mkdir()
    ro_file = copy_dir / "blob.bin"
    ro_file.write_bytes(b"abc")
    os.chmod(ro_file, stat.S_IREAD)
    adapter._cold_copies.append(("repo/m@rev", copy_dir))
    adapter._arm_dirs["arm1"] = (copy_dir, tmp_path)
    adapter._clear_model("repo/m@rev")
    assert not copy_dir.exists()
    assert adapter._cold_copies == []
    assert "arm1" not in adapter._arm_dirs

    # _cold_copy cleans up partial destination on failure and _run_robocopy enforces timeout.
    snap = tmp_path / "snap"
    snap.mkdir()
    adapter_fail = OpenvinoAdapter(copy_tree=lambda _argv: subprocess.CompletedProcess([], 16))
    with pytest.raises(Exception, match="cold copy failed"):
        _cold_copy(adapter_fail, "m", snap)
    cold_parent = tmp_path / ".interlock-cold"
    assert cold_parent.is_dir() and list(cold_parent.iterdir()) == []

    captured: dict[str, Any] = {}
    monkeypatch.setattr(
        "interlock.adapters.openvino.subprocess.run",
        lambda argv, **kw: captured.update(kw) or subprocess.CompletedProcess(argv, 0),
    )
    _run_robocopy(["robocopy", "a", "b"])
    assert captured["timeout"] == ROBOCOPY_TIMEOUT_S


# ---------------------------------------------------------------------------
# [2fb7c9d5] Pooled HTTPS, single-flight URL cache, parallel C2 live verify
# ---------------------------------------------------------------------------


def test_pooled_https_fetcher_reuses_connections_follows_redirects_and_retries():
    created: list[tuple[str, int]] = []
    closed: list[tuple[str, int]] = []
    fail_once = {"done": False}

    class _FakeResp:
        def __init__(self, status: int, body: bytes, location: str | None = None, will_close: bool = False):
            self.status = status
            self._body = body
            self._location = location
            self.will_close = will_close

        def read(self) -> bytes:
            return self._body

        def getheader(self, name: str) -> str | None:
            return self._location if name.lower() == "location" else None

    class _FakeConn:
        def __init__(self, host: str, port: int, timeout: float = 30.0):
            self.host = host
            self.port = port
            self.timeout = timeout
            self._last_target = "/"
            created.append((host, port))

        def request(self, method: str, target: str, headers: dict[str, str] | None = None):
            assert method == "GET"
            self._last_target = target
            if target == "/stale" and not fail_once["done"]:
                fail_once["done"] = True
                raise http.client.RemoteDisconnected("stale socket")
            if target == "/broken":
                raise OSError("reset")

        def getresponse(self):
            if self._last_target == "/redir":
                return _FakeResp(302, b"", location="https://cdn.example.com/blob")
            if self._last_target == "/downgrade":
                return _FakeResp(302, b"", location="http://insecure.example.com/blob")
            if self._last_target == "/loop":
                return _FakeResp(302, b"", location="/loop")
            return _FakeResp(200, b"payload:" + self._last_target.encode("utf-8"))

        def close(self):
            closed.append((self.host, self.port))

    with _PooledHttpsFetcher(connection_factory=_FakeConn) as fetcher:
        assert fetcher("https://registry.ollama.ai/a") == (200, b"payload:/a")
        assert fetcher("https://registry.ollama.ai/b") == (200, b"payload:/b")
        # Both requests reused the exact same pooled connection to registry.ollama.ai:443!
        assert created == [("registry.ollama.ai", 443)]
        # Redirects to HTTPS follow cleanly.
        assert fetcher("https://registry.ollama.ai/redir") == (200, b"payload:/blob")
        assert ("cdn.example.com", 443) in created
        # Stale keep-alive socket retries once cleanly.
        assert fetcher("https://registry.ollama.ai/stale") == (200, b"payload:/stale")
        # Non-HTTPS rejected initially and on redirect.
        with pytest.raises(LinuxCudaError, match="https://"):
            fetcher("http://registry.ollama.ai/a")
        with pytest.raises(LinuxCudaError, match="https://"):
            fetcher("https://registry.ollama.ai/downgrade")
        with pytest.raises(LinuxCudaError, match="too many redirects"):
            fetcher("https://registry.ollama.ai/loop")
        with pytest.raises(LinuxCudaError, match="network error"):
            fetcher("https://registry.ollama.ai/broken")
    assert len(closed) >= 2
    assert _use_pooled_default(lambda _u: (200, b"")) is False


def test_single_flight_cache_and_parallel_verify_c2_sources_live():
    call_count = 0
    count_lock = threading.Lock()
    gate = threading.Event()

    def slow_fetch(url: str) -> tuple[int, bytes]:
        nonlocal call_count
        with count_lock:
            call_count += 1
        gate.wait(timeout=1.0)
        return 200, url.encode("utf-8")

    cache = _SingleFlightUrlCache(slow_fetch)
    results: list[tuple[int, bytes]] = []

    def worker() -> None:
        results.append(cache("https://example.com/same"))

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    time.sleep(0.03)
    gate.set()
    for t in threads:
        t.join(timeout=2.0)
    assert call_count == 1
    assert len(results) == 4

    # Parallel verification: two distinct GGUF entries reach the barrier concurrently!
    barrier = threading.Barrier(2, timeout=2.0)
    sha_a = "a" * 64
    sha_b = "b" * 64
    tree_a = json.dumps([{"path": "a.gguf", "lfs": {"oid": sha_a, "size": 1024 * 1024}}]).encode()
    tree_b = json.dumps([{"path": "b.gguf", "lfs": {"oid": sha_b, "size": 2048 * 1024}}]).encode()

    def parallel_fetch(url: str) -> tuple[int, bytes]:
        barrier.wait()
        if "repo-a" in url:
            return 200, tree_a
        return 200, tree_b

    spec = {
        "platform": "linux-cuda",
        "models": [
            {
                "device": "colab:L4",
                "model": "m-a",
                "quant": "Q4_K_M",
                "gguf": {"repo": "org/repo-a", "revision": "rev1", "file": "a.gguf", "sha256": sha_a},
            },
            {
                "device": "colab:L4",
                "model": "m-b",
                "quant": "Q4_K_M",
                "gguf": {"repo": "org/repo-b", "revision": "rev2", "file": "b.gguf", "sha256": sha_b},
            },
        ],
    }
    verified = verify_c2_sources_live(spec, fetch=parallel_fetch, max_workers=4)
    assert [v["model"] for v in verified] == ["m-a", "m-b"]
    assert all(v["live_status"] == "PASS" for v in verified)


# ---------------------------------------------------------------------------
# [78c5c521] Batched git import & single SHA-256 per ladder run
# ---------------------------------------------------------------------------


def test_ladder_rows_hashes_content_once_and_batch_stream_validates_errors(monkeypatch):
    gold = [
        {"id": f"c{i}", "label": "unsupported", "ladder": {"cell": f"L{i}"}}
        for i in range(10)
    ]
    verdicts = [
        {"claim_id": f"c{i}", "status": "ok", "final_verdict": "unsupported", "model_verdict": "unsupported"}
        for i in range(10)
    ]
    manifest = {
        "started_at": 1791527981,
        "model": "qwen3:8b",
        "model_digest": "a" * 64,
        "ollama_version": "0.35.1",
        "settings": {"url": "http://127.0.0.1:11434", "think": "off", "quote_rule": 1},
    }
    hash_calls = 0
    orig_sha = sha256_bytes

    def counting_sha(data: bytes) -> str:
        nonlocal hash_calls
        hash_calls += 1
        return orig_sha(data)

    monkeypatch.setattr("interlock.importers.ladder.sha256_bytes", counting_sha)
    monkeypatch.setattr("interlock.importers.common.sha256_bytes", counting_sha)

    gold_bytes = b"gold-bytes\n"
    verdict_bytes = b"verdict-bytes\n"
    rows = ladder_rows(
        gold,
        manifest,
        verdicts,
        source_dir="ladder-run",
        gold_bytes=gold_bytes,
        verdict_bytes=verdict_bytes,
        gold_sha256=orig_sha(gold_bytes),
    )
    # 10 cells * 2 views = 20 rows, but content SHA-256 was computed ONCE (not 20 times)!
    assert len(rows) == 20
    assert hash_calls == 1
    expected_content_sha = orig_sha(gold_bytes + b"\n" + verdict_bytes)
    assert all(r["provenance"]["content_sha256"] == expected_content_sha for r in rows)

    # _show_many empty path fast-path & _parse_batch_stream error branches
    assert assemble._show_many(Path("."), "a" * 40, []) == {}
    with pytest.raises(ImportError_, match="missing"):
        assemble._parse_batch_stream(b"abc missing\n", "a" * 40, ["x.json"], allow_missing=False)
    assert assemble._parse_batch_stream(b"abc missing\n", "a" * 40, ["x.json"], allow_missing=True) == {"x.json": None}
    with pytest.raises(ImportError_, match="unexpected git object"):
        assemble._parse_batch_stream(b"000 tree 5\nhello\n", "a" * 40, ["x.json"], allow_missing=False)
    with pytest.raises(ImportError_, match="truncated git cat-file"):
        assemble._parse_batch_stream(b"", "a" * 40, ["x.json"], allow_missing=False)
    with pytest.raises(ImportError_, match="truncated git blob"):
        assemble._parse_batch_stream(b"000 blob 99\nshort\n", "a" * 40, ["x.json"], allow_missing=False)


# ---------------------------------------------------------------------------
# [6dcb2ea8] Lazy jsonschema, fast validator parity, single-pass privacy scan
# ---------------------------------------------------------------------------


def test_fast_validator_matches_jsonschema_across_valid_and_invalid_mutations():
    base = make_row()
    base_with_extras = {
        **make_row(),
        "artifacts": {"slots": []},
        "notes": "measured cleanly",
        "parity_valid": True,
        "partial": False,
        "aborted": False,
        "descriptive": False,
        "model_family": "bge",
        "gpu_resident": True,
        "cold_load_s": 1.2,
        "warm": True,
        "size": 100,
        "size_vram": 100,
        "offload_fraction": 1.0,
        "reloaded": False,
        "load_signal": "ps",
        "expires_at": "2026-10-12T12:00:00Z",
        "cost": {"seconds": 3.5, "tokens": 128},
        "per_type": {
            "t1": {
                "name": "accuracy",
                "value": 0.9,
                "n": 10,
                "interval": {"low": 0.6, "high": 0.99, "method": "wilson-95"},
                "dataset_hash": "abc",
            }
        },
        "provenance": {
            "experiment_spec": "experiments/e1/spec.yaml",
            "run_id": "run-1",
            "git_sha": "a" * 40,
            "clean_tree": True,
        },
    }
    rig_row = {
        **make_row(),
        "device": "rig:5090",
        "not_for_import": True,
        "remote_device": {
            "provider": "rig",
            "card": "RTX 5090",
            "vram_mib": 32607,
            "driver_version": "572.60",
            "cuda_version": "13.0",
            "pool": "local",
        },
    }
    valid_cases = [base, base_with_extras, rig_row]

    mutations: list[Any] = [
        "not-a-dict",
        {**base, "unknown_key": 1},
        {k: v for k, v in base.items() if k != "id"},
        {**base, "id": ""},
        {**base, "task": "unknown-task"},
        {**base, "device": "bad-device"},
        {**base, "device": "rig:5090"},  # missing not_for_import
        {**rig_row, "not_for_import": False},
        {**base, "date": "2026-10-12\n"},
        {**base, "repeats": True},
        {**base, "repeats": 0},
        {**base, "provisional": "yes"},
        {**base, "model": {**base["model"], "extra": 1}},
        {**base, "model": {**base["model"], "offload_fraction": 1.5}},
        {**base, "engine": {"name": "ollama"}},
        {**base, "settings": {**base["settings"], "price_snapshot": "bad-date"}},
        {**base, "settings": {**base["settings"], "batch": 0}},
        {**base, "latency": {**base["latency"], "cold_ms": -1.0}},
        {
            **base,
            "quality": [
                {
                    "name": "acc",
                    "value": 0.5,
                    "n": -1,
                    "interval": {"low": 0, "high": 1, "method": "w"},
                    "dataset_hash": "x",
                }
            ],
        },
        {
            **base,
            "quality": [
                {
                    "name": "acc",
                    "value": float("nan"),
                    "n": 1,
                    "interval": {"low": 0, "high": 1, "method": "w"},
                    "dataset_hash": "x",
                }
            ],
        },
        {**base, "outcome": "bogus_outcome"},
        {**base, "cost": {"seconds": -1, "tokens": 0}},
        {**base, "cost": {"seconds": 1}},
        {**base, "per_type": {"x": "not-a-metric"}},
        {**base, "notes": 123},
        {**base, "artifacts": []},
        {**base, "parity_valid": "true"},
        {**base, "provenance": {"source_receipt_path": "a", "commit_sha": None, "experiment_spec": "b", "run_id": "c"}},
        {**base, "provenance": {"experiment_spec": "e", "run_id": "r", "git_sha": "short"}},
        {**rig_row, "remote_device": {**rig_row["remote_device"], "vram_mib": 0}},
        {**rig_row, "remote_device": {**rig_row["remote_device"], "driver_version": "not-ver"}},
    ]

    v = validator()
    for good in valid_cases:
        assert is_valid_routing_row(good) is True
        assert list(v.iter_errors(good)) == []
    for bad in mutations:
        schema_ok = not any(v.iter_errors(copy.deepcopy(bad)))
        # Fast path must NEVER accept a schema-invalid row.
        if not schema_ok:
            assert is_valid_routing_row(bad) is False, f"fast validator falsely accepted: {bad!r}"


def test_single_pass_run_record_scan_catches_escapes_secrets_and_dirty_trees(tmp_path: Path):
    receipts = tmp_path / "receipts"
    receipts.mkdir()

    # Escaped unicode home path (\u0055sers) + escaped forward slash (\/home\/) + secret field + remote account token
    lines = [
        json.dumps({"id": "clean1", "url": "http://127.0.0.1:11434", "tokens": [1, 2, 3]}),
        json.dumps({"id": "dirty1", "settings": {"tree_clean": False}}),
        '{"id": "esc1", "p": "/\\u0055sers/alice/x"}',
        '{"id": "esc2", "p": "\\/home\\/bob\\/y"}',
        json.dumps({"id": "sec1", "api_key": "0123456789abcdef0123456789abcdef"}),
        json.dumps({"id": "rem1", "device": "colab:L4", "note": "account: plain_name"}),
    ]
    (receipts / "run.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    problems = _check_run_records(tmp_path)
    joined = "\n".join(problems)
    assert "dirty1" in joined and "tree_clean" in joined
    assert "esc1" in joined and "home-directory" in joined
    assert "esc2" in joined and "home-directory" in joined
    assert "sec1" in joined and "token-shaped" in joined
    assert "rem1" in joined and "unhashed account id" in joined
    assert "clean1" not in joined

    # Clean table + clean receipts validate cleanly in check_tree_with_count.
    clean_root = tmp_path / "clean_root"
    (clean_root / "table").mkdir(parents=True)
    (clean_root / "table" / "routing.jsonl").write_text(json.dumps(make_row()) + "\n", encoding="utf-8")
    clean_problems, count = check_tree_with_count(clean_root)
    assert clean_problems == []
    assert count == 1
    assert check_tree(clean_root) == []
