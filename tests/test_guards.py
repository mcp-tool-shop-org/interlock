import os
from pathlib import Path

import pytest

from interlock.guards import (
    HEARTBEAT_MAX_AGE_S,
    GuardError,
    assess_step,
    require_card_empty,
    require_cpu_window,
    require_grant,
    require_heartbeat,
    require_npu_session,
)


def test_grant_is_required_only_for_the_5090():
    assert require_grant(None, uses_5090=False) is None
    assert require_grant("  chain  ", uses_5090=True) == "chain"
    with pytest.raises(GuardError, match="--grant"):
        require_grant(None, uses_5090=True)
    with pytest.raises(GuardError, match="--grant"):
        require_grant("   ", uses_5090=True)


def test_npu_session_covers_npu_and_igpu_only():
    assert require_npu_session(" ledger ", device="NPU") == "ledger"
    assert require_npu_session("ledger", device="iGPU") == "ledger"
    assert require_npu_session(None, device="CPU") is None
    with pytest.raises(GuardError, match="iGPU"):
        require_npu_session("", device="iGPU")


def test_cpu_window_is_required_only_when_the_leg_is_heavy():
    assert require_cpu_window(None, required=False) is None
    assert require_cpu_window(" after the chain ", required=True) == "after the chain"
    with pytest.raises(GuardError, match="--cpu-window"):
        require_cpu_window(None, required=True)


def test_an_unset_heartbeat_reads_as_infinitely_stale_instead_of_crashing():
    from interlock.guards import heartbeat_age_s

    assert heartbeat_age_s(None, 1_000.0) == float("inf")


def test_an_unreadable_heartbeat_is_refused_with_how_to_set_one_and_never_as_an_infinite_age(tmp_path: Path):
    wanted = (
        "REFUSED: no watchdog heartbeat: set WATCHDOG_HEARTBEAT (or [paths] heartbeat) to the watchdog's "
        "heartbeat file, or pass --no-watchdog if you run no watchdog"
    )
    for unreadable in (None, tmp_path / "absent"):
        with pytest.raises(GuardError) as caught:
            require_heartbeat(unreadable, 1_000.0)
        assert str(caught.value) == wanted
        assert "inf" not in str(caught.value)
    path = tmp_path / "hb"
    path.write_text("pulse", encoding="utf-8")
    os.utime(path, (0, 0))
    with pytest.raises(GuardError, match=r"REFUSED: watchdog heartbeat is 1000s old"):
        require_heartbeat(path, 1_000.0)


def test_heartbeat_uses_mtime_and_refuses_a_stale_or_missing_file(tmp_path: Path):
    path = tmp_path / "_watchdog_HEARTBEAT"
    path.write_text("do not read this", encoding="utf-8")
    now = 1_000_000.0
    os.utime(path, (now - HEARTBEAT_MAX_AGE_S, now - HEARTBEAT_MAX_AGE_S))
    age = require_heartbeat(path, now)
    assert age == pytest.approx(HEARTBEAT_MAX_AGE_S)

    with pytest.raises(GuardError, match="61s"):
        require_heartbeat(path, now + 1)
    with pytest.raises(GuardError, match="no watchdog heartbeat"):
        require_heartbeat(tmp_path / "absent", now)


def test_card_must_be_empty():
    require_card_empty([])
    with pytest.raises(GuardError, match="1 model"):
        require_card_empty([{"name": "qwen3:8b"}])


def test_assess_step_refuses_the_wrong_flag_and_unknown_devices():
    granted = assess_step(device="5090", grant="the grant")
    assert granted["grant"] == "the grant"
    session = assess_step(device="NPU", npu_session="interlock E1")
    assert session["npu_session"] == "interlock E1"
    heavy = assess_step(device="CPU", cpu_heavy=True, cpu_window="quiet")
    assert heavy["cpu_window"] == "quiet"
    with pytest.raises(GuardError, match="--grant"):
        assess_step(device="5090")
    with pytest.raises(GuardError, match="--npu-session"):
        assess_step(device="iGPU", grant="not a session")
    with pytest.raises(GuardError, match="unknown device"):
        assess_step(device="GPU.1", grant="no")


def test_loopback_url_and_hf_pinning_guards():
    from interlock.adapters.base import AdapterError
    from interlock.adapters.ollama import default_transport
    from interlock.adapters.openvino import OpenvinoAdapter, _default_tokenizer_loader, _model_dir
    from interlock.guards import (
        is_pinned_hf_revision,
        resolve_pinned_model_ref,
        validate_loopback_http_url,
    )
    from interlock.harness.steady import warmup_policy
    from interlock.harness.storage import StorageError, default_snapshot_download
    from interlock.harness.watch import EXIT_OPERATOR_STOP, RunWatch, WatchHooks

    assert validate_loopback_http_url("http://127.0.0.1:11434/api/ps").hostname == "127.0.0.1"
    assert validate_loopback_http_url("http://[::1]:11434/api/ps").hostname == "::1"
    for bad in (
        "https://127.0.0.1:11434/api/ps",
        "file:///etc/passwd",
        "http://user:pass@127.0.0.1:11434/api/ps",
        "http://example.com:11434/api/ps",
        "",
    ):
        with pytest.raises(GuardError):
            validate_loopback_http_url(bad)
        with pytest.raises(AdapterError):
            default_transport("GET", bad, None)

    sha = "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"
    assert is_pinned_hf_revision(sha) is True
    assert is_pinned_hf_revision("unrecorded") is False
    assert is_pinned_hf_revision(None) is False
    assert resolve_pinned_model_ref("BAAI/bge-base-en-v1.5", sha) == f"BAAI/bge-base-en-v1.5@{sha}"
    assert resolve_pinned_model_ref(f"BAAI/bge-base-en-v1.5@{sha}", sha) == f"BAAI/bge-base-en-v1.5@{sha}"
    assert resolve_pinned_model_ref("BAAI/bge-base-en-v1.5", "unrecorded") == "BAAI/bge-base-en-v1.5"

    # Unpinned remote Hugging Face downloads are refused at the download boundary.
    adapter = OpenvinoAdapter()
    for bad_rev in (None, "", "unrecorded"):
        with pytest.raises(AdapterError, match="unpinned"):
            adapter._model_path("acme/no-pin", bad_rev)
        with pytest.raises(AdapterError, match="unpinned"):
            _default_tokenizer_loader("acme/no-pin", bad_rev)
        with pytest.raises(StorageError, match="unpinned"):
            default_snapshot_download("acme/no-pin", bad_rev)
    with pytest.raises(AdapterError, match="unpinned"):
        _model_dir("acme/no-pin")

    # OpenvinoAdapter defines its public methods directly in the class body.
    for method in ("run", "unload", "_pipeline", "start_session", "stop_session"):
        assert method in OpenvinoAdapter.__dict__

    # None-safety guards in steady.warmup_policy and watch.RunWatch.tick.
    assert warmup_policy({}) is None
    assert warmup_policy({"warmups": None}) is None
    assert warmup_policy({"warmups": 2}) is None

    exits: list[int] = []

    class _Tracker:
        def active(self):
            return None

    watch = RunWatch(
        _Tracker(),
        WatchHooks(exit_fn=exits.append, start_thread=False),
        ceiling_s=10.0,
        on_compile_timeout=lambda _info: None,
        on_ram_stop=lambda _reason: None,
        on_operator_stop=None,
    )
    watch._operator_stop_reason = lambda: "operator requested stop"  # type: ignore[method-assign]
    assert watch.tick() is True
    assert exits == [EXIT_OPERATOR_STOP]


def test_loopback_localhost_resolution_and_missing_host_edge_cases(monkeypatch):
    from interlock.guards import validate_loopback_http_url

    with pytest.raises(GuardError, match="no hostname"):
        validate_loopback_http_url("http:///no-host")

    monkeypatch.setattr(
        "interlock.guards.socket.getaddrinfo",
        lambda _host, _port: [(2, 1, 0, "", ("127.0.0.1", 0)), (10, 1, 0, "", ("::1", 0, 0, 0))],
    )
    assert validate_loopback_http_url("http://localhost:11434/api/ps").hostname == "localhost"

    for bad_addrinfo in (
        lambda _h, _p: (_ for _ in ()).throw(OSError("dns down")),
        lambda _h, _p: [],
        lambda _h, _p: [(2, 1, 0, "", (12345, 0))],
        lambda _h, _p: [(2, 1, 0, "", ("192.0.2.1", 0))],
        lambda _h, _p: [(2, 1, 0, "", ("not-an-ip", 0))],
    ):
        monkeypatch.setattr("interlock.guards.socket.getaddrinfo", bad_addrinfo)
        with pytest.raises(GuardError, match="loopback"):
            validate_loopback_http_url("http://localhost:11434/api/ps")
