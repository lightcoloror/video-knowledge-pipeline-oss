from __future__ import annotations

import os
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any

import pytest

from video_knowledge_pipeline import (
    final_grounded_summary,
    grounded_summary_mcp,
    qwen3_asr_python_runner,
    silero_vad_candidate,
)


def test_qwen_cpu_staging_resolution_and_kwargs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VKP_QWEN_LOAD_VIA_CPU", raising=False)
    assert qwen3_asr_python_runner.resolve_load_via_cpu(None, "cuda:0") is False
    assert qwen3_asr_python_runner.resolve_load_via_cpu(True, "cuda:0") is True
    assert qwen3_asr_python_runner.resolve_load_via_cpu(True, "cpu") is False

    monkeypatch.setenv("VKP_QWEN_LOAD_VIA_CPU", "1")
    assert qwen3_asr_python_runner.resolve_load_via_cpu(None, "cuda:0") is True
    assert qwen3_asr_python_runner.resolve_load_via_cpu(False, "cuda:0") is False

    kwargs, post_dev = qwen3_asr_python_runner.build_qwen_load_kwargs(
        dtype="bf16",
        selected_device="cuda:0",
        max_new_tokens=1024,
        forced_aligner="local/aligner",
        load_via_cpu=True,
    )
    assert kwargs["device_map"] == "cpu"
    assert kwargs["low_cpu_mem_usage"] is False
    assert kwargs["forced_aligner_kwargs"]["device_map"] == "cpu"
    assert kwargs["forced_aligner_kwargs"]["low_cpu_mem_usage"] is False
    assert post_dev == "cuda:0"

    kwargs_direct, post_direct = qwen3_asr_python_runner.build_qwen_load_kwargs(
        dtype="bf16",
        selected_device="cuda:0",
        max_new_tokens=1024,
        forced_aligner="local/aligner",
        load_via_cpu=False,
    )
    assert kwargs_direct["device_map"] == "cuda:0"
    assert kwargs_direct["low_cpu_mem_usage"] is True
    assert post_direct == ""


def test_move_qwen_runtime_to_device_moves_model_and_aligner() -> None:
    moved_targets: list[tuple[str, str]] = []

    class _FakeMod:
        def __init__(self, name: str) -> None:
            self.name = name

        def to(self, dev: str) -> None:
            moved_targets.append((self.name, dev))

    class _FakeAligner:
        def __init__(self) -> None:
            self.model = _FakeMod("aligner_model")

    class _FakeRuntime:
        def __init__(self) -> None:
            self.model = _FakeMod("asr_model")
            self.forced_aligner = _FakeAligner()

    assert qwen3_asr_python_runner._move_qwen_runtime_to_device(_FakeRuntime(), "cuda:0") is True
    assert ("asr_model", "cuda:0") in moved_targets
    assert ("aligner_model", "cuda:0") in moved_targets
    assert qwen3_asr_python_runner._move_qwen_runtime_to_device(_FakeRuntime(), "") is False


def test_silero_vad_onnx_thread_clamp_and_context_manager(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VKP_SILERO_ONNX_THREADS", raising=False)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    assert silero_vad_candidate.resolve_onnx_intra_op_threads(None) == 4
    assert silero_vad_candidate.resolve_onnx_intra_op_threads(32) == 8
    assert silero_vad_candidate.resolve_onnx_intra_op_threads(0) == 1

    monkeypatch.setenv("VKP_SILERO_ONNX_THREADS", "6")
    assert silero_vad_candidate.resolve_onnx_intra_op_threads(None) == 6

    class _FakeSessionOptions:
        def __init__(self) -> None:
            self.intra_op_num_threads = 16
            self.inter_op_num_threads = 8

    fake_ort = types.SimpleNamespace(SessionOptions=_FakeSessionOptions)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    with silero_vad_candidate._bounded_onnx_threads(3):
        assert os.environ["OMP_NUM_THREADS"] == "3"
        assert os.environ["ORT_NUM_THREADS"] == "3"
        opts = fake_ort.SessionOptions()
        assert opts.intra_op_num_threads == 3
        assert opts.inter_op_num_threads == 1

    assert fake_ort.SessionOptions is _FakeSessionOptions
    assert "OMP_NUM_THREADS" not in os.environ


def test_silero_vad_heartbeat_and_slow_stage_warning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    wav = tmp_path / "clip.wav"
    wav.write_bytes(b"RIFFfakewav")

    monkeypatch.setattr(silero_vad_candidate, "_runtime_status", lambda: {"available": True, "installed_version": "1.0.0"})

    class _FakeVadOpts:
        def __init__(self, **_kw: Any) -> None:
            pass

    def _slow_timestamps(audio: Any, **_kw: Any) -> list[dict[str, int]]:
        time.sleep(0.15)
        return [{"start": 0, "end": 8000}]

    monkeypatch.setattr(
        silero_vad_candidate,
        "_load_faster_whisper_vad_api",
        lambda: (
            lambda _path, sampling_rate=16000: [0.0] * 16000,
            _slow_timestamps,
            _FakeVadOpts,
            [{"name": "silero_vad_v6.onnx", "path": "x", "bytes": 1, "sha256": "a"}],
        ),
    )

    res = silero_vad_candidate.run_silero_vad_candidate(
        wav,
        output_path=tmp_path / "vad.json",
        onnx_threads=3,
        heartbeat_seconds=0.05,
        stage_timeout_warn_seconds=0.05,
        execute=True,
        write=True,
    )
    assert res["ok"] is True
    assert res["vad_settings"]["onnx_intra_op_threads"] == 3
    assert res["elapsed_seconds"] >= 0.1
    assert any("silero_vad_slow_stage" in w for w in res.get("warnings") or [])
    captured = capsys.readouterr()
    assert "[silero_vad] still running" in captured.err


def test_mcp_parent_orphan_watchdog_triggers_on_dead_parent(monkeypatch: pytest.MonkeyPatch) -> None:
    assert grounded_summary_mcp.is_parent_process_alive(os.getpid()) is True
    assert grounded_summary_mcp.is_parent_process_alive(99999999) is False

    triggered = threading.Event()
    stop_event = threading.Event()
    monkeypatch.delenv("VKP_MCP_DISABLE_PARENT_WATCHDOG", raising=False)
    thread = grounded_summary_mcp.start_parent_orphan_watchdog(
        parent_pid=99999999,
        poll_interval=0.05,
        on_orphan=triggered.set,
        stop_event=stop_event,
    )
    assert thread is not None
    assert triggered.wait(timeout=2.0), "Watchdog did not fire for non-existent parent PID"
    stop_event.set()
    thread.join(timeout=1.0)

    monkeypatch.setenv("VKP_MCP_DISABLE_PARENT_WATCHDOG", "1")
    assert grounded_summary_mcp.start_parent_orphan_watchdog(parent_pid=99999999) is None


def test_handoff_prompt_forbids_quoting_deliberate_mute_dbfs_values() -> None:
    packet = {
        "transcript_lines": ["[00:01] test"],
        "ocr_blocks": [],
        "visual_vlm_recoveries": [],
        "transient_burst_alerts": [],
        "deictic_motion_roi": [],
        "whisper_targeted_notes": [],
        "asr_guard_conflicts": [],
        "untrusted_webpage_metadata": {},
        "sdh_audio_events": [],
    }
    messages = final_grounded_summary._build_summary_messages(packet)
    system_prompt = messages[0]["content"]
    assert "DELIBERATE_MUTE" in system_prompt
    assert "dBFS" in system_prompt
    assert "numeric_grounding_audit" in system_prompt
