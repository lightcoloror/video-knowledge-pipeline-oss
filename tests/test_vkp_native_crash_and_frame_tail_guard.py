from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from video_knowledge_pipeline import asr_execution
from video_knowledge_pipeline import dual_asr_workflow as workflow
from video_knowledge_pipeline import local_targeted_asr_execution as targeted_exec
from video_knowledge_pipeline import orchestrator
from video_knowledge_pipeline import qwen_failed_window_recovery as recovery
from video_knowledge_pipeline import video
from video_knowledge_pipeline.file_hash import sha256_file
from video_knowledge_pipeline.models import EvidenceSegment
from video_knowledge_pipeline.storage import read_json, write_json


@pytest.mark.parametrize(
    ("code", "expected_crash", "expected_hex"),
    [
        (3221225477, True, "0xC0000005"),
        (-1073741819, True, "0xC0000005"),
        (3221225725, True, "0xC00000FD"),
        (3221226505, True, "0xC0000409"),
        (3221226356, True, "0xC0000374"),
        (-11, True, ""),
        (0, False, ""),
        (1, False, ""),
        (2, False, ""),
        (None, False, ""),
    ],
)
def test_classify_native_crash_exit_code(code, expected_crash, expected_hex) -> None:
    info = asr_execution.classify_native_crash_exit_code(code)
    assert info["native_crash_detected"] is expected_crash
    assert info["crash_exit_code_hex"] == expected_hex
    if expected_crash:
        assert info["crash_exit_code"] == code
        assert info["degradation_recommendation"]
    else:
        assert info["crash_exit_code"] is None


def test_run_asr_plan_circuit_breaks_oom_retry_on_native_crash(tmp_path: Path, monkeypatch) -> None:
    project = tmp_path / "proj"
    output_dir = project / "asr"
    expected = output_dir / "raw-asr-output.json"
    plan_path = output_dir / "asr-run-plan.json"
    write_json(
        plan_path,
        {
            "project": str(project),
            "preset": "sensevoice",
            "provider": "funasr_sensevoice",
            "runner": "funasr_python",
            "local_asr_device": "cuda",
            "available": True,
            "output_dir": str(output_dir),
            "expected_output_json": str(expected),
            "command": ["python", "-m", "video_knowledge_pipeline.funasr_python_runner", "--device", "cuda"],
        },
    )
    calls: list[list[str]] = []

    def fake_run(command, **kwargs):
        calls.append(list(command))
        return subprocess.CompletedProcess(
            command,
            3221225477,
            stdout="",
            stderr="CUDA out of memory before native access violation",
        )

    monkeypatch.setattr(asr_execution, "_run_command", fake_run)
    result = asr_execution.run_asr_plan(plan_path, execute=True, normalize=False)

    assert len(calls) == 1
    assert result["status"] == "failed"
    assert result["returncode"] == 3221225477
    assert result["native_crash_detected"] is True
    assert result["crash_exit_code"] == 3221225477
    assert result["crash_exit_code_hex"] == "0xC0000005"
    assert "circuit-break" in result["degradation_recommendation"].lower()


def test_dual_asr_workflow_circuit_breaks_secondary_recovery_on_native_crash(tmp_path: Path, monkeypatch) -> None:
    media = tmp_path / "media.wav"
    media.write_bytes(b"synthetic media")
    primary = tmp_path / "primary.json"
    write_json(primary, {"segments": [{"start": 0, "end": 120, "text": "主轨已完成"}]})
    activity = tmp_path / "activity.json"
    write_json(
        activity,
        {
            "source_media_sha256": sha256_file(media),
            "speech_intervals": [{"start": 0, "end": 120}],
            "evidence_kind": "non_silent_audio_not_proven_speech",
        },
    )
    sec_plan = tmp_path / "sec-plan.json"
    stale_raw = tmp_path / "stale-raw-asr-output.json"
    # Even if a stale partial raw output exists on disk, a native crash must circuit-break
    # immediately rather than triggering checkpoint retry or 24-window secondary_recovery.
    write_json(
        stale_raw,
        {
            "provider": "qwen3-asr",
            "status": "failed",
            "failed_chunks": [{"chunk_index": 0, "start": 0.0, "end": 120.0, "retry_exhausted": True}],
        },
    )
    write_json(sec_plan, {"command": ["python", "-m", "video_knowledge_pipeline.qwen3_asr_python_runner"], "available": True})

    asr_calls: list[str] = []
    monkeypatch.setattr(workflow, "plan_asr_run", lambda *a, **k: {"plan_path": str(sec_plan)})

    def fake_run_asr_plan(plan_path, **kwargs):
        asr_calls.append(str(plan_path))
        return {
            "status": "failed",
            "returncode": 3221225477,
            "raw_output_json": "",
            "expected_output_json": str(stale_raw),
            "native_crash_detected": True,
            "crash_exit_code": 3221225477,
            "crash_exit_code_hex": "0xC0000005",
            "crash_signal_name": "STATUS_ACCESS_VIOLATION",
            "degradation_recommendation": "circuit-break and keep primary",
        }

    monkeypatch.setattr(workflow, "run_asr_plan", fake_run_asr_plan)
    monkeypatch.setattr(
        workflow,
        "plan_qwen_failed_window_recovery",
        lambda *a, **k: pytest.fail("secondary_recovery must not be planned after native crash"),
    )
    monkeypatch.setattr(
        workflow,
        "run_qwen_failed_window_recovery",
        lambda *a, **k: pytest.fail("secondary_recovery must not execute after native crash"),
    )

    result = workflow.run_dual_asr_workflow(
        tmp_path,
        media_path=media,
        primary_transcript=primary,
        speech_activity_json=activity,
        execute=True,
    )

    assert len(asr_calls) == 1
    assert result["status"] == "secondary_failed"
    assert result["ok"] is False
    assert result["native_crash_detected"] is True
    assert result["crash_exit_code"] == 3221225477
    assert result["crash_exit_code_hex"] == "0xC0000005"
    assert result["degradation_recommendation"]
    assert result["stages"]["secondary"]["native_crash_detected"] is True
    assert result["stages"]["secondary"]["crash_exit_code"] == 3221225477
    assert result["stages"]["secondary_recovery"]["status"] == "circuit_broken_native_crash"
    assert result["stages"]["secondary_recovery"]["circuit_broken"] is True
    saved = read_json(tmp_path / "dual-asr-review.json")
    assert saved["native_crash_detected"] is True
    assert saved["crash_exit_code"] == 3221225477


def test_qwen_recovery_run_circuit_breaks_on_native_crash_and_propagates_to_workflow(tmp_path: Path, monkeypatch) -> None:
    media = tmp_path / "media.wav"
    media.write_bytes(b"synthetic media")
    primary = tmp_path / "primary.json"
    write_json(primary, {"segments": [{"start": 0, "end": 600, "text": "主轨正常"}]})
    activity = tmp_path / "activity.json"
    write_json(
        activity,
        {
            "source_media_sha256": sha256_file(media),
            "speech_intervals": [{"start": 0, "end": 600}],
            "evidence_kind": "non_silent_audio_not_proven_speech",
        },
    )
    partial = tmp_path / "partial.json"
    retry_cmd = [
        "python",
        "-m",
        "video_knowledge_pipeline.qwen3_asr_python_runner",
        "--input",
        str(media),
        "--output",
        str(partial),
        "--model",
        "/models/Qwen3-ASR-1.7B",
        "--forced-aligner",
        "/models/Qwen3-ForcedAligner-0.6B",
        "--chunk-seconds",
        "300",
        "--chunk-indexes",
        "0",
        "--timestamp-basis",
        "chunk_relative",
    ]
    write_json(
        partial,
        {
            "provider": "qwen3-asr",
            "status": "failed",
            "model": "/models/Qwen3-ASR-1.7B",
            "forced_aligner": "/models/Qwen3-ForcedAligner-0.6B",
            "input_path": str(media),
            "input_sha256": sha256_file(media),
            "chunk_seconds": 300,
            "timestamp_output_basis": "media_absolute",
            "window_plan": {"duration_ms": 600000},
            "successful_chunk_indexes": [],
            "results": [],
            "segments": [],
            "failed_chunks": [
                {
                    "chunk_index": 0,
                    "start": 0.0,
                    "end": 300.0,
                    "retry_exhausted": True,
                    "attempt_count": 2,
                    "retry_command": {"command": retry_cmd},
                }
            ],
        },
    )
    sec_plan = tmp_path / "sec-plan.json"
    write_json(sec_plan, {"command": retry_cmd, "available": True})
    monkeypatch.setattr(workflow, "plan_asr_run", lambda *a, **k: {"plan_path": str(sec_plan)})
    monkeypatch.setattr(
        workflow,
        "run_asr_plan",
        lambda *a, **k: {"status": "failed", "returncode": 1, "raw_output_json": str(partial)},
    )
    monkeypatch.setattr(
        recovery,
        "run_asr_plan",
        lambda *a, **k: {"status": "failed", "returncode": 3221225477},
    )

    result = workflow.run_dual_asr_workflow(
        tmp_path,
        media_path=media,
        primary_transcript=primary,
        speech_activity_json=activity,
        execute=True,
    )

    assert result["status"] == "secondary_failed"
    assert result["native_crash_detected"] is True
    assert result["crash_exit_code"] == 3221225477
    assert result["stages"]["secondary_recovery"]["status"] == "recovery_circuit_broken_native_crash"
    assert result["stages"]["secondary_recovery"]["circuit_broken"] is True
    assert result["stages"]["secondary_recovery"]["native_crash_detected"] is True


def test_targeted_asr_execution_circuit_breaks_24_window_loop_on_native_crash(tmp_path: Path, monkeypatch) -> None:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    media = tmp_path / "media.wav"
    media.write_bytes(b"synthetic media")
    write_json(bundle / "manifest.json", {"media_path": str(media)})
    windows = [
        {"retry_id": f"win-{i:02d}", "start": float(i * 10), "end": float((i + 1) * 10)}
        for i in range(5)
    ]
    plan_path = bundle / "selection.json"
    write_json(plan_path, {"retry_plan": {"windows": windows}})

    def fake_prepare(media_arg, plan_arg, out_dir, execute=False):
        artifacts = []
        for row in windows:
            clip = Path(out_dir) / f"{row['retry_id']}.wav"
            clip.parent.mkdir(parents=True, exist_ok=True)
            clip.write_bytes(b"clip")
            artifacts.append({"retry_id": row["retry_id"], "status": "completed", "path": str(clip)})
        manifest = Path(out_dir) / "asr-retry-snippets.json"
        write_json(manifest, {"artifacts": artifacts, "failed_chunks": []})
        return {"artifacts": artifacts, "failed_chunks": []}

    monkeypatch.setattr(targeted_exec, "prepare_asr_retry_snippets", fake_prepare)
    monkeypatch.setattr(targeted_exec, "plan_asr_run", lambda ws, clip, **kw: {"plan_path": str(Path(ws) / "plan.json"), "preset": "qwen3-asr-1.7b", "provider": "qwen3_asr"})

    run_calls = []

    def fake_run_asr_plan(*args, **kwargs):
        run_calls.append(args[0])
        return {"status": "failed", "returncode": -1073741819, "stderr": ""}

    monkeypatch.setattr(targeted_exec, "run_asr_plan", fake_run_asr_plan)

    result = targeted_exec.run_local_targeted_asr_evidence(bundle, media_path=media, input_plan=plan_path, execute=True)

    assert len(run_calls) == 1
    assert result["status"] == "local_asr_failed"
    assert result["circuit_broken"] is True
    assert result["native_crash_detected"] is True
    assert result["crash_exit_code"] == -1073741819
    assert result["crash_exit_code_hex"] == "0xC0000005"
    assert len(result["not_run"]) == 4
    assert all(row["reason"] == "native_crash_circuit_breaker" for row in result["not_run"])


def test_safe_sampling_upper_bound_and_add_video_clamp(tmp_path: Path, monkeypatch) -> None:
    assert video.safe_sampling_upper_bound(video_stream_duration=555.1, format_duration=555.165878) == pytest.approx(554.6)
    assert video.safe_sampling_upper_bound(video_stream_duration=0.3, format_duration=0.4) == 0.0
    assert video.safe_sampling_upper_bound(None, video_stream_duration=None, format_duration=None) is None

    media = tmp_path / "sample.mp4"
    media.write_bytes(b"fake mp4")
    monkeypatch.setattr(video, "resolve_media_tool", lambda name: "ffprobe")
    probe_payload = {
        "streams": [
            {"codec_type": "video", "duration": "555.100000", "width": 1280, "height": 720, "avg_frame_rate": "30/1"},
            {"codec_type": "audio", "duration": "555.165878"},
        ],
        "format": {"duration": "555.165878"},
    }
    monkeypatch.setattr(
        video.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout=__import__("json").dumps(probe_payload), stderr=""),
    )
    monkeypatch.setattr(orchestrator, "pyscenedetect_timepoints", lambda *a, **kw: ([(555.05, "scene_change")], {"backend": "stub"}))
    captured_midpoints: list[float] = []

    def fake_extract(vpath, out_dir, segments):
        for seg in segments:
            captured_midpoints.append(seg.midpoint)
            target = Path(out_dir) / f"{len(captured_midpoints):03d}.jpg"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"jpg")
            seg.frame_paths.append(str(target))
        return []

    monkeypatch.setattr(orchestrator, "extract_segment_frames", fake_extract)
    orchestrator.init_project(tmp_path / "proj", "clamp test")
    res = orchestrator.add_video(tmp_path / "proj", media, topic="clamp", sample_interval=5.0, max_frames=120)

    assert res["sampling_plan"]["sampling_upper_bound_seconds"] == pytest.approx(554.6)
    assert captured_midpoints
    assert max(captured_midpoints) <= 554.6 + 1e-9


def test_extract_segment_frames_skips_out_of_bounds_tail_frame_with_warning_and_keeps_prior_frames(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    media = tmp_path / "video.mp4"
    media.write_bytes(b"fake video")
    out_dir = tmp_path / "frames"
    segments = [
        EvidenceSegment(id=f"seg-{i}", video_id="vid", start=i * 5.0, end=i * 5.0 + 4.0, midpoint=i * 5.0, signals=["fixed_interval"])
        for i in range(4)
    ]
    monkeypatch.setattr(video, "resolve_media_tool", lambda name: "ffmpeg")

    def fake_ffmpeg(cmd, **kwargs):
        target = Path(cmd[-1])
        if target.name.startswith("004_"):
            # Simulate ffmpeg exit 0 without producing a decodable frame at the tail.
            target.write_bytes(b"")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="Output file is empty")
        target.write_bytes(b"valid-jpeg-bytes")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(video.subprocess, "run", fake_ffmpeg)

    with caplog.at_level(logging.WARNING):
        warnings = video.extract_segment_frames(media, out_dir, segments)

    assert len(warnings) == 1
    assert "ffmpeg produced no frame" in warnings[0]
    assert "Skipping out-of-bounds tail frame" in caplog.text
    assert all(len(seg.frame_paths) == 1 for seg in segments[:3])
    assert segments[3].frame_paths == []
    assert not list(out_dir.glob("004_*.jpg"))


def test_extract_segment_frames_still_fails_closed_when_zero_frames_succeed(tmp_path: Path, monkeypatch) -> None:
    media = tmp_path / "broken.mp4"
    media.write_bytes(b"fake video")
    out_dir = tmp_path / "frames"
    segments = [
        EvidenceSegment(id="seg-0", video_id="vid", start=0.0, end=4.0, midpoint=550.0, signals=["fixed_interval"])
    ]
    monkeypatch.setattr(video, "resolve_media_tool", lambda name: "ffmpeg")
    monkeypatch.setattr(
        video.subprocess,
        "run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 0, stdout="", stderr="Output file is empty"),
    )

    with pytest.raises(RuntimeError, match="ffmpeg produced no frame"):
        video.extract_segment_frames(media, out_dir, segments)


def test_add_video_prunes_skipped_tail_segment_and_preserves_warnings(tmp_path: Path, monkeypatch) -> None:
    media = tmp_path / "video.mp4"
    media.write_bytes(b"fake video")
    monkeypatch.setattr(video, "resolve_media_tool", lambda name: "ffprobe")
    probe_payload = {
        "streams": [
            {"codec_type": "video", "duration": "15.0", "width": 1280, "height": 720, "avg_frame_rate": "30/1"},
            {"codec_type": "audio", "duration": "15.1"},
        ],
        "format": {"duration": "15.1"},
    }
    monkeypatch.setattr(
        video.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout=__import__("json").dumps(probe_payload), stderr=""),
    )
    monkeypatch.setattr(orchestrator, "pyscenedetect_timepoints", lambda *a, **kw: ([], {}))

    def fake_extract(vpath, out_dir, segments):
        for seg in segments[:-1]:
            p = Path(out_dir) / f"{seg.id}.jpg"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"jpg")
            seg.frame_paths.append(str(p))
        return ["ffmpeg produced no frame for tail at 14.500s; the sampling point may be outside the decodable interval"]

    monkeypatch.setattr(orchestrator, "extract_segment_frames", fake_extract)
    proj = tmp_path / "proj"
    orchestrator.init_project(proj, "tail skip test")
    result = orchestrator.add_video(proj, media, topic="tail", sample_interval=5.0, max_frames=10)

    assert result["segment_count"] >= 1
    assert len(result["warnings"]) == 1
    saved_segments = read_json(Path(result["segments_path"]))
    assert all(seg["frame_paths"] for seg in saved_segments)
    sampling_plan = read_json(Path(result["sampling_plan_path"]))
    assert sampling_plan["warnings"] == result["warnings"]
    assert sampling_plan["skipped_tail_segment_ids"]
