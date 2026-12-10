import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from video_knowledge_pipeline import asr_vad_dialect_guard as guard
from video_knowledge_pipeline import faster_whisper_python_runner as faster
from video_knowledge_pipeline import cuda_runtime, media_tools, deictic_motion_roi, transient_burst_capture
from video_knowledge_pipeline import whisper_targeted_asr as targeted
from video_knowledge_pipeline.asr_rover_fusion import run_bundle_asr_rover_fusion
from video_knowledge_pipeline.dual_asr_workflow import run_dual_asr_workflow
from video_knowledge_pipeline.final_grounded_summary import prepare_grounded_summary_handoff
from video_knowledge_pipeline.p0_accessible_guards import detect_deliberate_mute_or_bleep_from_pcm
from video_knowledge_pipeline.storage import read_json, write_json


@pytest.mark.parametrize(("devices", "selected", "compute"), [(1, "cuda", "float16"), (0, "cpu", "int8")])
def test_faster_whisper_uses_own_device_probe_and_retains_dll_handles(tmp_path, monkeypatch, devices, selected, compute):
    if os.name != "nt":
        pytest.skip("the DLL bootstrap check is Windows-specific")
    source = tmp_path / "fixture.wav"
    source.write_bytes(b"fake")
    libraries = tmp_path / "Lib"
    libraries.mkdir()
    observed = []
    monkeypatch.setattr(faster, "asr_cuda_dll_dirs", lambda: [libraries, libraries])
    monkeypatch.setattr(cuda_runtime, "_CUDA_DLL_HANDLES", [])
    monkeypatch.setattr(cuda_runtime, "_CUDA_DLL_DIRS_READY", False)
    monkeypatch.setattr(cuda_runtime, "discover_nvidia_bin_dirs", lambda *_a: [])
    monkeypatch.setenv("PATH", os.environ.get("PATH", ""))
    monkeypatch.setattr(os, "add_dll_directory",
                        lambda path: observed.append(("dll", path)) or SimpleNamespace(close=lambda: observed.append("closed")),
                        raising=False)
    monkeypatch.setitem(sys.modules, "ctranslate2", SimpleNamespace(get_cuda_device_count=lambda: devices))

    def model(*_a, **kw):
        assert observed == [("dll", str(libraries))]
        assert kw == {"device": selected, "compute_type": compute, "local_files_only": True}

        def transcribe(*_a, **kw):
            assert kw["language"] is None
            return [SimpleNamespace(start=0, end=1, text="hello")], SimpleNamespace(language="en")

        return SimpleNamespace(transcribe=transcribe)

    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=model))
    result = faster.run_faster_whisper(input_path=str(source), output_path=str(tmp_path / "res.json"),
                                       model="local fixture", language="auto")
    assert result["ok"] and result["device"] == selected
    assert len(cuda_runtime._CUDA_DLL_HANDLES) == 1 and str(libraries) in os.environ["PATH"].split(os.pathsep)


def test_shared_ffmpeg_resolution_with_version_fallback(tmp_path, monkeypatch):
    if os.name != "nt":
        pytest.skip("Versioned media tool install candidates are Windows-specific")
    monkeypatch.delenv("FFMPEG_BINARY", raising=False)
    monkeypatch.delenv("LECTURE_FFMPEG_DIR", raising=False)
    monkeypatch.setattr(media_tools, "KNOWN_FFMPEG_DIRS", ())
    monkeypatch.setattr(media_tools, "KNOWN_JIANYING_ROOTS", (tmp_path,))
    for version in ("2.8", "2.12"):
        folder = tmp_path / version
        folder.mkdir()
        (folder / "ffmpeg.exe").touch()
    expected = str(tmp_path / "2.12" / "ffmpeg.exe")
    assert deictic_motion_roi._resolve_ffmpeg() == transient_burst_capture._resolve_ffmpeg() == expected
    explicit = tmp_path / "2.8" / "ffmpeg.exe"
    monkeypatch.setenv("FFMPEG_BINARY", str(explicit))
    assert media_tools.require_ffmpeg() == str(explicit)


def test_single_asr_normal_pause_not_mute_and_unverified_emotion_not_in_handoff(tmp_path, monkeypatch):
    source = tmp_path / "fixture.wav"
    source.write_bytes(b"synthetic")
    write_json(tmp_path / "manifest.json", {"media_path": str(source)})
    write_json(tmp_path / "timeline.json", [])
    write_json(tmp_path / "normalized-transcript.json", {"segments": [
        {"start": 0, "end": 1, "text": "First sentence ends.", "metadata": {"emotion": "angry", "language": "en"}},
        {"start": 1.6, "end": 6.0, "text": "Second sentence continues across a cut.", "emotion": "angry"},
    ]})
    hz = 16000
    pcm = np.zeros(6 * hz, dtype=np.float32)
    for a, b, tone in [(0, 1, 230), (1.6, 3, 230), (3.5, 4.6, 230), (4.6, 5.1, 1000), (5.1, 6, 230)]:
        lo, hi = round(a * hz), round(b * hz)
        pcm[lo:hi] = 0.2 * np.sin(np.arange(hi - lo) * (2 * np.pi * tone / hz))
    raw = detect_deliberate_mute_or_bleep_from_pcm(pcm)
    assert {x["start"] for x in raw} >= {1.0, 3.0, 4.6}
    monkeypatch.setattr(guard, "detect_deliberate_mute_anchors", lambda *_a: {"ok": True, "anchors": raw})
    monkeypatch.setattr(guard, "run_silero_vad_candidate", lambda *_a, **_kw: {
        "ok": True, "segments": [{"start": a, "end": b} for a, b in [(0, 1), (1.6, 3), (3.5, 4.6), (5.1, 6)]],
    })
    report = guard.run_asr_vad_dialect_guard(tmp_path)
    assert [(a["start"], a["kind"]) for a in report["deliberate_mute_anchors"]] == [
        (3.0, "deliberate_digital_mute"), (4.6, "censor_bleep_tone"),
    ]
    assert report["summary"]["uncorroborated_digital_mute_count"] == 1
    assert any(x["emotion"] == "angry" for x in report["sdh_audio_events"])
    packet = Path(prepare_grounded_summary_handoff(tmp_path)["evidence_packet_path"]).read_text(encoding="utf-8")
    assert "angry" not in packet and "舞台收音" in packet
    assert "00:04" in packet and "[DELIBERATE_MUTE" in packet


def test_imported_secondary_builds_adjudication_and_keeps_engine_binding(tmp_path, monkeypatch):
    primary, secondary = tmp_path / "p.json", tmp_path / "s.json"
    write_json(tmp_path / "manifest.json", {})
    write_json(tmp_path / "timeline.json", [])
    write_json(primary, {"provider": "funasr_sensevoice", "segments": [{"start": 0, "end": 6, "text": "There are 25 items"}]})
    write_json(secondary, {"provider": "faster-whisper", "segments": [{"start": 0, "end": 6, "text": "There are 50 items"}]})
    monkeypatch.setattr(targeted, "resolve_local_whisper_model", lambda *_a: pytest.fail("coverage decision must precede model lookup"))
    assert targeted.run_whisper_targeted_asr(tmp_path, write=False)["status"] == "comparison_evidence_missing"
    result = run_dual_asr_workflow(tmp_path, primary_transcript=primary, secondary_transcript=secondary)
    assert result["status"] == "dual_inputs_compared"
    assert result["stages"]["secondary"]["engine"] == "faster_whisper"
    pack = read_json(tmp_path / "asr-consensus-adjudication-pack.json")
    assert result["adjudication_pack"]["status"] == "ready_for_adjudication" and pack["cluster_count"] > 0
    asr_report = targeted.run_whisper_targeted_asr(tmp_path)
    assert asr_report["status"] == "skipped_already_covered_by_secondary_whisper"
    fused = run_bundle_asr_rover_fusion(tmp_path, write=False)
    assert fused["windows"] and fused["secondary_engine"] == "secondary_faster_whisper"
    serialized = json.dumps(fused)
    assert "secondary_faster_whisper" in serialized and "secondary_qwen3_asr" not in serialized
    # A changed file can no longer attest engine coverage to the comparison.
    write_json(secondary, {"provider": "faster-whisper", "segments": []})
    assert run_bundle_asr_rover_fusion(tmp_path, write=False)["secondary_engine"] == "secondary_unknown"
