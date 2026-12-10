import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from video_knowledge_pipeline import asr_runner, cli, dual_asr_workflow as dual
from video_knowledge_pipeline import local_full_pipeline as pipeline
from video_knowledge_pipeline.storage import write_json


@pytest.mark.parametrize(("primary", "secondary", "preset", "tag", "expected"), [
    ("auto", "auto", "auto", "en", ("faster-whisper", "en")),
    ("en", "auto", "qwen3-asr-1.7b", "zh", ("qwen3-asr-1.7b", "en")),
    ("zh", "en", "faster-whisper", "zh", ("faster-whisper", "en")),
    ("auto", "auto", "auto", "zh", ("qwen3-asr-1.7b", "zh")),
])
def test_dual_asr_cli_forwards_language_and_selects_secondary(tmp_path, monkeypatch, capsys,
                                                           primary, secondary, preset, tag, expected):
    media = tmp_path / "fixture.wav"
    media.write_bytes(b"synthetic")
    calls = []
    monkeypatch.setattr(dual, "probe_video", lambda *_: SimpleNamespace(duration_seconds=10))
    monkeypatch.setattr(dual, "probe_audio_silence", lambda *_a, **_kw: {
        "ok": True, "activity_intervals": [{"start": 0, "end": 10}],
    })
    monkeypatch.setattr(dual, "_model_ready", lambda **_kw: {"ready": True})

    def plan(root, _media, **kwargs):
        calls.append(kwargs)
        return {"plan_path": str(root / "plan.json")}

    def run(plan_path, **_kwargs):
        path = Path(plan_path).with_name("transcript.json")
        write_json(path, {"segments": [{"start": 0, "end": 10, "text": "Independent fixture words",
                                       "metadata": {"language": tag}}]})
        return {"status": "ok", "normalized": {"json_path": str(path)}}

    monkeypatch.setattr(dual, "plan_asr_run", plan)
    monkeypatch.setattr(dual, "run_asr_plan", run)
    args = ["--verbose", "dual-asr-review", str(tmp_path), "--media-path", str(media),
            "--language", primary, "--secondary-language", secondary, "--secondary-preset", preset, "--execute"]
    assert cli.main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "dual_model_completed"
    assert calls[0] == {"preset": "sensevoice", "language": primary}
    assert (calls[1]["preset"], calls[1]["language"]) == expected
    if expected[0] == "faster-whisper":
        assert "qwen_timestamps" not in calls[1]
        assert result["secondary_route"]["timestamps"]["precision"] == "native_segments"
    else:
        assert calls[1]["qwen_timestamps"] is True
    assert (tmp_path / "asr-consensus.json").is_file()
    assert cli.main(args) == 0
    assert len(calls) == 2


def test_full_pipeline_language_to_intake_dual_and_aligner(tmp_path, monkeypatch):
    media = tmp_path / "fixture.mp4"
    media.write_bytes(b"fixture")
    out = tmp_path / "out"
    bundle = out / "webui-bundle"
    seen = {}

    def intake(_media, _out, **kwargs):
        seen["intake"] = kwargs["asr_language"]
        write_json(bundle / "manifest.json", {})
        write_json(bundle / "timeline.json", [{"index": 1}])
        write_json(bundle / "normalized-transcript.json", {"segments": []})
        return {"ok": True}

    def record_dual(_bundle, **kwargs):
        seen["dual"] = (kwargs["language"], kwargs["secondary_language"], kwargs["secondary_preset"])
        for name in ("dual-asr-review.json", "asr-consensus.json"):
            write_json(bundle / name, {"ok": True})
        return {"ok": True}

    def align(_bundle, **kwargs):
        seen["align"] = kwargs["language"]
        write_json(bundle / "exports/forced-alignment.json", {"ok": True})
        return {"ok": True}

    monkeypatch.setattr(pipeline, "prepare_local_video_run", intake)
    monkeypatch.setattr(pipeline, "run_dual_asr_workflow", record_dual)
    monkeypatch.setattr(pipeline, "run_bundle_forced_alignment", align)
    monkeypatch.setattr(pipeline, "run_video_frame_router", lambda *_a, **_kw: {"ok": True})
    monkeypatch.setattr(pipeline, "run_asr_vad_dialect_guard", lambda *_a, **_kw: {"ok": True})
    monkeypatch.setattr(pipeline, "run_ocr_backfill", lambda *_a, **_kw:
                        write_json(bundle / "ocr-execution-inventory.json", {"ok": True}) or
                        {"ok": True, "runner": {"available": True}})
    monkeypatch.setattr(pipeline, "run_bundle_asr_rover_fusion", lambda *_a, **_kw:
                        write_json(bundle / "exports/asr-rover-fusion.json", {"ok": True}) or {"ok": True})
    assert cli.main(["run-local-full-pipeline", str(media), str(out), "--phase", "preprocess",
                     "--language", "English", "--secondary-language", "auto", "--secondary-preset", "faster-whisper",
                     "--enable-forced-aligner", "--skip-whisper"]) == 0
    assert seen == {"intake": "en", "dual": ("en", "auto", "faster-whisper"), "align": "en"}


def test_whisper_plan_uses_existing_separate_python_and_local_weights(tmp_path, monkeypatch):
    media = tmp_path / "fixture.wav"
    media.write_bytes(b"fixture")
    model = tmp_path / "model"
    model.mkdir()
    (model / "model.bin").write_bytes(b"fake")
    monkeypatch.setenv("LECTURE_WHISPER_MODEL_PATH", str(model))
    monkeypatch.setenv("LECTURE_FASTER_WHISPER_PYTHON", str(tmp_path / "fake-venv.exe"))
    monkeypatch.setattr(asr_runner, "_module_available_in_python",
                        lambda mod, exe: mod == "faster_whisper" and exe.endswith("fake-venv.exe"))
    plan = asr_runner.plan_asr_run(tmp_path / "job", media, preset="faster-whisper", language="en")
    args = plan["command"]
    assert plan["available"] and plan["python_executable"].endswith("fake-venv.exe")
    assert args[args.index("--language") + 1] == "en"
    assert Path(args[args.index("--model") + 1]) == model
