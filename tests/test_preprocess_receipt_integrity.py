from hashlib import sha256
import json

import pytest

from video_knowledge_pipeline import local_full_pipeline as pipeline
from video_knowledge_pipeline import cli
from video_knowledge_pipeline.storage import read_json, write_json


PROGRESSIVE = hasattr(pipeline, "profile_media")
VISUAL_STAGES = ("run_transient_burst_capture", "run_visual_vlm_recovery", "run_deictic_motion_roi")


def _files(root):
    return {
        path.relative_to(root).as_posix(): sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*")) if path.is_file()
    }


@pytest.fixture
def offline_pipeline(tmp_path, monkeypatch, capsys):
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"same synthetic media for each receipt case")
    out = tmp_path / "run"
    bundle = out / "webui-bundle"
    checkpoint = bundle / "full-pipeline-checkpoint.json"
    transcript = bundle / "normalized-transcript.json"
    calls = []
    settings = {"ocr_ok": True, "has_audio": True}

    def prepare(_media, _out, **kwargs):
        calls.append(["prepare", kwargs.get("execute_asr"), bool(kwargs.get("transcript_path"))])
        write_json(bundle / "manifest.json", {"media_sha256": sha256(media.read_bytes()).hexdigest()})
        write_json(bundle / "timeline.json", [{"index": 1, "start": 0, "end": 5}])
        if not kwargs.get("transcript_path"):
            rows = [{"start": 0, "end": 5, "text": "fresh fixture transcript"}] if settings["has_audio"] else []
            write_json(transcript, {"segments": rows})
        return {"ok": True, "status": "completed"}

    def ocr(_bundle, **_kwargs):
        calls.append(["ocr"])
        write_json(bundle / "ocr-execution-inventory.json", {"fixture": True})
        return {"ok": settings["ocr_ok"], "status": "completed" if settings["ocr_ok"] else "failed",
                "runner": {"available": True}}

    def fusion(_bundle, **_kwargs):
        write_json(bundle / "exports/asr-rover-fusion.json", {"windows": []})
        return {"ok": True}

    def make_visual_stage(stage):
        def run(*_args, **_kwargs):
            calls.append([stage])
            return {"ok": True, "status": "completed"}

        return run

    monkeypatch.setattr(pipeline, "prepare_local_video_run", prepare)
    monkeypatch.setattr(pipeline, "run_ocr_backfill", ocr)
    monkeypatch.setattr(pipeline, "run_bundle_asr_rover_fusion", fusion)
    monkeypatch.setattr(pipeline, "run_video_frame_router", lambda *_a, **_kw: {"ok": True})
    monkeypatch.setattr(pipeline, "run_asr_vad_dialect_guard", lambda *_a, **_kw: {"ok": True})
    for stage in VISUAL_STAGES:
        monkeypatch.setattr(pipeline, stage, make_visual_stage(stage))
    if PROGRESSIVE:
        def profile(*_args, bundle_dir=None, **_kwargs):
            calls.append(["profile", bundle_dir is not None])
            return {"selected_profile": "L2_screencast_courseware", "signals": {"has_audio": settings["has_audio"]}}

        monkeypatch.setattr(pipeline, "profile_media", profile)
        for name in ("build_grounded_evidence_packet", "build_multitrack_accessible_timeline",
                     "export_visual_html_report"):
            monkeypatch.setattr(pipeline, name, lambda *_a, **_kw: {})

    def invoke(phase):
        calls.clear()
        argv = ["--verbose", "run-local-full-pipeline", str(media), str(out), "--phase", phase,
                "--skip-dual-asr", "--skip-whisper", "--skip-vlm", "--skip-summary"]
        if PROGRESSIVE:
            argv.extend(("--media-profile", "L2_screencast_courseware"))
        try:
            code = cli.main(argv)
        except RuntimeError as exc:
            # The native CLI lets this exception escape. python -m exits 1.
            return {"command": argv, "exit": 1, "error": str(exc), "result": None, "calls": list(calls)}
        return {"command": argv, "exit": code, "result": json.loads(capsys.readouterr().out), "calls": list(calls)}

    return media, out, bundle, checkpoint, transcript, settings, invoke


def _record(record_property, bundle, before, observed):
    after = _files(bundle)
    record_property("evidence", json.dumps({"before": before, "after": after, **observed}))
    return after


@pytest.mark.parametrize("case", ["complete", "legacy_log_only", "missing", "failed", "foreign", "truncated"])
def test_vlm_preprocess_receipt(offline_pipeline, record_property, case):
    _media, _out, bundle, ckpt, _tx, settings, invoke = offline_pipeline
    settings["ocr_ok"] = case != "failed"
    seed = invoke("preprocess")
    assert seed["exit"] == (1 if case == "failed" else 0)
    original = read_json(ckpt)
    if case == "missing":
        ckpt.unlink()
    elif case == "foreign":
        original["preprocess_media_sha256"] = sha256(b"unrelated synthetic media").hexdigest()
        write_json(ckpt, original)
    elif case == "legacy_log_only":
        for key in ("preprocess_completed", "preprocess_media_sha256", "preprocess_status"):
            original.pop(key, None)
        write_json(ckpt, original)
    elif case == "truncated":
        original["preprocess_stage_log"] = original["preprocess_stage_log"][:1]
        write_json(ckpt, original)
    before = _files(bundle)

    result = invoke("vlm")
    after = _record(record_property, bundle, before, result)
    if case in {"complete", "legacy_log_only"}:
        assert result["exit"] == 0 and result["result"]["status"] == "completed"
        assert [call for call in result["calls"] if call[0] != "profile"] == [[stage] for stage in VISUAL_STAGES]
        assert before[ckpt.name] == after[ckpt.name]
    else:
        assert result["exit"] == 1 and "preprocess" in result["error"]
        assert result["calls"] == []
        assert before == after


@pytest.mark.skipif(not PROGRESSIVE, reason="fixed daily version has no progressive phases")
@pytest.mark.parametrize("case", [
    "complete", "missing", "identity_only", "failed", "foreign", "direct_no_audio", "direct_preprocess_failure",
])
def test_stage_b_preprocess_receipt(offline_pipeline, record_property, case):
    media, out, bundle, ckpt, transcript, settings, invoke = offline_pipeline
    if case in {"direct_no_audio", "direct_preprocess_failure"}:
        settings["has_audio"] = False
        settings["ocr_ok"] = case != "direct_preprocess_failure"
    else:
        seed = pipeline.run_local_full_pipeline(
            media, out, phase="stage_a_fast", media_profile="L2_screencast_courseware",
        )
        assert seed["ok"] and read_json(ckpt)["stage_a_completed"] is True
        original = read_json(ckpt)
        if case == "missing":
            ckpt.unlink()
        elif case == "identity_only":
            write_json(ckpt, {"media_sha256": original["media_sha256"]})
        elif case == "failed":
            original["stage_a_completed"] = False
            write_json(ckpt, original)
        elif case == "foreign":
            original["stage_a_media_sha256"] = sha256(b"unrelated synthetic media").hexdigest()
            write_json(ckpt, original)
        if case != "complete":
            write_json(transcript, {"segments": [{"text": "unproven previous transcript"}]})
    before = _files(bundle)
    result = invoke("stage_b_enrich")
    after = _record(record_property, bundle, before, result)
    if case in {"missing", "identity_only", "failed", "foreign"}:
        assert result["exit"] == 1 and "Stage A receipt" in result["error"]
        assert result["calls"] == [] and before == after
        return

    if case == "direct_preprocess_failure":
        assert result["exit"] == 1 and result["result"]["status"] == "completed_with_errors"
        assert read_json(ckpt)["preprocess_completed"] is False
        assert read_json(bundle / "manifest.json")["progressive_delivery_stage"] == "stage_b_failed"
        assert all(call[0] not in VISUAL_STAGES for call in result["calls"])
        return

    assert result["exit"] == 0 and result["result"]["status"] == "completed"
    prepare = next(call for call in result["calls"] if call[0] == "prepare")
    assert result["calls"].index(prepare) < result["calls"].index(["ocr"])
    assert read_json(ckpt)["preprocess_completed"] is True
    if case == "complete":
        assert prepare == ["prepare", False, True]
        assert before[transcript.name] == after[transcript.name]
    else:
        assert prepare == ["prepare", False, False] and not read_json(transcript)["segments"]
