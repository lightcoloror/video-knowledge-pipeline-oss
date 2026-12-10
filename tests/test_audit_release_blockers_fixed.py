from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import Mock

from video_knowledge_pipeline import cli
from video_knowledge_pipeline import funasr_diarization_hotword as diarization
from video_knowledge_pipeline import local_full_pipeline as pipeline
from video_knowledge_pipeline import video_rag_search as rag
from video_knowledge_pipeline.file_hash import sha256_file
from video_knowledge_pipeline.storage import write_json


def test_required_result_failure_marks_pipeline_failed_and_cli_exits_nonzero(tmp_path, monkeypatch):
    root = tmp_path / "out"
    bundle = root / "webui-bundle"
    bundle.mkdir(parents=True)
    media = tmp_path / "synthetic.mp4"
    media.write_bytes(b"synthetic")
    media_hash = sha256_file(media)
    write_json(bundle / "manifest.json", {"media_path": str(media), "media_sha256": media_hash})
    write_json(bundle / "timeline.json", [])
    write_json(bundle / "normalized-transcript.json", {"segments": []})
    write_json(bundle / "ocr-execution-inventory.json", {})

    for name in (
        "run_video_frame_router", "run_asr_vad_dialect_guard", "run_transient_burst_capture",
        "run_visual_vlm_recovery", "run_deictic_motion_roi",
    ):
        monkeypatch.setattr(pipeline, name, Mock(return_value={"ok": True, "status": "completed"}))
    monkeypatch.setattr(
        pipeline,
        "run_final_grounded_summary",
        Mock(return_value={"ok": False, "status": "audit_failed", "error": "injection_detected"}),
    )

    result = pipeline.run_local_full_pipeline(
        media, root, reuse_existing=True, skip_dual_asr=True, skip_whisper=True, skip_vlm=True,
    )
    stage = next(row for row in result["stages"] if row["stage"] == "run_final_grounded_summary")
    assert stage["status"] == "audit_failed"
    assert stage["ok"] is False
    assert result["ok"] is False
    assert result["status"] == "completed_with_errors"
    assert result["failed_stage_count"] == 1

    monkeypatch.setattr(
        cli,
        "run_local_full_pipeline",
        Mock(return_value={"ok": False, "status": "completed_with_errors", "failed_stage_count": 1}),
    )
    assert cli.main(["run-local-full-pipeline", str(media), str(root)]) == 1


def test_unrelated_bundle_is_never_reused_for_different_media(tmp_path, monkeypatch):
    root = tmp_path / "out"
    bundle = root / "webui-bundle"
    bundle.mkdir(parents=True)
    previous = tmp_path / "A.mp4"
    current = tmp_path / "B.mp4"
    previous.write_bytes(b"A")
    current.write_bytes(b"B")
    write_json(bundle / "manifest.json", {"media_path": str(previous)})
    write_json(bundle / "timeline.json", [{"index": 1, "transcript": "from A"}])
    write_json(bundle / "normalized-transcript.json", {"segments": []})
    write_json(bundle / "ocr-execution-inventory.json", {})
    write_json(bundle / "asr-consensus-adjudication-pack.json", {})

    def fake_prepare(_media, _out, **_kwargs):
        write_json(bundle / "timeline.json", [{"index": 1, "transcript": "from B"}])
        write_json(bundle / "normalized-transcript.json", {"segments": [{"start": 0, "end": 1, "text": "B"}]})
        return {"ok": True, "status": "completed"}

    prepare = Mock(side_effect=fake_prepare)
    ocr = Mock(side_effect=lambda *a, **kw: (write_json(bundle / "ocr-execution-inventory.json", {"for": "B"}), {"ok": True, "status": "filled", "runner": {"available": True}})[1])
    dual = Mock(side_effect=lambda *a, **kw: (write_json(bundle / "asr-consensus-adjudication-pack.json", {"for": "B"}), {"ok": True, "status": "completed"})[1])

    monkeypatch.setattr(pipeline, "prepare_local_video_run", prepare)
    monkeypatch.setattr(pipeline, "run_ocr_backfill", ocr)
    monkeypatch.setattr(pipeline, "run_dual_asr_workflow", dual)
    for name in (
        "run_video_frame_router", "run_asr_vad_dialect_guard", "run_transient_burst_capture",
        "run_visual_vlm_recovery", "run_deictic_motion_roi",
    ):
        monkeypatch.setattr(pipeline, name, Mock(return_value={"ok": True, "status": "completed"}))

    result = pipeline.run_local_full_pipeline(
        current, root, reuse_existing=True, skip_whisper=True, skip_summary=True, skip_vlm=True,
    )
    assert prepare.call_count == 1
    assert ocr.call_count == 1
    assert dual.call_count == 1
    assert [s["status"] for s in result["stages"] if s["status"].startswith("reused")] == []
    assert result["media_sha256"] == sha256_file(current)


def test_failed_diarization_worker_never_admits_previous_raw_file(tmp_path, monkeypatch):
    bundle = tmp_path / "bundle"
    exports = bundle / "exports"
    exports.mkdir(parents=True)
    media = tmp_path / "new.wav"
    media.write_bytes(b"RIFF")
    # Stale raw file sitting in exports/ from an earlier run
    stale_raw = exports / "funasr-diarization-hotword.raw.json"
    write_json(stale_raw, {"result": [{"text": "previous content"}]})

    monkeypatch.setattr(
        diarization.subprocess,
        "run",
        Mock(return_value=SimpleNamespace(returncode=17, stdout="", stderr="failure")),
    )
    result = diarization.run_funasr_diarization_hotword(
        bundle, media_path=media, python_executable="fake.py", auto_harvest_hotwords=False, write=True,
    )
    assert result["ok"] is False
    assert result["status"] == "failed"
    assert result["returncode"] == 17
    assert "segments" not in result


def test_vector_cache_invalidates_on_same_path_weight_change_and_dimension_mismatch(tmp_path, monkeypatch):
    model = tmp_path / "model"
    model.mkdir()
    weights = model / "model.safetensors"
    weights.write_bytes(b"version 1")
    monkeypatch.setattr(rag, "_resolve_embedding_model_dir", lambda: model)
    monkeypatch.setattr(rag, "_resolve_embedding_python", lambda: tmp_path / "fake.exe")

    embed = Mock(side_effect=[
        [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]],  # initial build (v1)
        [[0.0, 1.0], [0.0, 1.0], [1.0, 0.0]],  # full rebuild after weights changed (v2)
        [[0.0, 1.0, 0.0]],                      # query dim=3 vs cached dim=2 -> triggers rebuild
        [[0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],  # rebuilt at dim=3
    ])
    monkeypatch.setattr(rag, "_embed_texts_local", embed)
    chunks = [{"id": "a", "text": "alpha"}, {"id": "b", "text": "beta"}]
    idx_path = tmp_path / "index.json"
    args = {"query": "query", "top_k": 2, "vector_index_path": idx_path, "write_index": True}

    before, r1 = rag._rank_chunks_vector(chunks, **args)
    assert r1["index_built"] is True
    assert before[0]["chunk_id"] == "a"

    # Mutate weights at the exact same path -> MUST rebuild cache!
    weights.write_bytes(b"version 2")
    after, r2 = rag._rank_chunks_vector(chunks, **args)
    assert r2["index_built"] is True
    assert len(embed.call_args_list[1].args[0]) == 3  # query + 2 chunks
    assert after[0]["chunk_id"] == "a"

    # Query vector with mismatched dimension -> MUST detect & rebuild safely!
    rebuilt, r3 = rag._rank_chunks_vector(chunks, **args)
    assert r3["index_built"] is True
    assert json.loads(idx_path.read_text(encoding="utf-8"))["dim"] == 3
    assert rebuilt[0]["chunk_id"] == "a"


def test_scene_detection_runs_before_frame_router_and_enqueues_recapture(tmp_path, monkeypatch):
    root = tmp_path / "out"
    bundle = root / "webui-bundle"
    bundle.mkdir(parents=True)
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"video-bytes")
    media_hash = sha256_file(media)
    write_json(bundle / "manifest.json", {"media_path": str(media), "media_sha256": media_hash})
    write_json(bundle / "timeline.json", [{"index": 1, "start": 0.0, "end": 5.0}, {"index": 2, "start": 5.0, "end": 10.0}])
    write_json(bundle / "normalized-transcript.json", {"segments": []})
    write_json(
        bundle / "ocr-execution-inventory.json",
        {
            "summary": {
                "execution_complete": True,
                "failed": 0,
                "blocked": 0,
                "not_run": 0,
                "remaining": 0,
            },
            "pending_indexes": [],
        },
    )

    order: list[str] = []

    def fake_scene(_bundle, **_kwargs):
        order.append("scene")
        write_json(bundle / "exports" / "scene-detection.json", {"ok": True})
        return {"ok": True, "status": "completed", "boundaries": [{"index": 1, "seconds": 7.5}]}

    def fake_recapture(_bundle, **_kwargs):
        order.append("recapture")
        return {"ok": True, "backfill": {"updated": 1}}

    def fake_router(_bundle, **_kwargs):
        order.append("router")
        return {"ok": True, "status": "completed"}

    def fake_ocr(_bundle, **_kwargs):
        order.append("ocr")
        return {"ok": True, "status": "completed", "runner": {"available": True}, "summary": {"execution_complete": True, "failed": 0}}

    monkeypatch.setattr(pipeline, "run_scene_detection", fake_scene)
    monkeypatch.setattr(pipeline, "run_frame_recapture_plan", fake_recapture)
    monkeypatch.setattr(pipeline, "run_video_frame_router", fake_router)
    monkeypatch.setattr(pipeline, "run_ocr_backfill", fake_ocr)
    for name in ("run_asr_vad_dialect_guard", "run_transient_burst_capture", "run_visual_vlm_recovery", "run_deictic_motion_roi"):
        monkeypatch.setattr(pipeline, name, Mock(return_value={"ok": True, "status": "completed"}))

    res = pipeline.run_local_full_pipeline(
        media, root, reuse_existing=True, enable_scene_detection=True, skip_dual_asr=True, skip_whisper=True, skip_vlm=True, skip_summary=True,
    )
    assert res["ok"] is True
    assert order == ["scene", "recapture", "router", "ocr"]
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    recap_items = manifest["frame_recapture"]["items"]
    assert len(recap_items) == 1
    assert recap_items[0]["midpoint"] == 7.5
    assert recap_items[0]["index"] == 2


def test_two_phase_vram_split_and_ocr_review_warning_completion(tmp_path, monkeypatch):
    root = tmp_path / "out"
    bundle = root / "webui-bundle"
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"suite-b-bytes")

    def fake_prepare(_media, _out, **_kwargs):
        bundle.mkdir(parents=True, exist_ok=True)
        write_json(bundle / "manifest.json", {"media_path": str(media)})
        write_json(bundle / "timeline.json", [{"index": 1, "start": 0.0, "end": 5.0}])
        write_json(bundle / "normalized-transcript.json", {"segments": []})
        return {"ok": True, "status": "ok"}

    def fake_ocr(_bundle, **_kwargs):
        write_json(bundle / "ocr-execution-inventory.json", {"done": True})
        return {
            "ok": False,
            "status": "suspicious_results_need_review",
            "runner": {"available": True},
            "summary": {"failed": 0, "whole_bundle": {"execution_complete": True, "usable_text": 62, "suspicious": 7}},
        }

    def fake_summary(_bundle, **_kwargs):
        (bundle / "final-grounded-summary.md").write_text("# ok\n", encoding="utf-8")
        return {"ok": True, "status": "completed"}

    monkeypatch.setattr(pipeline, "prepare_local_video_run", fake_prepare)
    monkeypatch.setattr(pipeline, "run_ocr_backfill", fake_ocr)
    monkeypatch.setattr(pipeline, "run_video_frame_router", Mock(return_value={"ok": True, "status": "ok"}))
    monkeypatch.setattr(pipeline, "run_asr_vad_dialect_guard", Mock(return_value={"ok": True, "status": "completed"}))
    monkeypatch.setattr(pipeline, "run_transient_burst_capture", Mock(return_value={"ok": True, "status": "completed"}))
    monkeypatch.setattr(pipeline, "run_visual_vlm_recovery", Mock(return_value={"ok": True, "status": "completed"}))
    monkeypatch.setattr(pipeline, "run_deictic_motion_roi", Mock(return_value={"ok": True, "status": "completed"}))
    monkeypatch.setattr(pipeline, "run_final_grounded_summary", fake_summary)

    r1 = pipeline.run_local_full_pipeline(
        media, root, phase="preprocess", skip_dual_asr=True, skip_whisper=True,
    )
    assert r1["ok"] is True
    ocr_stage = next(s for s in r1["stages"] if s["stage"] == "run_ocr_backfill")
    assert ocr_stage["ok"] is True
    assert ocr_stage["status"] == "completed_with_review_warnings"

    r2 = pipeline.run_local_full_pipeline(media, root, phase="vlm")
    assert r2["ok"] is True
    assert r2["status"] == "completed"
    names = [s["stage"] for s in r2["stages"]]
    assert "prepare_local_video_run" in names
    assert "run_ocr_backfill" in names
    assert "run_final_grounded_summary" in names
