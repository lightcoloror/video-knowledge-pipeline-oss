from __future__ import annotations

import json
from pathlib import Path

import pytest

from video_knowledge_pipeline.file_hash import sha256_file
from video_knowledge_pipeline.local_full_pipeline import (
    _bundle_media_matches,
    _ocr_inventory_is_complete,
    run_local_full_pipeline,
)


def _write_complete_ocr_inventory(bundle: Path, *, pending: list[int] | None = None, failed: int = 0, complete: bool = True) -> None:
    (bundle / "ocr-execution-inventory.json").write_text(
        json.dumps(
            {
                "schema": "video_knowledge_pipeline.ocr_inventory.v1",
                "summary": {
                    "required": 2,
                    "executed": 2 if complete else 1,
                    "completed": 2 - failed if complete else 1,
                    "failed": failed,
                    "blocked": 0,
                    "not_run": 0 if complete else 1,
                    "remaining": len(pending or []),
                    "execution_complete": complete,
                },
                "pending_indexes": list(pending or []),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def test_bundle_media_matches_rejects_in_place_replaced_file_without_stored_hash(tmp_path: Path) -> None:
    media = tmp_path / "video.mp4"
    media.write_bytes(b"video-v1-bytes")
    new_media_bytes = b"video-v2-different-bytes"
    media.write_bytes(new_media_bytes)
    new_sha = sha256_file(media)

    bundle = tmp_path / "out" / "webui-bundle"
    bundle.mkdir(parents=True, exist_ok=True)
    # Legacy manifest with only media_path and NO stored media_sha256 / source_sha256 / input_sha256:
    (bundle / "manifest.json").write_text(json.dumps({"media_path": str(media)}), encoding="utf-8")

    matched, _ = _bundle_media_matches(bundle, media, new_sha)
    assert matched is False

    # Only explicit stored hash that matches succeeds:
    (bundle / "manifest.json").write_text(
        json.dumps({"media_path": str(media), "media_sha256": new_sha}),
        encoding="utf-8",
    )
    matched_with_hash, _ = _bundle_media_matches(bundle, media, new_sha)
    assert matched_with_hash is True


def test_prepare_failure_aborts_immediately_and_preserves_stale_checkpoint(tmp_path: Path, monkeypatch) -> None:
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"new-video-bytes")
    out_dir = tmp_path / "out"
    bundle = out_dir / "webui-bundle"
    bundle.mkdir(parents=True, exist_ok=True)

    # Pre-existing stale bundle & checkpoint from a prior run:
    (bundle / "timeline.json").write_text(json.dumps([{"index": 1, "start": 0.0, "end": 5.0}]), encoding="utf-8")
    (bundle / "normalized-transcript.json").write_text(json.dumps({"segments": []}), encoding="utf-8")
    old_ckpt = {"media_sha256": "old-video-sha256", "stages": {"prepare_local_video_run": {"ok": True}}}
    (bundle / "full-pipeline-checkpoint.json").write_text(json.dumps(old_ckpt), encoding="utf-8")

    downstream_called = {"router": False, "ocr": False}

    monkeypatch.setattr(
        "video_knowledge_pipeline.local_full_pipeline.prepare_local_video_run",
        lambda *a, **kw: {"ok": False, "status": "failed", "error": "ffmpeg crash"},
    )
    monkeypatch.setattr(
        "video_knowledge_pipeline.local_full_pipeline.run_video_frame_router",
        lambda *a, **kw: downstream_called.__setitem__("router", True) or {"ok": True},
    )
    monkeypatch.setattr(
        "video_knowledge_pipeline.local_full_pipeline.run_ocr_backfill",
        lambda *a, **kw: downstream_called.__setitem__("ocr", True) or {"ok": True},
    )

    with pytest.raises(RuntimeError, match="prepare_local_video_run failed"):
        run_local_full_pipeline(
            media,
            out_dir,
            phase="preprocess",
            reuse_existing=False,
            skip_dual_asr=True,
            skip_whisper=True,
        )

    assert downstream_called == {"router": False, "ocr": False}
    preserved = json.loads((bundle / "full-pipeline-checkpoint.json").read_text(encoding="utf-8"))
    assert preserved["media_sha256"] == "old-video-sha256"


def test_ocr_reuse_blocked_when_inventory_has_pending_or_failed_items(tmp_path: Path, monkeypatch) -> None:
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"same-video")
    media_sha = sha256_file(media)
    out_dir = tmp_path / "out"
    bundle = out_dir / "webui-bundle"
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / "manifest.json").write_text(json.dumps({"media_sha256": media_sha}), encoding="utf-8")
    (bundle / "timeline.json").write_text(json.dumps([{"index": 1, "start": 0.0, "end": 5.0}]), encoding="utf-8")
    (bundle / "normalized-transcript.json").write_text(json.dumps({"segments": []}), encoding="utf-8")
    (bundle / "full-pipeline-checkpoint.json").write_text(
        json.dumps(
            {
                "media_sha256": media_sha,
                "sample_interval": 5.0,
                "max_frames": 120,
                "stages": {
                    "prepare_local_video_run": {"ok": True, "media_sha256": media_sha},
                    "run_ocr_backfill": {"ok": True, "ocr_engine": "rapidocr"},
                },
            }
        ),
        encoding="utf-8",
    )

    # 1. Pending index in inventory -> helper rejects and pipeline must re-run OCR:
    _write_complete_ocr_inventory(bundle, pending=[2], failed=0, complete=False)
    assert _ocr_inventory_is_complete(bundle) is False

    ocr_calls = {"count": 0}
    monkeypatch.setattr("video_knowledge_pipeline.local_full_pipeline.run_video_frame_router", lambda *a, **kw: {"ok": True})
    monkeypatch.setattr("video_knowledge_pipeline.local_full_pipeline.run_asr_vad_dialect_guard", lambda *a, **kw: {"ok": True})

    def _fake_rover(*a, **kw):
        (bundle / "exports").mkdir(parents=True, exist_ok=True)
        (bundle / "exports" / "asr-rover-fusion.json").write_text(json.dumps({"windows": []}), encoding="utf-8")
        return {"ok": True}

    monkeypatch.setattr("video_knowledge_pipeline.local_full_pipeline.run_bundle_asr_rover_fusion", _fake_rover)

    def _fake_ocr(*a, **kw):
        ocr_calls["count"] += 1
        _write_complete_ocr_inventory(bundle, pending=[], failed=0, complete=True)
        return {"ok": True, "status": "completed", "runner": {"available": True}, "summary": {"execution_complete": True, "failed": 0}}

    monkeypatch.setattr("video_knowledge_pipeline.local_full_pipeline.run_ocr_backfill", _fake_ocr)

    res1 = run_local_full_pipeline(
        media,
        out_dir,
        phase="preprocess",
        reuse_existing=True,
        skip_dual_asr=True,
        skip_whisper=True,
    )
    assert res1["ok"] is True
    assert ocr_calls["count"] == 1

    # 2. Failed item in inventory -> still blocked from reuse:
    _write_complete_ocr_inventory(bundle, pending=[], failed=1, complete=True)
    assert _ocr_inventory_is_complete(bundle) is False
    res2 = run_local_full_pipeline(
        media,
        out_dir,
        phase="preprocess",
        reuse_existing=True,
        skip_dual_asr=True,
        skip_whisper=True,
    )
    assert res2["ok"] is True
    assert ocr_calls["count"] == 2

    # 3. Complete inventory (0 pending, 0 failed) -> now reused:
    res3 = run_local_full_pipeline(
        media,
        out_dir,
        phase="preprocess",
        reuse_existing=True,
        skip_dual_asr=True,
        skip_whisper=True,
    )
    assert res3["ok"] is True
    assert ocr_calls["count"] == 2
    ocr_stages = [s for s in res3["stages"] if s["stage"] == "run_ocr_backfill"]
    assert ocr_stages[-1]["status"] == "reused_existing_ocr"


def test_scene_detection_executes_recapture_same_run_and_invalidates_ocr_reuse(tmp_path: Path, monkeypatch) -> None:
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"video-bytes")
    media_sha = sha256_file(media)
    out_dir = tmp_path / "out"
    bundle = out_dir / "webui-bundle"
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / "manifest.json").write_text(json.dumps({"media_sha256": media_sha}), encoding="utf-8")
    (bundle / "timeline.json").write_text(
        json.dumps([{"index": 1, "start": 0.0, "end": 5.0}], ensure_ascii=False),
        encoding="utf-8",
    )
    (bundle / "normalized-transcript.json").write_text(json.dumps({"segments": []}), encoding="utf-8")
    _write_complete_ocr_inventory(bundle, pending=[], failed=0, complete=True)
    (bundle / "full-pipeline-checkpoint.json").write_text(
        json.dumps(
            {
                "media_sha256": media_sha,
                "sample_interval": 5.0,
                "max_frames": 120,
                "stages": {
                    "prepare_local_video_run": {"ok": True, "media_sha256": media_sha},
                    "run_ocr_backfill": {"ok": True, "ocr_engine": "rapidocr"},
                },
            }
        ),
        encoding="utf-8",
    )

    call_order: list[str] = []

    def _fake_scene(*a, **kw):
        (bundle / "exports").mkdir(parents=True, exist_ok=True)
        (bundle / "exports" / "scene-detection.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
        call_order.append("scene")
        return {"ok": True, "boundaries": [{"seconds": 3.2}]}

    def _fake_recapture(*a, **kw):
        call_order.append(f"recapture:{kw.get('execute')}")
        return {"ok": True, "backfill": {"updated": 1}}

    def _fake_router(*a, **kw):
        call_order.append("router")
        return {"ok": True}

    def _fake_ocr(*a, **kw):
        call_order.append("ocr")
        return {"ok": True, "status": "completed", "runner": {"available": True}, "summary": {"execution_complete": True, "failed": 0}}

    monkeypatch.setattr("video_knowledge_pipeline.local_full_pipeline.run_scene_detection", _fake_scene)
    monkeypatch.setattr("video_knowledge_pipeline.local_full_pipeline.run_frame_recapture_plan", _fake_recapture)
    monkeypatch.setattr("video_knowledge_pipeline.local_full_pipeline.run_video_frame_router", _fake_router)
    monkeypatch.setattr("video_knowledge_pipeline.local_full_pipeline.run_ocr_backfill", _fake_ocr)
    monkeypatch.setattr("video_knowledge_pipeline.local_full_pipeline.run_asr_vad_dialect_guard", lambda *a, **kw: {"ok": True})

    def _fake_rover2(*a, **kw):
        (bundle / "exports").mkdir(parents=True, exist_ok=True)
        (bundle / "exports" / "asr-rover-fusion.json").write_text(json.dumps({"windows": []}), encoding="utf-8")
        return {"ok": True}

    monkeypatch.setattr("video_knowledge_pipeline.local_full_pipeline.run_bundle_asr_rover_fusion", _fake_rover2)

    res = run_local_full_pipeline(
        media,
        out_dir,
        phase="preprocess",
        reuse_existing=True,
        enable_scene_detection=True,
        skip_dual_asr=True,
        skip_whisper=True,
    )
    assert res["ok"] is True
    assert call_order == ["scene", "recapture:True", "router", "ocr"]


def test_vlm_phase_host_agent_fails_closed_when_handoff_json_not_written(tmp_path: Path, monkeypatch) -> None:
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"vlm-phase-video")
    media_sha = sha256_file(media)
    out_dir = tmp_path / "out"
    bundle = out_dir / "webui-bundle"
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / "manifest.json").write_text(json.dumps({"media_sha256": media_sha}), encoding="utf-8")
    (bundle / "timeline.json").write_text(json.dumps([{"index": 1, "start": 0.0, "end": 5.0}]), encoding="utf-8")
    (bundle / "full-pipeline-checkpoint.json").write_text(
        json.dumps(
            {
                "media_sha256": media_sha,
                "stages": {"prepare_local_video_run": {"ok": True, "media_sha256": media_sha}},
                "preprocess_completed": True,
                "preprocess_status": "completed",
                "preprocess_media_sha256": media_sha,
                "preprocess_stage_log": [
                    {"stage": "prepare_local_video_run", "ok": True, "status": "ok", "elapsed_sec": 0.1},
                    {"stage": "run_video_frame_router", "ok": True, "status": "ok", "elapsed_sec": 0.1},
                    {"stage": "run_ocr_backfill", "ok": True, "status": "completed", "elapsed_sec": 0.1},
                ],
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr("video_knowledge_pipeline.local_full_pipeline.run_transient_burst_capture", lambda *a, **kw: {"ok": True, "status": "completed"})
    monkeypatch.setattr("video_knowledge_pipeline.local_full_pipeline.run_visual_vlm_recovery", lambda *a, **kw: {"ok": True, "status": "completed"})
    monkeypatch.setattr("video_knowledge_pipeline.local_full_pipeline.run_deictic_motion_roi", lambda *a, **kw: {"ok": True, "status": "completed"})
    # Simulate summary stage claiming ok=True without writing required handoff files
    monkeypatch.setattr(
        "video_knowledge_pipeline.local_full_pipeline.run_final_grounded_summary",
        lambda *a, **kw: {"ok": True, "status": "awaiting_host_agent"},
    )

    res = run_local_full_pipeline(
        media,
        out_dir,
        phase="vlm",
        skip_vlm=True,
        summary_mode="host-agent",
    )
    assert res["ok"] is False
    assert res["status"] == "completed_with_errors"
    assert res["failed_stage_count"] == 1
    summary_stage = [s for s in res["stages"] if s["stage"] == "run_final_grounded_summary"][-1]
    assert summary_stage["ok"] is False
    assert any("grounded-summary-handoff.json" in p for p in summary_stage.get("missing_artifacts") or [])


def test_reuse_existing_recovers_after_secondary_asr_failure_into_vlm_handoff(tmp_path: Path, monkeypatch) -> None:
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"recover-video")
    media_sha = sha256_file(media)
    out_dir = tmp_path / "out"
    bundle = out_dir / "webui-bundle"
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / "manifest.json").write_text(json.dumps({"media_sha256": media_sha}), encoding="utf-8")
    (bundle / "timeline.json").write_text(json.dumps([{"index": 1, "start": 0.0, "end": 5.0}]), encoding="utf-8")
    (bundle / "normalized-transcript.json").write_text(json.dumps({"segments": []}), encoding="utf-8")
    _write_complete_ocr_inventory(bundle, pending=[], failed=0, complete=True)
    # Prior preprocess failed only on dual_asr_review
    (bundle / "full-pipeline-checkpoint.json").write_text(
        json.dumps(
            {
                "media_sha256": media_sha,
                "sample_interval": 5.0,
                "max_frames": 120,
                "stages": {
                    "prepare_local_video_run": {"ok": True, "media_sha256": media_sha},
                    "run_ocr_backfill": {"ok": True, "ocr_engine": "rapidocr"},
                },
                "preprocess_stage_log": [
                    {"stage": "prepare_local_video_run", "ok": True, "status": "ok", "elapsed_sec": 1.0},
                    {"stage": "dual_asr_review", "ok": False, "status": "secondary_failed", "elapsed_sec": 2.0},
                ],
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr("video_knowledge_pipeline.local_full_pipeline.run_video_frame_router", lambda *a, **kw: {"ok": True})
    monkeypatch.setattr("video_knowledge_pipeline.local_full_pipeline.run_asr_vad_dialect_guard", lambda *a, **kw: {"ok": True})

    def _fake_rover(*a, **kw):
        (bundle / "exports").mkdir(parents=True, exist_ok=True)
        (bundle / "exports" / "asr-rover-fusion.json").write_text(json.dumps({"windows": []}), encoding="utf-8")
        return {"ok": True}

    monkeypatch.setattr("video_knowledge_pipeline.local_full_pipeline.run_bundle_asr_rover_fusion", _fake_rover)

    pre = run_local_full_pipeline(
        media,
        out_dir,
        phase="preprocess",
        reuse_existing=True,
        skip_dual_asr=True,
        skip_whisper=True,
    )
    assert pre["ok"] is True
    assert pre["failed_stage_count"] == 0

    monkeypatch.setattr("video_knowledge_pipeline.local_full_pipeline.run_transient_burst_capture", lambda *a, **kw: {"ok": True, "status": "completed"})
    monkeypatch.setattr("video_knowledge_pipeline.local_full_pipeline.run_visual_vlm_recovery", lambda *a, **kw: {"ok": True, "status": "completed"})
    monkeypatch.setattr("video_knowledge_pipeline.local_full_pipeline.run_deictic_motion_roi", lambda *a, **kw: {"ok": True, "status": "completed"})

    def _fake_handoff(*a, **kw):
        exports = bundle / "exports"
        exports.mkdir(parents=True, exist_ok=True)
        (exports / "grounded-summary-handoff.json").write_text(
            json.dumps({"handoff_id": "abc123", "status": "awaiting_host_agent"}),
            encoding="utf-8",
        )
        (exports / "grounded-summary-handoff-packet.md").write_text("# Packet\n", encoding="utf-8")
        return {"ok": True, "status": "awaiting_host_agent", "handoff_id": "abc123"}

    monkeypatch.setattr("video_knowledge_pipeline.local_full_pipeline.run_final_grounded_summary", _fake_handoff)

    vlm = run_local_full_pipeline(
        media,
        out_dir,
        phase="vlm",
        reuse_existing=True,
        skip_vlm=True,
        summary_mode="host-agent",
    )
    assert vlm["ok"] is True
    assert vlm["status"] == "awaiting_host_agent"
    assert vlm["failed_stage_count"] == 0
    assert vlm["summary_handoff"]["handoff_id"] == "abc123"
