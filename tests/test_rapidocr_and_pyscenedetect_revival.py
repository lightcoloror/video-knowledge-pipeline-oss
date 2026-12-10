from __future__ import annotations

import json
from pathlib import Path

from video_knowledge_pipeline import ocr_backfill as ob
from video_knowledge_pipeline import scene_detection_adapter as sda


def test_rapidocr_candidates_falls_back_to_worker_batch(tmp_path: Path, monkeypatch) -> None:
    img = tmp_path / "frame1.jpg"
    img.write_bytes(b"\xff\xd8\xff\xd9")

    # Force in-process ebook_markdown_pipeline lookup to fail cleanly.
    monkeypatch.setenv("VKP_WORKSPACE_ROOT", str(tmp_path / "empty-ws"))
    monkeypatch.delenv("VKP_RAPIDOCR_DISABLE_WORKER", raising=False)

    def fake_worker(candidates):
        runner = {
            "name": "ebook_rapidocr",
            "provider": "rapidocr_gpu_worker",
            "available": True,
            "device": "cuda",
            "offline": True,
            "worker_python": "fake-rapidocr-python.exe",
        }
        items = [
            {
                **ob._candidate_result(c, executed=True, ok=True),
                "text": "核心开源工具 OpenChatCut",
                "source": str(c["image_path"]),
                "ocr_blocks": [{"text": "核心开源工具 OpenChatCut", "score": 0.98, "box": []}],
                "recognition_status": "text_available",
                "authoritative_observation": True,
                "ocr_confidence": {
                    "minimum_block_score": 0.8,
                    "low_confidence_block_count": 0,
                    "block_count": 1,
                    "semantics": "engine_score_not_calibrated_factual_accuracy",
                },
            }
            for c in candidates
        ]
        return runner, items

    monkeypatch.setattr(ob, "_run_rapidocr_worker_batch", fake_worker)
    candidate = {"index": 1, "start": 0.0, "end": 5.0, "image_path": str(img), "quality_issues": ["missing_ocr"]}
    runner, items = ob._run_rapidocr_candidates([candidate])
    assert runner["available"] is True
    assert runner["device"] == "cuda"
    assert len(items) == 1
    assert items[0]["ok"] is True
    assert "OpenChatCut" in items[0]["text"]


def test_scene_detection_delegates_to_worker_on_import_error(tmp_path: Path, monkeypatch) -> None:
    bundle = tmp_path / "webui-bundle"
    bundle.mkdir()
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"fake-video")
    (bundle / "manifest.json").write_text(json.dumps({"media_path": str(media)}), encoding="utf-8")

    def raise_import(_source):
        raise ImportError("No module named 'cv2'")

    def fake_worker(_media, **_kwargs):
        scenes = [
            {"index": 1, "start": 0.0, "end": 12.5, "start_time": "00:00:00", "end_time": "00:00:12"},
            {"index": 2, "start": 12.5, "end": 25.0, "start_time": "00:00:12", "end_time": "00:00:25"},
        ]
        points = [{"index": 1, "seconds": 12.5, "time": "00:00:12", "reason": "pyscenedetect_scene_boundary"}]
        return scenes, points, "fake-cv2-python.exe"

    monkeypatch.setattr(sda, "_load_pyscenedetect", raise_import)
    monkeypatch.setattr(sda, "_run_pyscenedetect_worker", fake_worker)

    res = sda.run_scene_detection(bundle, media_path=media, write=True)
    assert res["backend"] == "pyscenedetect"
    assert res["ok"] is True
    assert res["scene_count"] == 2
    assert res["boundary_count"] == 1
    assert res["worker_python"] == "fake-cv2-python.exe"
    assert (bundle / "exports" / "scene-detection.json").is_file()
    assert (bundle / "exports" / "scene-detection.md").is_file()
