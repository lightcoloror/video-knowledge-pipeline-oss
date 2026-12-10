from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from video_knowledge_pipeline.deictic_motion_roi import (
    compute_motion_roi_from_frames,
    detect_deictic_windows,
    run_deictic_motion_roi,
)


def test_detect_deictic_windows_merges_ui_and_gesture_only() -> None:
    cues = [
        {"start": 10.0, "end": 18.0, "text": "第一页我们讲一下普通规则，报名费500元。"},
        {"start": 465.0, "end": 472.0, "text": "首先右上角这个千万不要勾"},
        {"start": 476.0, "end": 483.0, "text": "真正要选的是左下角这个把它勾上"},
        {"start": 490.0, "end": 498.0, "text": "下面右边这个数值改成60"},
        {"start": 550.0, "end": 558.0, "text": "看看能不能把这个手势给识别一下"},
        {"start": 566.0, "end": 575.0, "text": "这个数，减去这个数"},
    ]
    windows = detect_deictic_windows(cues, media_duration=580.0)
    assert len(windows) == 2
    assert windows[0]["start"] < 465.0 and windows[0]["end"] > 498.0
    assert "右上角" in windows[0]["triggers"]
    assert windows[1]["start"] < 550.0 and windows[1]["end"] > 575.0
    assert "手势" in windows[1]["triggers"]


def test_compute_motion_roi_locks_onto_compact_pip_corner(tmp_path: Path) -> None:
    frames: list[Path] = []
    timestamps: list[float] = []
    for i in range(6):
        img = Image.new("RGB", (1280, 720), (245, 245, 245))
        draw = ImageDraw.Draw(img)
        # Only draw motion inside top-right PiP box (960..1240, 40..280)
        draw.rectangle([960, 40, 1240, 280], fill=(30, 30, 40))
        if i in (2, 3):
            draw.ellipse([1040, 90, 1180, 240], fill=(220, 170, 140))
        elif i in (4, 5):
            draw.rectangle([1060, 100, 1130, 230], fill=(230, 180, 150))
        fp = tmp_path / f"f_{i:02d}.jpg"
        img.save(fp)
        frames.append(fp)
        timestamps.append(float(i))

    roi = compute_motion_roi_from_frames(frames, timestamps=timestamps, max_selected_frames=4)
    assert roi["crop_mode"] == "compact_motion_roi"
    x0, y0, x1, y1 = roi["roi_box"]
    assert x0 >= 750 and y1 <= 460
    assert roi["roi_area_ratio"] <= 0.35


def test_compute_motion_roi_uses_wide_context_for_fullscreen_motion(tmp_path: Path) -> None:
    frames: list[Path] = []
    timestamps: list[float] = []
    for i in range(5):
        img = Image.new("RGB", (1280, 720), (245, 245, 245))
        draw = ImageDraw.Draw(img)
        # Wide motion across top-left, center, and bottom-right
        offset = i * 220
        draw.rectangle([40 + offset, 40 + i * 120, 220 + offset, 200 + i * 120], fill=(20, 20, 20))
        fp = tmp_path / f"w_{i:02d}.jpg"
        img.save(fp)
        frames.append(fp)
        timestamps.append(float(i))

    roi = compute_motion_roi_from_frames(frames, timestamps=timestamps, max_selected_frames=4)
    assert roi["crop_mode"] == "wide_ui_context"
    assert roi["roi_area_ratio"] > 0.35


def test_remote_vlm_blocked_by_default(tmp_path: Path) -> None:
    (tmp_path / "timeline.json").write_text("[]", encoding="utf-8")
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="local-only safety boundary"):
        run_deictic_motion_roi(
            tmp_path,
            execute_vlm=True,
            provider_config={"provider": "openai", "base_url": "https://api.openai.com/v1", "model": "gpt-4o-mini"},
        )
