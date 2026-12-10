from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from video_knowledge_pipeline.p0_accessible_guards import (
    build_multitrack_accessible_timeline,
    collapse_continuous_sdh_events,
    detect_deliberate_mute_or_bleep_from_pcm,
    extract_sdh_audio_events,
    filter_high_confidence_mute_anchors,
)


def test_case1_bell_overlap_preserves_negation_numbers_units(tmp_path: Path) -> None:
    """Case 1: Short bell overlapping dialogue with negation, numbers, and units preserves keywords & separates sound cue."""
    packet = {
        "transcript_cues": [
            {"start": 1.0, "end": 5.5, "text": "不要超过 30 分钟，告警阈值 18.5%，至少保留 2 份。", "speaker": "讲师"},
        ],
        "sdh_audio_events": extract_sdh_audio_events(
            [{"segment_index": 0, "start": 2.0, "end": 2.6, "audio_events": ["Bell"], "emotion": "neutral"}]
        ),
        "deliberate_mute_anchors": [],
        "transient_burst_alerts": [],
        "visual_vlm_recoveries": [],
        "deictic_motion_roi": [],
    }
    res = build_multitrack_accessible_timeline(tmp_path, packet, write=True)
    captions_txt = Path(res["track_files"]["captions_vtt"]).read_text(encoding="utf-8")
    sdh_txt = Path(res["track_files"]["sdh_vtt"]).read_text(encoding="utf-8")

    assert "不要超过 30 分钟" in captions_txt
    assert "18.5%" in captions_txt
    assert "[铃声]" in sdh_txt
    assert "[DIALOGUE]" not in sdh_txt


def test_case2_continuous_bgm_collapses_without_spam_and_splits_on_pause(tmp_path: Path) -> None:
    """Case 2: 8 BGM segments with a 5s gap collapse into 2 continuous BGM spans instead of 8 repeated cues."""
    raw_sdh = []
    # Block 1: 0s..12s continuous BGM across 4 short segments
    for i in range(4):
        raw_sdh.append({"start": float(i * 3), "end": float(i * 3 + 2.5), "audio_events": ["BGM"], "emotion": ""})
    # 5s gap (11.5s -> 16.5s) where music stops
    # Block 2: 16.5s..28s continuous BGM across 4 short segments
    for i in range(4):
        raw_sdh.append({"start": 16.5 + i * 3.0, "end": 19.0 + i * 3.0, "audio_events": ["BGM"], "emotion": ""})

    collapsed = collapse_continuous_sdh_events(raw_sdh, max_bgm_gap_sec=2.5)
    assert len(collapsed) == 2
    assert collapsed[0]["merged_segment_count"] == 4
    assert collapsed[1]["merged_segment_count"] == 4

    res = build_multitrack_accessible_timeline(
        tmp_path,
        {"transcript_cues": [], "sdh_audio_events": raw_sdh},
        write=True,
    )
    assert res["bgm_collapsed_count"] == 6
    sdh_txt = Path(res["track_files"]["sdh_vtt"]).read_text(encoding="utf-8")
    assert sdh_txt.count("背景音乐") == 2


def test_case3_speaker_uncertainty_and_no_raw_emotion_leak(tmp_path: Path) -> None:
    """Case 3: Unknown speaker stays neutral; raw unreviewed emotion stays in internal JSON only, not audience SDH."""
    sdh_events = extract_sdh_audio_events(
        [
            {"segment_index": 0, "start": 0.5, "end": 3.0, "text": "先确认一下。", "emotion": "angry", "audio_events": ["Cough"]},
        ]
    )
    assert sdh_events[0]["time_source"] == "transcript_segment"
    assert sdh_events[0]["review_status"] == "candidate"
    assert sdh_events[0]["audio_events_zh"] == ["咳嗽声"]

    res = build_multitrack_accessible_timeline(
        tmp_path,
        {
            "transcript_cues": [{"start": 0.5, "end": 3.0, "text": "先确认一下。"}],
            "sdh_audio_events": sdh_events,
        },
        write=True,
    )
    internal_json = json.loads(Path(res["json_path"]).read_text(encoding="utf-8"))
    assert any("情绪:angry" in c["text"] for c in internal_json["cues"])

    sdh_txt = Path(res["track_files"]["sdh_vtt"]).read_text(encoding="utf-8")
    assert "[咳嗽声]" in sdh_txt
    assert "angry" not in sdh_txt
    assert "情绪:" not in sdh_txt


def test_case4_bleep_vs_natural_pause_flood_zero_false_mutes() -> None:
    """Case 4: 12 natural inter-sentence digital pauses plus 1 censor bleep reclassifies pause flood away from mutes."""
    sr = 16000
    t_total = 32.0
    n = int(t_total * sr)
    t = np.arange(n, dtype=np.float32) / sr
    speech = 0.25 * (np.sin(2 * np.pi * 220 * t) + 0.6 * np.sin(2 * np.pi * 440 * t) + 0.5 * np.sin(2 * np.pi * 1650 * t))
    pcm = speech.copy()
    # Inject 10 natural 0.55s breath pauses across speech
    for k in range(10):
        s0 = 1.0 + k * 2.5
        pcm[int(s0 * sr) : int((s0 + 0.55) * sr)] = 0.0
    # Inject 1 real 0.6s 1kHz censor bleep at 28.0s
    pcm[int(28.0 * sr) : int(28.6 * sr)] = 0.35 * np.sin(2 * np.pi * 1000.0 * t[int(28.0 * sr) : int(28.6 * sr)])

    raw_anchors = detect_deliberate_mute_or_bleep_from_pcm(pcm, sample_rate=sr)
    assert raw_anchors[0]["time_source"] == "acoustic_window"
    assert raw_anchors[0]["intent_inferred"] is False

    filtered = filter_high_confidence_mute_anchors(raw_anchors, pause_flood_threshold=8)
    assert filtered["pause_flood_filtered"] is True
    assert filtered["raw_digital_count"] == 10
    assert len(filtered["natural_pause_candidates"]) == 10
    assert [a["kind"] for a in filtered["high_confidence_anchors"]] == ["censor_bleep_tone"]


def test_case5_split_vtt_tracks_and_accessible_transcript_contract(tmp_path: Path) -> None:
    """Case 5: Audience captions, SDH, descriptions VTTs, and accessible-transcript.md all preserve clean contracts."""
    packet = {
        "transcript_cues": [{"start": 0.0, "end": 4.0, "text": "查看右侧菜单设置。"}],
        "sdh_audio_events": [{"start": 0.0, "end": 4.0, "audio_events": ["BGM"], "emotion": ""}],
        "deliberate_mute_anchors": [],
        "transient_burst_alerts": [{"start_sec": 2.0, "end_sec": 3.5, "parsed": {"summary": "弹出 ALERT-CODE-7741"}}],
        "visual_vlm_recoveries": [{"start_sec": 0.0, "end_sec": 4.0, "parsed": {"summary": "选中 Apple ProRes 422 HQ"}}],
        "deictic_motion_roi": [{"start_sec": 1.0, "end_sec": 3.0, "parsed": {"summary": "手势指向左侧按钮未点击"}}],
    }
    res = build_multitrack_accessible_timeline(tmp_path, packet, write=True)
    files = res["track_files"]
    for key in ("captions_vtt", "sdh_vtt", "descriptions_vtt", "transcript_md"):
        assert Path(files[key]).is_file()

    captions = Path(files["captions_vtt"]).read_text(encoding="utf-8")
    desc = Path(files["descriptions_vtt"]).read_text(encoding="utf-8")
    md = Path(files["transcript_md"]).read_text(encoding="utf-8")

    assert captions.startswith("WEBVTT")
    assert "[DIALOGUE]" not in captions
    assert desc.startswith("WEBVTT")
    assert "ALERT-CODE-7741" in desc
    assert "Apple ProRes 422 HQ" in desc
    assert "[AD_DELTA]" not in desc
    assert "[机审候选·待人工核实]" in md
    assert "【画面描述】" in md and "【听觉/对白】" in md
