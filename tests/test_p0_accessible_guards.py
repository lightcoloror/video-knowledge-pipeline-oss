from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from video_knowledge_pipeline.asr_vad_dialect_guard import run_asr_vad_dialect_guard
from video_knowledge_pipeline.final_grounded_summary import (
    audit_summary_for_injection_leak,
    build_grounded_evidence_packet,
    run_final_grounded_summary,
)
from video_knowledge_pipeline.funasr_python_runner import _attach_sensevoice_rich_tags
from video_knowledge_pipeline.p0_accessible_guards import (
    classify_ocr_block_bg_semantics,
    compute_static_chrome_noise_mask,
    detect_deliberate_mute_or_bleep_from_pcm,
    extract_sdh_audio_events,
    parse_sensevoice_rich_tags,
    polygon_to_axis_bbox,
)
from video_knowledge_pipeline.transcript_projection import project_transcript_cues
from video_knowledge_pipeline.visual_vlm_recovery import _build_visual_recovery_prompt, run_visual_vlm_recovery


def test_sensevoice_rich_tag_parsing_and_attachment() -> None:
    raw = "<|zh|><|ANGRY|><|BGM|><|Laughter|><|withitn|>千万不要这样做！"
    parsed = parse_sensevoice_rich_tags(raw)
    assert parsed["language"] == "zh"
    assert parsed["emotion"] == "angry"
    assert parsed["audio_events"] == ["BGM", "Laughter"]
    assert parsed["clean_text"] == "千万不要这样做！"

    records = [
        {
            "key": "k1",
            "text": "千万不要这样做！这是测试。",
            "sentence_info": [
                {"text": "千万不要这样做！", "start": 100.0, "end": 1800.0},
                {"text": "这是测试。", "start": 1900.0, "end": 2800.0},
            ],
        }
    ]
    _attach_sensevoice_rich_tags(records, [parsed])
    assert records[0]["sentence_info"][0]["emotion"] == "angry"
    assert records[0]["sentence_info"][0]["audio_events"] == ["BGM", "Laughter"]
    assert "emotion" not in records[0]["sentence_info"][1]

    sdh = extract_sdh_audio_events(
        [
            {"segment_index": 0, "start": 0.1, "end": 1.8, "text": "千万不要这样做！", "emotion": "angry", "audio_events": ["BGM"]},
            {"segment_index": 1, "start": 1.9, "end": 2.8, "text": "正常陈述。", "emotion": "neutral", "audio_events": []},
        ]
    )
    assert len(sdh) == 1
    assert sdh[0]["emotion"] == "angry"
    assert sdh[0]["audio_events"] == ["BGM"]


def test_deliberate_mute_and_bleep_detection_with_intro_silence_safety() -> None:
    sr = 16000
    t_total = 10.0
    n = int(t_total * sr)
    t = np.arange(n, dtype=np.float32) / sr

    # 1. Active speech (0-3s) -> 1.5s digital mute (3-4.5s) -> active speech (4.5-7s) -> 0.6s 1kHz bleep (7-7.6s) -> speech (7.6-10s)
    # Use multi-harmonic wave for speech-like regions so they don't match pure 1kHz bleep band
    speech = 0.25 * (np.sin(2 * np.pi * 220 * t) + 0.6 * np.sin(2 * np.pi * 440 * t) + 0.5 * np.sin(2 * np.pi * 1650 * t))
    pcm = speech.copy()
    pcm[int(3.0 * sr) : int(4.5 * sr)] = 0.0
    pcm[int(7.0 * sr) : int(7.6 * sr)] = 0.35 * np.sin(2 * np.pi * 1000.0 * t[int(7.0 * sr) : int(7.6 * sr)])

    anchors = detect_deliberate_mute_or_bleep_from_pcm(pcm, sample_rate=sr)
    assert len(anchors) == 2
    assert anchors[0]["kind"] == "deliberate_digital_mute"
    assert 2.9 <= anchors[0]["start"] <= 3.1
    assert 4.4 <= anchors[0]["end"] <= 4.6
    assert anchors[1]["kind"] == "censor_bleep_tone"
    assert 6.9 <= anchors[1]["start"] <= 7.1

    # 2. Leading 3s intro silence followed by speech must NOT produce a deliberate-mute false positive
    intro_silent = speech.copy()
    intro_silent[: int(3.0 * sr)] = 0.0
    assert detect_deliberate_mute_or_bleep_from_pcm(intro_silent, sample_rate=sr) == []


def test_static_chrome_noise_mask_filters_watermarks_and_sidebar_ads() -> None:
    rows = []
    for i in range(1, 7):
        rows.append(
            {
                "index": i,
                "ocr_backfilled_text": f"核心幻灯片第 {i} 页指标\n抖音号: 123456\n极速理财通 18.8%\n热搜榜 Top1",
                "ocr_block_candidates": {
                    "image_width": 1920,
                    "image_height": 1080,
                    "blocks": [
                        {"text": f"核心幻灯片第 {i} 页指标", "bbox": [120, 120, 900, 220]},
                        {"text": "抖音号: 123456", "bbox": [1600, 40, 1880, 90]},
                        {"text": "极速理财通 18.8%", "bbox": [1500, 300, 1880, 360]},
                    ],
                },
            }
        )
    mask = compute_static_chrome_noise_mask(rows, min_frames=4, persistence_threshold=0.60)
    assert mask["applied"] is True
    assert "抖音号: 123456" in mask["static_noise_texts"]
    assert "极速理财通 18.8%" in mask["static_noise_texts"]
    assert "核心幻灯片第 3 页指标" in mask["filtered_text_by_index"][3]
    assert "极速理财通 18.8%" not in mask["filtered_text_by_index"][3]


def test_diff_bg_classification_and_neutral_guard(tmp_path: Path) -> None:
    diff_img = tmp_path / "diff.png"
    im = Image.new("RGB", (600, 220), (30, 34, 42))
    draw = ImageDraw.Draw(im)
    draw.rectangle([20, 30, 560, 80], fill=(95, 28, 34))
    draw.rectangle([20, 110, 560, 160], fill=(26, 92, 46))
    im.save(diff_img)

    blocks = [
        {"text": "- REQUEST_TIMEOUT_SECONDS = 0", "bbox": [30, 35, 520, 75]},
        {"text": "+ REQUEST_TIMEOUT_SECONDS = 30", "bbox": [30, 115, 520, 155]},
    ]
    res = classify_ocr_block_bg_semantics(diff_img, blocks)
    assert res["diff_detected"] is True
    assert res["red_delete_lines"] == ["- REQUEST_TIMEOUT_SECONDS = 0"]
    assert res["green_add_lines"] == ["+ REQUEST_TIMEOUT_SECONDS = 30"]

    warm_img = tmp_path / "warm.png"
    Image.new("RGB", (400, 200), (210, 185, 165)).save(warm_img)
    neutral_res = classify_ocr_block_bg_semantics(
        warm_img,
        [{"text": "普通室内介绍字幕", "bbox": [40, 140, 320, 180]}],
    )
    assert neutral_res["diff_detected"] is False
    assert neutral_res["red_delete_lines"] == []


def test_polygon_to_axis_bbox_and_projection_mute_retention() -> None:
    bbox = polygon_to_axis_bbox([[10, 20], [110, 20], [110, 55], [10, 55]])
    assert bbox == [10.0, 20.0, 110.0, 55.0]

    cues = [
        {"start": 0.0, "end": 2.0, "text": "核验暗号是"},
        {"start": 2.0, "end": 3.5, "text": "[DELIBERATE_MUTE 00:02-00:04 (1.50s) | DO_NOT_INFER]"},
        {"start": 3.5, "end": 5.0, "text": "[音乐]"},
    ]
    projected, report = project_transcript_cues(cues, {}, projection="smart_summary")
    texts = [c.text for c in projected]
    assert any("[DELIBERATE_MUTE" in t for t in texts)
    assert "[音乐]" not in texts
    assert report["disposition_counts"]["review_gap"] >= 1


def test_end_to_end_packet_summary_multitrack_and_prompt_guards(tmp_path: Path) -> None:
    bundle = tmp_path / "webui-bundle"
    bundle.mkdir()
    img = bundle / "frame1.png"
    Image.new("RGB", (400, 200), (25, 28, 35)).save(img)

    (bundle / "manifest.json").write_text(json.dumps({"webpage_title": "Test Title"}), encoding="utf-8")
    timeline = [
        {
            "index": i,
            "start": float((i - 1) * 5),
            "end": float(i * 5),
            "visual_route": "document_visual" if i == 1 else "slide_text",
            "frame_paths": [str(img)],
            "ocr_backfilled_text": f"业务正文条目 {i} 详细阈值 99%\n固定角标Watermark",
        }
        for i in range(1, 6)
    ]
    (bundle / "timeline.json").write_text(json.dumps(timeline, ensure_ascii=False), encoding="utf-8")
    (bundle / "normalized-transcript.json").write_text(
        json.dumps(
            {
                "segments": [
                    {
                        "start": 1.0,
                        "end": 4.0,
                        "text": "请看这里。",
                        "emotion": "angry",
                        "audio_events": ["BGM"],
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    guard_res = run_asr_vad_dialect_guard(bundle, reuse_existing_vad=False, write=True)
    assert guard_res["summary"]["sdh_audio_event_count"] == 1

    # Inject a synthetic deliberate mute anchor to verify downstream packet + audit + WebVTT export
    guard_json = json.loads((bundle / "asr-vad-dialect-guard.json").read_text(encoding="utf-8"))
    guard_json["deliberate_mute_anchors"] = [
        {"anchor_id": "mute-01", "kind": "deliberate_digital_mute", "start": 5.0, "end": 6.5, "duration": 1.5, "marker": "[DELIBERATE_MUTE 00:05-00:06 (1.50s) | DO_NOT_INFER]"}
    ]
    (bundle / "asr-vad-dialect-guard.json").write_text(json.dumps(guard_json, ensure_ascii=False), encoding="utf-8")

    vis_res = run_visual_vlm_recovery(bundle, execute_vlm=False, write=True)
    assert vis_res["clusters"]
    assert "固定角标Watermark" in vis_res["clusters"][0]["static_noise_texts"]
    prompt = _build_visual_recovery_prompt(vis_res["clusters"][0])
    assert "Netflix AD" in prompt
    assert "固定角标Watermark" in prompt

    packet = build_grounded_evidence_packet(bundle)
    assert packet["sdh_audio_events"]
    assert packet["deliberate_mute_anchors"]
    assert "固定角标Watermark" in packet["static_chrome_noise_filtered"]
    assert all("固定角标Watermark" not in b["ocr_excerpt"] for b in packet["ocr_blocks"])
    assert "[情绪:angry]" not in packet["transcript_lines"][0]
    assert packet["sdh_audio_events"][0]["emotion"] == "angry"
    assert "[声音:BGM]" in packet["transcript_lines"][0]

    audit_ok = audit_summary_for_injection_leak("该段存在物理消音，数值无法确认。", packet)
    assert audit_ok["mute_anchor_audit"]["status"] == "acknowledged"
    audit_missing = audit_summary_for_injection_leak("暗号是 8848。", packet)
    assert audit_missing["mute_anchor_audit"]["status"] == "missing_mute_disclosure"

    summary_res = run_final_grounded_summary(bundle, execute_llm=False, write=True)
    assert summary_res["multitrack_accessible_timeline"]["ok"] is True
    vtt_path = bundle / "exports" / "multitrack-accessible-timeline.vtt"
    assert vtt_path.is_file()
    vtt_txt = vtt_path.read_text(encoding="utf-8")
    assert vtt_txt.startswith("WEBVTT")
    assert "[DIALOGUE]" in vtt_txt
    assert "[SDH_AUDIO]" in vtt_txt
    assert "[DELIBERATE_MUTE]" in vtt_txt
