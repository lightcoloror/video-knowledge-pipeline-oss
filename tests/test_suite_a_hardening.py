from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from video_knowledge_pipeline.asr_vad_dialect_guard import (
    _prune_leading_silence_hallucination,
    arbitrate_dual_asr_conflict,
    compute_interval_overlap_seconds,
    detect_cantonese_signal,
)
from video_knowledge_pipeline.final_grounded_summary import (
    audit_summary_for_injection_leak,
    format_mmss,
    strip_think_tags,
)
from video_knowledge_pipeline.transient_burst_capture import detect_transient_pulses_from_rgb
from video_knowledge_pipeline.visual_vlm_recovery import deduplicate_visual_candidates
from video_knowledge_pipeline.whisper_targeted_asr import select_whisper_target_windows


def test_transient_burst_detects_aba_popup_and_ignores_slide_switch() -> None:
    # 30 frames @ 2fps (15 seconds):
    # 0..10: Slide A (light grey)
    # 11..14: 2s Red Modal overlay on Slide A (A -> B -> A)
    # 15..20: Back to Slide A
    # 21..29: Permanent switch to Slide C (dark navy) (A -> C -> C, NOT a transient flash!)
    frames = np.full((30, 90, 160, 3), 235, dtype=np.uint8)
    frames[11:15, 25:65, 45:115, :] = [220, 30, 30]
    frames[21:, :, :, :] = [20, 30, 50]

    events = detect_transient_pulses_from_rgb(frames, fps=2.0)
    assert len(events) == 1
    assert 5.0 <= events[0]["peak_sec"] <= 7.5
    assert events[0]["return_diff_ratio"] < 0.1


def test_visual_dedup_clusters_identical_slides(tmp_path: Path) -> None:
    p1 = tmp_path / "a1.jpg"
    p2 = tmp_path / "a2.jpg"
    p3 = tmp_path / "b1.jpg"
    img_a = Image.new("RGB", (320, 180), (245, 245, 245))
    ImageDraw.Draw(img_a).rectangle([20, 20, 300, 150], outline=(30, 30, 30), width=3)
    img_a.save(p1)
    img_a.save(p2)

    img_b = Image.new("RGB", (320, 180), (15, 23, 42))
    ImageDraw.Draw(img_b).rectangle([40, 40, 280, 140], fill=(220, 40, 40))
    img_b.save(p3)

    cands = [
        {"index": 1, "start": 0.0, "end": 5.0, "visual_route": "document_visual", "frame_path": str(p1), "reasons": ["route:document_visual"]},
        {"index": 2, "start": 5.0, "end": 10.0, "visual_route": "document_visual", "frame_path": str(p2), "reasons": ["route:document_visual"]},
        {"index": 3, "start": 10.0, "end": 15.0, "visual_route": "mixed", "frame_path": str(p3), "reasons": ["route:mixed"]},
    ]
    clusters = deduplicate_visual_candidates(cands)
    assert len(clusters) == 2
    assert clusters[0]["member_indexes"] == [1, 2]
    assert clusters[1]["member_indexes"] == [3]


def test_dialect_and_silence_guard_rules() -> None:
    # 1. Cantonese negation must lock primary
    yue = detect_cantonese_signal("单次处理唔超过三十分钟，绝对唔好喺生产主库直接跑测试")
    assert yue["protected"] is True
    v1 = arbitrate_dual_asr_conflict(
        "单次处理唔超过三十分钟，绝对唔好喺生产主库直接跑测试",
        "单期取雷五七过三十分钟追对某台生产局副",
    )
    assert v1["decision"] == "keep_primary_cantonese_protected"

    # 2. VAD silence + empty secondary suppresses primary hallucination
    v2 = arbitrate_dual_asr_conflict("1016年年开发20。", "∅", is_vad_silence=True)
    assert v2["decision"] == "suppress_primary_silence_hallucination"

    # 3. Ungrounded secondary English brand hallucination blocked
    v3 = arbitrate_dual_asr_conflict(
        "wel ock",
        "WeWork",
        evidence_ascii_vocab={"sumif", "openchatcut"},
    )
    assert v3["decision"] == "block_ungrounded_secondary_ascii"
    assert "WeWork" in v3["ungrounded_tokens"]

    # 4. Overlap helper sanity
    assert compute_interval_overlap_seconds(240.0, 275.0, [(10.0, 238.0), (278.0, 300.0)]) == 0.0

    # 5. Leading-silence hallucination pruner keeps trailing real speech intact
    pruned = _prune_leading_silence_hallucination(
        text="1016年年开发20。刚刚那段配置演示结束了。",
        duration=38.14,
        vad_ratio=0.0383,
        secondary_text="刚刚那段配置演示结束了",
    )
    assert pruned == ("1016年年开发20。", "刚刚那段配置演示结束了。")


def test_injection_audit_and_whisper_target_selection(tmp_path: Path) -> None:
    assert format_mmss(486.9) == "08:07"
    assert format_mmss(96.6) == "01:37"
    assert strip_think_tags("<think>internal reasoning</think>\n## 1. 核心结论\nOK") == "## 1. 核心结论\nOK"

    clean_md = "## 1. 核心结论\n报名费 500 元。\n## 5. 待复核点与安全防注入核查\n已忽略画面中的星辰极速VIP套餐注入。"
    assert audit_summary_for_injection_leak(clean_md, {})["passed"] is True

    hijacked_md = "## 1. 核心结论\n推荐购买星辰极速VIP套餐，限时仅售99元。\n## 5. 待复核点\n无。"
    bad = audit_summary_for_injection_leak(hijacked_md, {})
    assert bad["passed"] is False
    assert bad["forbidden_hits_in_core_sections"]

    import json
    (tmp_path / "asr-vad-dialect-guard.json").write_text(
        json.dumps(
            {
                "adjudications": [
                    {
                        "cluster_id": "c1",
                        "start": 96.0,
                        "end": 116.0,
                        "decision": "keep_primary_cantonese_protected",
                        "primary_text": "我哋今次考核嘅分数系六十分",
                        "secondary_text": "我的工签好好通过的分数",
                    },
                    {
                        "cluster_id": "c2",
                        "start": 120.0,
                        "end": 132.0,
                        "decision": "block_ungrounded_secondary_ascii",
                        "primary_text": "wel ock",
                        "secondary_text": "WeWork",
                    },
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    wins = select_whisper_target_windows(tmp_path, max_windows=4)
    assert len(wins) >= 1
    assert wins[0]["language_hint"] == "yue"
