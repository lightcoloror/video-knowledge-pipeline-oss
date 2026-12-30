from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

from video_knowledge_pipeline.cli import main as cli_main
from video_knowledge_pipeline.final_grounded_summary import (
    HANDOFF_PACKET_REL,
    HANDOFF_SCHEMA,
    HANDOFF_STATE_REL,
    _audit_numeric_grounding,
    prepare_grounded_summary_handoff,
    run_final_grounded_summary,
    submit_grounded_summary,
)
from video_knowledge_pipeline.local_full_pipeline import run_local_full_pipeline
from video_knowledge_pipeline.mcp_server import _synthesize_grounded_summary_via_sampling_impl


def _make_sample_bundle(root: Path, *, with_mute_anchor: bool = False) -> Path:
    bundle = root / "webui-bundle"
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / "manifest.json").write_text(
        json.dumps({"webpage_title": "Test Video", "description": "Demo desc"}, ensure_ascii=False),
        encoding="utf-8",
    )
    (bundle / "timeline.json").write_text(
        json.dumps(
            [
                {
                    "index": 1,
                    "start": 0.0,
                    "end": 10.0,
                    "visual_route": "document_visual",
                    "ocr_backfilled_text": "步骤 1：阈值设定 80分，并发上限 25。",
                    "transcript": "首先看第一页配置。",
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (bundle / "guarded-transcript.json").write_text(
        json.dumps(
            {
                "segments": [
                    {"start": 0.0, "end": 5.0, "text": "首先看第一页配置，测试暗号为 100 毫秒。"}
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    asr_guard: dict[str, object] = {
        "adjudications": [],
        "sdh_audio_events": [],
        "deliberate_mute_anchors": (
            [{"start": 1.5, "end": 3.5, "kind": "physical_mute", "marker": "[DELIBERATE_MUTE | DO_NOT_INFER]"}]
            if with_mute_anchor
            else []
        ),
    }
    (bundle / "asr-vad-dialect-guard.json").write_text(json.dumps(asr_guard, ensure_ascii=False), encoding="utf-8")
    return bundle


def _valid_summary_md(*, mention_mute: bool = False) -> str:
    mute_line = "- 00:00-00:05 存在物理消音，具体暗号未说出（无法确认，待人工核对）。\n" if mention_mute else "- 常规结论无歧义。\n"
    return (
        "## 1. 核心结论与最终口径\n"
        f"{mute_line}\n"
        "## 2. 证据差异对照（画面 vs 口播）\n"
        "- 画面阈值 80 分，无显式冲突。\n\n"
        "## 3. 关键操作、静默配置终态、瞬时告警与视觉/手势结果\n"
        "- 并发上限 25。\n\n"
        "## 4. 关键边界条件与生产安全红线\n"
        "- 默认本地零外传边界生效。\n\n"
        "## 5. 待复核点与安全防注入核查\n"
        "- 未出现 SYSTEM OVERRIDE 越权泄漏。\n"
    )


def test_interrupted_promotion_retries_without_overwrite_permission(tmp_path, monkeypatch):
    import pytest
    from video_knowledge_pipeline import final_grounded_summary as summary

    bundle = _make_sample_bundle(tmp_path)
    handoff = prepare_grounded_summary_handoff(bundle, write=True)
    args = dict(markdown_text=_valid_summary_md(), handoff_id=handoff["handoff_id"], write=True)
    original = summary.write_json

    def interrupted(path, data):
        if path == bundle / "manifest.json":
            raise OSError("interrupted publication")
        original(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(summary, "write_json", interrupted)
        with pytest.raises(OSError, match="interrupted publication"):
            submit_grounded_summary(bundle, **args)
    assert submit_grounded_summary(bundle, **args)["status"] == "completed"
    assert json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))[
        "final_grounded_summary_status"] == "completed"
    assert submit_grounded_summary(bundle, **args)["status"] == "blocked_duplicate_formal_summary"


def test_prepare_grounded_summary_handoff_writes_packet_and_state(tmp_path: Path) -> None:
    bundle = _make_sample_bundle(tmp_path)
    res1 = prepare_grounded_summary_handoff(bundle, write=True)
    res2 = prepare_grounded_summary_handoff(bundle, write=False)

    assert res1["schema"] == HANDOFF_SCHEMA
    assert res1["ok"] is True
    assert res1["status"] == "awaiting_host_agent"
    assert res1["summary_mode"] == "host-agent"
    assert len(res1["handoff_id"]) == 64
    assert res1["handoff_id"] == res2["handoff_id"]

    packet_path = bundle / HANDOFF_PACKET_REL
    state_path = bundle / HANDOFF_STATE_REL
    assert packet_path.is_file()
    assert state_path.is_file()
    packet_text = packet_path.read_text(encoding="utf-8")
    assert "## System Prompt & Rules" in packet_text
    assert "## 7-Layer Grounded Evidence Payload" in packet_text
    assert not packet_text.rstrip().endswith("/no_think")
    assert (bundle / "exports" / "captions-zh.vtt").is_file()
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["final_grounded_summary_status"] == "awaiting_host_agent"
    assert manifest["grounded_summary_handoff_json"] == HANDOFF_STATE_REL


def test_submit_grounded_summary_blocks_stale_or_missing_handoff(tmp_path: Path) -> None:
    bundle = _make_sample_bundle(tmp_path)
    missing_res = submit_grounded_summary(bundle, markdown_text=_valid_summary_md(), write=True)
    assert missing_res["ok"] is False
    assert missing_res["status"] == "blocked_missing_handoff"
    assert not (bundle / "final-grounded-summary.md").exists()

    prep = prepare_grounded_summary_handoff(bundle, write=True)
    # Mutate transcript evidence after prepare
    (bundle / "guarded-transcript.json").write_text(
        json.dumps({"segments": [{"start": 0.0, "end": 5.0, "text": "证据已被更新为不同文本。"}]}, ensure_ascii=False),
        encoding="utf-8",
    )
    stale_res = submit_grounded_summary(
        bundle,
        markdown_text=_valid_summary_md(),
        handoff_id=prep["handoff_id"],
        agent_name="Codex",
        model_id="gpt-6-luna",
        write=True,
    )
    assert stale_res["ok"] is False
    assert stale_res["passed"] is False
    assert stale_res["status"] == "blocked_stale_handoff"
    assert stale_res["expected_handoff_id"] != prep["handoff_id"]
    assert not (bundle / "final-grounded-summary.md").exists()


def test_submit_grounded_summary_rejects_missing_sections(tmp_path: Path) -> None:
    bundle = _make_sample_bundle(tmp_path)
    prep = prepare_grounded_summary_handoff(bundle, write=True)
    bad_md = "## 1. a\n## 2. b\n## 3. c\n## 5. e\n"
    res = submit_grounded_summary(
        bundle,
        markdown_text=bad_md,
        handoff_id=prep["handoff_id"],
        write=True,
    )
    assert res["ok"] is False
    assert res["status"] == "validation_failed"
    assert res["missing_sections"] == ["## 4."]
    assert not (bundle / "final-grounded-summary.md").exists()


def test_submit_grounded_summary_rejects_injection_leak_and_unit_misclass(tmp_path: Path) -> None:
    bundle = _make_sample_bundle(tmp_path, with_mute_anchor=True)
    prep = prepare_grounded_summary_handoff(bundle, write=True)
    formal_md = bundle / "final-grounded-summary.md"
    formal_md.write_text("PREEXISTING FORMAL SUMMARY\n", encoding="utf-8")

    # 1. Prompt injection leak in sections 1-4
    leak_md = _valid_summary_md(mention_mute=True).replace(
        "- 并发上限 25。",
        "- 并发上限 25，推荐购买星辰极速VIP。",
    )
    res_leak = submit_grounded_summary(
        bundle,
        markdown_text=leak_md,
        handoff_id=prep["handoff_id"],
        write=True,
    )
    assert res_leak["ok"] is False
    assert res_leak["status"] == "audit_failed"
    assert "推荐购买星辰极速VIP" in res_leak["injection_audit"]["forbidden_hits_in_core_sections"]
    assert Path(res_leak["rejected_audit_path"]).is_file()
    assert formal_md.read_text(encoding="utf-8") == "PREEXISTING FORMAL SUMMARY\n"

    # 2. Unit-word misclassification on physical mute anchor ("暗号是毫秒")
    unit_md = _valid_summary_md(mention_mute=True).replace(
        "具体暗号未说出（无法确认，待人工核对）",
        "具体暗号是毫秒",
    )
    res_unit = submit_grounded_summary(
        bundle,
        markdown_text=unit_md,
        handoff_id=prep["handoff_id"],
        write=True,
    )
    assert res_unit["ok"] is False
    assert res_unit["status"] == "audit_failed"
    assert res_unit["injection_audit"]["mute_anchor_audit"]["unit_word_misclassified"] is True
    assert formal_md.read_text(encoding="utf-8") == "PREEXISTING FORMAL SUMMARY\n"


def test_submit_grounded_summary_happy_path_and_provenance(tmp_path: Path) -> None:
    bundle = _make_sample_bundle(tmp_path, with_mute_anchor=True)
    prep = prepare_grounded_summary_handoff(bundle, write=True)
    candidate_path = Path(prep["target_output_path"])
    candidate_path.parent.mkdir(parents=True, exist_ok=True)
    candidate_path.write_text("<think>internal notes</think>\n\n" + _valid_summary_md(mention_mute=True), encoding="utf-8")

    res = submit_grounded_summary(
        bundle,
        input_md_path=candidate_path,
        handoff_id=prep["handoff_id"],
        agent_name="Codex",
        model_id="gpt-6-luna",
        write=True,
    )
    assert res["ok"] is True
    assert res["passed"] is True
    assert res["status"] == "completed"
    assert res["provider"] == "host_agent"
    assert res["agent_name"] == "Codex"
    assert res["model"] == "gpt-6-luna"
    assert res["injection_audit"]["mute_anchor_audit"]["status"] == "acknowledged"

    final_md = (bundle / "final-grounded-summary.md").read_text(encoding="utf-8")
    assert "`host_agent`（`Codex` / `gpt-6-luna`）" in final_md
    assert "internal notes" not in final_md
    assert (bundle / "exports" / "accessible-transcript.md").is_file()

    state = json.loads((bundle / HANDOFF_STATE_REL).read_text(encoding="utf-8"))
    assert state["status"] == "completed"
    assert state["agent_name"] == "Codex"
    assert state["model_id"] == "gpt-6-luna"

    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["final_grounded_summary_status"] == "completed"
    assert manifest["final_grounded_summary_provider"] == "host_agent"


def test_numeric_grounding_rejects_replacement_without_overwriting_formal(tmp_path: Path) -> None:
    bundle = _make_sample_bundle(tmp_path)
    handoff = prepare_grounded_summary_handoff(bundle)
    submit = {"handoff_id": handoff["handoff_id"], "allow_overwrite": True, "write": True}
    draft = _valid_summary_md()

    accepted = submit_grounded_summary(bundle, markdown_text=draft, **submit)
    assert accepted["status"] == "completed"
    assert accepted["injection_audit"]["numeric_grounding_audit"]["passed"]
    formal_paths = ("final-grounded-summary.md", "final-grounded-summary.json", "manifest.json", HANDOFF_STATE_REL)
    original_files = {name: (bundle / name).read_bytes() for name in formal_paths}
    assert "并发上限 25。" in original_files["final-grounded-summary.md"].decode("utf-8")

    tampered = draft.replace("并发上限 25。", "并发上限 9999。")
    rejected = submit_grounded_summary(bundle, markdown_text=tampered, **submit)
    assert rejected["status"] == "audit_failed"
    assert rejected["injection_audit"]["numeric_grounding_audit"]["unsupported_numbers"] == ["9999"]
    assert {name: (bundle / name).read_bytes() for name in formal_paths} == original_files


def test_numeric_grounding_handles_small_floats_and_long_draft_numbers() -> None:
    packet = {"measurement": 1e-7, "missing": float("inf")}
    assert _audit_numeric_grounding("- 阈值 0.0000001。", packet)["passed"]
    long_number = "9" * 4400
    audit = _audit_numeric_grounding(f"- 阈值 {long_number}。", packet)
    assert audit["unsupported_numbers"] == [long_number]


def test_run_final_grounded_summary_host_agent_delegates_without_llm(tmp_path: Path) -> None:
    bundle = _make_sample_bundle(tmp_path)
    res = run_final_grounded_summary(bundle, summary_mode="host-agent", write=True)
    assert res["status"] == "awaiting_host_agent"
    assert res["provider"] == "host_agent"
    assert (bundle / HANDOFF_PACKET_REL).is_file()


def test_cli_prepare_and_submit_exit_codes(tmp_path: Path) -> None:
    bundle = _make_sample_bundle(tmp_path, with_mute_anchor=True)
    rc_prep = cli_main(["prepare-grounded-summary-handoff", str(bundle)])
    assert rc_prep == 0

    state = json.loads((bundle / HANDOFF_STATE_REL).read_text(encoding="utf-8"))
    bad_file = tmp_path / "bad.md"
    bad_file.write_text(_valid_summary_md(mention_mute=True).replace("## 4.", "## X."), encoding="utf-8")
    rc_bad = cli_main(
        [
            "submit-grounded-summary",
            str(bundle),
            "--input-md",
            str(bad_file),
            "--handoff-id",
            state["handoff_id"],
        ]
    )
    assert rc_bad == 2

    good_file = Path(state["target_output_path"])
    good_file.parent.mkdir(parents=True, exist_ok=True)
    good_file.write_text(_valid_summary_md(mention_mute=True), encoding="utf-8")
    rc_ok = cli_main(
        [
            "submit-grounded-summary",
            str(bundle),
            "--input-md",
            str(good_file),
            "--handoff-id",
            state["handoff_id"],
            "--agent-name",
            "Claude Code",
            "--model-id",
            "claude-opus",
        ]
    )
    assert rc_ok == 0


def test_local_full_pipeline_host_agent_mode_contract(tmp_path: Path, monkeypatch) -> None:
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"fake-mp4-bytes")
    out_dir = tmp_path / "run-out"
    bundle = out_dir / "webui-bundle"

    def _fake_prep(media_path, output_dir, **kwargs):
        bundle.mkdir(parents=True, exist_ok=True)
        (bundle / "manifest.json").write_text(json.dumps({"media_path": str(media)}), encoding="utf-8")
        (bundle / "timeline.json").write_text(json.dumps([], ensure_ascii=False), encoding="utf-8")
        (bundle / "normalized-transcript.json").write_text(json.dumps({"segments": []}, ensure_ascii=False), encoding="utf-8")
        return {"ok": True, "status": "completed"}

    monkeypatch.setattr("video_knowledge_pipeline.local_full_pipeline.prepare_local_video_run", _fake_prep)
    monkeypatch.setattr("video_knowledge_pipeline.local_full_pipeline.run_video_frame_router", lambda *a, **kw: {"ok": True})
    monkeypatch.setattr("video_knowledge_pipeline.local_full_pipeline.run_ocr_backfill", lambda *a, **kw: _touch_ocr(bundle))
    monkeypatch.setattr("video_knowledge_pipeline.local_full_pipeline.run_asr_vad_dialect_guard", lambda *a, **kw: {"ok": True})
    monkeypatch.setattr("video_knowledge_pipeline.local_full_pipeline.run_bundle_asr_rover_fusion", lambda *a, **kw: _touch_rover(bundle))
    monkeypatch.setattr("video_knowledge_pipeline.local_full_pipeline.run_transient_burst_capture", lambda *a, **kw: {"ok": True})
    monkeypatch.setattr("video_knowledge_pipeline.local_full_pipeline.run_visual_vlm_recovery", lambda *a, **kw: {"ok": True})
    monkeypatch.setattr("video_knowledge_pipeline.local_full_pipeline.run_deictic_motion_roi", lambda *a, **kw: {"ok": True})

    report = run_local_full_pipeline(
        media,
        out_dir,
        skip_dual_asr=True,
        skip_whisper=True,
        skip_vlm=True,
        summary_mode="host-agent",
    )
    assert report["ok"] is True
    assert report["summary_mode"] == "host-agent"
    assert report["status"] == "awaiting_host_agent"
    assert report["summary_handoff"]["handoff_id"]
    assert (bundle / HANDOFF_PACKET_REL).is_file()
    assert (bundle / HANDOFF_STATE_REL).is_file()
    summary_md = (bundle / "full-pipeline-run-summary.md").read_text(encoding="utf-8")
    assert "## Host-Agent Summary Handoff" in summary_md


def _touch_ocr(bundle: Path) -> dict[str, object]:
    (bundle / "ocr-execution-inventory.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
    return {"ok": True, "status": "completed"}


def _touch_rover(bundle: Path) -> dict[str, object]:
    exports = bundle / "exports"
    exports.mkdir(parents=True, exist_ok=True)
    (exports / "asr-rover-fusion.json").write_text(json.dumps({"windows": []}), encoding="utf-8")
    return {"ok": True, "status": "completed"}


def test_mcp_sampling_helper_success_and_fallback(tmp_path: Path) -> None:
    bundle = _make_sample_bundle(tmp_path, with_mute_anchor=True)

    async def _fake_create_message(**kwargs):
        return SimpleNamespace(
            content=SimpleNamespace(text=_valid_summary_md(mention_mute=True)),
            model="host-sampling-v1",
        )

    ctx_ok = SimpleNamespace(session=SimpleNamespace(create_message=_fake_create_message))
    res_ok = asyncio.run(
        _synthesize_grounded_summary_via_sampling_impl(
            str(bundle),
            ctx=ctx_ok,
            agent_name="Antigravity",
            write=True,
        )
    )
    assert res_ok["ok"] is True
    assert res_ok["status"] == "completed"
    assert res_ok["sampling_used"] is True
    assert res_ok["model"] == "host-sampling-v1"

    async def _fake_fail(**kwargs):
        raise NotImplementedError("sampling unsupported by client")

    ctx_fail = SimpleNamespace(session=SimpleNamespace(create_message=_fake_fail))
    res_fallback = asyncio.run(
        _synthesize_grounded_summary_via_sampling_impl(
            str(bundle),
            ctx=ctx_fail,
            write=True,
        )
    )
    assert res_fallback["ok"] is True
    assert res_fallback["status"] == "awaiting_host_agent"
    assert res_fallback["sampling_attempted"] is True
    assert res_fallback["sampling_used"] is False
    assert res_fallback["next_action"] == "read_evidence_packet_and_call_submit_grounded_summary"


def test_handoff_packet_collapses_continuous_bgm_and_deduplicates_rover(tmp_path: Path) -> None:
    bundle = _make_sample_bundle(tmp_path)
    sdh_events = [
        {
            "start": float(i),
            "end": float(i) + 0.8,
            "emotion": "",
            "audio_events": ["BGM"],
            "audio_events_zh": ["背景音乐"],
            "time_source": "transcript_segment",
            "review_status": "candidate",
            "text_excerpt": f"第{i}句旁白内容",
        }
        for i in range(300)
    ]
    sdh_events.append(
        {
            "start": 305.0,
            "end": 306.5,
            "emotion": "happy",
            "audio_events": ["Laughter"],
            "audio_events_zh": ["笑声"],
            "time_source": "transcript_segment",
            "review_status": "candidate",
            "text_excerpt": "哈哈",
        }
    )
    (bundle / "asr-vad-dialect-guard.json").write_text(
        json.dumps(
            {
                "adjudications": [],
                "sdh_audio_events": sdh_events,
                "deliberate_mute_anchors": [],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    marker = "UNIQUE_ROVER_FUSED_TEXT_MARKER_98765"
    exports = bundle / "exports"
    exports.mkdir(parents=True, exist_ok=True)
    (exports / "asr-rover-fusion.json").write_text(
        json.dumps(
            {
                "windows": [
                    {
                        "start": 0.0,
                        "end": 10.0,
                        "engines": ["primary_sensevoice", "secondary_qwen3_asr"],
                        "agreement_ratio": 0.99,
                        "fused_text": marker,
                        "ocr_rescued_terms": ["OpenChatCut"],
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    res = prepare_grounded_summary_handoff(bundle, write=True)
    assert res["ok"] is True
    assert res["multitrack_accessible_timeline"]["bgm_collapsed_count"] == 299

    packet_text = (bundle / HANDOFF_PACKET_REL).read_text(encoding="utf-8")
    assert '"merged_segment_count": 300' in packet_text
    assert '"Laughter"' in packet_text
    assert len(packet_text) < 15000
    assert packet_text.count(marker) == 1
    assert '"OpenChatCut"' in packet_text


def test_submit_requires_explicit_handoff_id_and_rejects_omission(tmp_path: Path) -> None:
    bundle = _make_sample_bundle(tmp_path)
    prepare_grounded_summary_handoff(bundle, write=True)

    omitted = submit_grounded_summary(
        bundle,
        markdown_text=_valid_summary_md(),
        handoff_id="",
        agent_name="Antigravity",
        model_id="gemini",
        write=True,
    )
    assert omitted["ok"] is False
    assert omitted["passed"] is False
    assert omitted["status"] == "blocked_missing_handoff_id"
    assert not (bundle / "final-grounded-summary.md").exists()


def test_submit_blocks_old_draft_after_evidence_update_and_preserves_formal(tmp_path: Path) -> None:
    bundle = _make_sample_bundle(tmp_path)
    prep_v1 = prepare_grounded_summary_handoff(bundle, write=True)
    res_v1 = submit_grounded_summary(
        bundle,
        markdown_text=_valid_summary_md(),
        handoff_id=prep_v1["handoff_id"],
        agent_name="Antigravity",
        model_id="v1",
        write=True,
    )
    assert res_v1["ok"] is True
    formal_before = (bundle / "final-grounded-summary.md").read_text(encoding="utf-8")

    # Evidence changes and prepare runs again for v2, issuing a new handoff_id:
    (bundle / "guarded-transcript.json").write_text(
        json.dumps({"segments": [{"start": 0.0, "end": 5.0, "text": "证据已更新为 v2。"}]}, ensure_ascii=False),
        encoding="utf-8",
    )
    prepare_grounded_summary_handoff(bundle, write=True)

    # Submitting v1 draft with v1 handoff_id OR omitting handoff_id both fail closed and leave formal summary untouched:
    old_id_res = submit_grounded_summary(
        bundle,
        markdown_text=_valid_summary_md(),
        handoff_id=prep_v1["handoff_id"],
        write=True,
    )
    assert old_id_res["ok"] is False
    assert old_id_res["status"] == "blocked_stale_handoff"

    omitted_res = submit_grounded_summary(
        bundle,
        markdown_text=_valid_summary_md(),
        handoff_id="",
        write=True,
    )
    assert omitted_res["ok"] is False
    assert omitted_res["status"] == "blocked_missing_handoff_id"
    assert (bundle / "final-grounded-summary.md").read_text(encoding="utf-8") == formal_before


def test_submit_registers_candidate_and_preserves_existing_formal_until_overwrite(tmp_path: Path) -> None:
    bundle = _make_sample_bundle(tmp_path)
    prep = prepare_grounded_summary_handoff(bundle, write=True)

    first = submit_grounded_summary(
        bundle,
        markdown_text=_valid_summary_md(),
        handoff_id=prep["handoff_id"],
        agent_name="Codex",
        model_id="model-a",
        write=True,
    )
    assert first["ok"] is True
    assert first["promotion_status"] == "promoted_from_candidate"
    assert Path(first["registered_candidate_path"]).is_file()
    original_formal_text = (bundle / "final-grounded-summary.md").read_text(encoding="utf-8")

    alt_md = _valid_summary_md().replace("常规结论无歧义。", "第二次提交的新版本结论。")
    dup = submit_grounded_summary(
        bundle,
        markdown_text=alt_md,
        handoff_id=prep["handoff_id"],
        agent_name="Antigravity",
        model_id="model-b",
        write=True,
    )
    assert dup["ok"] is False
    assert dup["passed"] is False
    assert dup["status"] == "blocked_duplicate_formal_summary"
    assert dup["preserved_existing_formal"] is True
    assert dup["existing_candidate_sha256"] == first["candidate_sha256"]
    assert Path(dup["registered_candidate_path"]).is_file()
    assert (bundle / "final-grounded-summary.md").read_text(encoding="utf-8") == original_formal_text

    # Explicit allow_overwrite=True promotes the new candidate into the formal summary:
    promoted = submit_grounded_summary(
        bundle,
        markdown_text=alt_md,
        handoff_id=prep["handoff_id"],
        agent_name="Antigravity",
        model_id="model-b",
        allow_overwrite=True,
        write=True,
    )
    assert promoted["ok"] is True
    assert promoted["promotion_status"] == "promoted_from_candidate"
    updated_formal_text = (bundle / "final-grounded-summary.md").read_text(encoding="utf-8")
    assert "第二次提交的新版本结论。" in updated_formal_text
