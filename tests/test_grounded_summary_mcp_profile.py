from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

from video_knowledge_pipeline.final_grounded_summary import HOST_AGENT_BATCH_INSTRUCTION, prepare_grounded_summary_handoff
from video_knowledge_pipeline.grounded_summary_mcp import (
    _pipeline_result,
    build_server,
    read_grounded_summary_packet,
    poll_local_pipeline_job,
    run_local_pipeline_for_host_agent,
    start_local_pipeline_job,
)


def _make_bundle(root: Path) -> Path:
    bundle = root / "webui-bundle"
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / "manifest.json").write_text(json.dumps({"webpage_title": "MCP Demo"}), encoding="utf-8")
    (bundle / "timeline.json").write_text(json.dumps([], ensure_ascii=False), encoding="utf-8")
    (bundle / "guarded-transcript.json").write_text(
        json.dumps({"segments": [{"start": 0.0, "end": 4.0, "text": "测试口播文本。"}]}, ensure_ascii=False),
        encoding="utf-8",
    )
    return bundle


def test_grounded_summary_mcp_exposes_job_and_summary_tools() -> None:
    server = build_server()
    tools = getattr(getattr(server, "_tool_manager", None), "_tools", {})
    assert sorted(tools.keys()) == [
        "vkp_poll_local_pipeline_status",
        "vkp_prepare_grounded_summary_handoff",
        "vkp_read_grounded_summary_packet",
        "vkp_run_local_pipeline",
        "vkp_start_local_pipeline",
        "vkp_submit_grounded_summary",
        "vkp_synthesize_grounded_summary_via_sampling",
    ]


def test_read_grounded_summary_packet_is_strictly_readonly_and_truncates(tmp_path: Path) -> None:
    bundle = _make_bundle(tmp_path)
    missing_res = read_grounded_summary_packet(str(bundle), max_chars=1200)
    assert missing_res["ok"] is False
    assert missing_res["status"] == "packet_missing"
    assert not (bundle / "exports").exists()

    prep = prepare_grounded_summary_handoff(bundle, write=True)
    res = read_grounded_summary_packet(str(bundle), max_chars=1200)
    assert res["ok"] is True
    assert res["handoff_id"] == prep["handoff_id"]
    assert res["expected_handoff_id"] == prep["handoff_id"]
    assert res["is_fresh"] is True
    assert res["status"] == "awaiting_host_agent"
    assert res["truncated"] is True
    assert len(res["packet_markdown"]) == 1200


def test_batch_protocol_in_discovery_prep_read_and_packet(tmp_path) -> None:
    bundle = _make_bundle(tmp_path)
    result = prepare_grounded_summary_handoff(bundle, write=True)
    packet = Path(result["evidence_packet_path"])
    before = packet.read_bytes()
    read = read_grounded_summary_packet(str(bundle))
    doc = Path(__file__).resolve().parents[1] / "AGENT_DISCOVERY.md"
    assert HOST_AGENT_BATCH_INSTRUCTION in doc.read_text(encoding="utf-8")
    assert HOST_AGENT_BATCH_INSTRUCTION in result["instructions"] == read["instructions"]
    assert HOST_AGENT_BATCH_INSTRUCTION.encode() in before
    assert packet.read_bytes() == before


def test_run_local_pipeline_for_host_agent_passes_summary_mode(tmp_path: Path, monkeypatch) -> None:
    media = tmp_path / "demo.mp4"
    media.write_bytes(b"mp4")
    out_dir = tmp_path / "out"
    bundle = out_dir / "webui-bundle"
    (bundle / "exports").mkdir(parents=True, exist_ok=True)
    (bundle / "exports" / "grounded-summary-handoff.json").write_text(
        json.dumps({"handoff_id": "abc123", "status": "awaiting_host_agent"}),
        encoding="utf-8",
    )
    fake_script = tmp_path / "run-vkp-full.ps1"
    fake_script.write_text("param()\n", encoding="utf-8")

    captured: dict[str, object] = {}

    def _fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    monkeypatch.setattr("video_knowledge_pipeline.grounded_summary_mcp.subprocess.run", _fake_run)
    res = run_local_pipeline_for_host_agent(
        str(media),
        output_dir=str(out_dir),
        summary_mode="host-agent",
        enable_ram_tagger=True,
        resource_mode="exclusive",
        language="en",
        script_path=fake_script,
    )
    assert res["ok"] is True
    assert res["handoff"]["handoff_id"] == "abc123"
    cmd_list = captured["cmd"]
    assert "-SummaryMode" in cmd_list
    assert "host-agent" in cmd_list
    assert "-EnableRamTagger" in cmd_list
    assert cmd_list[cmd_list.index("-ResourceMode") + 1] == res["resource_mode"] == "exclusive"
    assert cmd_list[cmd_list.index("-Language") + 1] == "en"
    assert res["resource_gate_blocked"] is False


def test_resource_gate_rejection_survives_combined_job_log(tmp_path) -> None:
    refusal = "resource_pressure_pause_required"
    for stdout, stderr, merged in (("", refusal, False), (refusal, "", True)):
        res = _pipeline_result(2, stdout, stderr, str(tmp_path), "host-agent", merged_output=merged)
        assert res["ok"] is False
        assert res["exit_code"] == 2
        assert res["resource_gate_blocked"] is True
        assert res["resource_mode"] == "persisted_default"


def test_background_pipeline_returns_and_polls_durable_job(tmp_path, monkeypatch) -> None:
    if os.name != "nt":
        import pytest
        pytest.skip("the native wrapper uses Windows PowerShell")
    media = tmp_path / "fixture.mp4"
    media.write_bytes(b"synthetic")
    job_root = tmp_path / "jobs"
    monkeypatch.setenv("VKP_LOCAL_PIPELINE_JOB_ROOT", str(job_root))
    script = tmp_path / "synthetic.ps1"
    script.write_text(
        'param($MediaPath, $OutputDir, $SummaryMode, $VlmModel)\n'
        '[IO.File]::WriteAllText($env:VKP_LOCAL_PIPELINE_PROGRESS, \'{"phase":"preprocess","stage":"fixture"}\')\n'
        'Start-Sleep -Milliseconds 1500\n'
        'Write-Output "fixture complete"\nexit 0\n',
        encoding="utf-8",
    )
    tick = time.monotonic()
    reply = start_local_pipeline_job(str(media), script_path=script)
    assert reply["status"] == "starting" and time.monotonic() - tick < 2
    assert reply["pid"] > 0 and reply["output_dir"]
    assert Path(reply["log_path"]).is_file()
    job_id = reply["job_id"]
    seen = False
    for _ in range(90):
        status = poll_local_pipeline_job(job_id)
        if status.get("progress", {}).get("stage") == "fixture":
            seen = True
        if status["status"] not in {"starting", "running"}:
            break
        time.sleep(0.1)
    assert seen and status["status"] == "completed", status
    assert status["exit_code"] == 0 and status["wrapper_pid"] > 0
    assert status["launcher_pid"] == reply["pid"] and status["worker_pid"] > 0
    assert "fixture complete" in Path(reply["log_path"]).read_text(encoding="utf-8")
    assert poll_local_pipeline_job(job_id)["exit_code"] == 0
