# Video Knowledge Pipeline discovery

Install the package in an isolated environment and provide the public clone
as the portable command's explicit `--project-root`.

```sh
video-knowledge-portable --project-root . doctor
video-knowledge-portable --project-root . smoke --output-dir .local/synthetic-smoke
video-knowledge-portable --project-root . validate-smoke --run-root .local/synthetic-smoke
```

These entries use bundled synthetic records. Model runtimes, real media,
credentials, uploads and publication have separate configuration and consent.
The discovery manifest grants no execution authority. Shared external contract
bundles are optional for metadata discovery and must match their recorded hash
when explicitly supplied. Optional runtime support has independent readiness.

## Universal Host-Agent Grounded Summary Handoff & MCP Sampling

- **Design**: Decouples Track A's final text-summary synthesis from any single local model so calling AI agents can generate the grounded summary via CLI or MCP (`--summary-mode host-agent`), while enforcing deterministic VKP freshness (`handoff_id` SHA-256) and anti-injection / mute-anchor / numeric-grounding audits (`submit-grounded-summary`).
- **Privacy Default**: `local-llm` remains the default (`summary_mode="local-llm"`) for sensitive videos (zero external egress). `host-agent` is strictly opt-in for non-sensitive or session-authorized media.
- **Stable CLI**:
  - `run-local-full-pipeline` / `run-final-grounded-summary --summary-mode host-agent`: prepares `exports/grounded-summary-handoff-packet.md` + `exports/grounded-summary-handoff.json` (`status: awaiting_host_agent`) + split DHH WebVTT tracks.
  - `prepare-grounded-summary-handoff <bundle_dir>`
  - `submit-grounded-summary <bundle_dir> --input-md <path> --handoff-id <id> --agent-name <name> --model-id <model>`: fails closed (`exit 2`) on `blocked_stale_handoff`, `blocked_missing_handoff`, `validation_failed`, or `audit_failed` without overwriting canonical `final-grounded-summary.md`; writes provenance (`provider="host_agent"`, `agent_name`, `model`, `handoff_id`, `candidate_sha256`) on pass.
- **Local pipeline jobs**: Use `vkp_start_local_pipeline` and keep its job ID, PID, output directory and log (`vkp_poll_local_pipeline_status` polls until a terminal state). `vkp_run_local_pipeline` is a compatibility alias. Keep the stdio host open while the job runs; set `VKP_FULL_RUN_SCRIPT` if overriding the wrapper script path.
- **Host-Agent summary tools**: `grounded_summary_mcp.py` exposes `vkp_prepare_grounded_summary_handoff`, `vkp_read_grounded_summary_packet`, `vkp_submit_grounded_summary`, and `vkp_synthesize_grounded_summary_via_sampling`. `mcp_server.py` retains the full tool set.
- 多视频批次每轮只起草并提交 1 条视频的总结。确认本条通过后再处理下一条，全部完成后再写批次总账。

## Language-Routed ASR Options

- `run-local-full-pipeline` and `dual-asr-review` accept `--language`, `--secondary-language`, and `--secondary-preset`. With both language and preset on `auto`, dominant English tags from SenseVoice select local `faster-whisper`; mixed or untagged speech keeps automatic language detection. Explicit Qwen presets use the requested language.
