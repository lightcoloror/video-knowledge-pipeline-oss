# Universal 7-Capability Routing (Host-Agent-First + Single-Key Reuse)

`video_knowledge_pipeline.universal_gateway_bridge` provides an additive,
zero-breaking-change routing layer for VKP's 5 AI capabilities (`text`, `vision`,
`asr`, `ocr`, `embedding`) while keeping biometric voiceprint processing and
Layer 0 probing strictly local.

## Two Operating Modes

1. **Standalone (default, zero extra package required)**:
   - Uses built-in host presets: `antigravity`, `codex`, `claude_code`, `cursor`,
     `headless_online`, and `strict_local`.
   - Reads standard single-provider environment variables in memory only:
     `OPENAI_API_KEY`, `GEMINI_API_KEY`, `DASHSCOPE_API_KEY`, `GROQ_API_KEY`,
     `MISTRAL_API_KEY`, `DEEPSEEK_API_KEY`, `ASSEMBLYAI_API_KEY`,
     `SILICONFLOW_API_KEY`.
2. **Shared [`model-provider-gateway-oss`](https://github.com/lightcoloror/model-provider-gateway-oss) mode (optional, `ec75a103dd595b7e1584c2584a4b3067476bbf8f`)**:
   - When `model-provider-gateway` is installed, automatically delegates routing,
     system keyring reuse (`provider/<provider_id>`), `RC=11` (`AWAITING_HOST_AGENT`)
     pause-and-submit handoffs, Web console (`model-provider-gateway ui`), and
     cost-capped zero-retry HTTP execution to MPG.

## Host-Agent-First Defaults

| Host preset | Handled by calling AI Agent (`host_agent`) | Gap routed to `online_api` / `local` |
| --- | --- | --- |
| `antigravity` / `codex` / `claude_code` / `cursor` | `text`, `vision`, `ocr` | `asr`, `embedding` -> `online_api` |
| `headless_online` | None | All 5 capabilities -> `online_api` |
| `strict_local` | None | All 5 capabilities -> `local` |

## Privacy Defaults & Opt-In Override

- `biometric_data=True` and `privacy_tier="sensitive"` default to `local`
  (`biometric_must_remain_local` / `privacy_requires_local`).
- Pass `allow_cloud_override=True` (with `strict_local=False`) to explicitly opt
  in to cloud routing (`host_agent` or `online_api`). `strict_local=True` always
  forces `local`.
- Saving an API key never authorizes remote uploads; `online_api` execution via
  MPG requires explicit `authorized=True` and positive `max_cost_usd`.
- Secrets are never logged, echoed, or written to route receipts.
