from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

from video_knowledge_pipeline.final_grounded_summary import (
    resolve_grounded_summary_route,
)
from video_knowledge_pipeline.universal_gateway_bridge import (
    EXIT_AWAITING_HOST_AGENT,
    execute_vkp_capability,
    resolve_gateway_provider_credentials,
    resolve_standalone_vkp_route,
    resolve_vkp_capability_route,
    vkp_universal_routing_status,
)

PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def test_standalone_routing_and_redlines(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("ASSEMBLYAI_API_KEY", raising=False)
    monkeypatch.delenv("SILICONFLOW_API_KEY", raising=False)

    ag = resolve_standalone_vkp_route("grounded_summary", host_runtime="antigravity")
    assert ag["mode"] == "host_agent"
    assert ag["exit_code"] == EXIT_AWAITING_HOST_AGENT

    asr_missing = resolve_standalone_vkp_route("cloud_asr", host_runtime="codex")
    assert asr_missing["mode"] == "online_api"
    assert asr_missing["status"] == "needs_configuration"

    monkeypatch.setenv("ASSEMBLYAI_API_KEY", "synthetic-aai-env")
    asr_ready = resolve_standalone_vkp_route("cloud_asr", host_runtime="codex")
    assert asr_ready["status"] == "ready"
    assert "assemblyai" in asr_ready["available_env_providers"]
    creds = resolve_gateway_provider_credentials()
    assert creds["assemblyai"] == "synthetic-aai-env"

    bio = resolve_standalone_vkp_route(
        "embedding", host_runtime="headless_online", biometric_data=True
    )
    assert bio["mode"] == "local"
    assert bio["reason"] == "biometric_must_remain_local"

    sens = resolve_standalone_vkp_route(
        "online_ocr", host_runtime="antigravity", privacy_tier="sensitive"
    )
    assert sens["mode"] == "local"
    assert sens["allowed_remote"] is False

    status = vkp_universal_routing_status(host_runtime="antigravity")
    assert set(status["capabilities"]) == {"text", "vision", "asr", "ocr", "embedding"}
    assert status["locked_local_redlines"]["biometric_voiceprint"] == "locked_local"
    assert status["default_local_policies"]["cloud_override_opt_in"] is True

    bio_override = resolve_standalone_vkp_route(
        "embedding",
        host_runtime="headless_online",
        biometric_data=True,
        allow_cloud_override=True,
    )
    assert bio_override["mode"] == "online_api"

    sens_override = resolve_standalone_vkp_route(
        "online_ocr",
        host_runtime="antigravity",
        privacy_tier="sensitive",
        allow_cloud_override=True,
    )
    assert sens_override["mode"] == "host_agent"

    strict_wins = resolve_standalone_vkp_route(
        "online_ocr",
        host_runtime="antigravity",
        privacy_tier="sensitive",
        strict_local=True,
        allow_cloud_override=True,
    )
    assert strict_wins["mode"] == "local"


def test_mpg_backed_all_five_capabilities_loopback(tmp_path: Path) -> None:
    pytest.importorskip("model_provider_gateway")
    from model_provider_gateway.capability_router import CapabilityRoutingStore
    from model_provider_gateway.mock_server import _minimal_wav_bytes, mock_server
    from model_provider_gateway.universal_catalog import (
        UniversalOnboardingService,
        UniversalProfileStore,
    )

    class _MemorySecrets:
        def __init__(self) -> None:
            self.values: dict[str, str] = {}

        def get(self, name: str) -> str | None:
            return self.values.get(name)

        def set(self, name: str, value: str) -> None:
            self.values[name] = value

    secrets = _MemorySecrets()
    r_store = CapabilityRoutingStore(tmp_path)
    svc = UniversalOnboardingService(UniversalProfileStore(tmp_path), secrets)
    svc.onboard_provider("assemblyai", api_key="synthetic-aai-mpg")
    creds = resolve_gateway_provider_credentials(state_dir=tmp_path, secret_store=secrets)
    assert creds["assemblyai"] == "synthetic-aai-mpg"

    cases = (
        ("grounded_summary", "text", "openai", "openai-gpt-5-6-luna", "text"),
        ("semantic_frame", "vision", "openai", "openai-gpt-5-6-luna", "image"),
        ("cloud_asr", "asr", "assemblyai", "assemblyai-universal-2", "audio"),
        ("online_ocr", "ocr", "mistral", "mistral-ocr-4-0", "image"),
        ("vlog_embedding", "embedding", "siliconflow", "siliconflow-bge-m3", "text"),
    )
    for task, cap, provider_id, preset_id, kind in cases:
        svc.onboard_provider(provider_id, preset_id=preset_id, api_key="synthetic-never-leak")
        r_store.bind_slot(
            cap,
            mode="online_api",
            provider_id=provider_id,
            preset_id=preset_id,
            max_cost_usd_per_call=1.0,
            daily_budget_usd=5.0,
        )
        if kind == "image":
            art = tmp_path / f"{cap}.png"
            art.write_bytes(PNG_1X1)
        elif kind == "audio":
            art = tmp_path / f"{cap}.wav"
            art.write_bytes(_minimal_wav_bytes())
        else:
            art = tmp_path / f"{cap}.txt"
            art.write_text("synthetic oss payload", encoding="utf-8")

        with mock_server() as base_url:
            res = execute_vkp_capability(
                task,
                prompt_text="Run synthetic OSS check.",
                artifact_paths=[art],
                output_dir=tmp_path / f"out-{cap}",
                state_dir=tmp_path,
                host_runtime="headless_online",
                authorized=True,
                max_cost_usd=0.2,
                secret_store=secrets,
                base_url_override=base_url,
            )
        assert res["ok"] is True
        assert res["status"] == "completed"
        assert "synthetic-never-leak" not in json.dumps(res)

    assert (
        resolve_grounded_summary_route(
            state_dir=tmp_path, host_runtime="antigravity", secret_store=secrets
        )["mode"]
        == "host_agent"
    )
    assert (
        resolve_vkp_capability_route(
            "embedding", state_dir=tmp_path, biometric_data=True, secret_store=secrets
        )["reason"]
        == "biometric_must_remain_local"
    )
