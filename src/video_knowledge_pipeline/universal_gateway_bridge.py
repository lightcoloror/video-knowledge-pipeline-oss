"""Sanitized universal 7-capability host-agent-first gateway bridge for VKP.

Works in two modes without modifying existing VKP contracts:
  1. MPG-backed mode: when `model-provider-gateway` is installed, routes through
     the shared 7-capability router, keyring key reuse, and `RC=11` handoff protocol.
  2. Standalone mode: when `model-provider-gateway` is absent, resolves the same
     6 host presets (`antigravity`, `codex`, `claude_code`, `cursor`,
     `headless_online`, `strict_local`) against standard provider environment vars.

Privacy redlines enforced in BOTH modes:
  - Biometric data (e.g. CAM++ voiceprint embeddings) MUST remain local.
  - `privacy_tier="sensitive"` and `biometric_data=True` default to local; pass `allow_cloud_override=True` (with `strict_local=False`) to opt in to cloud routing. `strict_local=True` always forces local.
  - Secret values are read in memory only and never printed, logged, or serialized.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from importlib import import_module
from pathlib import Path
from typing import Any

VKP_BRIDGE_SCHEMA = "video_knowledge_pipeline.universal_gateway_bridge.v1"
EXIT_AWAITING_HOST_AGENT = 11

VKP_TASK_TO_CAPABILITY: dict[str, str] = {
    "text": "text",
    "text_llm": "text",
    "summary_rewrite": "text",
    "transcript_correction": "text",
    "grounded_summary": "text",
    "vision": "vision",
    "visual": "vision",
    "semantic_frame": "vision",
    "document_visual": "vision",
    "temporal_sequence": "vision",
    "video_segment": "vision",
    "asr": "asr",
    "cloud_asr": "asr",
    "ocr": "ocr",
    "online_ocr": "ocr",
    "embedding": "embedding",
    "vlog_embedding": "embedding",
}

VKP_PROVIDER_TO_GATEWAY_ID: dict[str, str] = {
    "gemini": "gemini",
    "bailian": "dashscope",
    "assemblyai": "assemblyai",
    "groq": "groq",
    "mistral": "mistral",
    "deepseek": "deepseek",
    "openai": "openai",
    "anthropic": "anthropic",
    "openrouter": "openrouter",
    "ark": "ark",
    "siliconflow": "siliconflow",
    "zhipu": "zhipu",
    "kimi": "moonshot",
    "moonshot": "moonshot",
    "minimax": "minimax",
}

_GATEWAY_ID_TO_VKP_PROVIDER: dict[str, str] = {
    gw_id: vkp_id for vkp_id, gw_id in VKP_PROVIDER_TO_GATEWAY_ID.items()
}

STANDALONE_ENV_VARS: dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "bailian": "DASHSCOPE_API_KEY",
    "groq": "GROQ_API_KEY",
    "mistral": "MISTRAL_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "assemblyai": "ASSEMBLYAI_API_KEY",
    "siliconflow": "SILICONFLOW_API_KEY",
}

_STANDALONE_HOST_SLOTS: dict[str, dict[str, str]] = {
    "antigravity": {
        "text": "host_agent",
        "vision": "host_agent",
        "ocr": "host_agent",
        "asr": "online_api",
        "embedding": "online_api",
    },
    "codex": {
        "text": "host_agent",
        "vision": "host_agent",
        "ocr": "host_agent",
        "asr": "online_api",
        "embedding": "online_api",
    },
    "claude_code": {
        "text": "host_agent",
        "vision": "host_agent",
        "ocr": "host_agent",
        "asr": "online_api",
        "embedding": "online_api",
    },
    "cursor": {
        "text": "host_agent",
        "vision": "host_agent",
        "ocr": "host_agent",
        "asr": "online_api",
        "embedding": "online_api",
    },
    "headless_online": {
        "text": "online_api",
        "vision": "online_api",
        "ocr": "online_api",
        "asr": "online_api",
        "embedding": "online_api",
    },
    "strict_local": {
        "text": "local",
        "vision": "local",
        "ocr": "local",
        "asr": "local",
        "embedding": "local",
    },
}

_VKP_CORE_CAPABILITIES = ("text", "vision", "asr", "ocr", "embedding")


class SharedGatewayUnavailable(RuntimeError):
    """Raised when the optional `model-provider-gateway` package is unavailable."""


def _shared(module: str) -> Any:
    try:
        return import_module(f"model_provider_gateway.{module}")
    except ImportError as exc:
        raise SharedGatewayUnavailable(
            "model-provider-gateway is not installed or on PYTHONPATH"
        ) from exc


def normalize_vkp_capability(task_or_capability: str) -> str:
    key = str(task_or_capability or "").strip().lower()
    if key not in VKP_TASK_TO_CAPABILITY:
        raise ValueError(f"unsupported VKP task/capability: {task_or_capability}")
    return VKP_TASK_TO_CAPABILITY[key]


def _default_secret_store() -> Any | None:
    try:
        return _shared("secrets").KeyringSecretStore()
    except (ImportError, OSError, RuntimeError, ValueError, KeyError, AttributeError):
        return None


def _override_mode_for_host(
    capability: str,
    *,
    host_runtime: str | None,
    strict_local: bool,
    privacy_tier: str,
    allow_cloud_override: bool = False,
) -> tuple[str | None, bool, bool]:
    if strict_local or (privacy_tier == "sensitive" and not allow_cloud_override):
        return "local", True, False
    if not host_runtime:
        return None, False, True
    runtime_key = str(host_runtime).strip().lower()
    if runtime_key not in _STANDALONE_HOST_SLOTS:
        raise ValueError(f"unsupported host_runtime preset: {host_runtime}")
    if runtime_key == "strict_local":
        return "local", True, False
    mode = _STANDALONE_HOST_SLOTS[runtime_key][capability]
    return mode, False, runtime_key != "headless_online"


def resolve_standalone_vkp_route(
    task_or_capability: str,
    *,
    host_runtime: str | None = None,
    strict_local: bool = False,
    privacy_tier: str = "public",
    biometric_data: bool = False,
    allow_cloud_override: bool = False,
) -> dict[str, Any]:
    """Resolve a VKP route without requiring `model-provider-gateway`."""
    capability = normalize_vkp_capability(task_or_capability)
    if biometric_data and (strict_local or not allow_cloud_override):
        return {
            "schema": VKP_BRIDGE_SCHEMA,
            "task": str(task_or_capability),
            "capability": capability,
            "mode": "local",
            "dispatch_target": "local",
            "status": "ready",
            "reason": "biometric_must_remain_local",
            "allowed_remote": False,
            "host_agent_can_take_over": False,
            "exit_code": 0,
            "backend": "standalone",
            "available_env_providers": [],
            "gateway_decision": None,
        }
    if strict_local or (privacy_tier == "sensitive" and not allow_cloud_override):
        return {
            "schema": VKP_BRIDGE_SCHEMA,
            "task": str(task_or_capability),
            "capability": capability,
            "mode": "local",
            "dispatch_target": "local",
            "status": "ready",
            "reason": "privacy_requires_local",
            "allowed_remote": False,
            "host_agent_can_take_over": False,
            "exit_code": 0,
            "backend": "standalone",
            "available_env_providers": [],
            "gateway_decision": None,
        }

    preset = str(host_runtime or "antigravity").strip().lower()
    if preset not in _STANDALONE_HOST_SLOTS:
        raise ValueError(f"unsupported host_runtime preset: {host_runtime}")
    mode = _STANDALONE_HOST_SLOTS[preset][capability]
    env_providers = [
        pid for pid, env_name in STANDALONE_ENV_VARS.items() if os.environ.get(env_name, "").strip()
    ]
    if mode == "host_agent":
        return {
            "schema": VKP_BRIDGE_SCHEMA,
            "task": str(task_or_capability),
            "capability": capability,
            "mode": "host_agent",
            "dispatch_target": "host_agent",
            "status": "ready",
            "reason": None,
            "allowed_remote": False,
            "host_agent_can_take_over": True,
            "exit_code": EXIT_AWAITING_HOST_AGENT,
            "backend": "standalone",
            "available_env_providers": env_providers,
            "gateway_decision": None,
        }
    if mode == "local":
        return {
            "schema": VKP_BRIDGE_SCHEMA,
            "task": str(task_or_capability),
            "capability": capability,
            "mode": "local",
            "dispatch_target": "local",
            "status": "ready",
            "reason": None,
            "allowed_remote": False,
            "host_agent_can_take_over": False,
            "exit_code": 0,
            "backend": "standalone",
            "available_env_providers": env_providers,
            "gateway_decision": None,
        }
    ready = bool(env_providers)
    return {
        "schema": VKP_BRIDGE_SCHEMA,
        "task": str(task_or_capability),
        "capability": capability,
        "mode": "online_api",
        "dispatch_target": "online_api" if ready else None,
        "status": "ready" if ready else "needs_configuration",
        "reason": None if ready else "credential_missing",
        "allowed_remote": ready,
        "host_agent_can_take_over": False,
        "exit_code": 0 if ready else 2,
        "backend": "standalone",
        "available_env_providers": env_providers,
        "gateway_decision": None,
    }


def resolve_vkp_capability_route(
    task_or_capability: str,
    *,
    state_dir: str | Path | None = None,
    host_runtime: str | None = None,
    strict_local: bool = False,
    privacy_tier: str = "public",
    biometric_data: bool = False,
    allow_cloud_override: bool = False,
    secret_store: Any | None = None,
) -> dict[str, Any]:
    """Resolve one VKP task/capability via MPG when installed, else standalone."""
    capability = normalize_vkp_capability(task_or_capability)
    if biometric_data and (strict_local or not allow_cloud_override):
        return resolve_standalone_vkp_route(
            task_or_capability,
            host_runtime=host_runtime,
            strict_local=strict_local,
            privacy_tier=privacy_tier,
            biometric_data=True,
        )
    try:
        router_mod = _shared("capability_router")
        catalog_mod = _shared("universal_catalog")
    except SharedGatewayUnavailable:
        return resolve_standalone_vkp_route(
            task_or_capability,
            host_runtime=host_runtime,
            strict_local=strict_local,
            privacy_tier=privacy_tier,
            biometric_data=biometric_data,
            allow_cloud_override=allow_cloud_override,
        )

    override_mode, eff_strict, host_available = _override_mode_for_host(
        capability,
        host_runtime=host_runtime,
        strict_local=strict_local,
        privacy_tier=privacy_tier,
        allow_cloud_override=allow_cloud_override,
    )
    resolved_dir = Path(state_dir) if state_dir is not None else None
    r_store = router_mod.CapabilityRoutingStore(resolved_dir)
    p_store = catalog_mod.UniversalProfileStore(r_store.state_dir)
    s_store = secret_store if secret_store is not None else _default_secret_store()
    decision = router_mod.resolve_capability_route(
        capability,
        routing_store=r_store,
        profile_store=p_store,
        secret_store=s_store,
        privacy_tier=privacy_tier,
        host_agent_available=host_available,
        strict_local=eff_strict,
        allow_cloud_override=allow_cloud_override,
        override_mode=override_mode,
    )
    target = decision.get("dispatch_target")
    return {
        "schema": VKP_BRIDGE_SCHEMA,
        "task": str(task_or_capability),
        "capability": capability,
        "mode": str(decision.get("effective_mode") or ""),
        "dispatch_target": target,
        "status": decision.get("status"),
        "reason": decision.get("reason"),
        "allowed_remote": target == "online_api",
        "host_agent_can_take_over": target == "host_agent",
        "exit_code": int(decision.get("exit_code", 2)),
        "backend": "model_provider_gateway",
        "gateway_decision": decision,
    }


def resolve_gateway_provider_credentials(
    *,
    state_dir: str | Path | None = None,
    secret_store: Any | None = None,
) -> dict[str, str]:
    """Read stored MPG keys (or standalone env vars) in memory only."""
    found: dict[str, str] = {}
    try:
        catalog_mod = _shared("universal_catalog")
        s_store = secret_store if secret_store is not None else _default_secret_store()
    except SharedGatewayUnavailable:
        catalog_mod = None
        s_store = None

    if catalog_mod is not None and s_store is not None:
        for gw_id, vkp_name in _GATEWAY_ID_TO_VKP_PROVIDER.items():
            try:
                value = s_store.get(catalog_mod.provider_secret_name(gw_id))
            except (ImportError, OSError, RuntimeError, ValueError, KeyError, AttributeError):
                value = None
            cleaned = str(value or "").strip()
            if cleaned:
                found[vkp_name] = cleaned

    for vkp_name, env_name in STANDALONE_ENV_VARS.items():
        if vkp_name not in found:
            env_val = os.environ.get(env_name, "").strip()
            if env_val:
                found[vkp_name] = env_val
    return found


def prepare_vkp_host_handoff(
    *,
    task: str,
    instruction: str,
    input_artifacts: Iterable[str | Path] = (),
    output_dir: str | Path,
    expected_output_schema: dict[str, Any] | None = None,
    privacy_tier: str = "public",
    allow_cloud_override: bool = False,
    ttl_seconds: int = 3600,
    handoff_id: str | None = None,
    consumer_id: str = "vkp",
) -> dict[str, Any]:
    """Create a hash-bound RC=11 host-agent handoff packet via MPG."""
    capability = normalize_vkp_capability(task)
    return _shared("host_handoff").prepare_host_handoff(
        consumer_id=consumer_id,
        task=task,
        capability=capability,
        instruction=instruction,
        input_artifacts=input_artifacts,
        output_dir=output_dir,
        expected_output_schema=expected_output_schema,
        privacy_tier=privacy_tier,
        allow_cloud_override=allow_cloud_override,
        ttl_seconds=ttl_seconds,
        handoff_id=handoff_id,
    )


def submit_vkp_host_handoff(
    *,
    packet_path: str | Path,
    output_dir: str | Path,
    result_data: Any = None,
    output_files: Iterable[str | Path] = (),
    host_agent_id: str = "host_agent",
    verify_inputs: bool = True,
) -> dict[str, Any]:
    """Verify and accept a host-agent submission via MPG."""
    return _shared("host_handoff").submit_host_handoff(
        packet_path=packet_path,
        output_dir=output_dir,
        result_data=result_data,
        output_files=output_files,
        host_agent_id=host_agent_id,
        verify_inputs=verify_inputs,
    )


def execute_vkp_capability(
    task_or_capability: str,
    *,
    prompt_text: str = "",
    artifact_paths: Iterable[str | Path] = (),
    output_dir: str | Path,
    state_dir: str | Path | None = None,
    host_runtime: str | None = None,
    strict_local: bool = False,
    privacy_tier: str = "public",
    biometric_data: bool = False,
    allow_cloud_override: bool = False,
    authorized: bool = False,
    max_cost_usd: float = 0.0,
    transport: Any | None = None,
    ledger_path: str | Path | None = None,
    secret_store: Any | None = None,
    base_url_override: str | None = None,
    request_id: str | None = None,
    consumer_id: str = "vkp",
) -> dict[str, Any]:
    """Execute one VKP capability via MPG router (`host_agent`, `local`, or `online_api`)."""
    capability = normalize_vkp_capability(task_or_capability)
    if biometric_data and (strict_local or not allow_cloud_override):
        return {
            "schema": VKP_BRIDGE_SCHEMA,
            "ok": True,
            "status": "local_required",
            "exit_code": 0,
            "dispatch_target": "local",
            "capability": capability,
            "task": str(task_or_capability),
            "reason": "biometric_must_remain_local",
            "biometric_data": True,
            "allowed_remote": False,
        }
    router_mod = _shared("capability_router")
    catalog_mod = _shared("universal_catalog")
    exec_mod = _shared("multimodal_execution")
    override_mode, eff_strict, host_available = _override_mode_for_host(
        capability,
        host_runtime=host_runtime,
        strict_local=strict_local,
        privacy_tier=privacy_tier,
        allow_cloud_override=allow_cloud_override,
    )
    resolved_dir = Path(state_dir) if state_dir is not None else None
    r_store = router_mod.CapabilityRoutingStore(resolved_dir)
    p_store = catalog_mod.UniversalProfileStore(r_store.state_dir)
    s_store = secret_store if secret_store is not None else _default_secret_store()
    active_transport = transport
    if active_transport is None and base_url_override:
        active_transport = exec_mod.MultimodalHttpTransport.loopback_stub(base_url_override)

    return exec_mod.execute_capability_via_router(
        capability=capability,
        consumer_id=consumer_id,
        task=str(task_or_capability),
        instruction=prompt_text or f"Execute VKP task: {task_or_capability}",
        artifacts=tuple(artifact_paths),
        output_dir=output_dir,
        routing_store=r_store,
        profile_store=p_store,
        secret_store=s_store,
        data_type="vkp_input",
        privacy_tier=privacy_tier,
        host_agent_available=host_available,
        strict_local=eff_strict,
        allow_cloud_override=allow_cloud_override,
        override_mode=override_mode,
        authorized=authorized,
        max_cost_usd=float(max_cost_usd) if max_cost_usd and max_cost_usd > 0 else 0.0,
        request_id=request_id,
        transport=active_transport,
        ledger_path=ledger_path,
    )


def vkp_universal_routing_status(
    *,
    state_dir: str | Path | None = None,
    host_runtime: str | None = None,
    secret_store: Any | None = None,
) -> dict[str, Any]:
    """Summarize VKP's 5 AI capabilities plus fixed local privacy redlines."""
    try:
        router_mod = _shared("capability_router")
        catalog_mod = _shared("universal_catalog")
    except SharedGatewayUnavailable:
        capabilities = {
            cap: resolve_standalone_vkp_route(cap, host_runtime=host_runtime)
            for cap in _VKP_CORE_CAPABILITIES
        }
        return {
            "schema": VKP_BRIDGE_SCHEMA,
            "backend": "standalone",
            "host_agent_preset": host_runtime or "antigravity",
            "capabilities": capabilities,
            "missing_slots": [cap for cap, row in capabilities.items() if row["status"] != "ready"],
            "locked_local_redlines": {
                "biometric_voiceprint": "locked_local",
                "layer0_probe": "locked_local",
            },
            "default_local_policies": {
                "biometric_voiceprint": "default_local",
                "layer0_probe": "default_local",
                "sensitive_privacy_tier": "default_local",
                "cloud_override_opt_in": True,
            },
        }

    resolved_dir = Path(state_dir) if state_dir is not None else None
    r_store = router_mod.CapabilityRoutingStore(resolved_dir)
    p_store = catalog_mod.UniversalProfileStore(r_store.state_dir)
    s_store = secret_store if secret_store is not None else _default_secret_store()
    summary = router_mod.routing_status_summary(
        routing_store=r_store,
        profile_store=p_store,
        secret_store=s_store,
    )
    return {
        "schema": VKP_BRIDGE_SCHEMA,
        "backend": "model_provider_gateway",
        "host_agent_preset": summary["host_agent_preset"],
        "routing_revision": summary["routing_revision"],
        "capabilities": {cap: summary["slots"][cap] for cap in _VKP_CORE_CAPABILITIES},
        "missing_slots": [cap for cap in summary["missing_slots"] if cap in _VKP_CORE_CAPABILITIES],
        "locked_local_redlines": {
            "biometric_voiceprint": "locked_local",
            "layer0_probe": "locked_local",
        },
        "default_local_policies": {
            "biometric_voiceprint": "default_local",
            "layer0_probe": "default_local",
            "sensitive_privacy_tier": "default_local",
            "cloud_override_opt_in": True,
        },
    }


__all__ = [
    "EXIT_AWAITING_HOST_AGENT",
    "STANDALONE_ENV_VARS",
    "VKP_BRIDGE_SCHEMA",
    "VKP_PROVIDER_TO_GATEWAY_ID",
    "VKP_TASK_TO_CAPABILITY",
    "SharedGatewayUnavailable",
    "execute_vkp_capability",
    "normalize_vkp_capability",
    "prepare_vkp_host_handoff",
    "resolve_gateway_provider_credentials",
    "resolve_standalone_vkp_route",
    "resolve_vkp_capability_route",
    "submit_vkp_host_handoff",
    "vkp_universal_routing_status",
]
