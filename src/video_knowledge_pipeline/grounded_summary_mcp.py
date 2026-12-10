from __future__ import annotations

import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

import psutil

from .final_grounded_summary import (
    HANDOFF_PACKET_REL,
    HANDOFF_STATE_REL,
    prepare_grounded_summary_handoff,
    submit_grounded_summary,
)
from .mcp_server import _synthesize_grounded_summary_via_sampling_impl
from .path_defaults import workspace_root
from .storage import bundle_write_lock, read_json, write_json

try:
    from mcp.server.fastmcp import Context
except ImportError:  # pragma: no cover - optional extra
    Context = Any  # type: ignore[assignment,misc]

_DEFAULT_REPO_PIPELINE_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "video-knowledge.ps1"
DEFAULT_RUN_VKP_FULL_SCRIPT = Path(
    os.environ.get("VKP_FULL_RUN_SCRIPT", "").strip() or _DEFAULT_REPO_PIPELINE_SCRIPT
)
_OUTPUT_ARROW_RE = re.compile(r"->\s*(.+?)\s*$")
_SUPERVISORS: dict[str, subprocess.Popen] = {}


def read_grounded_summary_packet(
    bundle_dir: str,
    *,
    max_chars: int = 80000,
) -> dict[str, Any]:
    """Strictly read-only reader for the prepared Host-Agent evidence packet (never writes files)."""
    root = Path(bundle_dir).expanduser().resolve()
    state_path = root / HANDOFF_STATE_REL
    packet_path = root / HANDOFF_PACKET_REL

    if not state_path.is_file() or not packet_path.is_file():
        return {
            "ok": False,
            "status": "packet_missing",
            "bundle_dir": str(root),
            "error": f"Grounded summary handoff packet not found: {packet_path}",
            "next_action": "call vkp_prepare_grounded_summary_handoff first",
        }

    loaded = read_json(state_path)
    state = loaded if isinstance(loaded, dict) else {}
    recorded_id = str(state.get("handoff_id") or "").strip()
    expected = prepare_grounded_summary_handoff(root, write=False)
    expected_id = str(expected.get("handoff_id") or "").strip()

    raw_text = packet_path.read_text(encoding="utf-8")
    cap = max(1000, int(max_chars))
    truncated = len(raw_text) > cap
    return {
        "ok": True,
        "bundle_dir": str(root),
        "handoff_id": recorded_id,
        "expected_handoff_id": expected_id,
        "is_fresh": bool(recorded_id and recorded_id == expected_id),
        "status": str(state.get("status") or "awaiting_host_agent"),
        "target_output_path": str(state.get("target_output_path") or ""),
        "packet_path": str(packet_path),
        "total_chars": len(raw_text),
        "truncated": truncated,
        "packet_markdown": raw_text[:cap],
        "instructions": expected.get("instructions", []),
    }


def _extract_bundle_dir_from_output(stdout_text: str, output_dir: str) -> Path | None:
    if output_dir.strip():
        return Path(output_dir).expanduser().resolve() / "webui-bundle"
    for line in stdout_text.splitlines():
        if "Running PyTorch/ONNX Preprocess Pipeline ->" in line or "Handoff JSON" in line:
            if "Running PyTorch/ONNX Preprocess Pipeline ->" in line:
                match = _OUTPUT_ARROW_RE.search(line)
                if match:
                    return Path(match.group(1).strip()).expanduser().resolve() / "webui-bundle"
        if "Packet MD" in line and ":" in line:
            candidate = line.split(":", 1)[1].strip()
            p = Path(candidate)
            if p.name == "grounded-summary-handoff-packet.md" and p.parent.name == "exports":
                return p.parent.parent
    return None


def _pipeline_command(
    media_path: str,
    *,
    output_dir: str = "",
    summary_mode: str = "host-agent",
    enable_ram_tagger: bool = False,
    enable_forced_aligner: bool = False,
    enable_scene_detection: bool = False,
    enable_diarization_hotword: bool = False,
    enable_vector_rag: bool = False,
    reuse_existing: bool = False,
    vlm_model: str = "qwen/qwen3-vl-8b",
    language: str = "auto",
    secondary_language: str = "auto",
    secondary_preset: str = "auto",
    resource_mode: str = "",
    script_path: str | Path | None = None,
) -> list[str] | dict[str, Any]:
    mode = str(summary_mode or "host-agent").strip().lower()
    if mode not in {"host-agent", "local-llm"}:
        raise ValueError("summary_mode must be one of: host-agent, local-llm")
    media = Path(media_path).expanduser().resolve()
    if not media.is_file():
        return {"ok": False, "status": "media_not_found", "error": f"Media file not found: {media}"}
    resolved_script = (
        script_path
        if script_path is not None
        else (os.environ.get("VKP_FULL_RUN_SCRIPT", "").strip() or DEFAULT_RUN_VKP_FULL_SCRIPT)
    )
    ps_script = Path(resolved_script).expanduser().resolve()
    if not ps_script.is_file():
        return {"ok": False, "status": "script_not_found", "error": f"Pipeline script not found: {ps_script}"}

    res_mode = str(resource_mode or "").strip()
    cmd: list[str] = [
        "powershell",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(ps_script),
        "-MediaPath",
        str(media),
        "-SummaryMode",
        mode,
        "-VlmModel",
        str(vlm_model or "qwen/qwen3-vl-8b"),
    ]
    if str(output_dir or "").strip():
        cmd.extend(["-OutputDir", str(Path(output_dir).expanduser().resolve())])
    if res_mode:
        cmd.extend(["-ResourceMode", res_mode])
    if reuse_existing:
        cmd.append("-ReuseExisting")
    if enable_ram_tagger:
        cmd.append("-EnableRamTagger")
    if enable_forced_aligner:
        cmd.append("-EnableForcedAligner")
    if enable_scene_detection:
        cmd.append("-EnableSceneDetection")
    if enable_diarization_hotword:
        cmd.append("-EnableDiarizationHotword")
    if enable_vector_rag:
        cmd.append("-EnableVectorRag")
    if language != "auto":
        cmd.extend(["-Language", language])
    if secondary_language != "auto":
        cmd.extend(["-SecondaryLanguage", secondary_language])
    if secondary_preset != "auto":
        cmd.extend(["-SecondaryPreset", secondary_preset])
    return cmd


def run_local_pipeline_for_host_agent(
    media_path: str, *, timeout_seconds: int = 3600, resource_mode: str = "", **options: Any,
) -> dict[str, Any]:
    """Synchronous Python compatibility route; MCP uses durable jobs."""
    cmd = _pipeline_command(media_path, resource_mode=resource_mode, **options)
    if isinstance(cmd, dict):
        return cmd
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=max(30, int(timeout_seconds)),
        check=False,
    )
    return _pipeline_result(
        proc.returncode, proc.stdout or "", proc.stderr or "",
        str(options.get("output_dir") or ""), cmd[cmd.index("-SummaryMode") + 1],
        resource_mode=resource_mode,
    )


def _pipeline_result(
    exit_code: int, stdout: str, stderr: str, output_dir: str, mode: str, *,
    resource_mode: str = "", merged_output: bool = False,
) -> dict[str, Any]:
    gate_output = stdout if merged_output else stderr
    gate_blocked = bool(
        exit_code == 2
        and (
            "resource_pressure_pause_required" in gate_output
            or "tool_not_in_allowlist" in gate_output
        )
    )
    bundle_dir = _extract_bundle_dir_from_output(stdout, output_dir)
    result: dict[str, Any] = {
        "ok": exit_code == 0,
        "exit_code": exit_code,
        "summary_mode": mode,
        "resource_mode": str(resource_mode or "").strip() or "persisted_default",
        "resource_gate_blocked": gate_blocked,
        "bundle_dir": str(bundle_dir) if bundle_dir else "",
        "stdout_tail": stdout[-2000:],
        "stderr_tail": stderr[-2000:],
    }
    if bundle_dir and bundle_dir.is_dir():
        handoff_file = bundle_dir / HANDOFF_STATE_REL
        summary_file = bundle_dir / "final-grounded-summary.json"
        if mode == "host-agent" and handoff_file.is_file():
            loaded = read_json(handoff_file)
            if isinstance(loaded, dict):
                result["handoff"] = loaded
        elif summary_file.is_file():
            loaded = read_json(summary_file)
            if isinstance(loaded, dict):
                result["summary_report"] = loaded
    return result


def _jobs_root() -> Path:
    return Path(os.environ.get("VKP_LOCAL_PIPELINE_JOB_ROOT") or
                workspace_root() / "outputs" / "vkp-local-pipeline-jobs").expanduser().resolve()


def _job_dir(job_id: str) -> Path:
    if not re.fullmatch(r"[a-f0-9]{32}", job_id):
        raise ValueError("invalid local pipeline job ID")
    return _jobs_root() / job_id


def _supervisor_creation_time(pid: int) -> float | None:
    try:
        return psutil.Process(pid).create_time()
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return None


def _supervisor_ended(launch: dict[str, Any]) -> bool:
    if not launch.get("pid"):
        return False
    try:
        created = psutil.Process(launch["pid"]).create_time()
    except psutil.NoSuchProcess:
        return True
    except psutil.AccessDenied:
        return False
    return launch.get("created") is not None and launch["created"] != created


def start_local_pipeline_job(
    media_path: str, *, output_dir: str = "", timeout_seconds: int = 3600, **options: Any,
) -> dict[str, Any]:
    job_id = uuid4().hex
    job = _job_dir(job_id)
    output = str(Path(output_dir).expanduser().resolve() if output_dir.strip() else (job / "output"))
    cmd = _pipeline_command(media_path, output_dir=output, **options)
    if isinstance(cmd, dict):
        return cmd
    timeout = int(timeout_seconds)
    if timeout < 30:
        raise ValueError("timeout_seconds must be at least 30")
    job.mkdir(parents=True, exist_ok=False)
    log_path = job / "pipeline.log"
    request = {"media_path": media_path, "options": {k: str(v) if isinstance(v, Path) else v for k, v in options.items()},
               "timeout_seconds": timeout, "output_dir": output}
    write_json(job / "request.json", request)
    state = {"ok": True, "status": "starting", "job_id": job_id, "output_dir": output,
             "log_path": str(log_path), "deadline_unix": time.time() + timeout + 30}
    write_json(job / "status.json", state)
    launch = ({"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP}
              if os.name == "nt" else {"start_new_session": True})
    source_path = str(Path(__file__).resolve().parents[1])
    inherited_paths = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    python_path = os.pathsep.join([source_path, *(path for path in inherited_paths if path and path != source_path)])
    try:
        with log_path.open("ab") as log:
            proc = subprocess.Popen(
                [sys.executable, "-B", "-m", "video_knowledge_pipeline.grounded_summary_mcp",
                 "--run-pipeline-job", job_id],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                env={**os.environ, "PYTHONPATH": python_path},
                **launch,
            )
    except OSError as exc:
        failed = {**state, "ok": False, "status": "launch_failed", "error": str(exc)}
        write_json(job / "status.json", failed)
        return failed
    for key, child in list(_SUPERVISORS.items()):
        if child.poll() is not None:
            _SUPERVISORS.pop(key, None)
    _SUPERVISORS[job_id] = proc
    write_json(job / "launch.json", {"pid": proc.pid, "created": _supervisor_creation_time(proc.pid)})
    return {**state, "pid": proc.pid, "launcher_pid": proc.pid}


def poll_local_pipeline_job(job_id: str) -> dict[str, Any]:
    job = _job_dir(job_id)
    status_path = job / "status.json"
    if not status_path.is_file():
        return {"ok": False, "status": "job_not_found", "job_id": job_id}
    state = read_json(status_path)
    supervisor = _SUPERVISORS.get(job_id)
    launch_path = job / "launch.json"
    launch = read_json(launch_path) if launch_path.is_file() else {}
    stopped = (supervisor.poll() is not None if supervisor is not None else _supervisor_ended(launch))
    if stopped:
        _SUPERVISORS.pop(job_id, None)
        state = read_json(status_path)
    if launch.get("pid"):
        state = {**state, "pid": launch["pid"], "launcher_pid": launch["pid"]}
    if state["status"] in {"starting", "running"}:
        if stopped:
            return {**state, "ok": False, "status": "interrupted",
                    "error": "local supervisor exited without a terminal receipt; inspect its log before resuming"}
        if time.time() > state["deadline_unix"]:
            return {**state, "ok": False, "status": "worker_state_unknown",
                    "error": "no terminal receipt; check the log before restarting"}
        progress_path = job / "progress.json"
        if progress_path.is_file():
            state["progress"] = read_json(progress_path)
    return state


def _run_pipeline_job(job_id: str) -> None:
    job = _job_dir(job_id)
    status_path = job / "status.json"
    state = {**read_json(status_path), "worker_pid": os.getpid()}
    if state["status"] != "starting":
        return
    try:
        with (job / "worker.claim").open("x", encoding="utf-8") as claim:
            claim.write(str(os.getpid()))
    except FileExistsError:
        return
    request = read_json(job / "request.json")
    try:
        cmd = _pipeline_command(request["media_path"], output_dir=request["output_dir"], **request["options"])
        if isinstance(cmd, dict):
            write_json(status_path, {**state, **cmd})
            return
        with bundle_write_lock(job.parent, operation="host_agent_local_pipeline",
                               lock_name=".pipeline-active.lock", timeout_seconds=0, stale_after_seconds=5):
            with Path(state["log_path"]).open("ab") as log:
                proc = subprocess.Popen(
                    cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    env={**os.environ, "VKP_LOCAL_PIPELINE_PROGRESS": str(job / "progress.json")},
                    **({"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}),
                )
                state = {**state, "wrapper_pid": proc.pid}
                write_json(status_path, {**state, "status": "running"})
                try:
                    proc.wait(timeout=request["timeout_seconds"])
                except subprocess.TimeoutExpired:
                    cleanup = _stop_pipeline_wrapper(proc)
                    write_json(status_path, {**state, "ok": False, "status": "timed_out", "cleanup": cleanup})
                    return
            with Path(state["log_path"]).open("rb") as log:
                log.seek(max(0, log.seek(0, os.SEEK_END) - 8192))
                tail = log.read().decode("utf-8", errors="replace")
            result = _pipeline_result(
                proc.returncode, tail, "", request["output_dir"], cmd[cmd.index("-SummaryMode") + 1],
                resource_mode=str(request["options"].get("resource_mode") or ""), merged_output=True,
            )
            write_json(status_path, {**state, **result, "status": "completed" if result["ok"] else "failed"})
    except (OSError, RuntimeError, ValueError) as exc:
        write_json(status_path, {**state, "ok": False, "status": "failed", "error": str(exc)})


def _stop_pipeline_wrapper(proc: subprocess.Popen) -> str:
    if proc.poll() is not None:
        return "wrapper_already_exited"
    if os.name == "nt":
        taskkill = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "taskkill.exe"
        try:
            result = subprocess.run([str(taskkill), "/PID", str(proc.pid), "/T", "/F"],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
            if result.returncode == 0:
                proc.wait(timeout=5)
                return "wrapper_tree_stopped"
        except (OSError, subprocess.TimeoutExpired):
            pass
    proc.kill()
    proc.wait(timeout=5)
    return "wrapper_stopped_descendants_unverified"


def build_server() -> Any:
    """Build the narrow daily Host-Agent MCP profile for VKP grounded summaries."""
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise SystemExit("Install MCP support with: pip install -e .[mcp]") from exc

    server = FastMCP("video-knowledge-pipeline-host-agent")

    @server.tool(name="vkp_run_local_pipeline")
    @server.tool()
    def vkp_start_local_pipeline(
        media_path: str,
        output_dir: str = "",
        summary_mode: str = "host-agent",
        enable_ram_tagger: bool = False,
        enable_forced_aligner: bool = False,
        enable_scene_detection: bool = False,
        enable_diarization_hotword: bool = False,
        enable_vector_rag: bool = False,
        reuse_existing: bool = False,
        vlm_model: str = "qwen/qwen3-vl-8b",
        language: str = "auto",
        secondary_language: str = "auto",
        secondary_preset: str = "auto",
        timeout_seconds: int = 3600,
        resource_mode: str = "",
    ) -> dict[str, Any]:
        """Start one local VKP job and return its handle immediately. Poll that handle for the result."""
        return start_local_pipeline_job(
            media_path,
            output_dir=output_dir,
            summary_mode=summary_mode,
            enable_ram_tagger=enable_ram_tagger,
            enable_forced_aligner=enable_forced_aligner,
            enable_scene_detection=enable_scene_detection,
            enable_diarization_hotword=enable_diarization_hotword,
            enable_vector_rag=enable_vector_rag,
            reuse_existing=reuse_existing,
            vlm_model=vlm_model,
            language=language,
            secondary_language=secondary_language,
            secondary_preset=secondary_preset,
            timeout_seconds=timeout_seconds,
            resource_mode=resource_mode,
        )

    @server.tool()
    def vkp_poll_local_pipeline_status(job_id: str) -> dict[str, Any]:
        """Read the last durable status and phase of an existing local VKP job."""
        return poll_local_pipeline_job(job_id)

    @server.tool()
    def vkp_prepare_grounded_summary_handoff(bundle_dir: str, write: bool = True) -> dict[str, Any]:
        """Export a hash-bound 7-layer evidence packet and split DHH WebVTT tracks for an existing bundle."""
        return prepare_grounded_summary_handoff(bundle_dir, write=write)

    @server.tool()
    def vkp_read_grounded_summary_packet(bundle_dir: str, max_chars: int = 80000) -> dict[str, Any]:
        """Strictly read-only reader for the prepared 12-rule system prompt + 7-layer evidence packet (never writes files)."""
        return read_grounded_summary_packet(bundle_dir, max_chars=max_chars)

    @server.tool()
    def vkp_submit_grounded_summary(
        bundle_dir: str,
        markdown_text: str = "",
        input_md: str = "",
        handoff_id: str = "",
        agent_name: str = "host_agent",
        model_id: str = "unknown",
        allow_overwrite: bool = False,
        write: bool = True,
    ) -> dict[str, Any]:
        """Validate explicit handoff_id freshness, anti-injection, and duplicate gates, registering candidate then promoting formal summary."""
        return submit_grounded_summary(
            bundle_dir,
            input_md_path=input_md or None,
            markdown_text=markdown_text if markdown_text else None,
            handoff_id=handoff_id,
            agent_name=agent_name,
            model_id=model_id,
            allow_overwrite=allow_overwrite,
            write=write,
        )

    @server.tool()
    async def vkp_synthesize_grounded_summary_via_sampling(
        bundle_dir: str,
        ctx: Context,
        agent_name: str = "mcp_host_agent",
        model_id: str = "host_sampling",
        max_tokens: int = 4096,
        write: bool = True,
    ) -> dict[str, Any]:
        """Attempt 1-call MCP sampling/createMessage synthesis; falls back cleanly to 2-step handoff if unsupported."""
        return await _synthesize_grounded_summary_via_sampling_impl(
            bundle_dir,
            ctx=ctx,
            agent_name=agent_name,
            model_id=model_id,
            max_tokens=max_tokens,
            write=write,
        )

    return server


def is_parent_process_alive(ppid: int) -> bool:
    """Return False when the parent PID that spawned this stdio MCP server no longer exists."""
    if int(ppid or 0) <= 0:
        return True
    try:
        if not psutil.pid_exists(ppid):
            return False
        proc = psutil.Process(ppid)
        return proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False
    except Exception:
        return True


def start_parent_orphan_watchdog(
    *,
    parent_pid: int | None = None,
    poll_interval: float = 5.0,
    on_orphan: Callable[[], None] | None = None,
    stop_event: threading.Event | None = None,
) -> threading.Thread | None:
    """Start a lightweight daemon thread that exits the stdio MCP server if its parent process dies."""
    if str(os.environ.get("VKP_MCP_DISABLE_PARENT_WATCHDOG") or "").strip().lower() in {"1", "true", "yes"}:
        return None
    ppid = int(parent_pid if parent_pid is not None else os.getppid())
    if ppid <= 0:
        return None
    interval = max(0.05, float(poll_interval))
    stopper = stop_event or threading.Event()

    def _default_exit() -> None:
        print(f"[grounded_summary_mcp] parent process {ppid} exited; terminating orphan MCP server.", file=sys.stderr, flush=True)
        os._exit(0)

    exit_cb = on_orphan or _default_exit

    def _watch() -> None:
        while not stopper.wait(interval):
            if not is_parent_process_alive(ppid):
                exit_cb()
                return

    thread = threading.Thread(target=_watch, name="vkp-mcp-parent-watchdog", daemon=True)
    thread.start()
    return thread


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--run-pipeline-job":
        _run_pipeline_job(sys.argv[2])
        return
    stop_event = threading.Event()
    start_parent_orphan_watchdog(stop_event=stop_event)
    try:
        build_server().run()
    except (EOFError, BrokenPipeError):
        return
    finally:
        stop_event.set()


if __name__ == "__main__":  # pragma: no cover
    main()
