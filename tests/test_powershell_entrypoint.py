from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


def test_cli_import_does_not_require_autopilot_runtime_dependency() -> None:
    repo = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(repo / "src") + (
        os.pathsep + existing_pythonpath if existing_pythonpath else ""
    )
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import builtins; "
                "original_import = builtins.__import__; "
                "builtins.__import__ = lambda name, *args, **kwargs: "
                "(_ for _ in ()).throw(ModuleNotFoundError('blocked transitions')) "
                "if name.split('.', 1)[0] == 'transitions' "
                "else original_import(name, *args, **kwargs); "
                "import video_knowledge_pipeline.cli"
            ),
        ],
        cwd=repo,
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr


def test_video_knowledge_wrapper_routes_all_full_cli_commands_through_project_python() -> None:
    repo = Path(__file__).resolve().parents[1]
    wrapper = (repo / "scripts" / "video-knowledge.ps1").read_text(encoding="utf-8")

    assert '$venvPython = Join-Path $root ".venv\\Scripts\\python.exe"' in wrapper
    assert "python -m video_knowledge_pipeline.cli @args" not in wrapper
    assert "& $PythonExe -m video_knowledge_pipeline.cli @CliArgs" in wrapper
    assert wrapper.count("Invoke-VkpCliWithGate -PythonExe $pythonCommand -CliArgs $args") >= 2
    assert (
        "& $pythonCommand -m video_knowledge_pipeline.model_destination_allowlist"
        in wrapper
    )


@pytest.mark.skipif(sys.platform != "win32", reason="PowerShell wrapper is Windows-only")
def test_video_knowledge_wrapper_propagates_cli_failure() -> None:
    powershell = shutil.which("powershell")
    if not powershell:
        pytest.skip("Windows PowerShell is unavailable")
    repo = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["VKP_MODEL_CONNECTOR_ALLOWED_DESTINATIONS"] = "test.invalid"

    completed = subprocess.run(
        [
            powershell,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(repo / "scripts" / "video-knowledge.ps1"),
            "definitely-not-a-vkp-command",
        ],
        cwd=repo,
        capture_output=True,
        text=True,
        env=env,
        timeout=180,
        check=False,
    )

    assert completed.returncode != 0


@pytest.mark.skipif(sys.platform != "win32", reason="PowerShell wrapper is Windows-only")
def test_video_knowledge_wrapper_loads_prepare_command_from_project_venv() -> None:
    powershell = shutil.which("pwsh") or shutil.which("powershell")
    if not powershell:
        pytest.skip("PowerShell is unavailable")
    repo = Path(__file__).resolve().parents[1]
    venv_python = repo / ".venv" / "Scripts" / "python.exe"
    if not venv_python.is_file():
        pytest.skip("Project venv is unavailable")
    env = dict(os.environ)
    env["VKP_MODEL_CONNECTOR_ALLOWED_DESTINATIONS"] = "test.invalid"

    completed = subprocess.run(
        [
            powershell,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(repo / "scripts" / "video-knowledge.ps1"),
            "prepare-local-video-run",
            "--help",
        ],
        cwd=repo,
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "usage: video-knowledge prepare-local-video-run" in completed.stdout
    assert "ModuleNotFoundError" not in completed.stderr


@pytest.mark.skipif(sys.platform != "win32", reason="Windows launcher")
@pytest.mark.parametrize("flag", ["--help", "-h"])
def test_managed_root_help_is_parsed_by_gate_and_forwarded(tmp_path: Path, flag: str) -> None:
    repo = Path(__file__).resolve().parents[1]
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    wrapper = scripts / "video-knowledge.ps1"
    shutil.copyfile(repo / "scripts" / wrapper.name, wrapper)
    config = wrapper.parents[1] / ".local/vision.env"
    config.parent.mkdir()
    config.write_text("LECTURE_SYNTHETIC_SENTINEL=should-not-load\n", encoding="utf-8")
    env = dict(os.environ)
    for key in ("VKP_WORKSPACE_ROOT", "LOCAL_TOOLS_WORKSPACE_ROOT", "SELF_MEDIA_HEAVY_GATE_ACTIVE",
                "LECTURE_SYNTHETIC_SENTINEL"):
        env.pop(key, None)
    gate = scripts / "heavy_media_gate.py"
    env["VKP_HEAVY_MEDIA_GATE_SCRIPT"] = str(gate)
    gate.write_text(
        "import argparse, json, os, sys\n"
        "assert 'LECTURE_SYNTHETIC_SENTINEL' not in os.environ\n"
        "parser = argparse.ArgumentParser()\n"
        "run = parser.add_subparsers(required=True).add_parser('run')\n"
        "run.add_argument('--tool', choices=['vkp'], required=True)\n"
        "run.add_argument('--subcommand', required=True)\n"
        "run.add_argument('command', nargs=argparse.REMAINDER)\n"
        "a = parser.parse_args()\n"
        "print(json.dumps([a.subcommand, a.command]))\n"
        "sys.exit(16)\n", encoding="utf-8")
    command = ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(wrapper), flag]
    result = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, timeout=30)
    assert result.returncode == 16, result.stderr
    subcommand, forwarded = json.loads(result.stdout)
    assert subcommand == flag
    assert forwarded == ["--", "python", "-m", "video_knowledge_pipeline.cli", flag]
