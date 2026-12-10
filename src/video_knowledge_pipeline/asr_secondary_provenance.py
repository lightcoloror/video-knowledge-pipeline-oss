"""Identify the independent secondary track used by the current comparison."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .file_hash import sha256_file
from .storage import read_json


def asr_engine(value: Any) -> str:
    tag = str(value or "").strip().lower().replace("_", "-")
    if tag == "faster-whisper":
        return "faster_whisper"
    if tag == "qwen3-asr" or tag.startswith("qwen3-asr-"):
        return "qwen3_asr"
    return ""


def supplied_transcript_engine(path: Path) -> str:
    if path.suffix.lower() != ".json":
        return ""
    try:
        report = read_json(path)
    except (OSError, ValueError):
        return ""
    return asr_engine(report.get("provider")) if isinstance(report, dict) else ""


def comparison_secondary(root: Path, consensus: dict[str, Any]) -> tuple[str, Path | None]:
    """Only label a track when the review path and SHA identify the comparison input."""
    report_path = root / "dual-asr-review.json"
    if not report_path.is_file() or not consensus.get("secondary_transcript"):
        return "", None
    report = read_json(report_path)
    if not isinstance(report, dict) or report.get("ok") is not True:
        return "", None
    stages = report.get("stages")
    stage = stages.get("secondary") if isinstance(stages, dict) else None
    if not isinstance(stage, dict) or not stage.get("path"):
        return "", None
    path = Path(stage["path"]).resolve()
    if (path != Path(consensus["secondary_transcript"]).resolve() or not path.is_file()
            or stage.get("sha256") != sha256_file(path)):
        return "", None
    if stage.get("status") == "supplied":
        return supplied_transcript_engine(path), path
    if stage.get("status") in {"completed", "composed_reference"}:
        return asr_engine(stage.get("preset")), path
    return "", None
