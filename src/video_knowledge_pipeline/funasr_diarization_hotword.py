from __future__ import annotations

import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from .asr_runner import _resolve_python_executable
from .media_tools import resolve_media_tool
from .models import now_iso
from .storage import read_json, write_json, write_text_atomic

SCHEMA = "video_knowledge_pipeline.funasr_diarization_hotword.v1"
DEFAULT_CONTEXTUAL_MODEL = "iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404"
_ASCII_TERM_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_.-]{2,31}\b")
_STOP_ASCII = {
    "http", "https", "www", "com", "org", "net", "html", "json", "true", "false", "null", "none",
    "the", "and", "for", "with", "from", "this", "that", "your", "file", "path", "line", "text",
    "jpg", "png", "mp4", "wav", "pdf", "utf", "assets", "frames", "videos", "bundle", "webui",
}


def harvest_bundle_hotwords(
    bundle_dir: str | Path,
    *,
    extra_hotwords: list[str] | tuple[str, ...] | None = None,
    max_hotwords: int = 40,
) -> list[str]:
    """Extract evidence-derived domain hotwords from bundle OCR, VLM recoveries, and page metadata."""
    root = Path(bundle_dir).expanduser().resolve()
    candidates: list[str] = []
    seen: set[str] = set()

    def _add(term: str) -> None:
        cleaned = " ".join(str(term or "").split()).strip(" ,.;:!?\"'()[]{}`")
        if len(cleaned) < 2 or len(cleaned) > 32:
            return
        low = cleaned.casefold()
        if low in _STOP_ASCII or low in seen:
            return
        seen.add(low)
        candidates.append(cleaned)

    for term in extra_hotwords or []:
        _add(term)

    # 1. Page metadata tags / title tokens
    for meta_name in ("page-metadata.json", "manifest.json"):
        meta_path = root / meta_name
        if not meta_path.is_file():
            continue
        meta = read_json(meta_path)
        if not isinstance(meta, dict):
            continue
        for tag in meta.get("tags") or []:
            _add(str(tag))
        for field in ("title", "page_title"):
            text = str(meta.get(field) or "")
            for m in _ASCII_TERM_RE.findall(text):
                _add(m)

    # 2. Verified bundle visual text (timeline OCR + VLM recovery + burst alerts)
    text_sources: list[str] = []
    timeline_path = root / "timeline.json"
    if timeline_path.is_file():
        timeline = read_json(timeline_path)
        if isinstance(timeline, list):
            for item in timeline:
                if isinstance(item, dict):
                    vt = str(item.get("visual_text") or "").strip()
                    if vt:
                        text_sources.append(vt)
    for extra_json in ("visual-vlm-recovery.json", "transient-burst-capture.json"):
        p = root / extra_json
        if p.is_file():
            data = read_json(p)
            if isinstance(data, dict):
                for row in data.get("clusters") or data.get("events") or []:
                    if isinstance(row, dict):
                        txt = str(row.get("vlm_text") or row.get("summary") or "").strip()
                        if txt:
                            text_sources.append(txt)

    counts: dict[str, int] = {}
    canonical: dict[str, str] = {}
    for blob in text_sources:
        for token in _ASCII_TERM_RE.findall(blob):
            low = token.casefold()
            if low in _STOP_ASCII or token.isdigit():
                continue
            # Prefer CamelCase, ALLCAPS, snake_case, or hyphenated technical identifiers
            if any(c.isupper() for c in token) or "_" in token or "-" in token or any(c.isdigit() for c in token):
                counts[low] = counts.get(low, 0) + 1
                canonical.setdefault(low, token)

    for low, _cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        _add(canonical[low])
        if len(candidates) >= max_hotwords:
            break

    return candidates[: max(0, int(max_hotwords))]


def run_funasr_diarization_hotword(
    bundle_dir: str | Path,
    *,
    media_path: str | Path | None = None,
    hotwords: list[str] | tuple[str, ...] | None = None,
    auto_harvest_hotwords: bool = True,
    enable_diarization: bool = True,
    preset_speaker_count: int | None = None,
    speaker_merge_threshold: float | None = None,
    model: str = DEFAULT_CONTEXTUAL_MODEL,
    device: str = "cuda",
    python_executable: str | None = None,
    write: bool = True,
) -> dict[str, Any]:
    """Run local FunASR Contextual Paraformer (hotword) + CAM++ speaker diarization on a VKP bundle."""
    root = Path(bundle_dir).expanduser().resolve()
    manifest_path = root / "manifest.json"
    manifest = read_json(manifest_path) if manifest_path.is_file() else {}
    manifest = manifest if isinstance(manifest, dict) else {}

    resolved_media: Path | None = None
    for candidate in (
        media_path,
        manifest.get("media_path"),
        manifest.get("source_media_path"),
        manifest.get("source_video"),
    ):
        if candidate:
            p = Path(str(candidate)).expanduser()
            if not p.is_absolute():
                p = root / p
            if p.is_file():
                resolved_media = p.resolve()
                break
    if resolved_media is None:
        raise FileNotFoundError(f"media_path not found for FunASR diarization/hotword in {root}")

    used_hotwords = (
        harvest_bundle_hotwords(root, extra_hotwords=hotwords)
        if auto_harvest_hotwords
        else [str(h).strip() for h in (hotwords or []) if str(h).strip()]
    )
    hotword_str = " ".join(used_hotwords)

    exports_dir = root / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)
    output_json = exports_dir / "funasr-diarization-hotword.json"
    output_md = exports_dir / "funasr-diarization-hotword.md"

    py_exec = str(python_executable or _resolve_python_executable())
    src_root = str(Path(__file__).resolve().parents[1])
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_root}{os.pathsep}{existing_pp}" if existing_pp else src_root

    with tempfile.TemporaryDirectory(prefix="vkp-funasr-dh-") as tmp_dir:
        raw_output_path = Path(tmp_dir) / "funasr-diarization-hotword.raw.json"
        runner_input = resolved_media
        if resolved_media.suffix.lower() != ".wav":
            ffmpeg = resolve_media_tool("ffmpeg")
            if ffmpeg:
                wav_path = Path(tmp_dir) / "audio16k.wav"
                ff = subprocess.run(
                    [
                        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                        "-i", str(resolved_media), "-vn", "-ac", "1", "-ar", "16000", str(wav_path),
                    ],
                    capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
                )
                if ff.returncode == 0 and wav_path.is_file() and wav_path.stat().st_size > 0:
                    runner_input = wav_path

        cmd = [
            py_exec,
            "-m",
            "video_knowledge_pipeline.funasr_python_runner",
            "--input",
            str(runner_input),
            "--output",
            str(raw_output_path),
            "--provider",
            "contextual-paraformer",
            "--model",
            model,
            "--vad-model",
            "fsmn-vad",
            "--punc-model",
            "ct-punc",
            "--device",
            device,
        ]
        if enable_diarization:
            cmd.extend(["--spk-model", "cam++", "--no-merge-vad"])
            if preset_speaker_count is not None:
                cmd.extend(["--preset-speaker-count", str(int(preset_speaker_count))])
            if speaker_merge_threshold is not None:
                cmd.extend(["--speaker-merge-threshold", str(float(speaker_merge_threshold))])
        if hotword_str:
            cmd.extend(["--hotword", hotword_str])

        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            check=False,
        )

        raw = read_json(raw_output_path) if raw_output_path.is_file() else None
        raw_ok = isinstance(raw, dict) and raw.get("ok") is not False

        if completed.returncode != 0 or not raw_output_path.is_file() or not raw_ok:
            err_tail = ((completed.stderr or "") + "\n" + (completed.stdout or "")).strip()[-1000:]
            payload = {
                "schema": SCHEMA,
                "ok": False,
                "status": "failed",
                "returncode": int(completed.returncode),
                "bundle_dir": str(root),
                "media_path": str(resolved_media),
                "worker_python": py_exec,
                "model": model,
                "spk_model": "cam++" if enable_diarization else "",
                "hotwords": used_hotwords,
                "error": f"funasr_diarization_hotword_failed (rc={completed.returncode}): {err_tail}",
                "updated_at": now_iso(),
            }
            if write:
                write_json(output_json, payload)
                write_text_atomic(output_md, _render_markdown(payload))
            return payload

    segments, speakers = _extract_speaker_segments(raw)
    full_text = "".join(str(seg.get("text") or "") for seg in segments).strip()
    if not full_text:
        rows = raw.get("result") if isinstance(raw, dict) else []
        if isinstance(rows, list) and rows and isinstance(rows[0], dict):
            full_text = str(rows[0].get("text") or "").strip()

    payload = {
        "schema": SCHEMA,
        "ok": bool(segments or full_text),
        "status": "completed" if (segments or full_text) else "empty",
        "bundle_dir": str(root),
        "media_path": str(resolved_media),
        "worker_python": py_exec,
        "model": model,
        "spk_model": "cam++" if enable_diarization else "",
        "device": str((raw or {}).get("device") or device),
        "hotwords": used_hotwords,
        "hotword_count": len(used_hotwords),
        "segment_count": len(segments),
        "speaker_count": len(speakers),
        "speakers": speakers,
        "segments": segments,
        "text_preview": full_text[:600],
        "operator_boundary": {
            "local_only": True,
            "no_cloud_call": True,
            "biometric_centers_stripped_from_export": True,
            "person_identity_inferred": False,
        },
        "artifacts": {
            "json": "exports/funasr-diarization-hotword.json",
            "markdown": "exports/funasr-diarization-hotword.md",
        },
        "updated_at": now_iso(),
    }

    if write:
        write_json(output_json, payload)
        write_text_atomic(output_md, _render_markdown(payload))
        if manifest_path.is_file():
            manifest["funasr_diarization_hotword_json"] = "exports/funasr-diarization-hotword.json"
            manifest["funasr_diarization_hotword_markdown"] = "exports/funasr-diarization-hotword.md"
            manifest["funasr_diarization_hotword_summary"] = {
                "status": payload["status"],
                "ok": payload["ok"],
                "model": model,
                "spk_model": payload["spk_model"],
                "hotword_count": payload["hotword_count"],
                "speaker_count": payload["speaker_count"],
                "segment_count": payload["segment_count"],
                "updated_at": payload["updated_at"],
            }
            write_json(manifest_path, manifest)
    return payload


def _extract_speaker_segments(raw: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = raw.get("result") if isinstance(raw, dict) else []
    if not isinstance(rows, list):
        rows = [rows] if isinstance(rows, dict) else []
    segments: list[dict[str, Any]] = []
    speaker_stats: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        sentence_info = row.get("sentence_info")
        if isinstance(sentence_info, list) and sentence_info:
            for item in sentence_info:
                if not isinstance(item, dict):
                    continue
                start_s = round(float(item.get("start") or 0.0) / 1000.0, 3)
                end_s = round(float(item.get("end") or 0.0) / 1000.0, 3)
                spk_raw = item.get("spk")
                speaker = f"speaker_{int(spk_raw)}" if spk_raw is not None and str(spk_raw).strip() != "" else "speaker_unknown"
                text = str(item.get("text") or "").strip()
                if not text:
                    continue
                segments.append(
                    {
                        "index": len(segments) + 1,
                        "start": start_s,
                        "end": end_s,
                        "speaker": speaker,
                        "text": text,
                    }
                )
                stat = speaker_stats.setdefault(speaker, {"speaker": speaker, "segment_count": 0, "duration_seconds": 0.0})
                stat["segment_count"] += 1
                stat["duration_seconds"] = round(stat["duration_seconds"] + max(0.0, end_s - start_s), 3)
        elif row.get("text"):
            segments.append(
                {
                    "index": len(segments) + 1,
                    "start": 0.0,
                    "end": round(float(raw.get("duration_seconds") or 0.0), 3) if isinstance(raw, dict) else 0.0,
                    "speaker": "speaker_0",
                    "text": str(row.get("text") or "").strip(),
                }
            )
            stat = speaker_stats.setdefault("speaker_0", {"speaker": "speaker_0", "segment_count": 0, "duration_seconds": 0.0})
            stat["segment_count"] += 1
    speakers = sorted(speaker_stats.values(), key=lambda s: (-s["duration_seconds"], s["speaker"]))
    return segments, speakers


def _render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# FunASR Contextual Paraformer (Hotword) + CAM++ Speaker Diarization",
        "",
        f"- Status: `{payload.get('status')}` (`ok={payload.get('ok')}`)",
        f"- ASR Model: `{payload.get('model')}` | Diarization: `{payload.get('spk_model') or 'disabled'}`",
        f"- Speakers detected: `{payload.get('speaker_count', 0)}` | Segments: `{payload.get('segment_count', 0)}`",
        f"- Hotwords ({payload.get('hotword_count', 0)}): `{', '.join(payload.get('hotwords') or [])}`",
        "",
    ]
    if payload.get("speakers"):
        lines.extend(["## Speakers", "", "| Speaker | Segments | Duration (s) |", "|---|---:|---:|"])
        for s in payload["speakers"]:
            lines.append(f"| `{s['speaker']}` | {s['segment_count']} | {s['duration_seconds']} |")
        lines.append("")
    if payload.get("segments"):
        lines.extend(["## Speaker-Attributed Transcript (First 40 Segments)", "", "| # | Time | Speaker | Text |", "|---:|---|---|---|"])
        for seg in payload["segments"][:40]:
            txt = str(seg.get("text") or "").replace("|", "\\|").replace("\n", " ")
            lines.append(f"| {seg['index']} | `{seg['start']}s - {seg['end']}s` | `{seg['speaker']}` | {txt} |")
    if payload.get("error"):
        lines.extend(["", f"- Error: {payload['error']}"])
    return "\n".join(lines).rstrip() + "\n"
