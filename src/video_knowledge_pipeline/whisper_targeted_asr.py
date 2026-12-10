from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

from .asr_vad_dialect_guard import detect_cantonese_signal
from .asr_secondary_provenance import comparison_secondary
from .deictic_motion_roi import _resolve_ffmpeg, _resolve_source_video
from .models import now_iso
from .path_defaults import local_model_root
from .storage import read_json, write_json, write_text_atomic

SCHEMA = "video_knowledge_pipeline.whisper_targeted_asr.v1"

DEFAULT_WHISPER_MODEL_DIRS: tuple[str, ...] = ()


def select_whisper_target_windows(
    root: Path,
    *,
    max_windows: int = 8,
    merge_gap_seconds: float = 6.0,
    pad_seconds: float = 1.5,
) -> list[dict[str, Any]]:
    """Select hard dialect / accented-English / low-agreement conflict windows for targeted Whisper-large-v3."""
    guard_path = root / "asr-vad-dialect-guard.json"
    pack_path = root / "asr-consensus-adjudication-pack.json"

    raw_spans: list[dict[str, Any]] = []
    if guard_path.is_file():
        guard = read_json(guard_path)
        for adj in (guard.get("adjudications") or []):
            if not isinstance(adj, dict):
                continue
            dec = str(adj.get("decision") or "")
            p_txt = str(adj.get("primary_text") or "")
            s_txt = str(adj.get("secondary_text") or "")
            start = float(adj.get("start") or 0.0)
            end = float(adj.get("end") or start)
            if end <= start:
                continue
            reason = ""
            priority = 0
            lang_hint: str | None = None
            if dec == "block_ungrounded_secondary_ascii":
                reason = "ungrounded_ascii_english_conflict"
                priority = 3
                lang_hint = None  # auto handles code-switched zh+en best
            elif dec == "keep_primary_cantonese_protected":
                reason = "cantonese_dialect_protected"
                priority = 3
                lang_hint = "yue"
            elif dec == "candidate_secondary_or_review" and len(p_txt) >= 18 and len(s_txt) >= 18:
                # Long high-divergence conflict (e.g. fast nasal Cantonese or heavy accent)
                reason = "high_divergence_long_conflict"
                priority = 2
                lang_hint = "yue" if detect_cantonese_signal(p_txt)["markers"] else None
            if priority > 0:
                # Clamp overly wide cluster spans to focused sub-windows if cluster spans > 50s
                if (end - start) > 50.0:
                    continue
                raw_spans.append(
                    {
                        "cluster_id": str(adj.get("cluster_id") or ""),
                        "start": max(0.0, round(start - pad_seconds, 2)),
                        "end": round(end + pad_seconds, 2),
                        "reason": reason,
                        "priority": priority,
                        "language_hint": lang_hint,
                        "primary_excerpt": p_txt[:140],
                        "secondary_excerpt": s_txt[:140],
                    }
                )

    # Also inspect raw adjudication pack differences for long (>15 char) non-trivial diffs whose cluster span was >50s
    if pack_path.is_file():
        pack = read_json(pack_path)
        for d in (pack.get("differences") or []):
            if not isinstance(d, dict):
                continue
            p_txt = str(d.get("primary_text") or "").strip()
            s_txt = str(d.get("secondary_text") or "").strip()
            et = d.get("estimated_time") or {}
            start = float(et.get("start") or 0.0)
            end = float(et.get("end") or start)
            if end <= start or (end - start) > 45.0:
                continue
            yue = detect_cantonese_signal(p_txt)
            has_ascii = any(ch.isascii() and ch.isalpha() for ch in (p_txt + s_txt))
            if yue["protected"] or (has_ascii and len(p_txt) + len(s_txt) >= 10) or (len(p_txt) >= 16 and len(s_txt) >= 16):
                raw_spans.append(
                    {
                        "cluster_id": str(d.get("cluster_id") or d.get("diff_id") or ""),
                        "start": max(0.0, round(start - pad_seconds, 2)),
                        "end": round(end + pad_seconds, 2),
                        "reason": "cantonese_diff" if yue["protected"] else ("mixed_english_diff" if has_ascii else "heavy_divergence_diff"),
                        "priority": 3 if (yue["protected"] or has_ascii) else 2,
                        "language_hint": "yue" if yue["protected"] else None,
                        "primary_excerpt": p_txt[:140],
                        "secondary_excerpt": s_txt[:140],
                    }
                )

    if not raw_spans:
        return []

    raw_spans.sort(key=lambda x: (float(x["start"]), -int(x["priority"])))
    merged: list[dict[str, Any]] = []
    for sp in raw_spans:
        if merged and (sp["start"] - merged[-1]["end"]) <= merge_gap_seconds and (sp["end"] - merged[-1]["start"]) <= 45.0:
            cur = merged[-1]
            cur["end"] = max(cur["end"], sp["end"])
            cur["priority"] = max(cur["priority"], sp["priority"])
            if sp["reason"] not in cur["reasons"]:
                cur["reasons"].append(sp["reason"])
            if sp["cluster_id"] and sp["cluster_id"] not in cur["cluster_ids"]:
                cur["cluster_ids"].append(sp["cluster_id"])
            if sp["language_hint"] == "yue":
                cur["language_hint"] = "yue"
        else:
            merged.append(
                {
                    "start": sp["start"],
                    "end": sp["end"],
                    "priority": sp["priority"],
                    "reasons": [sp["reason"]],
                    "cluster_ids": [sp["cluster_id"]] if sp["cluster_id"] else [],
                    "language_hint": sp["language_hint"],
                    "primary_excerpt": sp["primary_excerpt"],
                    "secondary_excerpt": sp["secondary_excerpt"],
                }
            )

    merged.sort(key=lambda w: (-int(w["priority"]), float(w["start"])))
    selected = sorted(merged[: max(1, int(max_windows))], key=lambda w: float(w["start"]))
    for i, w in enumerate(selected, start=1):
        w["window_id"] = f"whisper-{i:02d}"
        w["duration"] = round(w["end"] - w["start"], 2)
    return selected


def resolve_local_whisper_model(model_path: str | Path | None = None, *, allow_turbo: bool = True) -> str | None:
    if model_path:
        p = Path(model_path).expanduser()
        if p.exists():
            return str(p.resolve())
    env_p = os.environ.get("LECTURE_WHISPER_MODEL_PATH", "").strip()
    if env_p and Path(env_p).exists():
        return str(Path(env_p).resolve())
    model_root = local_model_root()
    for cand in (
        model_root / "faster-whisper-large-v3",
        model_root / "faster-whisper-large-v3-turbo",
        *DEFAULT_WHISPER_MODEL_DIRS,
    ):
        p = Path(cand)
        if not allow_turbo and "turbo" in p.name:
            continue
        if p.is_dir() and (p / "model.bin").is_file():
            return str(p)
    # Check huggingface hub cache snapshots
    hub_candidates: list[Path] = []
    hf_hub_cache = os.environ.get("HF_HUB_CACHE", "").strip()
    if hf_hub_cache:
        hub_candidates.append(Path(hf_hub_cache).expanduser())
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        hub_candidates.append(Path(hf_home).expanduser() / "hub")
    hub_candidates.append(Path.home() / ".cache" / "huggingface" / "hub")
    for hub_root in hub_candidates:
        for pat in ("models--Systran--faster-whisper-large-v3/snapshots/*", "models--*whisper-large-v3*/snapshots/*"):
            for snap in sorted(hub_root.glob(pat)):
                if not allow_turbo and "turbo" in snap.parent.parent.name:
                    continue
                if (snap / "model.bin").is_file():
                    return str(snap)
    return None


def _extract_wav_clip(ffmpeg_bin: str, video_path: Path, start: float, duration: float, out_wav: Path) -> Path:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{max(0.0, start):.3f}",
        "-t",
        f"{max(0.5, duration):.3f}",
        "-i",
        str(video_path),
        "-ar",
        "16000",
        "-ac",
        "1",
        str(out_wav),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return out_wav


def run_whisper_targeted_asr(
    bundle_dir: str | Path,
    *,
    media_path: str | Path | None = None,
    model_path: str | Path | None = None,
    device: str = "cuda",
    compute_type: str = "float16",
    max_windows: int = 8,
    write: bool = True,
) -> dict[str, Any]:
    """Run local faster-whisper-large-v3 ONLY on targeted Cantonese/English/high-divergence conflict windows."""
    root = Path(bundle_dir).expanduser().resolve()
    manifest_path = root / "manifest.json"
    timeline_path = root / "timeline.json"
    if not timeline_path.exists():
        raise FileNotFoundError(f"timeline.json not found: {timeline_path}")

    manifest = read_json(manifest_path) if manifest_path.exists() else {}
    manifest = manifest if isinstance(manifest, dict) else {}
    timeline = read_json(timeline_path)
    timeline = timeline if isinstance(timeline, list) else []

    source_video = _resolve_source_video(root, manifest, timeline, media_path=media_path)
    consensus_path = root / "asr-consensus.json"
    consensus = read_json(consensus_path) if consensus_path.is_file() else {}
    consensus = consensus if isinstance(consensus, dict) else {}
    engine, _secondary = comparison_secondary(root, consensus)
    covered = engine == "faster_whisper" and consensus.get("secondary_scope") == "full"
    windows = [] if covered else select_whisper_target_windows(root, max_windows=max_windows)
    if not windows:
        status = ("skipped_already_covered_by_secondary_whisper" if covered
                  else "no_target_windows" if (root / "asr-consensus-adjudication-pack.json").is_file()
                  else "comparison_evidence_missing")
        report = {
            "schema": SCHEMA, "bundle_dir": str(root), "source_video_path": source_video,
            "status": status, "model_path": "", "windows": [],
            "summary": {"target_window_count": 0, "transcribed_count": 0, "updated_at": now_iso()},
        }
        if write:
            write_json(root / "whisper-targeted-asr.json", report)
            write_text_atomic(root / "whisper-targeted-asr.md", _render_markdown(report))
        return report
    resolved_model = resolve_local_whisper_model(model_path)

    if not resolved_model:
        report = {
            "schema": SCHEMA,
            "bundle_dir": str(root),
            "source_video_path": source_video,
            "status": "model_not_cached",
            "model_path": "",
            "summary": {
                "target_window_count": len(windows),
                "transcribed_count": 0,
                "reason": "Local faster-whisper-large-v3 model.bin not found; skipped gracefully without network download.",
                "updated_at": now_iso(),
            },
            "windows": windows,
        }
        if write:
            write_json(root / "whisper-targeted-asr.json", report)
            write_text_atomic(root / "whisper-targeted-asr.md", _render_markdown(report))
        return report

    if not source_video or not Path(source_video).is_file():
        report = {
            "schema": SCHEMA,
            "bundle_dir": str(root),
            "source_video_path": source_video,
            "status": "missing_source_video",
            "model_path": resolved_model,
            "summary": {"target_window_count": len(windows), "transcribed_count": 0, "updated_at": now_iso()},
            "windows": windows,
        }
        if write:
            write_json(root / "whisper-targeted-asr.json", report)
            write_text_atomic(root / "whisper-targeted-asr.md", _render_markdown(report))
        return report

    from faster_whisper import WhisperModel

    ffmpeg_bin = _resolve_ffmpeg()
    t_load0 = time.perf_counter()
    model = WhisperModel(resolved_model, device=device, compute_type=compute_type, local_files_only=True)
    load_ms = round((time.perf_counter() - t_load0) * 1000.0, 1)

    clips_dir = root / "whisper-targeted-clips"
    results: list[dict[str, Any]] = []
    for win in windows:
        wav = _extract_wav_clip(
            ffmpeg_bin,
            Path(source_video),
            float(win["start"]),
            float(win["duration"]),
            clips_dir / f"{win['window_id']}.wav",
        )
        t0 = time.perf_counter()
        # Run auto language first; if Cantonese hinted, also run explicit yue pass for comparison
        segs_auto, info_auto = model.transcribe(str(wav), language=None, beam_size=5, vad_filter=True)
        auto_text = " ".join(s.text.strip() for s in segs_auto if s.text.strip()).strip()
        yue_text = ""
        if win.get("language_hint") == "yue" and info_auto.language != "yue":
            segs_yue, _ = model.transcribe(str(wav), language="yue", beam_size=5, vad_filter=True)
            yue_text = " ".join(s.text.strip() for s in segs_yue if s.text.strip()).strip()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        results.append(
            {
                **win,
                "clip_path": str(wav),
                "detected_language": str(info_auto.language or ""),
                "language_probability": round(float(info_auto.language_probability or 0.0), 4),
                "whisper_auto_text": auto_text,
                "whisper_yue_text": yue_text,
                "preferred_whisper_text": yue_text if (win.get("language_hint") == "yue" and yue_text) else auto_text,
                "elapsed_ms": elapsed_ms,
                "status": "completed",
            }
        )

    report = {
        "schema": SCHEMA,
        "bundle_dir": str(root),
        "source_video_path": source_video,
        "status": "completed",
        "model_path": resolved_model,
        "summary": {
            "target_window_count": len(results),
            "transcribed_count": len(results),
            "model_load_ms": load_ms,
            "device": device,
            "compute_type": compute_type,
            "updated_at": now_iso(),
        },
        "windows": results,
    }

    if write:
        write_json(root / "whisper-targeted-asr.json", report)
        write_text_atomic(root / "whisper-targeted-asr.md", _render_markdown(report))
        manifest["whisper_targeted_asr_json"] = "whisper-targeted-asr.json"
        manifest["whisper_targeted_asr_markdown"] = "whisper-targeted-asr.md"
        manifest["whisper_targeted_asr_summary"] = {**report["summary"], "status": report["status"]}
        write_json(manifest_path, manifest)

    return report


def _render_markdown(report: dict[str, Any]) -> str:
    s = report.get("summary") or {}
    lines = [
        "# Targeted Whisper-large-v3 ASR Recovery Report",
        "",
        f"- Bundle: `{report.get('bundle_dir')}`",
        f"- Status: `{report.get('status')}`",
        f"- Model: `{report.get('model_path') or '(not cached)'}`",
        f"- Transcribed windows: `{s.get('transcribed_count', 0)}` / `{s.get('target_window_count', 0)}`",
        "",
    ]
    for w in report.get("windows") or []:
        lines.extend(
            [
                f"## {w.get('window_id')} · {w.get('start')}s - {w.get('end')}s (`{', '.join(w.get('reasons') or [])}`)",
                "",
                f"- Detected lang: `{w.get('detected_language', '')}` ({w.get('language_probability', 0)}) | elapsed: `{w.get('elapsed_ms', 0)}ms`",
                f"- Whisper auto: `{w.get('whisper_auto_text', '')}`",
            ]
        )
        if w.get("whisper_yue_text"):
            lines.append(f"- Whisper yue: `{w.get('whisper_yue_text')}`")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
