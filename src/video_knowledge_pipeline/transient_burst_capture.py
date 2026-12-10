from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path
from typing import Any

from .deictic_motion_roi import _is_local_vlm_config, _resolve_source_video
from .media_tools import require_ffmpeg as _resolve_ffmpeg
from .models import now_iso
from .p1_compressed_motion import scan_compressed_domain_spikes
from .storage import read_json, write_json, write_text_atomic
from .vision_api import call_vision_model, parse_model_json, resolve_provider_config

SCHEMA = "video_knowledge_pipeline.transient_burst_capture.v1"
_ASSET_MS_RE = re.compile(r"_(\d+)ms\.[a-zA-Z0-9]+$")


def detect_transient_pulses_from_rgb(
    frames_rgb: Any,
    *,
    fps: float = 2.0,
    min_peak_diff: float = 8.0,
    max_return_ratio: float = 0.30,
    min_changed_ratio: float = 0.06,
    pixel_change_threshold: int = 25,
    max_events: int = 8,
) -> list[dict[str, Any]]:
    """Detect short-lived A-B-A transient overlays (popups, alerts, toasts) from low-res RGB sequence.

    A normal slide switch is A -> B -> B (return_diff stays high).
    A transient flash modal/popup is A -> B -> A (peak_diff high AND return_diff low).
    """
    import numpy as np

    n = int(frames_rgb.shape[0]) if hasattr(frames_rgb, "shape") else len(frames_rgb)
    if n < 7:
        return []

    arr = np.asarray(frames_rgb, dtype=np.int16)
    offsets = [max(2, int(round(s * fps))) for s in (1.5, 2.5, 3.5, 4.5)]
    offsets = sorted(set(offsets))

    pulse_scores: list[tuple[int, float, float, float]] = []
    for i in range(offsets[0], n - offsets[0]):
        best_score = 0.0
        best_changed = 0.0
        best_ret_ratio = 1.0
        cur = arr[i]
        for off in offsets:
            pre_i = i - off
            post_i = i + off
            if pre_i < 0 or post_i >= n:
                continue
            pre = arr[pre_i]
            post = arr[post_i]
            ret_diff = float(np.abs(post - pre).mean())
            diff_pre_map = np.abs(cur - pre)
            peak_pre = float(diff_pre_map.mean())
            if peak_pre < min_peak_diff:
                continue
            peak_post = float(np.abs(cur - post).mean())
            peak_min = min(peak_pre, peak_post)
            if peak_min < min_peak_diff:
                continue
            ret_ratio = ret_diff / max(1e-6, peak_min)
            if ret_ratio > max_return_ratio:
                continue
            changed_ratio = float((diff_pre_map.max(axis=-1) > pixel_change_threshold).mean())
            if changed_ratio < min_changed_ratio:
                continue
            score = peak_min * (1.0 - ret_ratio)
            if score > best_score:
                best_score = score
                best_changed = changed_ratio
                best_ret_ratio = ret_ratio
        if best_score > 0.0:
            pulse_scores.append((i, best_score, best_changed, best_ret_ratio))

    if not pulse_scores:
        return []

    # Group contiguous transient frames (gap <= 2.5s)
    max_gap = max(2, int(round(2.5 * fps)))
    groups: list[list[tuple[int, float, float, float]]] = []
    for item in pulse_scores:
        if groups and (item[0] - groups[-1][-1][0]) <= max_gap:
            groups[-1].append(item)
        else:
            groups.append([item])

    events: list[dict[str, Any]] = []
    for g in groups:
        peak = max(g, key=lambda x: x[1])
        start_sec = round(g[0][0] / fps, 2)
        end_sec = round(g[-1][0] / fps, 2)
        peak_sec = round(peak[0] / fps, 2)
        events.append(
            {
                "start_sec": start_sec,
                "end_sec": end_sec,
                "duration_sec": round(max(1.0 / fps, end_sec - start_sec + (1.0 / fps)), 2),
                "peak_sec": peak_sec,
                "peak_score": round(peak[1], 3),
                "changed_pixel_ratio": round(peak[2], 4),
                "return_diff_ratio": round(peak[3], 4),
                "pulse_frame_count": len(g),
            }
        )

    events.sort(key=lambda e: (-float(e["peak_score"]), float(e["peak_sec"])))
    selected = sorted(events[: max(1, int(max_events))], key=lambda e: float(e["peak_sec"]))
    for idx, ev in enumerate(selected, start=1):
        ev["event_id"] = f"burst-{idx:02d}"
    return selected


def _stream_lowres_rgb(
    *,
    ffmpeg_bin: str,
    video_path: Path,
    fps: float = 2.0,
    width: int = 160,
    height: int = 90,
) -> Any:
    import numpy as np

    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"fps={fps:.4f},scale={width}:{height}",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, check=True, capture_output=True)
    raw = proc.stdout
    frame_bytes = width * height * 3
    n_frames = len(raw) // frame_bytes
    if n_frames <= 0:
        return np.zeros((0, height, width, 3), dtype=np.uint8)
    return np.frombuffer(raw[: n_frames * frame_bytes], dtype=np.uint8).reshape((n_frames, height, width, 3))


def _existing_keyframe_timestamps(root: Path, timeline: list[dict[str, Any]]) -> list[float]:
    ts: list[float] = []
    assets_dir = root / "assets"
    if assets_dir.is_dir():
        for fp in assets_dir.glob("*.jpg"):
            m = _ASSET_MS_RE.search(fp.name)
            if m:
                ts.append(int(m.group(1)) / 1000.0)
    if not ts:
        for row in timeline:
            if isinstance(row, dict) and row.get("midpoint") is not None:
                try:
                    ts.append(float(row["midpoint"]))
                except (TypeError, ValueError):
                    pass
    return sorted(set(ts))


def _extract_single_frame(ffmpeg_bin: str, video_path: Path, timestamp_sec: float, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{max(0.0, timestamp_sec):.3f}",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-q:v",
        "2",
        str(out_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return out_path


def _prepare_vlm_copy(src: Path, dst: Path, *, max_edge: int = 1280) -> Path:
    from PIL import Image

    with Image.open(src) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        longest = max(w, h)
        if longest > max_edge:
            scale = max_edge / float(longest)
            rgb = rgb.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.LANCZOS)
        rgb.save(dst, format="JPEG", quality=88)
    return dst


def _build_transient_vlm_prompt(ev: dict[str, Any]) -> str:
    return (
        "你是严格基于画面证据的多模态视频分析器。这张截图是系统通过 2fps 帧差突变检测捕获到的短促瞬时画面（例如一闪而过的安全告警弹窗、错误提示框或临时浮层）。\n"
        f"捕获时间窗：{ev['start_sec']:.2f}s - {ev['end_sec']:.2f}s（峰值帧 {ev['peak_sec']:.2f}s）\n"
        "请完整、逐字提取画面中出现的瞬时弹窗/提示内容，禁止省略编号、日期、域名、命令参数。只输出一个合法 JSON 对象：\n"
        "{\n"
        '  "overlay_present": true,\n'
        '  "overlay_type": "security_alert / error_modal / toast / notification / other",\n'
        '  "title": "弹窗标题原文",\n'
        '  "codes_or_ids": ["如 ALERT-CODE-XXXX 或错误码"],\n'
        '  "timestamps_or_deadlines": ["画面中出现的日期/到期时间原文"],\n'
        '  "commands_or_actions": ["画面中出现的命令、URL 或操作指令原文"],\n'
        '  "verbatim_text": "弹窗内全部可读文字逐字抄录",\n'
        '  "summary": "1-2 句简洁中文总结该瞬时弹窗的核心告警信息",\n'
        '  "uncertainty": []\n'
        "}\n"
    )


def run_transient_burst_capture(
    bundle_dir: str | Path,
    *,
    media_path: str | Path | None = None,
    scan_fps: float = 2.0,
    min_peak_diff: float = 8.0,
    max_return_ratio: float = 0.30,
    min_changed_ratio: float = 0.06,
    max_events: int = 8,
    only_uncovered: bool = True,
    execute_vlm: bool = False,
    allow_remote_vlm: bool = False,
    provider_config: dict[str, Any] | None = None,
    max_tokens: int = 1000,
    write: bool = True,
) -> dict[str, Any]:
    """Scan full video at 2fps low-res RGB to catch brief A-B-A transient flash modals missed by fixed sampling."""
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
    if not source_video or not Path(source_video).is_file():
        raise FileNotFoundError(f"source video not found: {source_video}")

    cfg = resolve_provider_config(provider_config)
    if execute_vlm and not _is_local_vlm_config(cfg) and not allow_remote_vlm:
        raise ValueError(
            f"Refusing remote VLM execution for provider={cfg.get('provider')} base_url={cfg.get('base_url')} "
            "without --allow-remote-vlm (local-only safety boundary)."
        )

    ffmpeg_bin = _resolve_ffmpeg()
    compressed_probe = scan_compressed_domain_spikes(source_video, max_spikes=max_events)
    t_scan0 = time.perf_counter()
    rgb = _stream_lowres_rgb(ffmpeg_bin=ffmpeg_bin, video_path=Path(source_video), fps=scan_fps)
    scan_ms = round((time.perf_counter() - t_scan0) * 1000.0, 1)

    events = detect_transient_pulses_from_rgb(
        rgb,
        fps=scan_fps,
        min_peak_diff=min_peak_diff,
        max_return_ratio=max_return_ratio,
        min_changed_ratio=min_changed_ratio,
        max_events=max_events,
    )
    existing_ts = _existing_keyframe_timestamps(root, timeline)
    out_root = root / "transient-burst-capture"

    captured_events: list[dict[str, Any]] = []
    for ev in events:
        covered = any((ev["start_sec"] - 0.25) <= kt <= (ev["end_sec"] + 0.25) for kt in existing_ts)
        ev["covered_by_existing_keyframes"] = covered
        ev["frame_path"] = ""
        ev["vlm"] = {"executed": False, "ok": False, "error": "", "parsed": None, "raw_content": ""}
        if only_uncovered and covered:
            ev["status"] = "already_covered"
            captured_events.append(ev)
            continue

        if write:
            raw_frame = _extract_single_frame(
                ffmpeg_bin,
                Path(source_video),
                float(ev["peak_sec"]),
                out_root / f"{ev['event_id']}_{int(round(ev['peak_sec'] * 1000)):08d}ms.jpg",
            )
            ev["frame_path"] = str(raw_frame)
            ev["status"] = "frame_captured"
            if execute_vlm:
                vlm_img = _prepare_vlm_copy(raw_frame, out_root / f"{ev['event_id']}_vlm.jpg")
                t0 = time.perf_counter()
                resp = call_vision_model(
                    provider_config=cfg,
                    prompt=_build_transient_vlm_prompt(ev),
                    image_paths=[str(vlm_img)],
                    max_tokens=max_tokens,
                )
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                raw_content = str(resp.get("content") or "")
                parsed = None
                parse_err = ""
                if resp.get("ok") and raw_content.strip():
                    try:
                        parsed = parse_model_json(raw_content)
                    except Exception as exc:
                        parse_err = str(exc)
                ev["vlm"] = {
                    "executed": True,
                    "ok": bool(resp.get("ok") and isinstance(parsed, dict)),
                    "provider": cfg.get("provider"),
                    "model": cfg.get("model"),
                    "elapsed_ms": elapsed_ms,
                    "error": str(resp.get("error") or parse_err or ""),
                    "parsed": parsed,
                    "raw_content": raw_content,
                }
                ev["status"] = "vlm_completed" if ev["vlm"]["ok"] else "vlm_failed"
        else:
            ev["status"] = "planned_no_write"
        captured_events.append(ev)

    uncovered_count = sum(1 for e in captured_events if not e.get("covered_by_existing_keyframes"))
    vlm_ok = sum(1 for e in captured_events if (e.get("vlm") or {}).get("ok"))
    report = {
        "schema": SCHEMA,
        "bundle_dir": str(root),
        "source_video_path": source_video,
        "status": "completed" if (not execute_vlm or vlm_ok == uncovered_count) else "partial",
        "summary": {
            "scanned_frames": int(rgb.shape[0]),
            "scan_fps": scan_fps,
            "scan_elapsed_ms": scan_ms,
            "detected_event_count": len(captured_events),
            "uncovered_event_count": uncovered_count,
            "vlm_ok_count": vlm_ok,
            "provider": cfg.get("provider"),
            "model": cfg.get("model"),
            "compressed_domain_available": bool(compressed_probe.get("available")),
            "compressed_spike_count": len(compressed_probe.get("spikes") or []),
            "updated_at": now_iso(),
        },
        "compressed_domain_spikes": compressed_probe,
        "events": captured_events,
    }

    if write:
        write_json(root / "transient-burst-capture.json", report)
        write_text_atomic(root / "transient-burst-capture.md", _render_markdown(report))
        updated_segs = _attach_events_to_timeline(timeline, captured_events)
        if updated_segs:
            write_json(timeline_path, timeline)
        manifest["transient_burst_capture_json"] = "transient-burst-capture.json"
        manifest["transient_burst_capture_markdown"] = "transient-burst-capture.md"
        manifest["transient_burst_capture_summary"] = {
            **report["summary"],
            "status": report["status"],
            "timeline_segments_updated": updated_segs,
        }
        write_json(manifest_path, manifest)

    return report


def _attach_events_to_timeline(timeline: list[dict[str, Any]], events: list[dict[str, Any]]) -> int:
    captured = [e for e in events if e.get("frame_path")]
    if not captured:
        return 0
    updated = 0
    for seg in timeline:
        if not isinstance(seg, dict):
            continue
        s0 = float(seg.get("start") or 0.0)
        s1 = float(seg.get("end") or 0.0)
        hits = [e for e in captured if float(e["end_sec"]) >= s0 and float(e["start_sec"]) <= s1]
        if not hits:
            continue
        seg["transient_burst_evidence"] = [
            {
                "event_id": e["event_id"],
                "start_sec": e["start_sec"],
                "end_sec": e["end_sec"],
                "peak_sec": e["peak_sec"],
                "frame_path": e["frame_path"],
                "parsed": (e.get("vlm") or {}).get("parsed"),
            }
            for e in hits
        ]
        updated += 1
    return updated


def _render_markdown(report: dict[str, Any]) -> str:
    s = report.get("summary") or {}
    lines = [
        "# Transient Burst Capture Report",
        "",
        f"- Bundle: `{report.get('bundle_dir')}`",
        f"- Status: `{report.get('status')}`",
        f"- Scanned: `{s.get('scanned_frames')}` frames @ `{s.get('scan_fps')} fps` in `{s.get('scan_elapsed_ms')}ms`",
        f"- Detected events: `{s.get('detected_event_count')}` (uncovered: `{s.get('uncovered_event_count')}`, VLM ok: `{s.get('vlm_ok_count')}`)",
        "",
    ]
    for ev in report.get("events") or []:
        lines.extend(
            [
                f"## {ev.get('event_id')} · {ev.get('start_sec')}s - {ev.get('end_sec')}s (peak {ev.get('peak_sec')}s, {ev.get('status')})",
                "",
                f"- Peak diff score: `{ev.get('peak_score')}` | Changed ratio: `{ev.get('changed_pixel_ratio')}` | Return diff ratio: `{ev.get('return_diff_ratio')}`",
                f"- Covered by existing keyframes: `{ev.get('covered_by_existing_keyframes')}`",
                f"- Captured frame: `{ev.get('frame_path') or '(none)'}`",
                "",
            ]
        )
        vlm = ev.get("vlm") or {}
        if vlm.get("executed"):
            lines.append(f"- VLM ok: `{vlm.get('ok')}` | elapsed: `{vlm.get('elapsed_ms')}ms` | error: `{vlm.get('error') or 'none'}`")
            if isinstance(vlm.get("parsed"), dict):
                lines.extend(["", "```json", json.dumps(vlm["parsed"], ensure_ascii=False, indent=2), "```", ""])
    return "\n".join(lines).rstrip() + "\n"
