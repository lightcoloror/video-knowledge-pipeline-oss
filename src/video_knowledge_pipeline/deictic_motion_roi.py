from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

from .media_async_client import _is_loopback_base_url
from .media_tools import require_ffmpeg as _resolve_ffmpeg
from .models import now_iso
from .storage import read_json, write_json, write_text_atomic
from .vision_api import call_vision_model, parse_model_json, resolve_provider_config

SCHEMA = "video_knowledge_pipeline.deictic_motion_roi.v1"

STRONG_DEICTIC_CUES: tuple[str, ...] = (
    "不要勾这个",
    "别勾这个",
    "千万不要勾",
    "勾上这个",
    "把它勾上",
    "不要点",
    "千万别点",
    "别点",
    "点右边",
    "点左边",
    "点这里",
    "看这里",
    "右上角",
    "左下角",
    "左上角",
    "右下角",
    "右边这个",
    "左边这个",
    "下面右边",
    "上面左边",
    "鼠标指代",
    "鼠标指带",
    "手势",
    "这个数",
    "减去这个数",
    "加上这个数",
    "几根手指",
    "比划",
    "千万别碰",
    "别碰",
    "不要碰",
    "拿走",
    "带走",
    "拿起",
    "指着",
    "这个物品",
    "右边那个",
    "左边那个",
    "手上拿着",
    "手里拿着",
    "哪个可以碰",
    "click this",
    "check this",
    "uncheck this",
    "don't click",
    "this button",
    "this number",
    "gesture",
    "look here",
)

SUPPORT_DEICTIC_CUES: tuple[str, ...] = (
    "改成",
    "勾选",
    "这个选项",
    "这个按钮",
    "这个开关",
    "这个数值",
    "右色",
    "右侧",
    "左侧",
)

REAL_OBJECT_DEICTIC_CUES: tuple[str, ...] = (
    "千万别碰",
    "别碰",
    "不要碰",
    "拿走",
    "带走",
    "拿起",
    "手上拿着",
    "手里拿着",
    "哪个可以碰",
    "这个物品",
    "右边那个",
    "左边那个",
)

UI_ONLY_DEICTIC_CUES: tuple[str, ...] = (
    "勾选",
    "勾选框",
    "按钮",
    "开关",
    "菜单",
    "输入框",
    "对话框",
)


def detect_deictic_windows(
    cues: list[dict[str, Any]],
    *,
    media_duration: float = 0.0,
    merge_gap_seconds: float = 14.0,
    pad_before_seconds: float = 1.5,
    pad_after_seconds: float = 4.5,
    min_window_weight: int = 2,
    max_windows: int = 6,
) -> list[dict[str, Any]]:
    """Detect transcript time windows containing strong visual/deictic references."""
    hits: list[dict[str, Any]] = []
    for idx, cue in enumerate(cues):
        text = str(cue.get("text") or cue.get("transcript") or "").strip()
        if not text:
            continue
        low = text.lower()
        strong = [kw for kw in STRONG_DEICTIC_CUES if kw in low]
        support = [kw for kw in SUPPORT_DEICTIC_CUES if kw in low]
        weight = len(strong) * 2 + len(support)
        if weight <= 0:
            continue
        start = _float(cue.get("start"))
        end = max(start + 0.5, _float(cue.get("end")))
        hits.append(
            {
                "cue_index": idx,
                "start": start,
                "end": end,
                "text": text,
                "strong_cues": strong,
                "support_cues": support,
                "weight": weight,
            }
        )

    if not hits:
        return []

    merged: list[dict[str, Any]] = []
    for hit in hits:
        if merged and (hit["start"] - merged[-1]["raw_end"]) <= merge_gap_seconds:
            cur = merged[-1]
            cur["raw_end"] = max(cur["raw_end"], hit["end"])
            cur["weight"] += hit["weight"]
            cur["matched_cues"].append(hit)
            cur["triggers"] = _dedupe(cur["triggers"] + hit["strong_cues"] + hit["support_cues"])
        else:
            merged.append(
                {
                    "raw_start": hit["start"],
                    "raw_end": hit["end"],
                    "weight": hit["weight"],
                    "triggers": _dedupe(hit["strong_cues"] + hit["support_cues"]),
                    "matched_cues": [hit],
                }
            )

    windows: list[dict[str, Any]] = []
    for raw in merged:
        if raw["weight"] < min_window_weight:
            continue
        start = max(0.0, round(raw["raw_start"] - pad_before_seconds, 2))
        end = round(raw["raw_end"] + pad_after_seconds, 2)
        if media_duration > 0:
            end = min(round(media_duration, 2), end)
        if end <= start + 0.5:
            continue
        transcript_lines = []
        for cue in cues:
            cs = _float(cue.get("start"))
            ce = _float(cue.get("end"))
            txt = str(cue.get("text") or cue.get("transcript") or "").strip()
            if txt and ce >= start and cs <= end:
                transcript_lines.append(f"[{cs:06.2f}s-{ce:06.2f}s] {txt}")
        windows.append(
            {
                "start": start,
                "end": end,
                "duration": round(end - start, 2),
                "weight": raw["weight"],
                "triggers": raw["triggers"],
                "matched_cue_count": len(raw["matched_cues"]),
                "transcript_lines": transcript_lines,
                "transcript_excerpt": "\n".join(transcript_lines),
            }
        )

    windows.sort(key=lambda w: (-int(w["weight"]), float(w["start"])))
    selected = sorted(windows[: max(1, int(max_windows))], key=lambda w: float(w["start"]))
    for wid, win in enumerate(selected, start=1):
        win["window_id"] = f"deictic-{wid:02d}"
    return selected


def compute_motion_roi_from_frames(
    frame_paths: list[Path],
    *,
    timestamps: list[float],
    grid_cols: int = 32,
    grid_rows: int = 18,
    pixel_diff_threshold: int = 18,
    active_cell_ratio: float = 0.32,
    pad_ratio: float = 0.18,
    min_crop_edge: int = 380,
    compact_area_threshold: float = 0.35,
    max_selected_frames: int = 8,
) -> dict[str, Any]:
    """Compute spatial active-motion ROI and peak-activity frame indices using Pillow + numpy."""
    import numpy as np
    from PIL import Image

    if not frame_paths:
        return {"status": "empty", "selected_indices": [], "crop_mode": "none", "roi_box": None}

    with Image.open(frame_paths[0]) as first:
        orig_w, orig_h = first.size

    work_w, work_h = 320, 180
    grays: list[np.ndarray] = []
    for fp in frame_paths:
        with Image.open(fp) as im:
            grays.append(np.asarray(im.convert("L").resize((work_w, work_h)), dtype=np.int16))

    cell_h = work_h // grid_rows
    cell_w = work_w // grid_cols
    cell_energy = np.zeros((grid_rows, grid_cols), dtype=np.float64)
    frame_motion_scores: list[float] = [0.0]

    for i in range(1, len(grays)):
        diff = np.abs(grays[i] - grays[i - 1])
        changed = (diff > pixel_diff_threshold).astype(np.float64)
        # Pool into grid_rows x grid_cols cells
        trimmed = changed[: cell_h * grid_rows, : cell_w * grid_cols]
        grid_delta = trimmed.reshape(grid_rows, cell_h, grid_cols, cell_w).mean(axis=(1, 3))
        cell_energy += grid_delta
        # Score by top-2% cell peak so tiny 3% PiP hand gestures register strongly
        top_k = max(1, int(grid_delta.size * 0.02))
        peak = float(np.partition(grid_delta.ravel(), -top_k)[-top_k:].mean())
        frame_motion_scores.append(round(peak, 6))

    max_cell = float(cell_energy.max()) if cell_energy.size else 0.0
    if max_cell > 0.015:
        active_mask = cell_energy >= (max_cell * active_cell_ratio)
        # Keep the dominant 8-connected motion cluster if it holds >= 65% of active energy
        # (drops brief stray cursor flicks while preserving multi-zone UI interaction spans)
        active_mask = _dominant_motion_mask(active_mask, cell_energy, dominance_ratio=0.65)
        ys, xs = np.where(active_mask)
        gx0, gx1 = int(xs.min()), int(xs.max()) + 1
        gy0, gy1 = int(ys.min()), int(ys.max()) + 1
        rx0 = int(round((gx0 / grid_cols) * orig_w))
        rx1 = int(round((gx1 / grid_cols) * orig_w))
        ry0 = int(round((gy0 / grid_rows) * orig_h))
        ry1 = int(round((gy1 / grid_rows) * orig_h))

        bw = max(min_crop_edge, rx1 - rx0)
        bh = max(min_crop_edge, ry1 - ry0)
        cx, cy = (rx0 + rx1) / 2.0, (ry0 + ry1) / 2.0
        pad_w = bw * (1.0 + 2.0 * pad_ratio)
        pad_h = bh * (1.0 + 2.0 * pad_ratio)
        x0 = max(0, int(round(cx - pad_w / 2.0)))
        y0 = max(0, int(round(cy - pad_h / 2.0)))
        x1 = min(orig_w, int(round(cx + pad_w / 2.0)))
        y1 = min(orig_h, int(round(cy + pad_h / 2.0)))
        area_ratio = round(((x1 - x0) * (y1 - y0)) / float(max(1, orig_w * orig_h)), 4)
        crop_mode = "compact_motion_roi" if area_ratio <= compact_area_threshold else "wide_ui_context"
        roi_box = [x0, y0, x1, y1]
    else:
        area_ratio = 1.0
        crop_mode = "wide_ui_context"
        roi_box = [0, 0, orig_w, orig_h]

    # Select up to max_selected_frames balancing temporal coverage + motion peaks + distinctness
    selected_indices = _select_informative_indices(
        grays,
        frame_motion_scores,
        roi_box=roi_box,
        orig_size=(orig_w, orig_h),
        work_size=(work_w, work_h),
        max_frames=max_selected_frames,
    )

    mid_col = max(1, grid_cols // 2)
    mid_px = max(1, work_w // 2)
    left_energy = round(float(cell_energy[:, :mid_col].mean()), 4) if cell_energy.size else 0.0
    right_energy = round(float(cell_energy[:, mid_col:].mean()), 4) if cell_energy.size else 0.0
    if len(grays) >= 2:
        left_net = round(float(np.abs(grays[-1][:, :mid_px] - grays[0][:, :mid_px]).mean()), 4)
        right_net = round(float(np.abs(grays[-1][:, mid_px:] - grays[0][:, mid_px:]).mean()), 4)
    else:
        left_net = 0.0
        right_net = 0.0
    if right_net > left_net * 1.15 and right_net > 0.5:
        dominant_half = "right"
    elif left_net > right_net * 1.15 and left_net > 0.5:
        dominant_half = "left"
    else:
        dominant_half = "balanced"

    return {
        "status": "ok",
        "original_size": [orig_w, orig_h],
        "roi_box": roi_box,
        "roi_area_ratio": area_ratio,
        "crop_mode": crop_mode,
        "max_cell_energy": round(max_cell, 4),
        "spatial_half_motion": {
            "left_motion_energy": left_energy,
            "right_motion_energy": right_energy,
            "left_net_change": left_net,
            "right_net_change": right_net,
            "dominant_half": dominant_half,
        },
        "frame_motion_scores": frame_motion_scores,
        "selected_indices": selected_indices,
        "selected_timestamps": [round(timestamps[i], 2) for i in selected_indices if i < len(timestamps)],
    }


def _dominant_motion_mask(active_mask: Any, cell_energy: Any, *, dominance_ratio: float = 0.65) -> Any:
    import numpy as np

    rows, cols = active_mask.shape
    visited = np.zeros((rows, cols), dtype=bool)
    components: list[tuple[float, list[tuple[int, int]]]] = []
    for r in range(rows):
        for c in range(cols):
            if not active_mask[r, c] or visited[r, c]:
                continue
            stack = [(r, c)]
            visited[r, c] = True
            cells: list[tuple[int, int]] = []
            energy = 0.0
            while stack:
                cr, cc = stack.pop()
                cells.append((cr, cc))
                energy += float(cell_energy[cr, cc])
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < rows and 0 <= nc < cols and active_mask[nr, nc] and not visited[nr, nc]:
                            visited[nr, nc] = True
                            stack.append((nr, nc))
            components.append((energy, cells))

    if len(components) <= 1:
        return active_mask
    total_energy = sum(e for e, _ in components)
    components.sort(key=lambda item: -item[0])
    top_energy, top_cells = components[0]
    if total_energy > 0 and (top_energy / total_energy) >= dominance_ratio:
        dom = np.zeros_like(active_mask)
        for r, c in top_cells:
            dom[r, c] = True
        return dom
    return active_mask


def _select_informative_indices(
    grays: list[Any],
    motion_scores: list[float],
    *,
    roi_box: list[int],
    orig_size: tuple[int, int],
    work_size: tuple[int, int],
    max_frames: int,
) -> list[int]:
    import numpy as np

    n = len(grays)
    if n <= max_frames:
        return list(range(n))

    orig_w, orig_h = orig_size
    work_w, work_h = work_size
    wx0 = max(0, int(roi_box[0] * work_w / max(1, orig_w)))
    wy0 = max(0, int(roi_box[1] * work_h / max(1, orig_h)))
    wx1 = min(work_w, max(wx0 + 4, int(roi_box[2] * work_w / max(1, orig_w))))
    wy1 = min(work_h, max(wy0 + 4, int(roi_box[3] * work_h / max(1, orig_h))))

    # Compute ROI-local frame difference to capture held states right AFTER motion peaks
    roi_patches = [g[wy0:wy1, wx0:wx1] for g in grays]
    chosen = [0, n - 1]

    # Greedily add frames that maximize minimum visual distance inside ROI to already-chosen frames
    # weighted slightly by local motion activity so transitions and distinct held poses are captured
    while len(chosen) < max_frames:
        best_idx = -1
        best_score = -1.0
        for i in range(1, n - 1):
            if i in chosen:
                continue
            min_visual_diff = min(
                float(np.abs(roi_patches[i] - roi_patches[c]).mean()) for c in chosen
            )
            min_time_gap = min(abs(i - c) for c in chosen)
            # Combine visual novelty inside ROI + temporal spread + local activity bonus
            activity = motion_scores[i] if i < len(motion_scores) else 0.0
            prev_act = motion_scores[i - 1] if i - 1 >= 0 and i - 1 < len(motion_scores) else 0.0
            # Peak OR immediate post-motion settle frame (e.g. hand held steady after raising)
            settle_bonus = 1.0 + 0.35 * max(activity, prev_act)
            spread_bonus = min(1.0, min_time_gap / 2.0)
            score = min_visual_diff * settle_bonus * (0.4 + 0.6 * spread_bonus)
            if score > best_score:
                best_score = score
                best_idx = i
        if best_idx < 0:
            break
        chosen.append(best_idx)

    return sorted(chosen)


def _save_prepared_roi_frames(
    frame_paths: list[Path],
    timestamps: list[float],
    roi_info: dict[str, Any],
    out_dir: Path,
    *,
    compact_max_edge: int = 768,
    wide_max_edge: int = 1280,
    jpeg_quality: int = 86,
) -> tuple[list[str], str]:
    from PIL import Image, ImageDraw

    out_dir.mkdir(parents=True, exist_ok=True)
    crop_mode = str(roi_info.get("crop_mode") or "wide_ui_context")
    roi_box = roi_info.get("roi_box")
    selected_indices: list[int] = list(roi_info.get("selected_indices") or [])

    saved_paths: list[str] = []
    sheet_tiles: list[tuple[Any, str]] = []

    for rank, idx in enumerate(selected_indices, start=1):
        src = frame_paths[idx]
        ts = timestamps[idx]
        with Image.open(src) as im:
            rgb = im.convert("RGB")
            if crop_mode == "compact_motion_roi" and roi_box and len(roi_box) == 4:
                work = rgb.crop(tuple(int(v) for v in roi_box))
                target_edge = compact_max_edge
            else:
                work = rgb
                target_edge = wide_max_edge

            w, h = work.size
            longest = max(w, h)
            if crop_mode == "compact_motion_roi" and longest < target_edge:
                scale = target_edge / float(max(1, longest))
                work = work.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.LANCZOS)
            elif longest > target_edge:
                scale = target_edge / float(longest)
                work = work.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.LANCZOS)

            label = f"F{rank:02d}  t={ts:.1f}s"
            draw = ImageDraw.Draw(work)
            draw.rectangle([8, 8, 178, 36], fill=(10, 15, 28))
            draw.text((14, 14), label, fill=(255, 240, 80))

            out_path = out_dir / f"roi_frame_{rank:02d}_{int(round(ts * 1000)):08d}ms.jpg"
            work.save(out_path, format="JPEG", quality=jpeg_quality)
            saved_paths.append(str(out_path))
            sheet_tiles.append((work.copy(), label))

    contact_sheet_path = ""
    if sheet_tiles:
        cols = min(4, len(sheet_tiles))
        rows = (len(sheet_tiles) + cols - 1) // cols
        tw, th = 480, 320
        sheet = Image.new("RGB", (cols * tw, rows * th), (15, 23, 42))
        for i, (tile, _lbl) in enumerate(sheet_tiles):
            tile.thumbnail((tw - 8, th - 8), Image.Resampling.LANCZOS)
            ox = (i % cols) * tw + (tw - tile.width) // 2
            oy = (i // cols) * th + (th - tile.height) // 2
            sheet.paste(tile, (ox, oy))
        sheet_file = out_dir / "contact-sheet.jpg"
        sheet.save(sheet_file, format="JPEG", quality=85)
        contact_sheet_path = str(sheet_file)

    return saved_paths, contact_sheet_path


def _is_real_object_deictic_window(window: dict[str, Any]) -> bool:
    """Return True when transcript/triggers describe physical object interaction rather than desktop UI controls."""
    haystack = " ".join(
        [str(x) for x in (window.get("triggers") or [])]
        + [str(window.get("transcript_excerpt") or "")]
    )
    has_real = any(cue in haystack for cue in REAL_OBJECT_DEICTIC_CUES)
    has_ui_only = any(cue in haystack for cue in UI_ONLY_DEICTIC_CUES)
    return has_real and not has_ui_only


def _select_real_object_vlm_frames(
    frame_paths: list[str],
    timestamps: list[float],
    *,
    max_keep: int = 5,
) -> tuple[list[str], list[float]]:
    """Keep 4-5 evenly anchored frames (first/mid/last) so compact VLMs compare left vs right state cleanly."""
    if len(frame_paths) <= max_keep:
        return list(frame_paths), list(timestamps)
    cap = max(2, int(max_keep))
    last = len(frame_paths) - 1
    chosen_idx = sorted({round(i * last / float(cap - 1)) for i in range(cap)})
    sel_paths = [frame_paths[i] for i in chosen_idx]
    sel_ts = [timestamps[i] for i in chosen_idx if i < len(timestamps)]
    return sel_paths, sel_ts


def _build_deictic_vlm_prompt(
    window: dict[str, Any],
    roi_info: dict[str, Any],
    *,
    selected_timestamps: list[float] | None = None,
) -> str:
    crop_mode = str(roi_info.get("crop_mode") or "wide_ui_context")
    ts_list = selected_timestamps if selected_timestamps is not None else (roi_info.get("selected_timestamps") or [])
    frame_times = ", ".join(f"F{i:02d}={t:.1f}s" for i, t in enumerate(ts_list, start=1))
    if _is_real_object_deictic_window(window):
        half_info = roi_info.get("spatial_half_motion") or {}
        return (
            "你是严格基于实拍画面的物理物品交互取证器。禁止猜测桌面勾选框、输入框或未出现的物体。\n"
            "注意：以下是有序实拍独立高清关键帧（非软件截图）。请逐帧对比桌面/手中左右两侧实体物品的变化：\n"
            f"- 像素空间半区运动统计（辅助锚点）：{json.dumps(half_info, ensure_ascii=False)}\n"
            f"- 时间窗：{window['start']:.2f}s - {window['end']:.2f}s | 有序帧：{frame_times}\n"
            f"- 口播转写（可能含同音误差，请以画面实体为准）：\n{window.get('transcript_excerpt') or '(无)'}\n\n"
            "核心核查任务（对比首帧、中段动作帧、末帧）：\n"
            "1. 左侧与右侧各有哪些真实可见的物理物品（如水杯/搪瓷杯、鼠标、手机、键盘、瓶子等）？\n"
            "2. 哪个方位的哪个物品只是被手指向/提醒“千万别碰/不要碰”，但始终留在原地未被拿走？\n"
            "3. 哪个物品被真实用手拿起/握在手里/从桌面拿走（导致该半区前后画面明显变化）？\n"
            "4. 若口播出现明显误听（如把某物体念成“卡车”），请结合真实画面在 `deictic_resolutions` 中指明真实物体名称。\n"
            "只输出一个合法 JSON 对象：\n"
            "{\n"
            '  "deictic_resolutions": [\n'
            '    {"spoken_phrase": "口播指代短语", "target": "真实实体物品名称与左右方位（如 桌面左侧黑色鼠标 / 右侧白色杯子）", "action_or_status": "指向未碰/拿起带走/放在桌面", "timestamp_sec": 0.0, "evidence_frames": ["F01"]}\n'
            "  ],\n"
            '  "state_changes": [\n'
            '    {"target": "物理物品名", "before": "起始位置（如 桌面右侧）", "after": "结束位置（如 被右手拿起/移离桌面）", "confirmed_applied": true, "timestamp_sec": 0.0}\n'
            "  ],\n"
            '  "visual_gesture_or_count": {"present": true, "observations": [{"timestamp_sec": 0.0, "frame_id": "F01", "gesture_description": "手势指向或抓握动作", "number_value": null}], "computed_answer": null},\n'
            '  "summary": "用 2-4 句明确写出：未碰/留原地的物品（含左右） vs 真实拿起/带走的物品（含左右）与前后帧依据。",\n'
            '  "uncertainty": ["若存在遮挡或模糊无法确认请如实列出，否则空数组"]\n'
            "}\n"
        )
    mode_note = (
        "这些图片是系统根据像素帧差自动定位并放大裁切的局部运动区域（如画中画人物手势或局部控件），每张图左上角已标出帧号与时间戳。"
        if crop_mode == "compact_motion_roi"
        else "这些图片是按时间顺序抽取的完整操作界面关键帧，每张图左上角已标出帧号与时间戳，请注意观察鼠标光标位置、勾选框状态变化、输入框数值变化以及底部状态栏。"
    )
    return (
        "你是严格基于画面证据的多模态视频分析器。禁止猜测或编造画面中看不清的内容。\n"
        f"{mode_note}\n"
        f"时间窗：{window['start']:.2f}s - {window['end']:.2f}s\n"
        f"有序帧列表：{frame_times}\n"
        f"该时间窗内的口播转写（含指代词）：\n{window.get('transcript_excerpt') or '(无)'}\n\n"
        "特别注意：如果口播明确提出基于画面手势/数字的计算（如“这个数减去这个数”），必须根据你在画面中观测到的 `number_value` 亲自算出结果并填入 `computed_answer`（例如 5 减 2 填 3）；若无计算请求则填 null。\n"
        "请只输出一个合法 JSON 对象（不要加多余解释），字段严格如下：\n"
        "{\n"
        '  "deictic_resolutions": [\n'
        '    {"spoken_phrase": "口播指代短语", "target": "画面中真实对应的元素/按钮/选项/手势", "action_or_status": "悬停未点/真实勾选/修改数值/比出手势数字等", "timestamp_sec": 0.0, "evidence_frames": ["F01"]}\n'
        "  ],\n"
        '  "state_changes": [\n'
        '    {"target": "控件或参数名", "before": "变化前", "after": "变化后", "confirmed_applied": true, "timestamp_sec": 0.0}\n'
        "  ],\n"
        '  "visual_gesture_or_count": {\n'
        '    "present": false,\n'
        '    "observations": [{"timestamp_sec": 0.0, "frame_id": "F01", "gesture_description": "", "number_value": null}],\n'
        '    "computed_answer": null\n'
        "  },\n"
        '  "summary": "用 2-4 句简洁中文总结该窗口内真实可见的操作、指代绑定与最终生效状态或手势识别结果",\n'
        '  "uncertainty": ["若有任何遮挡、模糊或无法确认之处，如实列出，否则空数组"]\n'
        "}\n"
    )


def run_deictic_motion_roi(
    bundle_dir: str | Path,
    *,
    media_path: str | Path | None = None,
    sample_fps: float = 1.0,
    max_raw_frames: int = 75,
    max_vlm_frames: int = 8,
    max_windows: int = 6,
    execute_vlm: bool = False,
    allow_remote_vlm: bool = False,
    provider_config: dict[str, Any] | None = None,
    max_tokens: int = 1200,
    write: bool = True,
) -> dict[str, Any]:
    """Trigger high-frequency motion-ROI sampling on deictic transcript windows and optionally run local VLM."""
    root = Path(bundle_dir).expanduser().resolve()
    manifest_path = root / "manifest.json"
    timeline_path = root / "timeline.json"
    if not timeline_path.exists():
        raise FileNotFoundError(f"timeline.json not found: {timeline_path}")

    manifest = read_json(manifest_path) if manifest_path.exists() else {}
    manifest = manifest if isinstance(manifest, dict) else {}
    timeline = read_json(timeline_path)
    timeline = timeline if isinstance(timeline, list) else []

    cues = _load_transcript_cues(root, timeline)
    media_duration = _media_duration(manifest, timeline, cues)
    source_video = _resolve_source_video(root, manifest, timeline, media_path=media_path)
    windows = detect_deictic_windows(
        cues,
        media_duration=media_duration,
        max_windows=max_windows,
    )

    cfg = resolve_provider_config(provider_config)
    vlm_is_local = _is_local_vlm_config(cfg)
    if execute_vlm and not vlm_is_local and not allow_remote_vlm:
        raise ValueError(
            f"Refusing remote VLM execution for provider={cfg.get('provider')} base_url={cfg.get('base_url')} "
            "without --allow-remote-vlm (local-only safety boundary)."
        )

    ffmpeg_bin = _resolve_ffmpeg()
    work_root = root / "deictic-motion-roi"
    window_results: list[dict[str, Any]] = []

    for win in windows:
        wid = win["window_id"]
        win_dir = work_root / wid
        raw_dir = win_dir / "raw"
        roi_dir = win_dir / "roi"

        entry: dict[str, Any] = {
            **win,
            "roi": {},
            "prepared_frame_paths": [],
            "contact_sheet_path": "",
            "vlm": {"executed": False, "ok": False, "error": "", "parsed": None, "raw_content": ""},
        }

        if not source_video or not Path(source_video).is_file():
            entry["status"] = "missing_source_video"
            window_results.append(entry)
            continue

        if write:
            raw_frames, raw_timestamps = _extract_window_frames(
                ffmpeg_bin=ffmpeg_bin,
                video_path=Path(source_video),
                start=float(win["start"]),
                duration=float(win["duration"]),
                sample_fps=sample_fps,
                max_raw_frames=max_raw_frames,
                out_dir=raw_dir,
            )
            roi_info = compute_motion_roi_from_frames(
                raw_frames,
                timestamps=raw_timestamps,
                max_selected_frames=max_vlm_frames,
            )
            prepared_paths, contact_sheet = _save_prepared_roi_frames(
                raw_frames,
                raw_timestamps,
                roi_info,
                roi_dir,
            )
            entry["roi"] = roi_info
            entry["raw_frame_count"] = len(raw_frames)
            entry["prepared_frame_paths"] = prepared_paths
            entry["contact_sheet_path"] = contact_sheet
            entry["status"] = "roi_extracted"

            if execute_vlm and prepared_paths:
                vlm_frames = list(prepared_paths)
                vlm_timestamps = list(roi_info.get("selected_timestamps") or [])
                if _is_real_object_deictic_window(win):
                    vlm_frames, vlm_timestamps = _select_real_object_vlm_frames(
                        vlm_frames,
                        vlm_timestamps,
                        max_keep=5,
                    )
                prompt = _build_deictic_vlm_prompt(win, roi_info, selected_timestamps=vlm_timestamps)
                t0 = time.perf_counter()
                resp = call_vision_model(
                    provider_config=cfg,
                    prompt=prompt,
                    image_paths=vlm_frames,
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
                entry["vlm"] = {
                    "executed": True,
                    "ok": bool(resp.get("ok") and isinstance(parsed, dict)),
                    "provider": cfg.get("provider"),
                    "model": cfg.get("model"),
                    "base_url": cfg.get("base_url"),
                    "elapsed_ms": elapsed_ms,
                    "error": str(resp.get("error") or parse_err or ""),
                    "finish_reason": str(resp.get("finish_reason") or ""),
                    "parsed": parsed,
                    "raw_content": raw_content,
                }
                entry["status"] = "vlm_completed" if entry["vlm"]["ok"] else "vlm_failed"
        else:
            entry["status"] = "planned_no_write"

        window_results.append(entry)

    summary = {
        "window_count": len(window_results),
        "roi_extracted_count": sum(1 for w in window_results if w.get("prepared_frame_paths")),
        "vlm_executed_count": sum(1 for w in window_results if (w.get("vlm") or {}).get("executed")),
        "vlm_ok_count": sum(1 for w in window_results if (w.get("vlm") or {}).get("ok")),
        "provider": cfg.get("provider"),
        "model": cfg.get("model"),
        "local_only_enforced": not allow_remote_vlm,
        "updated_at": now_iso(),
    }

    report = {
        "schema": SCHEMA,
        "bundle_dir": str(root),
        "source_video_path": source_video,
        "status": _overall_status(window_results, execute_vlm=execute_vlm),
        "summary": summary,
        "windows": window_results,
    }

    if write:
        json_path = root / "deictic-motion-roi.json"
        md_path = root / "deictic-motion-roi.md"
        write_json(json_path, report)
        write_text_atomic(md_path, _render_markdown(report))

        # Attach structured VLM observations back into overlapping timeline segments
        timeline_updated = _attach_to_timeline(timeline, window_results)
        if timeline_updated:
            write_json(timeline_path, timeline)

        manifest["deictic_motion_roi_json"] = "deictic-motion-roi.json"
        manifest["deictic_motion_roi_markdown"] = "deictic-motion-roi.md"
        manifest["deictic_motion_roi_summary"] = {
            **summary,
            "status": report["status"],
            "timeline_segments_updated": timeline_updated,
        }
        write_json(manifest_path, manifest)

    return report


def _extract_window_frames(
    *,
    ffmpeg_bin: str,
    video_path: Path,
    start: float,
    duration: float,
    sample_fps: float,
    max_raw_frames: int,
    out_dir: Path,
) -> tuple[list[Path], list[float]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("raw_*.jpg"):
        old.unlink(missing_ok=True)

    eff_fps = float(sample_fps or 1.0)
    if duration > 0 and duration * eff_fps > max_raw_frames:
        eff_fps = max(0.25, max_raw_frames / duration)

    pattern = str(out_dir / "raw_%04d.jpg")
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{start:.3f}",
        "-t",
        f"{max(0.5, duration):.3f}",
        "-i",
        str(video_path),
        "-vf",
        f"fps={eff_fps:.4f}",
        "-q:v",
        "3",
        pattern,
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    frames = sorted(out_dir.glob("raw_*.jpg"))
    timestamps = [round(start + (i / eff_fps), 2) for i in range(len(frames))]
    return frames, timestamps


def _attach_to_timeline(timeline: list[dict[str, Any]], windows: list[dict[str, Any]]) -> int:
    updated = 0
    completed = [w for w in windows if (w.get("vlm") or {}).get("ok")]
    if not completed:
        return 0
    for seg in timeline:
        if not isinstance(seg, dict):
            continue
        s0 = _float(seg.get("start"))
        s1 = _float(seg.get("end"))
        overlapping = [w for w in completed if float(w["end"]) >= s0 and float(w["start"]) <= s1]
        if not overlapping:
            continue
        seg["deictic_motion_roi_evidence"] = [
            {
                "window_id": w["window_id"],
                "start": w["start"],
                "end": w["end"],
                "crop_mode": (w.get("roi") or {}).get("crop_mode"),
                "roi_box": (w.get("roi") or {}).get("roi_box"),
                "frame_paths": w.get("prepared_frame_paths") or [],
                "parsed": (w.get("vlm") or {}).get("parsed"),
            }
            for w in overlapping
        ]
        updated += 1
    return updated


def _load_transcript_cues(root: Path, timeline: list[dict[str, Any]]) -> list[dict[str, Any]]:
    norm_path = root / "normalized-transcript.json"
    if norm_path.exists():
        data = read_json(norm_path)
        if isinstance(data, dict):
            segs = data.get("segments") or data.get("cues") or []
            if isinstance(segs, list) and segs:
                return [s for s in segs if isinstance(s, dict)]
        elif isinstance(data, list) and data:
            return [s for s in data if isinstance(s, dict)]
    return [
        {"start": row.get("start", 0), "end": row.get("end", 0), "text": row.get("transcript") or ""}
        for row in timeline
        if isinstance(row, dict)
    ]


def _media_duration(manifest: dict[str, Any], timeline: list[dict[str, Any]], cues: list[dict[str, Any]]) -> float:
    for row in timeline:
        dur = _float(row.get("video_duration_seconds"))
        if dur > 0:
            return dur
    end_t = max([_float(r.get("end")) for r in timeline] + [_float(c.get("end")) for c in cues] + [0.0])
    return end_t


def _resolve_source_video(
    root: Path,
    manifest: dict[str, Any],
    timeline: list[dict[str, Any]],
    *,
    media_path: str | Path | None = None,
) -> str:
    candidates: list[str] = []
    if media_path:
        candidates.append(str(media_path))
    for key in ("source_media_path", "media_path", "video_path"):
        if manifest.get(key):
            candidates.append(str(manifest[key]))
    sp = manifest.get("source_package")
    if isinstance(sp, dict):
        for key in ("source_media_path", "media_path", "video_path", "input_media"):
            if sp.get(key):
                candidates.append(str(sp[key]))
    sa_path = root / "source-artifacts.json"
    if sa_path.exists():
        sa = read_json(sa_path)
        if isinstance(sa, dict):
            for v in _walk_strings(sa):
                if v.lower().endswith((".mp4", ".mkv", ".mov", ".webm")):
                    candidates.append(v)
    for row in timeline:
        vk = str(row.get("video_key") or "")
        if vk:
            candidates.append(vk)
            break
    for cand in candidates:
        p = Path(cand).expanduser()
        if p.is_file():
            return str(p.resolve())
    return candidates[0] if candidates else ""


def _walk_strings(obj: Any) -> list[str]:
    out: list[str] = []
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            out.extend(_walk_strings(v))
    elif isinstance(obj, list):
        for v in obj:
            out.extend(_walk_strings(v))
    return out


def _is_local_vlm_config(cfg: dict[str, Any]) -> bool:
    provider = str(cfg.get("provider") or "").strip().lower()
    base_url = str(cfg.get("base_url") or "").strip()
    if provider == "fixture":
        return True
    if provider in {"local_vlm", "local_qwen_vl"} and _is_loopback_base_url(base_url):
        return True
    return _is_loopback_base_url(base_url)


def _overall_status(windows: list[dict[str, Any]], *, execute_vlm: bool) -> str:
    if not windows:
        return "no_deictic_windows_detected"
    if not execute_vlm:
        return "roi_extracted" if any(w.get("prepared_frame_paths") for w in windows) else "planned"
    ok_count = sum(1 for w in windows if (w.get("vlm") or {}).get("ok"))
    if ok_count == len(windows):
        return "completed"
    if ok_count > 0:
        return "partial"
    return "vlm_failed"


def _render_markdown(report: dict[str, Any]) -> str:
    summary = report.get("summary") or {}
    lines = [
        "# Deictic Motion ROI Temporal Visual Report",
        "",
        f"- Bundle: `{report.get('bundle_dir', '')}`",
        f"- Source video: `{report.get('source_video_path', '')}`",
        f"- Status: `{report.get('status', '')}`",
        f"- Triggered windows: `{summary.get('window_count', 0)}`",
        f"- VLM ok / executed: `{summary.get('vlm_ok_count', 0)}` / `{summary.get('vlm_executed_count', 0)}` (`{summary.get('provider', '')}` / `{summary.get('model', '')}`)",
        "",
    ]
    for w in report.get("windows") or []:
        roi = w.get("roi") or {}
        vlm = w.get("vlm") or {}
        lines.extend(
            [
                f"## {w.get('window_id')} · {w.get('start')}s - {w.get('end')}s ({w.get('status')})",
                "",
                f"- Triggers: `{', '.join(w.get('triggers') or [])}` (weight={w.get('weight')})",
                f"- Crop mode: `{roi.get('crop_mode')}` | ROI box: `{roi.get('roi_box')}` | Area ratio: `{roi.get('roi_area_ratio')}`",
                f"- Selected timestamps: `{roi.get('selected_timestamps')}`",
                f"- Contact sheet: `{w.get('contact_sheet_path')}`",
                "",
            ]
        )
        if vlm.get("executed"):
            lines.append(f"- VLM ok: `{vlm.get('ok')}` | elapsed: `{vlm.get('elapsed_ms')}ms` | error: `{vlm.get('error') or 'none'}`")
            parsed = vlm.get("parsed")
            if isinstance(parsed, dict):
                lines.append("")
                lines.append("```json")
                lines.append(json.dumps(parsed, ensure_ascii=False, indent=2))
                lines.append("```")
            elif vlm.get("raw_content"):
                lines.append("")
                lines.append("Raw VLM output:")
                lines.append("```")
                lines.append(str(vlm.get("raw_content"))[:2000])
                lines.append("```")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _float(val: Any) -> float:
    try:
        return float(val or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out
