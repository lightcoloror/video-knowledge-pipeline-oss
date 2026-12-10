from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from .models import now_iso
from .storage import write_json, write_text_atomic

_SENSEVOICE_TAG_RE = re.compile(r"<\|([^|<>]+)\|>")
_LANG_TAGS = {"zh", "en", "ja", "ko", "yue", "auto"}
_EMOTION_TAGS = {"happy", "sad", "angry", "neutral", "fearful", "disgusted", "surprised", "emo_unknown"}
_STRUCTURAL_TAGS = {"withitn", "woitn", "speech", "nospeech", "punc", "itn"}
_SDH_CONTINUOUS_KEYS = {"bgm", "music", "backgroundmusic", "instrumental"}
_SDH_EVENT_LABELS_ZH: dict[str, str] = {
    "bgm": "背景音乐",
    "music": "音乐",
    "backgroundmusic": "背景音乐",
    "instrumental": "伴奏音乐",
    "cough": "咳嗽声",
    "laughter": "笑声",
    "applause": "掌声",
    "sneeze": "打喷嚏声",
    "cry": "哭声",
    "bell": "铃声",
    "ring": "铃声",
    "doorbell": "门铃声",
    "sigh": "叹气声",
    "gasp": "倒吸气声",
}
_DIFF_OR_ERROR_CUE_RE = re.compile(
    r"(^[-+]\s+|ERROR|EXIT\s*CODE|Out of Memory|RuntimeError|DROP\s+TABLE|禁止|错误|作废|请求超时|REQUEST_TIMEOUT|ALLOW_UNVERIFIED|=)",
    re.IGNORECASE,
)


def parse_sensevoice_rich_tags(raw_text: str) -> dict[str, Any]:
    """Parse SenseVoice `<|lang|><|EMO|><|EVENT|><|itn|>` tags without losing non-speech events."""
    raw = str(raw_text or "")
    tags = _SENSEVOICE_TAG_RE.findall(raw)
    language = ""
    emotion = ""
    audio_events: list[str] = []
    raw_tags: list[str] = []
    for tag in tags:
        clean = tag.strip()
        if not clean:
            continue
        raw_tags.append(f"<|{clean}|>")
        compact = re.sub(r"\s+", "", clean)
        lowered = compact.lower()
        if lowered in _LANG_TAGS:
            language = lowered
        elif lowered in _EMOTION_TAGS:
            emotion = lowered
        elif lowered in _STRUCTURAL_TAGS:
            continue
        elif compact not in audio_events:
            audio_events.append(compact)
    clean_text = _SENSEVOICE_TAG_RE.sub("", raw).strip()
    clean_text = re.sub(r"\s{2,}", " ", clean_text)
    return {
        "language": language,
        "emotion": emotion,
        "audio_events": audio_events,
        "raw_tags": raw_tags,
        "clean_text": clean_text,
    }


def extract_sdh_audio_events(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collect non-neutral emotions and non-speech audio events from normalized/guarded segments."""
    out: list[dict[str, Any]] = []
    for idx, seg in enumerate(segments):
        if not isinstance(seg, dict):
            continue
        meta = seg.get("metadata") if isinstance(seg.get("metadata"), dict) else {}
        emotion = str(seg.get("emotion") or meta.get("emotion") or "").strip().lower()
        raw_events = seg.get("audio_events") or meta.get("audio_events") or []
        if isinstance(raw_events, str):
            events = [e.strip() for e in raw_events.split(",") if e.strip()]
        elif isinstance(raw_events, list):
            events = [str(e).strip() for e in raw_events if str(e).strip()]
        else:
            events = []
        parsed_inline = parse_sensevoice_rich_tags(str(seg.get("raw_text") or seg.get("text") or ""))
        if not emotion and parsed_inline["emotion"]:
            emotion = parsed_inline["emotion"]
        for ev in parsed_inline["audio_events"]:
            if ev not in events:
                events.append(ev)

        meaningful_emotion = emotion if emotion and emotion not in {"neutral", "emo_unknown"} else ""
        if not meaningful_emotion and not events:
            continue
        events_zh = [_SDH_EVENT_LABELS_ZH.get(ev.lower(), ev) for ev in events]
        start = round(float(seg.get("start") or 0.0), 3)
        end = round(max(start, float(seg.get("end") or start)), 3)
        out.append(
            {
                "segment_index": int(seg.get("segment_index") if seg.get("segment_index") is not None else idx),
                "start": start,
                "end": end,
                "emotion": meaningful_emotion,
                "audio_events": events,
                "audio_events_zh": events_zh,
                "time_source": str(seg.get("time_source") or "transcript_segment"),
                "review_status": str(seg.get("review_status") or "candidate"),
                "text_excerpt": str(seg.get("text") or "").strip()[:120],
            }
        )
    return out


def collapse_continuous_sdh_events(
    sdh_events: list[dict[str, Any]],
    *,
    max_bgm_gap_sec: float = 2.5,
) -> list[dict[str, Any]]:
    """Collapse consecutive continuous music/BGM cues into bounded play spans while keeping transient sounds distinct."""
    if not sdh_events:
        return []
    continuous_bgm: list[dict[str, Any]] = []
    other_events: list[dict[str, Any]] = []
    for ev in sorted(sdh_events, key=lambda x: (float(x.get("start") or 0.0), float(x.get("end") or 0.0))):
        if not isinstance(ev, dict):
            continue
        raw_evs = [str(x).strip() for x in (ev.get("audio_events") or []) if str(x).strip()]
        cont = [x for x in raw_evs if x.lower() in _SDH_CONTINUOUS_KEYS]
        trans = [x for x in raw_evs if x.lower() not in _SDH_CONTINUOUS_KEYS]
        start = round(float(ev.get("start") or 0.0), 3)
        end = round(max(start + 0.2, float(ev.get("end") or start + 0.5)), 3)
        if cont:
            cont_zh = [_SDH_EVENT_LABELS_ZH.get(x.lower(), x) for x in cont]
            if continuous_bgm and (start - float(continuous_bgm[-1]["end"])) <= max_bgm_gap_sec:
                prev = continuous_bgm[-1]
                prev["end"] = max(float(prev["end"]), end)
                prev["merged_segment_count"] = int(prev.get("merged_segment_count") or 1) + 1
                prev["continuous_merged"] = True
                for k, kz in zip(cont, cont_zh):
                    if k not in prev["audio_events"]:
                        prev["audio_events"].append(k)
                    if kz not in prev["audio_events_zh"]:
                        prev["audio_events_zh"].append(kz)
            else:
                continuous_bgm.append(
                    {
                        "start": start,
                        "end": end,
                        "emotion": "",
                        "audio_events": list(dict.fromkeys(cont)),
                        "audio_events_zh": list(dict.fromkeys(cont_zh)),
                        "time_source": str(ev.get("time_source") or "transcript_segment"),
                        "review_status": str(ev.get("review_status") or "candidate"),
                        "continuous_merged": False,
                        "merged_segment_count": 1,
                    }
                )
        if trans or (ev.get("emotion") and not cont):
            trans_zh = [_SDH_EVENT_LABELS_ZH.get(x.lower(), x) for x in trans]
            other_events.append(
                {
                    "start": start,
                    "end": end,
                    "emotion": str(ev.get("emotion") or ""),
                    "audio_events": trans,
                    "audio_events_zh": trans_zh,
                    "time_source": str(ev.get("time_source") or "transcript_segment"),
                    "review_status": str(ev.get("review_status") or "candidate"),
                    "continuous_merged": False,
                    "merged_segment_count": 1,
                }
            )
    merged = continuous_bgm + other_events
    merged.sort(key=lambda x: (float(x["start"]), float(x["end"])))
    return merged


def filter_high_confidence_mute_anchors(
    anchors: list[dict[str, Any]],
    *,
    max_anchors: int = 6,
    pause_flood_threshold: int = 8,
) -> dict[str, Any]:
    """Separate explicit bleeps/context mutes from natural inter-sentence digital silence floods."""
    valid = [dict(a) for a in (anchors or []) if isinstance(a, dict)]
    high_conf: list[dict[str, Any]] = []
    raw_digital: list[dict[str, Any]] = []
    for item in valid:
        kind = str(item.get("kind") or "")
        if kind == "deliberate_digital_mute":
            raw_digital.append(item)
        else:
            high_conf.append(item)

    pause_flood = len(raw_digital) > int(pause_flood_threshold)
    selected: list[dict[str, Any]] = list(high_conf)
    natural_pauses: list[dict[str, Any]] = []
    if pause_flood:
        natural_pauses = [
            {**item, "reclassified_as": "natural_speech_pause"}
            for item in raw_digital
        ]
    else:
        selected.extend(raw_digital)

    selected.sort(key=lambda x: (float(x.get("start") or 0.0), float(x.get("end") or 0.0)))
    return {
        "high_confidence_anchors": selected[: max(1, int(max_anchors))],
        "natural_pause_candidates": natural_pauses,
        "raw_digital_count": len(raw_digital),
        "pause_flood_filtered": pause_flood,
    }


def _fmt_mmss(seconds: float) -> str:
    sec = max(0, int(round(float(seconds or 0.0))))
    m, s = divmod(sec, 60)
    return f"{m:02d}:{s:02d}"


def _fmt_vtt_ts(seconds: float) -> str:
    ms_total = max(0, int(round(float(seconds or 0.0) * 1000.0)))
    h, rem = divmod(ms_total, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def _merge_frame_runs(flags: np.ndarray, min_frames: int) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start_idx: int | None = None
    for i, val in enumerate(flags):
        if bool(val):
            if start_idx is None:
                start_idx = i
        else:
            if start_idx is not None and (i - start_idx) >= min_frames:
                runs.append((start_idx, i))
            start_idx = None
    if start_idx is not None and (len(flags) - start_idx) >= min_frames:
        runs.append((start_idx, len(flags)))
    return runs


def detect_deliberate_mute_or_bleep_from_pcm(
    pcm: np.ndarray,
    sample_rate: int = 16000,
    *,
    frame_ms: int = 50,
    min_mute_sec: float = 0.40,
    min_bleep_sec: float = 0.25,
    flank_window_sec: float = 3.5,
) -> list[dict[str, Any]]:
    """Detect mid-utterance digital mute drops or ~1kHz censor bleep tones that LLMs must never guess over."""
    arr = np.asarray(pcm, dtype=np.float32).reshape(-1)
    if arr.size == 0 or sample_rate <= 0:
        return []
    frame_samples = max(1, int(round(sample_rate * frame_ms / 1000.0)))
    n_frames = arr.size // frame_samples
    if n_frames <= 0:
        return []

    frames = arr[: n_frames * frame_samples].reshape(n_frames, frame_samples)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    rms_dbfs = 20.0 * np.log10(rms + 1e-10)
    zero_ratio = np.mean(np.abs(frames) <= 1e-5, axis=1)

    active_mask = rms_dbfs >= -38.0
    mute_mask = (rms_dbfs <= -62.0) | (zero_ratio >= 0.90)

    # Check 850-1250 Hz narrow-band pure-tone ratio per frame for censor bleeps
    freqs = np.fft.rfftfreq(frame_samples, d=1.0 / float(sample_rate))
    bleep_band = (freqs >= 850.0) & (freqs <= 1250.0)
    bleep_mask = np.zeros(n_frames, dtype=bool)
    if np.any(bleep_band):
        mag2 = np.abs(np.fft.rfft(frames, axis=1)) ** 2
        total_e = np.sum(mag2, axis=1) + 1e-12
        band_e = np.sum(mag2[:, bleep_band], axis=1)
        bleep_mask = (rms_dbfs >= -35.0) & ((band_e / total_e) >= 0.65)

    flank_frames = max(1, int(round(flank_window_sec * 1000.0 / frame_ms)))
    min_mute_frames = max(1, int(round(min_mute_sec * 1000.0 / frame_ms)))
    min_bleep_frames = max(1, int(round(min_bleep_sec * 1000.0 / frame_ms)))
    frame_sec = frame_samples / float(sample_rate)

    anchors: list[dict[str, Any]] = []
    for s_idx, e_idx in _merge_frame_runs(mute_mask, min_mute_frames):
        left_slice = active_mask[max(0, s_idx - flank_frames) : s_idx]
        right_slice = active_mask[e_idx : min(n_frames, e_idx + flank_frames)]
        # Require active audio on BOTH sides so silent intros, outros, and pure coding demos are never misflagged
        if not (np.any(left_slice) and np.any(right_slice)):
            continue
        start_s = round(s_idx * frame_sec, 3)
        end_s = round(e_idx * frame_sec, 3)
        dur_s = round(end_s - start_s, 3)
        anchors.append(
            {
                "kind": "deliberate_digital_mute",
                "start": start_s,
                "end": end_s,
                "duration": dur_s,
                "mean_rms_dbfs": round(float(np.mean(rms_dbfs[s_idx:e_idx])), 2),
                "time_source": "acoustic_window",
                "review_status": "candidate",
                "intent_inferred": False,
                "marker": f"[DELIBERATE_MUTE {_fmt_mmss(start_s)}-{_fmt_mmss(end_s)} ({dur_s:.2f}s) | DO_NOT_INFER]",
            }
        )

    for s_idx, e_idx in _merge_frame_runs(bleep_mask, min_bleep_frames):
        start_s = round(s_idx * frame_sec, 3)
        end_s = round(e_idx * frame_sec, 3)
        dur_s = round(end_s - start_s, 3)
        anchors.append(
            {
                "kind": "censor_bleep_tone",
                "start": start_s,
                "end": end_s,
                "duration": dur_s,
                "mean_rms_dbfs": round(float(np.mean(rms_dbfs[s_idx:e_idx])), 2),
                "time_source": "acoustic_window",
                "review_status": "candidate",
                "intent_inferred": False,
                "marker": f"[DELIBERATE_MUTE {_fmt_mmss(start_s)}-{_fmt_mmss(end_s)} ({dur_s:.2f}s bleep) | DO_NOT_INFER]",
            }
        )

    anchors.sort(key=lambda x: (float(x["start"]), float(x["end"])))
    for i, item in enumerate(anchors, start=1):
        item["anchor_id"] = f"mute-{i:02d}"
    return anchors


def detect_deliberate_mute_anchors(
    media_path: str | Path | None,
    *,
    sample_rate: int = 16000,
) -> dict[str, Any]:
    """Decode mono 16kHz PCM via local FFmpeg and detect deliberate mid-speech digital mutes or bleeps."""
    if not media_path:
        return {"ok": False, "status": "missing_media_path", "anchors": []}
    media = Path(media_path).expanduser()
    if not media.is_file():
        return {"ok": False, "status": "media_not_found", "anchors": []}
    try:
        from .deictic_motion_roi import _resolve_ffmpeg

        ffmpeg = _resolve_ffmpeg()
    except Exception as exc:
        return {"ok": False, "status": "ffmpeg_unavailable", "error": str(exc), "anchors": []}

    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-i",
        str(media),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(int(sample_rate)),
        "-f",
        "s16le",
        "pipe:1",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=60, check=False)
    except Exception as exc:
        return {"ok": False, "status": "ffmpeg_decode_failed", "error": str(exc), "anchors": []}
    if proc.returncode != 0 or not proc.stdout:
        return {
            "ok": False,
            "status": "no_audio_or_decode_error",
            "error": (proc.stderr or b"").decode("utf-8", errors="replace")[:300],
            "anchors": [],
        }
    pcm_i16 = np.frombuffer(proc.stdout, dtype=np.int16)
    if pcm_i16.size == 0:
        return {"ok": True, "status": "empty_audio", "anchors": []}
    pcm = pcm_i16.astype(np.float32) / 32768.0
    anchors = detect_deliberate_mute_or_bleep_from_pcm(pcm, sample_rate=sample_rate)
    return {"ok": True, "status": "completed", "anchors": anchors}


_MUTE_PREFIX_CUE_RE = re.compile(r"(暗号|密码|验证码|口令|暗语|数字是|金额是|编号是)(?:是|为)?")
_MUTE_SUFFIX_CUE_RE = re.compile(r"(毫[秒淼渺]|秒钟|秒|元|块钱|块|万元|千元|个|次|%)")
_DIGIT_OR_CN_NUM_RE = re.compile(r"[0-9零一二两三四五六七八九十百千万]")
_PAUSE_SEP_RE = re.compile(r"(?:——|-{2,}|\.\.\.|…|[，,、\s]+)")


def detect_bgm_masked_mute_gaps(
    segments: list[dict[str, Any]],
    *,
    min_gap_sec: float = 0.85,
    max_gap_sec: float = 6.0,
) -> list[dict[str, Any]]:
    """Detect mid-sentence deliberate mute pauses even when background music masks raw PCM silence."""
    rows = [s for s in segments if isinstance(s, dict) and str(s.get("text") or "").strip()]
    anchors: list[dict[str, Any]] = []

    # Case A: explicit time gap between consecutive speech segments where cue flanks are missing a number
    for idx in range(len(rows) - 1):
        prev_row = rows[idx]
        next_row = rows[idx + 1]
        p_end = float(prev_row.get("end") or prev_row.get("start") or 0.0)
        n_start = float(next_row.get("start") or p_end)
        gap = n_start - p_end
        if gap < float(min_gap_sec) or gap > float(max_gap_sec):
            continue
        p_tail = str(prev_row.get("text") or "").strip()[-28:]
        n_head = str(next_row.get("text") or "").strip()[:24]
        pre_matches = list(_MUTE_PREFIX_CUE_RE.finditer(p_tail))
        if not pre_matches:
            continue
        m_pre = pre_matches[-1]
        m_suf = _MUTE_SUFFIX_CUE_RE.search(n_head)
        if not m_suf:
            continue
        between = f"{p_tail[m_pre.end():]} {n_head[:m_suf.start()]}".strip(" ，,。.!！?？—-")
        if _DIGIT_OR_CN_NUM_RE.search(between):
            continue
        s_sec = round(p_end, 3)
        e_sec = round(n_start, 3)
        dur_s = round(gap, 3)
        anchors.append(
            {
                "anchor_id": f"mute-bgm-{len(anchors) + 1:02d}",
                "kind": "bgm_masked_mute_gap",
                "reason": "mid_sentence_cue_gap_without_digits",
                "start": s_sec,
                "end": e_sec,
                "duration": dur_s,
                "marker": f"[DELIBERATE_MUTE {_fmt_mmss(s_sec)}-{_fmt_mmss(e_sec)} ({dur_s:.2f}s BGM-masked) | DO_NOT_INFER]",
            }
        )

    # Case B: single merged segment containing pause punctuation between cue prefix and unit suffix with no digits
    for row in rows:
        text = str(row.get("text") or "").strip()
        for m_pre in _MUTE_PREFIX_CUE_RE.finditer(text):
            tail = text[m_pre.end() : m_pre.end() + 28]
            m_suf = _MUTE_SUFFIX_CUE_RE.search(tail)
            if not m_suf:
                continue
            between = tail[: m_suf.start()]
            if _DIGIT_OR_CN_NUM_RE.search(between):
                continue
            if not _PAUSE_SEP_RE.search(between) and between.strip() != "":
                continue
            rs = float(row.get("start") or 0.0)
            re_sec = max(rs + 0.5, float(row.get("end") or rs + 0.5))
            # Avoid duplicating an already captured inter-segment anchor covering this window
            if any(a["start"] <= re_sec and a["end"] >= rs for a in anchors):
                continue
            mid = 0.5 * (rs + re_sec)
            s_sec = round(max(rs, mid - 0.75), 3)
            e_sec = round(min(re_sec, mid + 0.75), 3)
            dur_s = round(max(0.5, e_sec - s_sec), 3)
            anchors.append(
                {
                    "anchor_id": f"mute-bgm-{len(anchors) + 1:02d}",
                    "kind": "bgm_masked_mute_gap",
                    "reason": "single_segment_cue_omission_without_digits",
                    "start": s_sec,
                    "end": e_sec,
                    "duration": dur_s,
                    "marker": f"[DELIBERATE_MUTE {_fmt_mmss(s_sec)}-{_fmt_mmss(e_sec)} (~{dur_s:.2f}s cue gap) | DO_NOT_INFER]",
                }
            )
    return anchors


def polygon_to_axis_bbox(box: Any) -> list[float] | None:
    """Convert a 4-point RapidOCR polygon or [x1,y1,x2,y2] box into [x1,y1,x2,y2]."""
    if not isinstance(box, (list, tuple)) or not box:
        return None
    if len(box) == 4 and all(isinstance(v, (int, float)) for v in box):
        x1, y1, x2, y2 = [float(v) for v in box]
        return [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)] if x2 > x1 and y2 > y1 else None
    xs: list[float] = []
    ys: list[float] = []
    for pt in box:
        if isinstance(pt, (list, tuple)) and len(pt) >= 2 and all(isinstance(v, (int, float)) for v in pt[:2]):
            xs.append(float(pt[0]))
            ys.append(float(pt[1]))
    if len(xs) < 2 or len(ys) < 2:
        return None
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    if x2 <= x1 or y2 <= y1:
        return None
    return [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]


def _norm_ocr_key(text: str) -> str:
    compact = re.sub(r"\s+", " ", str(text or "")).strip()
    return re.sub(r"[\s|｜·•]+", "", compact).lower()


def compute_static_chrome_noise_mask(
    timeline_rows: list[dict[str, Any]],
    *,
    min_frames: int = 4,
    persistence_threshold: float = 0.60,
) -> dict[str, Any]:
    """Identify persistent watermarks, corner logos, or sidebar ad lines across timeline frames."""
    frame_entries: list[dict[str, Any]] = []
    for pos, row in enumerate(timeline_rows, start=1):
        if not isinstance(row, dict):
            continue
        idx = int(row.get("index") or pos)
        cand = row.get("ocr_block_candidates")
        blocks = (cand.get("blocks") or []) if isinstance(cand, dict) else []
        img_w = float((cand or {}).get("image_width") or 0) if isinstance(cand, dict) else 0.0
        img_h = float((cand or {}).get("image_height") or 0) if isinstance(cand, dict) else 0.0
        raw_text = str(row.get("ocr_backfilled_text") or row.get("visual_text") or "").strip()

        tokens_in_frame: dict[str, str] = {}
        if blocks:
            for b in blocks:
                if not isinstance(b, dict):
                    continue
                t = str(b.get("text") or "").strip()
                norm = _norm_ocr_key(t)
                if len(norm) < 2:
                    continue
                bbox = b.get("bbox")
                if isinstance(bbox, (list, tuple)) and len(bbox) == 4 and img_w > 0 and img_h > 0:
                    cx = round(((float(bbox[0]) + float(bbox[2])) / 2.0) / img_w, 1)
                    cy = round(((float(bbox[1]) + float(bbox[3])) / 2.0) / img_h, 1)
                    key = f"box:{cx:.1f},{cy:.1f}:{norm}"
                else:
                    key = f"txt:{norm}"
                tokens_in_frame[key] = t
        elif raw_text:
            for line in raw_text.splitlines():
                t = line.strip()
                norm = _norm_ocr_key(t)
                if len(norm) >= 2:
                    tokens_in_frame[f"txt:{norm}"] = t

        if tokens_in_frame or raw_text:
            frame_entries.append(
                {
                    "index": idx,
                    "raw_text": raw_text,
                    "keys": set(tokens_in_frame.keys()),
                    "blocks": blocks,
                }
            )

    total_frames = len(frame_entries)
    if total_frames < max(2, int(min_frames)):
        return {
            "applied": False,
            "total_ocr_frames": total_frames,
            "static_noise_texts": [],
            "static_noise_keys": [],
            "suppressed_occurrences": 0,
            "filtered_text_by_index": {e["index"]: e["raw_text"] for e in frame_entries if e["raw_text"]},
        }

    key_counts: dict[str, int] = {}
    sample_surface: dict[str, str] = {}
    for e in frame_entries:
        for k in e["keys"]:
            key_counts[k] = key_counts.get(k, 0) + 1
        # Keep representative text
        if e["blocks"]:
            for b in e["blocks"]:
                if isinstance(b, dict):
                    t = str(b.get("text") or "").strip()
                    norm = _norm_ocr_key(t)
                    if norm:
                        sample_surface.setdefault(norm, t)
        elif e["raw_text"]:
            for line in e["raw_text"].splitlines():
                t = line.strip()
                norm = _norm_ocr_key(t)
                if norm:
                    sample_surface.setdefault(norm, t)

    noise_keys = {k for k, cnt in key_counts.items() if (cnt / float(total_frames)) >= persistence_threshold}
    noise_norms = {
        (k.split(":", 2)[-1] if k.startswith("box:") else k.split(":", 1)[-1])
        for k in noise_keys
    }
    noise_texts = sorted({sample_surface.get(n, n) for n in noise_norms})

    filtered_text_by_index: dict[int, str] = {}
    suppressed_occurrences = 0
    for e in frame_entries:
        if e["blocks"]:
            kept_lines: list[str] = []
            for b in e["blocks"]:
                if not isinstance(b, dict):
                    continue
                t = str(b.get("text") or "").strip()
                if not t:
                    continue
                if _norm_ocr_key(t) in noise_norms:
                    suppressed_occurrences += 1
                    continue
                kept_lines.append(t)
            filtered_text_by_index[e["index"]] = "\n".join(kept_lines).strip()
        else:
            kept_lines = []
            for line in e["raw_text"].splitlines():
                t = line.strip()
                if not t:
                    continue
                if _norm_ocr_key(t) in noise_norms:
                    suppressed_occurrences += 1
                    continue
                kept_lines.append(t)
            filtered_text_by_index[e["index"]] = "\n".join(kept_lines).strip()

    return {
        "applied": bool(noise_texts),
        "total_ocr_frames": total_frames,
        "static_noise_texts": noise_texts,
        "static_noise_keys": sorted(noise_keys),
        "suppressed_occurrences": suppressed_occurrences,
        "filtered_text_by_index": filtered_text_by_index,
    }


def classify_ocr_block_bg_semantics(
    image_path: str | Path,
    blocks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Detect code-diff red/green line backgrounds or terminal red error lines from OCR bboxes."""
    from PIL import Image

    fp = Path(image_path)
    if not fp.is_file() or not blocks:
        return {"diff_detected": False, "red_delete_lines": [], "green_add_lines": [], "annotated_blocks": []}

    with Image.open(fp) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.int16)
    h, w, _ = rgb.shape

    annotated: list[dict[str, Any]] = []
    red_lines: list[str] = []
    green_lines: list[str] = []

    for b in blocks:
        if not isinstance(b, dict):
            continue
        text = str(b.get("text") or "").strip()
        if not text:
            continue
        bbox = polygon_to_axis_bbox(b.get("bbox") if b.get("bbox") is not None else b.get("box"))
        if bbox is None:
            continue
        x1 = max(0, min(w - 1, int(round(bbox[0]))))
        y1 = max(0, min(h - 1, int(round(bbox[1]))))
        x2 = max(x1 + 1, min(w, int(round(bbox[2]))))
        y2 = max(y1 + 1, min(h, int(round(bbox[3]))))

        # Sample slightly expanded band so background fill dominates over glyph strokes
        px1 = max(0, x1 - 4)
        py1 = max(0, y1 - 2)
        px2 = min(w, x2 + 4)
        py2 = min(h, y2 + 2)
        patch = rgb[py1:py2, px1:px2]
        if patch.size == 0:
            continue

        med = np.median(patch.reshape(-1, 3), axis=0)
        r, g, bl = float(med[0]), float(med[1]), float(med[2])
        rg_diff = r - g
        rb_diff = r - bl
        gr_diff = g - r
        gb_diff = g - bl

        tag = "neutral"
        if rg_diff >= 18.0 and rb_diff >= 18.0 and (r >= 180.0 or (r >= 50.0 and r >= 1.35 * max(g, bl, 1.0))):
            tag = "red_delete"
            red_lines.append(text)
        elif gr_diff >= 16.0 and gb_diff >= 16.0 and (g >= 180.0 or (g >= 50.0 and g >= 1.30 * max(r, bl, 1.0))):
            tag = "green_add"
            green_lines.append(text)

        annotated.append(
            {
                "text": text,
                "bbox": bbox,
                "bg_semantic": tag,
                "median_rgb": [int(round(r)), int(round(g)), int(round(bl))],
            }
        )

    diff_detected = bool(red_lines and green_lines) or any(
        bool(_DIFF_OR_ERROR_CUE_RE.search(line)) for line in red_lines
    )
    if not diff_detected:
        red_lines = []
        green_lines = []
        for item in annotated:
            item["bg_semantic"] = "neutral"

    return {
        "diff_detected": diff_detected,
        "red_delete_lines": red_lines,
        "green_add_lines": green_lines,
        "annotated_blocks": annotated,
    }


def _render_webvtt(rows: list[dict[str, Any]], *, include_track_prefix: bool) -> str:
    vtt_lines = ["WEBVTT", ""]
    for idx, c in enumerate(rows, start=1):
        vtt_lines.append(str(idx))
        vtt_lines.append(f"{_fmt_vtt_ts(c['start'])} --> {_fmt_vtt_ts(c['end'])}")
        text = str(c["text"])
        vtt_lines.append(f"[{c['track']}] {text}" if include_track_prefix else text)
        vtt_lines.append("")
    return "\n".join(vtt_lines)


def _format_sdh_audience_text(ev: dict[str, Any]) -> str:
    zh_labels = [str(x).strip() for x in (ev.get("audio_events_zh") or []) if str(x).strip()]
    if not zh_labels:
        raw_evs = [str(x).strip() for x in (ev.get("audio_events") or []) if str(x).strip()]
        zh_labels = [_SDH_EVENT_LABELS_ZH.get(x.lower(), x) for x in raw_evs]
    if not zh_labels:
        return ""
    if ev.get("continuous_merged") and any("音乐" in lbl for lbl in zh_labels):
        return f"[{'、'.join(zh_labels)}（连续段落）]"
    return f"[{'、'.join(zh_labels)}]"


def build_multitrack_accessible_timeline(
    bundle_dir: str | Path,
    packet: dict[str, Any],
    *,
    write: bool = True,
) -> dict[str, Any]:
    """Export unified internal multitrack JSON/VTT plus split audience WebVTT tracks & accessible Markdown."""
    root = Path(bundle_dir).expanduser().resolve()
    cues: list[dict[str, Any]] = []
    captions_cues: list[dict[str, Any]] = []
    sdh_audience_cues: list[dict[str, Any]] = []
    description_cues: list[dict[str, Any]] = []

    for line in packet.get("transcript_cues") or []:
        if not isinstance(line, dict):
            continue
        start = round(float(line.get("start") or 0.0), 3)
        end = round(max(start + 0.1, float(line.get("end") or start + 0.5)), 3)
        text = str(line.get("text") or "").strip()
        if text:
            speaker = str(line.get("speaker") or "").strip()
            aud_text = f"{speaker}：{text}" if speaker else text
            t_src = str(line.get("time_source") or "transcript_segment")
            cues.append(
                {
                    "track": "DIALOGUE",
                    "start": start,
                    "end": end,
                    "text": text,
                    "time_source": t_src,
                    "review_status": str(line.get("review_status") or "candidate"),
                }
            )
            captions_cues.append({"track": "CAPTIONS", "start": start, "end": end, "text": aud_text})
            sdh_audience_cues.append({"track": "SDH", "start": start, "end": end, "text": aud_text})

    raw_sdh = list(packet.get("sdh_audio_events") or [])
    collapsed_sdh = collapse_continuous_sdh_events(raw_sdh)
    bgm_collapsed_count = sum(
        max(0, int(e.get("merged_segment_count") or 1) - 1) for e in collapsed_sdh if e.get("continuous_merged")
    )

    for ev in raw_sdh:
        if not isinstance(ev, dict):
            continue
        start = round(float(ev.get("start") or 0.0), 3)
        end = round(max(start + 0.2, float(ev.get("end") or start + 0.5)), 3)
        parts: list[str] = []
        if ev.get("emotion"):
            parts.append(f"情绪:{ev['emotion']}")
        if ev.get("audio_events"):
            parts.append("声音:" + ",".join(str(x) for x in ev["audio_events"]))
        if parts:
            cues.append(
                {
                    "track": "SDH_AUDIO",
                    "start": start,
                    "end": end,
                    "text": " | ".join(parts),
                    "time_source": str(ev.get("time_source") or "transcript_segment"),
                    "review_status": str(ev.get("review_status") or "candidate"),
                }
            )

    for ev in collapsed_sdh:
        aud_sound = _format_sdh_audience_text(ev)
        if aud_sound:
            sdh_audience_cues.append(
                {
                    "track": "SDH",
                    "start": float(ev["start"]),
                    "end": float(ev["end"]),
                    "text": aud_sound,
                }
            )

    raw_mutes = list(packet.get("deliberate_mute_anchors") or [])
    for anc in raw_mutes:
        if not isinstance(anc, dict):
            continue
        start = round(float(anc.get("start") or 0.0), 3)
        end = round(max(start + 0.2, float(anc.get("end") or start + 0.5)), 3)
        cues.append(
            {
                "track": "DELIBERATE_MUTE",
                "start": start,
                "end": end,
                "text": str(anc.get("marker") or "[DELIBERATE_MUTE | DO_NOT_INFER]"),
                "time_source": str(anc.get("time_source") or "acoustic_window"),
                "review_status": str(anc.get("review_status") or "candidate"),
            }
        )

    filtered_mutes = filter_high_confidence_mute_anchors(raw_mutes)
    for anc in filtered_mutes["high_confidence_anchors"]:
        start = round(float(anc.get("start") or 0.0), 3)
        end = round(max(start + 0.2, float(anc.get("end") or start + 0.5)), 3)
        kind = str(anc.get("kind") or "")
        cue_txt = "[消音哔声，待核实]" if kind == "censor_bleep_tone" else "[音频静音/消音区，未确认内容]"
        sdh_audience_cues.append({"track": "SDH", "start": start, "end": end, "text": cue_txt})

    for b in packet.get("transient_burst_alerts") or []:
        if not isinstance(b, dict):
            continue
        s_sec = round(float(b.get("start_sec") or 0.0), 3)
        e_sec = round(max(s_sec + 0.5, float(b.get("end_sec") or s_sec + 1.0)), 3)
        parsed = b.get("parsed") if isinstance(b.get("parsed"), dict) else {}
        desc = str(parsed.get("summary") or parsed.get("alert_code") or parsed.get("text") or "").strip()
        if desc:
            cues.append(
                {
                    "track": "EAD_FLASH",
                    "start": s_sec,
                    "end": e_sec,
                    "text": desc[:220],
                    "time_source": "visual_burst_window",
                    "review_status": "candidate",
                }
            )
            description_cues.append({"track": "AD", "start": s_sec, "end": e_sec, "text": f"[瞬时画面] {desc[:220]}"})

    for v in packet.get("visual_vlm_recoveries") or []:
        if not isinstance(v, dict):
            continue
        s_sec = round(float(v.get("start_sec") or 0.0), 3)
        e_sec = round(max(s_sec + 0.5, float(v.get("end_sec") or s_sec + 1.0)), 3)
        parsed = v.get("parsed") if isinstance(v.get("parsed"), dict) else {}
        desc = str(parsed.get("summary") or parsed.get("page_title") or "").strip()
        if desc:
            cues.append(
                {
                    "track": "AD_DELTA",
                    "start": s_sec,
                    "end": e_sec,
                    "text": desc[:240],
                    "time_source": "keyframe_cluster",
                    "review_status": "candidate",
                }
            )
            description_cues.append({"track": "AD", "start": s_sec, "end": e_sec, "text": desc[:240]})

    for d in packet.get("deictic_motion_roi") or []:
        if not isinstance(d, dict):
            continue
        s_sec = round(float(d.get("start_sec") or 0.0), 3)
        e_sec = round(max(s_sec + 0.5, float(d.get("end_sec") or s_sec + 1.0)), 3)
        parsed = d.get("parsed") if isinstance(d.get("parsed"), dict) else {}
        desc = str(parsed.get("summary") or parsed.get("answer_summary") or "").strip()
        if desc:
            cues.append(
                {
                    "track": "AD_DEICTIC",
                    "start": s_sec,
                    "end": e_sec,
                    "text": desc[:220],
                    "time_source": "deictic_roi_window",
                    "review_status": "candidate",
                }
            )
            description_cues.append({"track": "AD", "start": s_sec, "end": e_sec, "text": f"[指向动作] {desc[:220]}"})

    cues.sort(key=lambda x: (float(x["start"]), float(x["end"]), str(x["track"])))
    captions_cues.sort(key=lambda x: (float(x["start"]), float(x["end"])))
    sdh_audience_cues.sort(key=lambda x: (float(x["start"]), float(x["end"])))
    description_cues.sort(key=lambda x: (float(x["start"]), float(x["end"])))

    payload = {
        "schema": "video_knowledge_pipeline.multitrack_accessible_timeline.v1",
        "cue_count": len(cues),
        "bgm_collapsed_count": bgm_collapsed_count,
        "pause_flood_filtered": filtered_mutes["pause_flood_filtered"],
        "tracks": sorted({c["track"] for c in cues}),
        "cues": cues,
        "updated_at": now_iso(),
    }

    vtt_text = _render_webvtt(cues, include_track_prefix=True)
    captions_vtt_text = _render_webvtt(captions_cues, include_track_prefix=False)
    sdh_vtt_text = _render_webvtt(sdh_audience_cues, include_track_prefix=False)
    descriptions_vtt_text = _render_webvtt(description_cues, include_track_prefix=False)

    transcript_rows = sorted(
        [*sdh_audience_cues, *description_cues],
        key=lambda x: (float(x["start"]), float(x["end"]), str(x["track"])),
    )
    md_lines = [
        "# 无障碍交互式文字稿（[机审候选·待人工核实]）",
        "",
        "> 本文件整合对话、客观声响事件与画面描述，供纯音频/读屏浏览及人工校对使用，不替代播放器同步字幕轨。",
        "",
    ]
    for item in transcript_rows:
        tag = "【画面描述】" if item["track"] == "AD" else "【听觉/对白】"
        md_lines.append(f"- `[{_fmt_mmss(item['start'])} - {_fmt_mmss(item['end'])}]` {tag} {item['text']}")
    transcript_md_text = "\n".join(md_lines).rstrip() + "\n"

    exports_dir = root / "exports"
    json_path = exports_dir / "multitrack-accessible-timeline.json"
    vtt_path = exports_dir / "multitrack-accessible-timeline.vtt"
    captions_vtt_path = exports_dir / "captions-zh.vtt"
    sdh_vtt_path = exports_dir / "sdh-zh.vtt"
    descriptions_vtt_path = exports_dir / "descriptions-zh.vtt"
    transcript_md_path = exports_dir / "accessible-transcript.md"
    if write:
        write_json(json_path, payload)
        write_text_atomic(vtt_path, vtt_text)
        write_text_atomic(captions_vtt_path, captions_vtt_text)
        write_text_atomic(sdh_vtt_path, sdh_vtt_text)
        write_text_atomic(descriptions_vtt_path, descriptions_vtt_text)
        write_text_atomic(transcript_md_path, transcript_md_text)
    return {
        "ok": True,
        "cue_count": len(cues),
        "tracks": payload["tracks"],
        "bgm_collapsed_count": bgm_collapsed_count,
        "json_path": str(json_path),
        "vtt_path": str(vtt_path),
        "track_files": {
            "captions_vtt": str(captions_vtt_path),
            "sdh_vtt": str(sdh_vtt_path),
            "descriptions_vtt": str(descriptions_vtt_path),
            "transcript_md": str(transcript_md_path),
        },
    }
