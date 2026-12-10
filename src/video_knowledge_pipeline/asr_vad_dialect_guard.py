from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .deictic_motion_roi import _load_transcript_cues, _resolve_source_video
from .models import now_iso
from .p0_accessible_guards import (
    detect_bgm_masked_mute_gaps,
    detect_deliberate_mute_anchors,
    extract_sdh_audio_events,
    filter_high_confidence_mute_anchors,
    parse_sensevoice_rich_tags,
)
from .silero_vad_candidate import run_silero_vad_candidate
from .storage import read_json, write_json, write_text_atomic

SCHEMA = "video_knowledge_pipeline.asr_vad_dialect_guard.v1"

CANTONESE_MARKERS: tuple[str, ...] = (
    "我哋",
    "佢哋",
    "你哋",
    "今次",
    "嘅",
    "喺",
    "唔",
    "唔好",
    "唔超过",
    "唔系",
    "冇",
    "蚊",
    "嚟",
    "嗰",
    "咁",
    "系六",
    "系一",
)

CANTONESE_NEGATION_MARKERS: tuple[str, ...] = (
    "唔好",
    "唔超过",
    "唔系",
    "唔",
    "冇",
)

_ASCII_PROPER_RE = re.compile(r"\b[A-Z][A-Za-z0-9]{2,}\b")


def detect_cantonese_signal(text: str) -> dict[str, Any]:
    s = str(text or "")
    hits = [m for m in CANTONESE_MARKERS if m in s]
    neg_hits = [m for m in CANTONESE_NEGATION_MARKERS if m in s]
    # Also detect "系" used as Cantonese copula alongside other markers
    if "系" in s and hits and "系" not in hits:
        hits.append("系")
    protected = len(hits) >= 2 or len(neg_hits) >= 1
    return {
        "protected": protected,
        "markers": hits,
        "negation_markers": neg_hits,
    }


def compute_interval_overlap_seconds(
    start: float, end: float, intervals: list[tuple[float, float]]
) -> float:
    if end <= start or not intervals:
        return 0.0
    total = 0.0
    for a, b in intervals:
        if b <= start:
            continue
        if a >= end:
            break
        ov = min(end, b) - max(start, a)
        if ov > 0:
            total += ov
    return round(total, 4)


def arbitrate_dual_asr_conflict(
    primary_text: str,
    secondary_text: str,
    *,
    is_vad_silence: bool = False,
    evidence_ascii_vocab: set[str] | None = None,
) -> dict[str, Any]:
    """Arbitrate a single primary-vs-secondary ASR conflict with dialect & grounding protection."""
    p = str(primary_text or "").strip()
    s = str(secondary_text or "").strip()
    p_clean = "" if p in {"∅", ""} else p
    s_clean = "" if s in {"∅", ""} else s

    if is_vad_silence and p_clean and not s_clean:
        return {
            "decision": "suppress_primary_silence_hallucination",
            "winner": "empty",
            "reason": "Independent Silero VAD detected zero speech and secondary ASR is empty.",
        }

    yue = detect_cantonese_signal(p_clean)
    if yue["protected"]:
        return {
            "decision": "keep_primary_cantonese_protected",
            "winner": "primary",
            "reason": f"Primary contains Cantonese markers ({', '.join(yue['markers'])}); block Mandarin-biased secondary overwrite.",
            "cantonese_markers": yue["markers"],
        }

    # Check if secondary introduces an ungrounded capitalized English proper noun (e.g. WeWork)
    vocab = {w.lower() for w in (evidence_ascii_vocab or set())}
    sec_ascii = _ASCII_PROPER_RE.findall(s_clean)
    pri_ascii_low = {w.lower() for w in _ASCII_PROPER_RE.findall(p_clean)}
    ungrounded = [
        tok for tok in sec_ascii if tok.lower() not in vocab and tok.lower() not in pri_ascii_low
    ]
    if ungrounded:
        return {
            "decision": "block_ungrounded_secondary_ascii",
            "winner": "review_required",
            "reason": f"Secondary introduced ungrounded English token(s) absent from screen OCR/metadata: {', '.join(ungrounded)}",
            "ungrounded_tokens": ungrounded,
        }

    if _is_numeral_surface_only(p_clean, s_clean):
        return {
            "decision": "equivalent_numeral_surface",
            "winner": "primary",
            "reason": "Numeric format difference only (Arabic vs Chinese numerals).",
        }

    if s_clean and not p_clean:
        return {
            "decision": "prefer_secondary_nonempty",
            "winner": "secondary",
            "reason": "Primary empty while secondary recovered spoken text.",
        }

    return {
        "decision": "candidate_secondary_or_review",
        "winner": "secondary_candidate",
        "reason": "No Cantonese marker or ungrounded ASCII risk detected; secondary available as Mandarin/domain candidate.",
    }


def _is_numeral_surface_only(a: str, b: str) -> bool:
    num_chars = set("0123456789零一二两三四五六七八九十百千万点.%")
    a_s = re.sub(r"[\s…，。,.]", "", a)
    b_s = re.sub(r"[\s…，。,.]", "", b)
    if not a_s or not b_s:
        return False
    return all(ch in num_chars for ch in a_s) and all(ch in num_chars for ch in b_s)


def run_asr_vad_dialect_guard(
    bundle_dir: str | Path,
    *,
    media_path: str | Path | None = None,
    min_silence_duration_ms: int = 800,
    speech_pad_ms: int = 250,
    silence_overlap_threshold_sec: float = 0.25,
    reuse_existing_vad: bool = True,
    write: bool = True,
) -> dict[str, Any]:
    """Run Silero VAD silence-hallucination gate + Cantonese-aware dual-ASR conflict arbitration."""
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
    primary_cues = _load_transcript_cues(root, timeline)
    secondary_cues = _load_secondary_cues(root, manifest)

    vad_path = root / "silero-vad-candidate.json"
    vad_report: dict[str, Any]
    if reuse_existing_vad and vad_path.is_file():
        vad_report = read_json(vad_path)
    elif source_video and Path(source_video).is_file():
        vad_report = run_silero_vad_candidate(
            source_video,
            output_path=vad_path,
            min_silence_duration_ms=min_silence_duration_ms,
            speech_pad_ms=speech_pad_ms,
            execute=True,
            write=write,
        )
    else:
        vad_report = {"ok": False, "status": "missing_source_video", "segments": []}

    vad_intervals = sorted(
        (float(s["start"]), float(s["end"]))
        for s in (vad_report.get("segments") or [])
        if isinstance(s, dict) and float(s.get("end", 0)) > float(s.get("start", 0))
    )

    # 1. Segment-level Silero VAD silence-hallucination & empty-segment gate
    guarded_segments: list[dict[str, Any]] = []
    suppressed_segments: list[dict[str, Any]] = []
    empty_dropped = 0
    silence_hallucinations: list[dict[str, Any]] = []

    for idx, cue in enumerate(primary_cues):
        start = float(cue.get("start") or 0.0)
        end = float(cue.get("end") or start)
        dur = max(0.0, end - start)
        text = str(cue.get("text") or "").strip()
        if not text:
            empty_dropped += 1
            suppressed_segments.append({"segment_index": idx, "start": start, "end": end, "text": "", "reason": "empty_segment"})
            continue

        vad_ov = compute_interval_overlap_seconds(start, end, vad_intervals)
        vad_ratio = round(vad_ov / max(0.01, dur), 4)
        sec_text = _secondary_text_in_span(secondary_cues, start, end)

        # Case A: Entire segment has near-zero VAD speech (strictly require low ratio too so short real words like 0.06s are never dropped)
        is_full_silence_hallucination = (
            bool(vad_intervals)
            and vad_ratio < 0.15
            and (vad_ov < silence_overlap_threshold_sec or (dur >= 8.0 and vad_ratio < 0.03))
            and not sec_text
        )
        if is_full_silence_hallucination:
            item = {
                "segment_index": idx,
                "start": round(start, 3),
                "end": round(end, 3),
                "duration": round(dur, 3),
                "text": text,
                "vad_speech_seconds": vad_ov,
                "vad_speech_ratio": vad_ratio,
                "secondary_text": sec_text,
                "reason": "silence_hallucination_suppressed",
            }
            silence_hallucinations.append(item)
            suppressed_segments.append(item)
            continue

        # Case B: Long segment dominated by silence (>88% silent void) with a hallucinated leading sentence absent from secondary ASR
        trimmed_prefix = _prune_leading_silence_hallucination(
            text=text,
            duration=dur,
            vad_ratio=vad_ratio,
            secondary_text=sec_text,
        )
        if trimmed_prefix is not None:
            dropped_sentence, kept_text = trimmed_prefix
            item = {
                "segment_index": idx,
                "start": round(start, 3),
                "end": round(end, 3),
                "duration": round(dur, 3),
                "text": dropped_sentence,
                "kept_text": kept_text,
                "vad_speech_seconds": vad_ov,
                "vad_speech_ratio": vad_ratio,
                "secondary_text": sec_text[:120],
                "reason": "leading_silence_hallucination_pruned",
            }
            silence_hallucinations.append(item)
            suppressed_segments.append(item)
            text = kept_text

        yue = detect_cantonese_signal(text)
        cue_meta = cue.get("metadata") if isinstance(cue.get("metadata"), dict) else {}
        inline_rich = parse_sensevoice_rich_tags(str(cue.get("raw_text") or cue.get("text") or ""))
        emotion = str(cue.get("emotion") or cue_meta.get("emotion") or inline_rich.get("emotion") or "").strip().lower()
        raw_evs = cue.get("audio_events") or cue_meta.get("audio_events") or []
        audio_events = list(dict.fromkeys([str(x).strip() for x in raw_evs if str(x).strip()] + list(inline_rich.get("audio_events") or [])))
        seg_row: dict[str, Any] = {
            **cue,
            "text": text,
            "segment_index": idx,
            "vad_speech_seconds": vad_ov,
            "vad_speech_ratio": vad_ratio,
            "cantonese_protected": yue["protected"],
            "cantonese_markers": yue["markers"],
        }
        if emotion:
            seg_row["emotion"] = emotion
        if audio_events:
            seg_row["audio_events"] = audio_events
        guarded_segments.append(seg_row)

    # 2. Dual-ASR conflict arbitration with dialect & ASCII grounding protection
    evidence_ascii_vocab = _collect_evidence_ascii_vocab(timeline, manifest)
    adjudication_items = _arbitrate_bundle_conflicts(
        root,
        vad_intervals=vad_intervals,
        silence_threshold=silence_overlap_threshold_sec,
        evidence_ascii_vocab=evidence_ascii_vocab,
    )

    decision_counts: dict[str, int] = {}
    for row in adjudication_items:
        d = str(row.get("decision") or "unknown")
        decision_counts[d] = decision_counts.get(d, 0) + 1

    mute_probe = (
        detect_deliberate_mute_anchors(source_video)
        if source_video and Path(source_video).is_file()
        else {"ok": False, "status": "missing_source_video", "anchors": []}
    )
    deliberate_mute_anchors = list(mute_probe.get("anchors") or [])
    uncorroborated_mute_count = 0
    if not secondary_cues or not (root / "asr-consensus.json").is_file():
        before_filter = len(deliberate_mute_anchors)
        # Near-zero energy between separate utterances is common in edited speech.
        # Require same-cue context and independent VAD on both sides for raw digital drops.
        deliberate_mute_anchors = [
            anchor for anchor in deliberate_mute_anchors
            if anchor.get("kind") != "deliberate_digital_mute"
            or _supports_in_utterance_mute(anchor, guarded_segments, vad_intervals)
        ]
        selected = filter_high_confidence_mute_anchors(
            deliberate_mute_anchors, max_anchors=max(1, len(deliberate_mute_anchors)),
        )
        deliberate_mute_anchors = selected["high_confidence_anchors"]
        uncorroborated_mute_count = before_filter - len(deliberate_mute_anchors)
    for bgm_anc in detect_bgm_masked_mute_gaps(guarded_segments):
        b0, b1 = float(bgm_anc["start"]), float(bgm_anc["end"])
        if not any(min(b1, float(a["end"])) - max(b0, float(a["start"])) > 0.25 for a in deliberate_mute_anchors):
            deliberate_mute_anchors.append(bgm_anc)
    deliberate_mute_anchors.sort(key=lambda a: (float(a.get("start") or 0.0), float(a.get("end") or 0.0)))
    sdh_audio_events = extract_sdh_audio_events(guarded_segments)

    cantonese_segment_count = sum(1 for s in guarded_segments if s.get("cantonese_protected"))
    report = {
        "schema": SCHEMA,
        "bundle_dir": str(root),
        "source_video_path": source_video,
        "status": "completed" if vad_report.get("ok") else "partial_without_vad",
        "summary": {
            "primary_segment_count": len(primary_cues),
            "guarded_segment_count": len(guarded_segments),
            "empty_segments_dropped": empty_dropped,
            "silence_hallucinations_suppressed": len(silence_hallucinations),
            "cantonese_protected_segments": cantonese_segment_count,
            "vad_speech_segment_count": len(vad_intervals),
            "deliberate_mute_anchor_count": len(deliberate_mute_anchors),
            "uncorroborated_digital_mute_count": uncorroborated_mute_count,
            "sdh_audio_event_count": len(sdh_audio_events),
            "adjudicated_conflict_count": len(adjudication_items),
            "adjudication_decision_counts": decision_counts,
            "updated_at": now_iso(),
        },
        "silence_hallucinations": silence_hallucinations,
        "suppressed_segments": suppressed_segments,
        "deliberate_mute_anchors": deliberate_mute_anchors,
        "sdh_audio_events": sdh_audio_events,
        "adjudications": adjudication_items,
    }

    if write:
        write_json(root / "asr-vad-dialect-guard.json", report)
        write_text_atomic(root / "asr-vad-dialect-guard.md", _render_markdown(report))
        write_json(
            root / "guarded-transcript.json",
            {
                "schema": "video_knowledge_pipeline.guarded_transcript.v1",
                "source_transcript": "normalized-transcript.json",
                "segment_count": len(guarded_segments),
                "suppressed_count": len(suppressed_segments),
                "deliberate_mute_anchors": deliberate_mute_anchors,
                "sdh_audio_events": sdh_audio_events,
                "segments": guarded_segments,
                "updated_at": now_iso(),
            },
        )
        manifest["asr_vad_dialect_guard_json"] = "asr-vad-dialect-guard.json"
        manifest["asr_vad_dialect_guard_markdown"] = "asr-vad-dialect-guard.md"
        manifest["guarded_transcript_json"] = "guarded-transcript.json"
        manifest["asr_vad_dialect_guard_summary"] = {
            **report["summary"],
            "status": report["status"],
        }
        write_json(manifest_path, manifest)

    return report


def _load_secondary_cues(root: Path, manifest: dict[str, Any]) -> list[dict[str, Any]]:
    sec = manifest.get("asr_secondary_transcript")
    candidates: list[Path] = []
    if isinstance(sec, str) and sec.strip():
        p = Path(sec)
        candidates.append(p if p.is_absolute() else root / p)
    elif isinstance(sec, dict):
        for k in ("path", "normalized_transcript_json", "transcript_path"):
            v = sec.get(k)
            if isinstance(v, str) and v.strip():
                p = Path(v)
                candidates.append(p if p.is_absolute() else root / p)
    for fp in root.glob("dual-asr-runs/*/secondary/transcripts/*/normalized-transcript.json"):
        candidates.append(fp)
    for cand in candidates:
        if cand.is_file():
            data = read_json(cand)
            if isinstance(data, dict):
                segs = data.get("segments") or data.get("cues") or []
                if isinstance(segs, list):
                    return [s for s in segs if isinstance(s, dict)]
            elif isinstance(data, list):
                return [s for s in data if isinstance(s, dict)]
    return []


def _supports_in_utterance_mute(
    anchor: dict[str, Any], cues: list[dict[str, Any]], vad: list[tuple[float, float]],
) -> bool:
    start, end = float(anchor["start"]), float(anchor["end"])
    flank = 0.25
    return (
        any(float(cue.get("start") or 0) <= start - flank and float(cue.get("end") or 0) >= end + flank for cue in cues)
        and compute_interval_overlap_seconds(start - flank, start, vad) >= 0.15
        and compute_interval_overlap_seconds(end, end + flank, vad) >= 0.15
        and compute_interval_overlap_seconds(start, end, vad) <= 0.05
    )


def _secondary_text_in_span(secondary_cues: list[dict[str, Any]], start: float, end: float) -> str:
    parts = []
    for cue in secondary_cues:
        cs = float(cue.get("start") or 0.0)
        ce = float(cue.get("end") or cs)
        # Require meaningful overlap inside segment (avoid edge spillover)
        ov = min(end, ce) - max(start, cs)
        if ov >= 0.5:
            t = str(cue.get("text") or "").strip()
            if t:
                parts.append(t)
    return " ".join(parts).strip()


def _collect_evidence_ascii_vocab(timeline: list[dict[str, Any]], manifest: dict[str, Any]) -> set[str]:
    blobs: list[str] = []
    for seg in timeline:
        if isinstance(seg, dict):
            blobs.append(str(seg.get("visual_text") or ""))
            blobs.append(str(seg.get("ocr_backfilled_text") or ""))
    for k in ("webpage_title", "description", "title"):
        if manifest.get(k):
            blobs.append(str(manifest[k]))
    pm = manifest.get("page_metadata")
    if isinstance(pm, dict):
        blobs.append(json.dumps(pm, ensure_ascii=False))
    vocab: set[str] = set()
    for blob in blobs:
        for tok in re.findall(r"[A-Za-z][A-Za-z0-9_.-]{1,}", blob):
            vocab.add(tok.lower())
    return vocab


def _prune_leading_silence_hallucination(
    *,
    text: str,
    duration: float,
    vad_ratio: float,
    secondary_text: str,
) -> tuple[str, str] | None:
    """When >88% of a long segment is silent, prune a leading sentence absent from secondary ASR."""
    if duration < 10.0 or vad_ratio >= 0.12:
        return None
    parts = [p.strip() for p in re.split(r"(?<=[。！？!?])", text) if p.strip()]
    if len(parts) < 2:
        return None
    lead = parts[0]
    rest = "".join(parts[1:]).strip()
    if not rest:
        return None
    # Check character overlap of leading sentence against secondary ASR in the same span
    lead_chars = set(re.sub(r"[\W_]+", "", lead))
    sec_chars = set(re.sub(r"[\W_]+", "", secondary_text))
    overlap = len(lead_chars & sec_chars) / float(max(1, len(lead_chars)))
    if overlap < 0.25:
        return lead, rest
    return None


def _arbitrate_bundle_conflicts(
    root: Path,
    *,
    vad_intervals: list[tuple[float, float]],
    silence_threshold: float,
    evidence_ascii_vocab: set[str],
) -> list[dict[str, Any]]:
    pack_path = root / "asr-consensus-adjudication-pack.json"
    if not pack_path.is_file():
        return []
    pack = read_json(pack_path)
    if not isinstance(pack, dict):
        return []
    clusters = pack.get("clusters") or []
    diffs = pack.get("differences") or []
    diffs_by_cluster: dict[str, list[dict[str, Any]]] = {}
    for d in diffs:
        if isinstance(d, dict):
            cid = str(d.get("cluster_id") or "")
            diffs_by_cluster.setdefault(cid, []).append(d)

    out: list[dict[str, Any]] = []
    for cl in clusters:
        if not isinstance(cl, dict):
            continue
        cid = str(cl.get("cluster_id") or cl.get("id") or "")
        cdiffs = diffs_by_cluster.get(cid) or []
        if cdiffs:
            p_text = " … ".join(str(d.get("primary_text") or "∅") for d in cdiffs)
            s_text = " … ".join(str(d.get("secondary_text") or "∅") for d in cdiffs)
            starts = [float((d.get("estimated_time") or {}).get("start") or 0.0) for d in cdiffs]
            ends = [float((d.get("estimated_time") or {}).get("end") or 0.0) for d in cdiffs]
            start = min(starts) if starts else 0.0
            end = max(ends) if ends else start
        else:
            p_text = str(cl.get("primary_text") or cl.get("candidate_a") or "")
            s_text = str(cl.get("secondary_text") or cl.get("candidate_b") or "")
            start, end = _parse_time_range(str(cl.get("time_range") or ""))

        vad_ov = compute_interval_overlap_seconds(start, end, vad_intervals)
        dur = max(0.01, end - start)
        # Also detect per-diff silence hallucination when primary has text, secondary is empty, and >88% of span is silent
        has_empty_secondary_diff = any(
            str(d.get("primary_text") or "").strip() and not str(d.get("secondary_text") or "").strip()
            for d in cdiffs
        )
        is_sil = bool(vad_intervals) and (
            (vad_ov / dur) < 0.12
            and (vad_ov < silence_threshold or dur >= 10.0)
            and (not s_text.strip(" ∅…") or has_empty_secondary_diff)
        )
        if is_sil and has_empty_secondary_diff:
            # Target specifically the empty-secondary diff inside the silent span
            sil_p = " … ".join(
                str(d.get("primary_text") or "")
                for d in cdiffs
                if str(d.get("primary_text") or "").strip() and not str(d.get("secondary_text") or "").strip()
            )
            verdict = arbitrate_dual_asr_conflict(
                sil_p,
                "∅",
                is_vad_silence=True,
                evidence_ascii_vocab=evidence_ascii_vocab,
            )
        else:
            verdict = arbitrate_dual_asr_conflict(
                p_text,
                s_text,
                is_vad_silence=is_sil,
                evidence_ascii_vocab=evidence_ascii_vocab,
            )
        out.append(
            {
                "cluster_id": cid,
                "start": round(start, 3),
                "end": round(end, 3),
                "primary_text": p_text[:200],
                "secondary_text": s_text[:200],
                "vad_speech_seconds": vad_ov,
                **verdict,
            }
        )
    return out


def _parse_time_range(text: str) -> tuple[float, float]:
    m = re.findall(r"(\d+):(\d+):(\d+(?:\.\d+)?)", text)
    if len(m) >= 2:
        def _sec(t: tuple[str, str, str]) -> float:
            return int(t[0]) * 3600 + int(t[1]) * 60 + float(t[2])
        return _sec(m[0]), _sec(m[1])
    return 0.0, 0.0


def _render_markdown(report: dict[str, Any]) -> str:
    s = report.get("summary") or {}
    lines = [
        "# ASR Silero VAD & Dialect-Aware Guard Report",
        "",
        f"- Bundle: `{report.get('bundle_dir')}`",
        f"- Status: `{report.get('status')}`",
        f"- Primary segments: `{s.get('primary_segment_count')}` -> Guarded segments: `{s.get('guarded_segment_count')}`",
        f"- Empty segments dropped: `{s.get('empty_segments_dropped')}`",
        f"- Silence hallucinations suppressed: `{s.get('silence_hallucinations_suppressed')}`",
        f"- Cantonese-protected segments: `{s.get('cantonese_protected_segments')}`",
        f"- Silero VAD speech segments: `{s.get('vad_speech_segment_count')}`",
        f"- Deliberate mute/bleep anchors: `{s.get('deliberate_mute_anchor_count', 0)}` | SDH audio/emotion cues: `{s.get('sdh_audio_event_count', 0)}`",
        f"- Dual-ASR conflict decisions: `{json.dumps(s.get('adjudication_decision_counts') or {}, ensure_ascii=False)}`",
        "",
        "## Suppressed Silence Hallucinations",
        "",
    ]
    halls = report.get("silence_hallucinations") or []
    if not halls:
        lines.append("- (none)")
    for h in halls:
        lines.append(
            f"- `seg[{h['segment_index']}]` `{h['start']}s-{h['end']}s` (VAD speech={h['vad_speech_seconds']}s, ratio={h['vad_speech_ratio']}): `{h['text']}`"
        )
    lines.extend(["", "## Key Protected / Blocked Dual-ASR Conflicts", ""])
    interesting = [
        a
        for a in (report.get("adjudications") or [])
        if a.get("decision")
        in {
            "keep_primary_cantonese_protected",
            "suppress_primary_silence_hallucination",
            "block_ungrounded_secondary_ascii",
        }
    ]
    if not interesting:
        lines.append("- (none)")
    for a in interesting:
        lines.append(
            f"- `{a['cluster_id']}` `{a['start']}s-{a['end']}s` -> **`{a['decision']}`** | primary=`{a['primary_text']}` | secondary=`{a['secondary_text']}` | reason: {a['reason']}"
        )
    return "\n".join(lines).rstrip() + "\n"
