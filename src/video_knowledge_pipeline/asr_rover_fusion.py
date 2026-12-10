from __future__ import annotations

import difflib
import re
from pathlib import Path
from statistics import median
from typing import Any

from .asr_secondary_provenance import comparison_secondary
from .models import now_iso
from .storage import read_json, write_json, write_text_atomic

SCHEMA = "video_knowledge_pipeline.asr_rover_fusion.v1"
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*%?|[\u4e00-\u9fff]")
_ASCII_OCR_TERM_RE = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{2,}")
_CJK_BRACKET_TERM_RE = re.compile(r"[「『【《\"]([\u4e00-\u9fffA-Za-z0-9_.-]{2,16})[」』】》\"]")


def tokenize_mixed_cjk_ascii(text: str) -> list[str]:
    """Tokenize mixed Chinese/English text into per-character CJK and whole ASCII/numeric tokens."""
    return _TOKEN_RE.findall(str(text or ""))


def _join_tokens(tokens: list[str]) -> str:
    if not tokens:
        return ""
    out: list[str] = []
    for tok in tokens:
        if not tok:
            continue
        is_ascii = bool(tok[0].isascii() and (tok[0].isalnum() or tok[0] in "_"))
        if out:
            prev = out[-1]
            prev_ascii = bool(prev[-1].isascii() and (prev[-1].isalnum() or prev[-1] in "%._-"))
            if is_ascii and prev_ascii:
                out.append(" ")
        out.append(tok)
    return "".join(out).strip()


def align_and_vote_rover(
    hypotheses: list[dict[str, Any]],
    *,
    ocr_prior_terms: list[str] | None = None,
    min_consensus_ratio: float = 0.60,
    ocr_prior_bonus: float = 0.95,
) -> dict[str, Any]:
    """Perform NIST ROVER-style multi-engine confusion-network alignment and weighted voting."""
    prepared: list[dict[str, Any]] = []
    for idx, hyp in enumerate(hypotheses or []):
        if not isinstance(hyp, dict):
            continue
        text = str(hyp.get("text") or "").strip()
        tokens = tokenize_mixed_cjk_ascii(text)
        if not tokens:
            continue
        engine = str(hyp.get("engine") or f"engine-{idx + 1}").strip()
        weight = max(0.05, float(hyp.get("weight") or 1.0))
        prepared.append(
            {
                "engine": engine,
                "text": text,
                "tokens": tokens,
                "norm_tokens": [t.lower() for t in tokens],
                "weight": weight,
            }
        )

    if not prepared:
        return {
            "schema": SCHEMA,
            "engine_count": 0,
            "engines": [],
            "fused_text": "",
            "agreement_ratio": 1.0,
            "ocr_rescued_terms": [],
            "disagreements": [],
            "review_required_count": 0,
            "slot_count": 0,
        }

    if len(prepared) == 1:
        only = prepared[0]
        return {
            "schema": SCHEMA,
            "engine_count": 1,
            "engines": [only["engine"]],
            "fused_text": _join_tokens(only["tokens"]),
            "agreement_ratio": 1.0,
            "ocr_rescued_terms": [],
            "disagreements": [],
            "review_required_count": 0,
            "slot_count": len(only["tokens"]),
        }

    med_len = float(median(len(h["tokens"]) for h in prepared))
    bb_idx = max(
        range(len(prepared)),
        key=lambda i: (prepared[i]["weight"], -abs(len(prepared[i]["tokens"]) - med_len)),
    )
    backbone = prepared[bb_idx]
    bb_len = len(backbone["tokens"])
    total_weight = sum(h["weight"] for h in prepared)

    # For each backbone position [0..bb_len-1], collect per-engine vote;
    # for each gap [0..bb_len], collect inserted token sequences by non-backbone engines.
    match_votes: list[list[tuple[str, str, float]]] = [
        [(backbone["engine"], backbone["tokens"][i], backbone["weight"])] for i in range(bb_len)
    ]
    gap_votes: list[dict[str, list[tuple[str, float]]]] = [{} for _ in range(bb_len + 1)]

    for h_i, hyp in enumerate(prepared):
        if h_i == bb_idx:
            continue
        sm = difflib.SequenceMatcher(None, backbone["norm_tokens"], hyp["norm_tokens"], autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag in {"equal", "replace"}:
                span_bb = i2 - i1
                span_hyp = j2 - j1
                paired = min(span_bb, span_hyp)
                for k in range(paired):
                    match_votes[i1 + k].append((hyp["engine"], hyp["tokens"][j1 + k], hyp["weight"]))
                for i in range(i1 + paired, i2):
                    match_votes[i].append((hyp["engine"], "", hyp["weight"]))
                if span_hyp > paired:
                    extra = hyp["tokens"][j1 + paired : j2]
                    gap_votes[i2][hyp["engine"]] = gap_votes[i2].get(hyp["engine"], []) + extra
            elif tag == "delete":
                for i in range(i1, i2):
                    match_votes[i].append((hyp["engine"], "", hyp["weight"]))
            elif tag == "insert":
                extra = hyp["tokens"][j1:j2]
                gap_votes[i1][hyp["engine"]] = gap_votes[i1].get(hyp["engine"], []) + extra

    # Flatten confusion network: gap[0], match[0], gap[1], ..., match[bb_len-1], gap[bb_len]
    slots: list[list[tuple[str, str, float]]] = []
    engine_weights = {h["engine"]: h["weight"] for h in prepared}

    def _append_gap(gap_map: dict[str, list[str]]) -> None:
        if not gap_map:
            return
        max_ins = max(len(seq) for seq in gap_map.values())
        for pos in range(max_ins):
            slot: list[tuple[str, str, float]] = []
            for eng, w in engine_weights.items():
                seq = gap_map.get(eng) or []
                tok = seq[pos] if pos < len(seq) else ""
                slot.append((eng, tok, w))
            slots.append(slot)

    for idx in range(bb_len):
        _append_gap(gap_votes[idx])
        slots.append(match_votes[idx])
    _append_gap(gap_votes[bb_len])

    prior_norms: set[str] = set()
    for term in ocr_prior_terms or []:
        t_clean = str(term or "").strip().lower()
        if t_clean:
            prior_norms.add(t_clean)
            for sub in tokenize_mixed_cjk_ascii(t_clean):
                if len(sub) >= 2:
                    prior_norms.add(sub)

    fused_tokens: list[str] = []
    disagreements: list[dict[str, Any]] = []
    ocr_rescued: list[str] = []
    slot_shares: list[float] = []

    for slot_idx, entries in enumerate(slots):
        buckets: dict[str, dict[str, Any]] = {}
        for eng, tok, w in entries:
            norm = tok.lower()
            b = buckets.setdefault(
                norm,
                {"raw_weight": 0.0, "score": 0.0, "surfaces": {}, "engines": []},
            )
            b["raw_weight"] += w
            b["score"] += w
            b["engines"].append(eng)
            if tok:
                b["surfaces"][tok] = b["surfaces"].get(tok, 0.0) + w

        applied_prior_to: set[str] = set()
        for norm, b in buckets.items():
            if norm and norm in prior_norms and b["raw_weight"] < total_weight:
                b["score"] += float(ocr_prior_bonus)
                applied_prior_to.add(norm)

        best_norm, best_bucket = max(
            buckets.items(),
            key=lambda kv: (kv[1]["score"], kv[1]["raw_weight"], 1 if kv[0] else 0, len(kv[0])),
        )
        raw_top_share = round(best_bucket["raw_weight"] / max(1e-6, total_weight), 4)
        slot_shares.append(raw_top_share)

        best_surface = ""
        if best_norm and best_bucket["surfaces"]:
            best_surface = max(
                best_bucket["surfaces"].items(),
                key=lambda kv: (kv[1], 1 if any(c.isupper() for c in kv[0]) else 0, len(kv[0])),
            )[0]
            fused_tokens.append(best_surface)

        if best_norm in applied_prior_to:
            # Verify prior actually resolved a close or tied vote
            runner_up = max(
                (b["raw_weight"] for k, b in buckets.items() if k != best_norm),
                default=0.0,
            )
            if best_bucket["raw_weight"] <= runner_up + 0.05 and best_surface and best_surface not in ocr_rescued:
                ocr_rescued.append(best_surface)

        if raw_top_share < float(min_consensus_ratio):
            alts = [
                {
                    "token": (max(b["surfaces"], key=b["surfaces"].get) if b["surfaces"] else "<GAP>"),
                    "weight": round(b["raw_weight"], 3),
                    "engines": b["engines"],
                }
                for b in buckets.values()
            ]
            alts.sort(key=lambda x: -float(x["weight"]))
            disagreements.append(
                {
                    "slot_index": slot_idx,
                    "selected": best_surface or "<GAP>",
                    "consensus_ratio": raw_top_share,
                    "review_required": True,
                    "alternatives": alts,
                }
            )

    agreement_ratio = round(sum(slot_shares) / max(1, len(slot_shares)), 4)
    return {
        "schema": SCHEMA,
        "engine_count": len(prepared),
        "engines": [h["engine"] for h in prepared],
        "fused_text": _join_tokens(fused_tokens),
        "agreement_ratio": agreement_ratio,
        "ocr_rescued_terms": ocr_rescued,
        "disagreements": disagreements,
        "review_required_count": len(disagreements),
        "slot_count": len(slots),
    }


def collect_ocr_prior_terms(bundle_dir: str | Path) -> list[str]:
    """Harvest ASCII identifiers and explicitly delimited terms from timeline OCR + page metadata."""
    root = Path(bundle_dir).expanduser().resolve()
    timeline = read_json(root / "timeline.json") if (root / "timeline.json").is_file() else []
    manifest = read_json(root / "manifest.json") if (root / "manifest.json").is_file() else {}
    terms: list[str] = []
    seen: set[str] = set()

    def _add(t: str) -> None:
        clean = t.strip()
        if not clean or clean.lower() in seen:
            return
        seen.add(clean.lower())
        terms.append(clean)

    for row in timeline if isinstance(timeline, list) else []:
        if not isinstance(row, dict):
            continue
        blob = f"{row.get('ocr_backfilled_text') or ''}\n{row.get('visual_text') or ''}"
        for tok in _ASCII_OCR_TERM_RE.findall(blob):
            _add(tok)
        for m in _CJK_BRACKET_TERM_RE.findall(blob):
            _add(m)

    if isinstance(manifest, dict):
        for k in ("webpage_title", "title"):
            v = str(manifest.get(k) or "")
            for tok in _ASCII_OCR_TERM_RE.findall(v):
                _add(tok)
    return terms[:200]


def _span_text(cues: list[dict[str, Any]], start: float, end: float) -> str:
    parts: list[str] = []
    for c in cues:
        if not isinstance(c, dict):
            continue
        cs = float(c.get("start") or 0.0)
        ce = float(c.get("end") or cs)
        if min(end, ce) - max(start, cs) >= 0.35 or (cs >= start - 0.2 and ce <= end + 0.2):
            t = str(c.get("text") or "").strip()
            if t:
                parts.append(t)
    return " ".join(parts).strip()


def run_bundle_asr_rover_fusion(
    bundle_dir: str | Path,
    *,
    extra_tracks: list[dict[str, Any]] | None = None,
    write: bool = True,
) -> dict[str, Any]:
    """Fuse overlapping multi-engine ASR hypotheses across bundle conflict/targeted windows."""
    root = Path(bundle_dir).expanduser().resolve()
    guarded = read_json(root / "guarded-transcript.json") if (root / "guarded-transcript.json").is_file() else {}
    norm = read_json(root / "normalized-transcript.json") if (root / "normalized-transcript.json").is_file() else {}
    primary_cues = (
        (guarded.get("segments") if isinstance(guarded, dict) else None)
        or (norm.get("segments") if isinstance(norm, dict) else (norm if isinstance(norm, list) else []))
    )

    consensus_path = root / "asr-consensus.json"
    cons = read_json(consensus_path) if consensus_path.is_file() else {}
    cons = cons if isinstance(cons, dict) else {}
    engine, secondary_path = comparison_secondary(root, cons)
    secondary_engine = f"secondary_{engine or 'unknown'}"
    secondary_cues: list[dict[str, Any]] = []
    if secondary_path and secondary_path.suffix.lower() == ".json":
        data = read_json(secondary_path)
        segs = data.get("segments") if isinstance(data, dict) else (data if isinstance(data, list) else [])
        if isinstance(segs, list) and segs:
            secondary_cues = [s for s in segs if isinstance(s, dict)]

    whisper = read_json(root / "whisper-targeted-asr.json") if (root / "whisper-targeted-asr.json").is_file() else {}
    whisper_windows = [w for w in (whisper.get("windows") or []) if isinstance(w, dict) and w.get("status") == "completed"]
    if engine == "faster_whisper" and cons.get("secondary_scope") == "full":
        whisper_windows = []  # Don't admit an older same-engine retry as a third independent vote.
    asr_guard = read_json(root / "asr-vad-dialect-guard.json") if (root / "asr-vad-dialect-guard.json").is_file() else {}
    ocr_priors = collect_ocr_prior_terms(root)

    fused_windows: list[dict[str, Any]] = []
    seen_spans: set[tuple[int, int]] = set()

    # 1. Fuse targeted Whisper windows against primary + secondary
    for idx, w in enumerate(whisper_windows, start=1):
        s0 = float(w.get("start") or 0.0)
        s1 = float(w.get("end") or s0)
        hyps: list[dict[str, Any]] = []
        p_txt = _span_text(primary_cues, s0, s1)
        if p_txt:
            hyps.append({"engine": "primary_sensevoice", "text": p_txt, "weight": 1.0})
        sec_txt = _span_text(secondary_cues, s0, s1)
        if sec_txt:
            hyps.append({"engine": secondary_engine, "text": sec_txt, "weight": 1.05})
        w_txt = str(w.get("preferred_whisper_text") or w.get("whisper_auto_text") or "").strip()
        if w_txt:
            hyps.append({"engine": "targeted_whisper_large_v3", "text": w_txt, "weight": 1.1})
        for tr in extra_tracks or []:
            t_txt = _span_text(tr.get("segments") or [], s0, s1)
            if t_txt:
                hyps.append({"engine": str(tr.get("engine") or "extra"), "text": t_txt, "weight": float(tr.get("weight") or 1.0)})
        if len(hyps) < 2:
            continue
        seen_spans.add((int(round(s0)), int(round(s1))))
        voted = align_and_vote_rover(hyps, ocr_prior_terms=ocr_priors)
        fused_windows.append({"window_id": f"rover-w-{idx:02d}", "start": round(s0, 2), "end": round(s1, 2), "source": "whisper_targeted", **voted})

    # 2. Fuse remaining Dual-ASR adjudication conflict spans not covered above
    for idx, adj in enumerate(asr_guard.get("adjudications") or [], start=1):
        if not isinstance(adj, dict):
            continue
        s0 = float(adj.get("start") or 0.0)
        s1 = float(adj.get("end") or s0)
        if (int(round(s0)), int(round(s1))) in seen_spans:
            continue
        p_txt = str(adj.get("primary_text") or "").strip()
        sec_txt = str(adj.get("secondary_text") or "").strip()
        hyps = []
        if p_txt:
            hyps.append({"engine": "primary_sensevoice", "text": p_txt, "weight": 1.0})
        if sec_txt:
            hyps.append({"engine": secondary_engine, "text": sec_txt, "weight": 1.0})
        if len(hyps) < 2:
            continue
        voted = align_and_vote_rover(hyps, ocr_prior_terms=ocr_priors)
        seen_spans.add((int(round(s0)), int(round(s1))))
        fused_windows.append({"window_id": f"rover-c-{idx:02d}", "start": round(s0, 2), "end": round(s1, 2), "source": "dual_asr_conflict", **voted})

    # 3. Fallback to asr-consensus.json conflict windows when no adjudication pack / Whisper window fired
    if cons:
        for idx, cw in enumerate(cons.get("windows") or [], start=1):
            if not isinstance(cw, dict):
                continue
            p_txt = str(cw.get("primary_text") or "").strip()
            sec_txt = str(cw.get("secondary_text") or "").strip()
            if not p_txt or not sec_txt or p_txt == sec_txt:
                continue
            s0 = float(cw.get("primary_start") if cw.get("primary_start") is not None else (cw.get("start") or 0.0))
            s1 = float(cw.get("primary_end") if cw.get("primary_end") is not None else (cw.get("end") or s0))
            if (int(round(s0)), int(round(s1))) in seen_spans:
                continue
            hyps = [
                {"engine": "primary_sensevoice", "text": p_txt, "weight": 1.0},
                {"engine": secondary_engine, "text": sec_txt, "weight": 1.05},
            ]
            for tr in extra_tracks or []:
                t_txt = _span_text(tr.get("segments") or [], s0, s1)
                if t_txt:
                    hyps.append({"engine": str(tr.get("engine") or "extra"), "text": t_txt, "weight": float(tr.get("weight") or 1.0)})
            seen_spans.add((int(round(s0)), int(round(s1))))
            voted = align_and_vote_rover(hyps, ocr_prior_terms=ocr_priors)
            fused_windows.append({"window_id": f"rover-ac-{idx:02d}", "start": round(s0, 2), "end": round(s1, 2), "source": "asr_consensus_conflict", **voted})

    rescued_all = sorted({t for fw in fused_windows for t in (fw.get("ocr_rescued_terms") or [])})
    report = {
        "schema": SCHEMA,
        "bundle_dir": str(root),
        "status": "completed",
        "ok": True,
        "secondary_engine": secondary_engine,
        "summary": {
            "fused_window_count": len(fused_windows),
            "ocr_prior_term_count": len(ocr_priors),
            "ocr_rescued_terms": rescued_all,
            "total_disagreements": sum(int(fw.get("review_required_count") or 0) for fw in fused_windows),
            "updated_at": now_iso(),
        },
        "windows": fused_windows,
    }
    if write:
        exports = root / "exports"
        exports.mkdir(parents=True, exist_ok=True)
        write_json(exports / "asr-rover-fusion.json", report)
        md_lines = [
            "# ASR ROVER Multi-Engine Confusion-Network Fusion",
            "",
            f"- Windows fused: `{len(fused_windows)}` | OCR prior terms: `{len(ocr_priors)}` | OCR rescued: `{rescued_all}`",
            "",
        ]
        for fw in fused_windows:
            md_lines.append(
                f"- [{fw['start']:.1f}s-{fw['end']:.1f}s] (`{fw['engine_count']}` engines, agree=`{fw['agreement_ratio']:.2f}`): {fw['fused_text']}"
            )
        write_text_atomic(exports / "asr-rover-fusion.md", "\n".join(md_lines).rstrip() + "\n")
    return report
