from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from .asr_language import asr_language, recognized_language
from .asr_rover_fusion import run_bundle_asr_rover_fusion
from .asr_vad_dialect_guard import run_asr_vad_dialect_guard
from .deictic_motion_roi import run_deictic_motion_roi
from .dual_asr_workflow import run_dual_asr_workflow
from .file_hash import sha256_file
from .final_grounded_summary import run_final_grounded_summary
from .frame_recapture import run_frame_recapture_plan
from .funasr_diarization_hotword import run_funasr_diarization_hotword
from .general_tagger_adapter import run_general_tagger
from .local_video_run import prepare_local_video_run
from .models import now_iso
from .ocr_backfill import run_ocr_backfill
from .page_metadata import import_page_metadata
from .qwen3_forced_aligner_runner import run_bundle_forced_alignment
from .scene_detection_adapter import run_scene_detection
from .storage import read_json, write_json, write_text_atomic
from .transient_burst_capture import run_transient_burst_capture
from .video_frame_router import run_video_frame_router
from .video_rag_search import search_video_rag
from .visual_vlm_recovery import run_visual_vlm_recovery
from .whisper_targeted_asr import run_whisper_targeted_asr

SCHEMA = "video_knowledge_pipeline.local_full_pipeline.v1"
CHECKPOINT_SCHEMA = "video_knowledge_pipeline.local_full_pipeline_checkpoint.v1"
_FAIL_STATUSES = {
    "error",
    "failed",
    "audit_failed",
    "blocked",
    "blocked_setup",
    "alignment_failed",
    "completed_with_errors",
}


def _bundle_media_matches(bundle_dir: Path, media: Path, media_sha256: str) -> tuple[bool, dict[str, Any]]:
    """Verify strictly against persisted generation-time fingerprints; never re-hash manifest media_path on disk."""
    del media
    ckpt_path = bundle_dir / "full-pipeline-checkpoint.json"
    ckpt = read_json(ckpt_path) if ckpt_path.is_file() else {}
    ckpt = ckpt if isinstance(ckpt, dict) else {}
    if ckpt.get("media_sha256"):
        return str(ckpt.get("media_sha256")) == media_sha256, ckpt

    manifest_path = bundle_dir / "manifest.json"
    manifest = read_json(manifest_path) if manifest_path.is_file() else {}
    manifest = manifest if isinstance(manifest, dict) else {}
    for key in ("media_sha256", "source_sha256", "input_sha256"):
        val = str(manifest.get(key) or "").strip()
        if val:
            return val == media_sha256, ckpt

    # Fail closed: without positive generation-time cryptographic identity match, never reuse.
    return False, ckpt


def _completed_preprocess_log(checkpoint: dict[str, Any], media_sha256: str) -> list[dict[str, Any]] | None:
    # Older runs recorded the final stage log without separate completion fields.
    if (
        checkpoint.get("media_sha256") != media_sha256
        or checkpoint.get("preprocess_media_sha256", media_sha256) != media_sha256
        or checkpoint.get("preprocess_completed", True) is not True
        or checkpoint.get("preprocess_status", "completed") != "completed"
    ):
        return None
    log = checkpoint.get("preprocess_stage_log")
    if not isinstance(log, list) or not all(
        isinstance(row, dict)
        and isinstance(row.get("stage"), str)
        and row.get("ok") is True
        and str(row.get("status") or "").strip().lower() not in _FAIL_STATUSES
        for row in log
    ):
        return None
    required = {"prepare_local_video_run", "run_video_frame_router", "run_ocr_backfill"}
    return log if required <= {row["stage"] for row in log} else None


def _save_checkpoint(bundle_dir: Path, state: dict[str, Any]) -> None:
    if bundle_dir.is_dir():
        state["schema"] = CHECKPOINT_SCHEMA
        state["updated_at"] = now_iso()
        write_json(bundle_dir / "full-pipeline-checkpoint.json", state)


def _ocr_inventory_is_complete(bundle_dir: Path) -> bool:
    """Return True only when OCR execution inventory exists with zero pending, failed, blocked, or remaining items."""
    inv_path = bundle_dir / "ocr-execution-inventory.json"
    if not inv_path.is_file():
        return False
    try:
        inv = read_json(inv_path)
    except (OSError, ValueError):
        return False
    if not isinstance(inv, dict):
        return False
    summary = inv.get("summary")
    if not isinstance(summary, dict):
        return False
    pending = inv.get("pending_indexes")
    if isinstance(pending, list) and len(pending) > 0:
        return False
    return (
        summary.get("execution_complete") is True
        and int(summary.get("failed") or 0) == 0
        and int(summary.get("blocked") or 0) == 0
        and int(summary.get("not_run") or 0) == 0
        and int(summary.get("remaining") or 0) == 0
    )


def _enqueue_scene_boundary_recapture(bundle_dir: Path, media: Path, scene_res: dict[str, Any]) -> dict[str, Any]:
    """Feed uncovered PySceneDetect boundaries into manifest.frame_recapture so recapture can fill gaps."""
    manifest_path = bundle_dir / "manifest.json"
    timeline_path = bundle_dir / "timeline.json"
    if not manifest_path.is_file() or not timeline_path.is_file():
        return {"enqueued": 0, "skipped_reason": "manifest_or_timeline_missing"}
    boundaries = scene_res.get("boundaries") if isinstance(scene_res, dict) else []
    if not isinstance(boundaries, list) or not boundaries:
        return {"enqueued": 0, "skipped_reason": "no_scene_boundaries"}

    timeline = read_json(timeline_path)
    timeline = timeline if isinstance(timeline, list) else []
    sampled_times: list[float] = []
    for row in timeline:
        if isinstance(row, dict):
            sampled_times.append(float(row.get("start") or 0.0))

    manifest = read_json(manifest_path)
    manifest = manifest if isinstance(manifest, dict) else {}
    recapture = manifest.get("frame_recapture")
    if not isinstance(recapture, dict):
        recapture = {
            "schema": "video_knowledge_pipeline.frame_recapture.v1",
            "source": "pyscenedetect_scene_boundary",
            "planned_at": now_iso(),
            "items": [],
        }
    items = list(recapture.get("items") or [])
    existing_midpoints = {round(float(it.get("midpoint") or -999.0), 2) for it in items if isinstance(it, dict)}

    added = 0
    for b_idx, row in enumerate(boundaries, start=1):
        if not isinstance(row, dict):
            continue
        sec = round(float(row.get("seconds") or 0.0), 3)
        if sec <= 0.0:
            continue
        if any(abs(sec - t) <= 1.0 for t in sampled_times):
            continue
        if round(sec, 2) in existing_midpoints:
            continue
        # Map boundary to nearest timeline segment index
        nearest_index = 1
        best_dist = float("inf")
        for pos, trow in enumerate(timeline, start=1):
            if not isinstance(trow, dict):
                continue
            tstart = float(trow.get("start") or 0.0)
            tend = float(trow.get("end") or tstart)
            dist = 0.0 if tstart <= sec <= tend else min(abs(sec - tstart), abs(sec - tend))
            if dist < best_dist:
                best_dist = dist
                nearest_index = int(trow.get("index") or pos)
        out_rel = f"recaptured-frames/scene-boundary-{b_idx:03d}-{int(round(sec * 1000)):010d}ms.jpg"
        items.append(
            {
                "index": nearest_index,
                "midpoint": sec,
                "video_path": str(media),
                "output_path": str((bundle_dir / out_rel).resolve()),
                "recommended_action": "scene_boundary_recapture",
                "priority": "high",
                "reasons": ["pyscenedetect_scene_boundary_uncovered"],
                "cloud_vision_allowed_by_default": False,
            }
        )
        existing_midpoints.add(round(sec, 2))
        added += 1

    if added > 0:
        recapture["items"] = items
        recapture["planned_at"] = now_iso()
        manifest["frame_recapture"] = recapture
        write_json(manifest_path, manifest)
    return {"enqueued": added, "total_recapture_items": len(items)}


def run_local_full_pipeline(
    media_path: str | Path,
    output_dir: str | Path,
    *,
    title: str = "",
    page_metadata_json: str | Path | None = None,
    sample_interval: float = 5.0,
    max_frames: int = 120,
    secondary_asr_preset: str = "auto",
    language: str = "auto",
    secondary_language: str = "auto",
    whisper_model_path: str | Path | None = None,
    skip_dual_asr: bool = False,
    skip_whisper: bool = False,
    skip_vlm: bool = False,
    skip_summary: bool = False,
    enable_ram_tagger: bool = False,
    enable_forced_aligner: bool = False,
    enable_scene_detection: bool = False,
    enable_diarization_hotword: bool = False,
    enable_vector_rag: bool = False,
    ocr_engine: str = "rapidocr",
    forced_aligner_language: str = "",
    reuse_existing: bool = False,
    phase: str = "all",
    provider_config: dict[str, Any] | None = None,
    summary_mode: str = "local-llm",
) -> dict[str, Any]:
    """One-command local zero-paid end-to-end VKP pipeline from raw MP4 to final grounded summary.

    ``phase`` supports:
      - ``"all"`` (default): run all enabled stages in one invocation.
      - ``"preprocess"``: run PyTorch/ONNX audio, OCR, tagging, scene, and vector stages without LM Studio VLM.
      - ``"vlm"``: verify checkpoint media identity and run LM Studio VLM + final summary stages, merging
        with recorded ``preprocess`` stage receipts into one unified report.
    """
    if phase not in {"all", "preprocess", "vlm"}:
        raise ValueError("phase must be one of: all, preprocess, vlm")
    language, secondary_language = asr_language(language), asr_language(secondary_language)
    normalized_summary_mode = str(summary_mode or "local-llm").strip().lower()
    if normalized_summary_mode not in {"local-llm", "host-agent"}:
        raise ValueError("summary_mode must be one of: local-llm, host-agent")
    media = Path(media_path).expanduser().resolve()
    if not media.is_file():
        raise FileNotFoundError(f"media not found: {media}")
    media_sha256 = sha256_file(media)
    out_root = Path(output_dir).expanduser().resolve()
    bundle_dir = out_root / "webui-bundle"
    t_total0 = time.perf_counter()
    stages: list[dict[str, Any]] = []

    check_existing = reuse_existing or phase == "vlm"
    media_match, prev_ckpt = _bundle_media_matches(bundle_dir, media, media_sha256) if check_existing else (False, {})
    if phase == "vlm":
        prior_stages = _completed_preprocess_log(prev_ckpt, media_sha256)
        if not media_match or prior_stages is None or not (bundle_dir / "timeline.json").is_file():
            raise RuntimeError(
                f"phase='vlm' requires a completed matching preprocess receipt at {bundle_dir}; "
                "run phase='preprocess' first"
            )
        stages.extend(prior_stages)
    ckpt_state: dict[str, Any] = {
        "media_path": str(media),
        "media_sha256": media_sha256,
        "sample_interval": float(sample_interval),
        "max_frames": int(max_frames),
        "ocr_engine": str(ocr_engine),
        "secondary_asr_preset": str(secondary_asr_preset),
        "asr_language": language,
        "secondary_language": secondary_language,
        "stages": dict(prev_ckpt.get("stages") or {}) if media_match else {},
    }
    progress_path = os.environ.get("VKP_LOCAL_PIPELINE_PROGRESS")

    def _run_stage(name: str, fn: Any, *, required_files: list[Path] | None = None) -> Any:
        if progress_path:
            write_json(Path(progress_path), {"phase": phase, "stage": name, "status": "running"})
        t0 = time.perf_counter()
        try:
            res = fn()
            explicit_ok = res.get("ok") if isinstance(res, dict) else None
            status = str(res.get("status") or ("ok" if explicit_ok is not False else "failed")) if isinstance(res, dict) else "ok"
            missing = [str(p) for p in (required_files or []) if not p.is_file() or p.stat().st_size == 0]
            stage_ok = (explicit_ok is not False) and (status.strip().lower() not in _FAIL_STATUSES) and (not missing)
            entry: dict[str, Any] = {
                "stage": name,
                "ok": stage_ok,
                "status": status,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }
            if not stage_ok:
                err_msg = str(res.get("error") or "") if isinstance(res, dict) else ""
                if missing:
                    missing_msg = f"missing_required_artifacts: {', '.join(missing)}"
                    err_msg = f"{err_msg}; {missing_msg}".strip("; ")
                entry["error"] = err_msg or f"stage_returned_unhealthy_status: {status}"
                if missing:
                    entry["missing_artifacts"] = missing
            stages.append(entry)
            return res
        except Exception as exc:
            stages.append({"stage": name, "ok": False, "status": "error", "error": str(exc), "elapsed_sec": round(time.perf_counter() - t0, 2)})
            return {"ok": False, "status": "error", "error": str(exc)}

    run_preprocess = phase in {"all", "preprocess"}
    run_vlm_stages = phase in {"all", "vlm"}

    # 1. Intake + primary ASR (SenseVoiceSmall) + dense keyframes
    can_reuse_bundle = (
        reuse_existing
        and media_match
        and (language == "auto" or prev_ckpt.get("asr_language", "zh") == language)
        and (bundle_dir / "timeline.json").is_file()
        and (bundle_dir / "normalized-transcript.json").is_file()
        and (
            not prev_ckpt.get("sample_interval")
            or (
                float(prev_ckpt.get("sample_interval")) == float(sample_interval)
                and int(prev_ckpt.get("max_frames") or max_frames) == int(max_frames)
            )
        )
    )
    if run_preprocess:
        if can_reuse_bundle:
            stages.append({"stage": "prepare_local_video_run", "ok": True, "status": "reused_existing_bundle", "elapsed_sec": 0.0})
        else:
            prep_res = _run_stage(
                "prepare_local_video_run",
                lambda: prepare_local_video_run(
                    str(media),
                    str(out_root),
                    title=title or media.stem,
                    execute_asr=True,
                    asr_language=language,
                    build_initial_bundle=True,
                    sample_interval=sample_interval,
                    max_frames=max_frames,
                    sample_mode="dense-local",
                ),
                required_files=[bundle_dir / "timeline.json", bundle_dir / "normalized-transcript.json"],
            )
            if not stages[-1]["ok"]:
                raise RuntimeError(f"prepare_local_video_run failed for {media}: {prep_res}")
            manifest_path = bundle_dir / "manifest.json"
            if manifest_path.is_file():
                try:
                    manifest_obj = read_json(manifest_path)
                    if isinstance(manifest_obj, dict) and str(manifest_obj.get("media_sha256") or "") != media_sha256:
                        manifest_obj["media_sha256"] = media_sha256
                        write_json(manifest_path, manifest_obj)
                except (OSError, ValueError):
                    pass
            ckpt_state["stages"]["prepare_local_video_run"] = {"ok": True, "media_sha256": media_sha256}
            _save_checkpoint(bundle_dir, ckpt_state)

        if not (bundle_dir / "timeline.json").is_file():
            raise RuntimeError(f"prepare_local_video_run did not create bundle at {bundle_dir}")

        # Ensure checkpoint records current media_sha256 once bundle exists
        _save_checkpoint(bundle_dir, ckpt_state)

        # 2. Optional page metadata import
        if page_metadata_json:
            _run_stage("import_page_metadata", lambda: import_page_metadata(bundle_dir, page_metadata_json, write=True))

        # 2b. Optional local PySceneDetect shot-boundary detection BEFORE frame routing & OCR,
        #     enqueuing uncovered scene boundaries into manifest.frame_recapture and executing recapture same-run.
        scene_recapture_updated = False
        if enable_scene_detection:
            scene_res = _run_stage(
                "run_scene_detection",
                lambda: run_scene_detection(bundle_dir, media_path=str(media), detector="adaptive", write=True),
                required_files=[bundle_dir / "exports" / "scene-detection.json"],
            )
            if isinstance(scene_res, dict) and scene_res.get("ok"):
                recap_info = _enqueue_scene_boundary_recapture(bundle_dir, media, scene_res)
                enqueued_count = int(recap_info.get("enqueued") or 0)
                stages[-1]["recapture_enqueued"] = enqueued_count
                if enqueued_count > 0:
                    recap_run = _run_stage(
                        "run_frame_recapture_plan",
                        lambda: run_frame_recapture_plan(bundle_dir, execute=True),
                        required_files=[bundle_dir / "timeline.json"],
                    )
                    if isinstance(recap_run, dict) and int((recap_run.get("backfill") or {}).get("updated") or 0) > 0:
                        scene_recapture_updated = True

        # 3. Video frame router (with deictic triggers)
        _run_stage("run_video_frame_router", lambda: run_video_frame_router(bundle_dir, write=True))

        # 3b. Optional local RAM++ open-set bilingual tagging (CUDA GPU worker, 0 paid calls)
        if enable_ram_tagger:
            _run_stage(
                "run_general_tagger",
                lambda: run_general_tagger(bundle_dir, device="cuda", prefer_language="zh", execute=True, write=True),
                required_files=[bundle_dir / "exports" / "general-tagger.json"],
            )

        # 4. Local OCR backfill (RapidOCR 3.8.1 GPU worker with automatic Tesseract fallback)
        prev_ocr_meta = (prev_ckpt.get("stages") or {}).get("run_ocr_backfill") if isinstance(prev_ckpt.get("stages"), dict) else None
        can_reuse_ocr = (
            can_reuse_bundle
            and not scene_recapture_updated
            and _ocr_inventory_is_complete(bundle_dir)
            and (not prev_ocr_meta or (prev_ocr_meta.get("ok") and prev_ocr_meta.get("ocr_engine") == ocr_engine))
        )
        if can_reuse_ocr:
            stages.append({"stage": "run_ocr_backfill", "ok": True, "status": "reused_existing_ocr", "elapsed_sec": 0.0})
        else:
            def _run_ocr_with_fallback() -> dict[str, Any]:
                res = run_ocr_backfill(bundle_dir, execute=True, engine=ocr_engine, language="chi_sim+eng")
                if ocr_engine == "rapidocr" and not (res.get("runner") or {}).get("available"):
                    res = run_ocr_backfill(bundle_dir, execute=True, engine="auto", language="chi_sim+eng")
                # Distinguish complete OCR execution with low-confidence or empty real-camera frames from hard OCR failure.
                summary = res.get("summary") if isinstance(res, dict) else {}
                whole = summary.get("whole_bundle") if isinstance(summary, dict) else {}
                orig_status = str(res.get("status") or "") if isinstance(res, dict) else ""
                if (
                    isinstance(res, dict)
                    and orig_status in {"suspicious_results_need_review", "empty_results_need_recovery"}
                    and whole.get("execution_complete") is True
                    and int(summary.get("failed") or 0) == 0
                ):
                    return {
                        **res,
                        "ok": True,
                        "status": "completed_with_review_warnings",
                        "warning": orig_status,
                    }
                return res

            _run_stage(
                "run_ocr_backfill",
                _run_ocr_with_fallback,
                required_files=[bundle_dir / "ocr-execution-inventory.json"],
            )
            if stages[-1]["ok"]:
                ckpt_state["stages"]["run_ocr_backfill"] = {"ok": True, "ocr_engine": ocr_engine}
                _save_checkpoint(bundle_dir, ckpt_state)

        # 5. Dual-ASR review with an independent local secondary recognizer.
        prev_dual_meta = (prev_ckpt.get("stages") or {}).get("dual_asr_review") if isinstance(prev_ckpt.get("stages"), dict) else None
        can_reuse_dual = (
            can_reuse_bundle
            and (bundle_dir / "dual-asr-review.json").is_file()
            and (bundle_dir / "asr-consensus.json").is_file()
            and (
                (not prev_dual_meta and language == secondary_language == secondary_asr_preset == "auto")
                or (prev_dual_meta and prev_dual_meta.get("ok")
                    and prev_dual_meta.get("secondary_asr_preset") == secondary_asr_preset
                    and prev_dual_meta.get("language", "auto") == language
                    and prev_dual_meta.get("secondary_language", "auto") == secondary_language)
            )
        )
        if skip_dual_asr:
            stages.append({"stage": "dual_asr_review", "ok": True, "status": "skipped", "elapsed_sec": 0.0})
        elif can_reuse_dual:
            stages.append({"stage": "dual_asr_review", "ok": True, "status": "reused_existing_dual_asr", "elapsed_sec": 0.0})
        else:
            _run_stage(
                "dual_asr_review",
                lambda: run_dual_asr_workflow(
                    bundle_dir,
                    media_path=str(media),
                    mode="important",
                    secondary_preset=secondary_asr_preset,
                    language=language,
                    secondary_language=secondary_language,
                    execute=True,
                    write=True,
                ),
                required_files=[bundle_dir / "dual-asr-review.json", bundle_dir / "asr-consensus.json"],
            )
            if stages[-1]["ok"]:
                ckpt_state["stages"]["dual_asr_review"] = {
                    "ok": True, "secondary_asr_preset": secondary_asr_preset,
                    "language": language, "secondary_language": secondary_language,
                }
                _save_checkpoint(bundle_dir, ckpt_state)

        # 6. Independent Silero VAD + Dialect/ASCII guard
        _run_stage(
            "run_asr_vad_dialect_guard",
            lambda: run_asr_vad_dialect_guard(bundle_dir, media_path=str(media), reuse_existing_vad=can_reuse_bundle, write=True),
        )

        # 6b. Optional local Qwen3-ForcedAligner-0.6B word-level timestamp alignment (CUDA GPU worker, 120s chunks)
        if enable_forced_aligner:
            align_language = forced_aligner_language or (
                recognized_language(bundle_dir / "normalized-transcript.json") if language == "auto" else language
            )
            _run_stage(
                "run_bundle_forced_alignment",
                lambda: run_bundle_forced_alignment(
                    bundle_dir,
                    media_path=str(media),
                    language=align_language,
                    device="cuda",
                    chunk_seconds=120,
                    write=True,
                ) if align_language != "auto" else {"ok": False, "status": "blocked",
                                                    "error": "set --forced-aligner-language for mixed or untagged speech"},
                required_files=[bundle_dir / "exports" / "forced-alignment.json"],
            )

        # 6c. Optional local FunASR Contextual Paraformer (hotword) + CAM++ speaker diarization
        if enable_diarization_hotword:
            _run_stage(
                "run_funasr_diarization_hotword",
                lambda: run_funasr_diarization_hotword(
                    bundle_dir,
                    media_path=str(media),
                    auto_harvest_hotwords=True,
                    enable_diarization=True,
                    device="cuda",
                    write=True,
                ),
                required_files=[bundle_dir / "exports" / "funasr-diarization-hotword.json"],
            )

        # 7. Targeted 3rd-engine Whisper-large-v3 on Cantonese / English / high-divergence conflict windows
        if skip_whisper:
            stages.append({"stage": "run_whisper_targeted_asr", "ok": True, "status": "skipped", "elapsed_sec": 0.0})
        else:
            _run_stage(
                "run_whisper_targeted_asr",
                lambda: run_whisper_targeted_asr(bundle_dir, media_path=str(media), model_path=whisper_model_path, write=True),
            )

        # 7a. Pure-Python NIST ROVER confusion-network voting across available ASR engines + OCR prior
        _run_stage(
            "run_bundle_asr_rover_fusion",
            lambda: run_bundle_asr_rover_fusion(bundle_dir, write=True),
            required_files=[bundle_dir / "exports" / "asr-rover-fusion.json"],
        )

        # 7b. Optional local VideoRAG vector index build before LM Studio VLM claims VRAM
        if enable_vector_rag:
            _run_stage(
                "build_video_rag_vector_index",
                lambda: search_video_rag(
                    bundle_dir,
                    query=title or media.stem,
                    top_k=8,
                    ensure_pack=True,
                    retrieval_backend="vector",
                    write=True,
                ),
                required_files=[bundle_dir / "exports" / "video-rag-vectors.json"],
            )

        preprocess_completed = all(stage["ok"] for stage in stages)
        ckpt_state["preprocess_completed"] = preprocess_completed
        ckpt_state["preprocess_status"] = "completed" if preprocess_completed else "failed"
        ckpt_state["preprocess_media_sha256"] = media_sha256
        ckpt_state["preprocess_stage_log"] = list(stages)
        _save_checkpoint(bundle_dir, ckpt_state)

    summary_handoff_res: dict[str, Any] | None = None
    if run_vlm_stages:
        # 8. 2fps A-B-A transient flash modal capture + local VLM
        _run_stage(
            "run_transient_burst_capture",
            lambda: run_transient_burst_capture(
                bundle_dir,
                media_path=str(media),
                execute_vlm=not skip_vlm,
                provider_config=provider_config,
                write=True,
            ),
        )

        # 9. Deduplicated local VLM recovery on document_visual / mixed / empty-OCR / state-change frames
        _run_stage(
            "run_visual_vlm_recovery",
            lambda: run_visual_vlm_recovery(
                bundle_dir,
                execute_vlm=not skip_vlm,
                provider_config=provider_config,
                write=True,
            ),
        )

        # 10. Deictic trigger -> 1fps pixel-delta motion ROI -> local VLM
        _run_stage(
            "run_deictic_motion_roi",
            lambda: run_deictic_motion_roi(
                bundle_dir,
                media_path=str(media),
                execute_vlm=not skip_vlm,
                provider_config=provider_config,
                write=True,
            ),
        )

        # 11. Final evidence-grounded local summary synthesis + anti-injection audit (or universal Host-Agent handoff)
        if skip_summary:
            stages.append({"stage": "run_final_grounded_summary", "ok": True, "status": "skipped", "elapsed_sec": 0.0})
        elif normalized_summary_mode == "host-agent":
            summary_handoff_res = _run_stage(
                "run_final_grounded_summary",
                lambda: run_final_grounded_summary(
                    bundle_dir,
                    summary_mode="host-agent",
                    write=True,
                ),
                required_files=[
                    bundle_dir / "exports" / "grounded-summary-handoff.json",
                    bundle_dir / "exports" / "grounded-summary-handoff-packet.md",
                ],
            )
        else:
            _run_stage(
                "run_final_grounded_summary",
                lambda: run_final_grounded_summary(
                    bundle_dir,
                    execute_llm=not skip_vlm,
                    provider_config=provider_config,
                    summary_mode="local-llm",
                    write=True,
                ),
                required_files=[bundle_dir / "final-grounded-summary.md"],
            )

    total_sec = round(time.perf_counter() - t_total0, 2)
    failed = [s for s in stages if not s.get("ok")]
    awaiting_host_agent = (
        not failed
        and run_vlm_stages
        and not skip_summary
        and normalized_summary_mode == "host-agent"
    )
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "ok": len(failed) == 0,
        "media_path": str(media),
        "media_sha256": media_sha256,
        "output_dir": str(out_root),
        "bundle_dir": str(bundle_dir),
        "summary_mode": normalized_summary_mode,
        "status": "completed_with_errors" if failed else ("awaiting_host_agent" if awaiting_host_agent else "completed"),
        "total_elapsed_sec": total_sec,
        "stage_count": len(stages),
        "failed_stage_count": len(failed),
        "stages": stages,
        "artifacts": {
            "final_summary_md": str(bundle_dir / "final-grounded-summary.md"),
            "grounded_summary_handoff_json": str(bundle_dir / "exports" / "grounded-summary-handoff.json"),
            "grounded_summary_handoff_packet_md": str(bundle_dir / "exports" / "grounded-summary-handoff-packet.md"),
            "guarded_transcript_json": str(bundle_dir / "guarded-transcript.json"),
            "asr_guard_md": str(bundle_dir / "asr-vad-dialect-guard.md"),
            "whisper_targeted_md": str(bundle_dir / "whisper-targeted-asr.md"),
            "asr_rover_fusion_json": str(bundle_dir / "exports" / "asr-rover-fusion.json"),
            "transient_burst_md": str(bundle_dir / "transient-burst-capture.md"),
            "visual_vlm_recovery_md": str(bundle_dir / "visual-vlm-recovery.md"),
            "deictic_motion_roi_md": str(bundle_dir / "deictic-motion-roi.md"),
            "general_tagger_md": str(bundle_dir / "exports" / "general-tagger.md"),
            "forced_alignment_md": str(bundle_dir / "exports" / "forced-alignment.md"),
            "scene_detection_md": str(bundle_dir / "exports" / "scene-detection.md"),
            "funasr_diarization_hotword_md": str(bundle_dir / "exports" / "funasr-diarization-hotword.md"),
            "video_rag_vectors_json": str(bundle_dir / "exports" / "video-rag-vectors.json"),
        },
        "updated_at": now_iso(),
    }
    if isinstance(summary_handoff_res, dict) and summary_handoff_res.get("handoff_id"):
        report["summary_handoff"] = {
            "status": summary_handoff_res.get("status"),
            "handoff_id": summary_handoff_res.get("handoff_id"),
            "evidence_packet_path": summary_handoff_res.get("evidence_packet_path"),
            "handoff_state_path": summary_handoff_res.get("handoff_state_path"),
            "target_output_path": summary_handoff_res.get("target_output_path"),
            "submit_command": summary_handoff_res.get("submit_command"),
        }
    write_json(bundle_dir / "full-pipeline-run-summary.json", report)
    write_text_atomic(bundle_dir / "full-pipeline-run-summary.md", _render_markdown(report))
    return report


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# VKP Local Full Pipeline Run Summary",
        "",
        f"- Media: `{report.get('media_path')}`",
        f"- Media SHA-256: `{report.get('media_sha256')}`",
        f"- Bundle: `{report.get('bundle_dir')}`",
        f"- Summary Mode: `{report.get('summary_mode', 'local-llm')}`",
        f"- Status: `{report.get('status')}` (`ok={report.get('ok')}`) | Total elapsed: `{report.get('total_elapsed_sec')}s`",
        "",
        "| # | Stage | OK | Status | Elapsed (s) |",
        "|---|---|---|---|---|",
    ]
    for i, s in enumerate(report.get("stages") or [], start=1):
        lines.append(f"| {i} | `{s['stage']}` | `{s['ok']}` | `{s['status']}` | {s['elapsed_sec']} |")
    handoff = report.get("summary_handoff")
    if isinstance(handoff, dict) and handoff.get("handoff_id"):
        lines.extend(
            [
                "",
                "## Host-Agent Summary Handoff",
                "",
                f"- Handoff ID: `{handoff.get('handoff_id')}`",
                f"- Evidence Packet: `{handoff.get('evidence_packet_path')}`",
                f"- Target Output Markdown: `{handoff.get('target_output_path')}`",
                f"- Submit Command: `{handoff.get('submit_command')}`",
            ]
        )
    lines.extend(["", "## Deliverables", ""])
    for k, v in (report.get("artifacts") or {}).items():
        lines.append(f"- `{k}`: `{v}`")
    return "\n".join(lines).rstrip() + "\n"
