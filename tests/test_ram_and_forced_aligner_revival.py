from __future__ import annotations

import json
from pathlib import Path

from video_knowledge_pipeline import general_tagger_adapter as gta
from video_knowledge_pipeline import path_defaults as pd
from video_knowledge_pipeline import qwen3_forced_aligner_runner as qfa


def test_path_defaults_discover_workspace_and_shared_models_without_hardcoded_paths(monkeypatch) -> None:
    monkeypatch.delenv("VKP_WORKSPACE_ROOT", raising=False)
    monkeypatch.delenv("VKP_LOCAL_MODEL_ROOT", raising=False)
    ws = pd.workspace_root()
    assert ws.is_dir()
    assert (ws / "tool-source-review").is_dir() or (ws / "source-reviews").is_dir() or ws == pd.project_root().parent
    src_text = Path(pd.__file__).read_text(encoding="utf-8").casefold()
    assert ":\\users\\" not in src_text
    assert ("used-" + "by-codex") not in src_text


def test_resolve_local_forced_aligner_model_prefers_local_dir(tmp_path: Path, monkeypatch) -> None:
    models = tmp_path / "models"
    fa_dir = models / "Qwen3-ForcedAligner-0.6B"
    fa_dir.mkdir(parents=True)
    (fa_dir / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("VKP_LOCAL_MODEL_ROOT", str(models))
    resolved = qfa.resolve_local_forced_aligner_model(qfa.DEFAULT_HF_MODEL)
    assert Path(resolved) == fa_dir.resolve()


def test_general_tagger_uses_worker_batch_when_in_process_ram_unavailable(tmp_path: Path, monkeypatch) -> None:
    bundle = tmp_path / "webui-bundle"
    frames_dir = bundle / "frames"
    frames_dir.mkdir(parents=True)
    img_path = frames_dir / "f1.jpg"
    img_path.write_bytes(b"\xff\xd8\xff\xd9")

    (bundle / "manifest.json").write_text(json.dumps({"title": "demo"}), encoding="utf-8")
    (bundle / "timeline.json").write_text(
        json.dumps([{"index": 1, "start": 0.0, "end": 5.0, "frame_paths": ["frames/f1.jpg"]}]),
        encoding="utf-8",
    )

    fake_src = tmp_path / "recognize-anything"
    fake_src.mkdir()
    fake_ckpt = tmp_path / "ram_plus.pth"
    fake_ckpt.write_bytes(b"ckpt")
    fake_tok = tmp_path / "tok"
    fake_tok.mkdir()
    (fake_tok / "vocab.txt").write_text("[PAD]\n", encoding="utf-8")
    monkeypatch.setenv("VKP_RAM_PLUS_TOKENIZER", str(fake_tok))
    monkeypatch.setattr(gta, "_can_import_ram_in_process", lambda _src: False)

    called: dict[str, int] = {"count": 0}

    def fake_worker(frame_paths, **_kwargs):
        called["count"] += 1
        return {
            str(Path(p).resolve()): {
                "tags_en": ["gym", "squat"],
                "tags_zh": ["健身房", "蹲"],
            }
            for p in frame_paths
        }

    monkeypatch.setattr(gta, "_run_ram_plus_worker_batch", fake_worker)

    res = gta.run_general_tagger(
        bundle,
        source_root=fake_src,
        checkpoint_path=fake_ckpt,
        device="cuda",
        prefer_language="zh",
        execute=True,
        write=True,
    )
    assert res["status"] == "completed"
    assert res["ok"] is True
    assert called["count"] == 1
    assert res["annotation_count"] == 1
    assert res["annotations"][0]["tags"] == ["健身房", "蹲"]
    assert (bundle / "exports" / "general-tagger.json").is_file()
    assert (bundle / "exports" / "general-tagger.md").is_file()


def test_run_bundle_forced_alignment_writes_exports_and_manifest(tmp_path: Path, monkeypatch) -> None:
    bundle = tmp_path / "webui-bundle"
    bundle.mkdir()
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"fake-mp4")
    (bundle / "manifest.json").write_text(json.dumps({"title": "demo", "media_path": str(media)}), encoding="utf-8")
    (bundle / "guarded-transcript.json").write_text(
        json.dumps({"segments": [{"start": 0.0, "end": 2.0, "text": "你好世界"}]}, ensure_ascii=False),
        encoding="utf-8",
    )

    def fake_run(cmd, **_kwargs):
        out_idx = cmd.index("--output") + 1
        out_path = Path(cmd[out_idx])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(
                {
                    "schema": qfa.SCHEMA,
                    "provider": "qwen3-forced-aligner",
                    "model": "local-fa",
                    "ok": True,
                    "status": "completed",
                    "word_count": 4,
                    "chunk_count": 1,
                    "timestamps_monotonic": True,
                    "timing_resolution_seconds": 0.08,
                    "device": "cuda:0",
                    "dtype": "bfloat16",
                    "language": "Chinese",
                    "transcript_path": str(bundle / "guarded-transcript.json"),
                    "words": [
                        {"text": "你", "start": 0.1, "end": 0.3, "chunk_index": 0},
                        {"text": "好", "start": 0.3, "end": 0.5, "chunk_index": 0},
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        class _Done:
            returncode = 0
            stdout = "{}"
            stderr = ""

        return _Done()

    monkeypatch.setattr(qfa.subprocess, "run", fake_run)
    res = qfa.run_bundle_forced_alignment(bundle, python_executable="fake-python.exe", write=True)
    assert res["ok"] is True
    assert res["word_count"] == 4
    assert (bundle / "exports" / "forced-alignment.json").is_file()
    assert (bundle / "exports" / "forced-alignment.md").is_file()
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["forced_alignment_json"] == "exports/forced-alignment.json"
    assert manifest["forced_alignment_summary"]["word_count"] == 4


def test_bundle_frame_records_remaps_external_frame_path_to_copied_bundle_asset(tmp_path: Path) -> None:
    bundle = tmp_path / "webui-bundle"
    assets_dir = bundle / "assets"
    assets_dir.mkdir(parents=True)
    copied = assets_dir / "0001-frame.jpg"
    copied.write_bytes(b"\xff\xd8\xff\xd9")
    external = tmp_path / "videos" / "v1" / "frames" / "001.jpg"
    external.parent.mkdir(parents=True)
    external.write_bytes(b"\xff\xd8\xff\xd9")

    timeline = [
        {
            "index": 1,
            "start": 0.0,
            "end": 5.0,
            "frame_paths": [str(external)],
            "assets": [{"source": str(external), "path": "assets/0001-frame.jpg", "copied": "true"}],
        }
    ]
    rows = gta.bundle_frame_records(bundle, timeline)
    assert len(rows) == 1
    assert rows[0]["frame_path"] == copied.resolve()
