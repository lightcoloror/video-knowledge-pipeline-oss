from __future__ import annotations

import json
from pathlib import Path

from video_knowledge_pipeline import funasr_diarization_hotword as fdh
from video_knowledge_pipeline import video_rag_search as vrs


def test_harvest_bundle_hotwords_extracts_technical_terms_and_tags(tmp_path: Path) -> None:
    bundle = tmp_path / "webui-bundle"
    bundle.mkdir()
    (bundle / "manifest.json").write_text(json.dumps({"title": "OpenChatCut Demo", "tags": ["VLOOKUP"]}), encoding="utf-8")
    (bundle / "timeline.json").write_text(
        json.dumps([{"index": 1, "visual_text": "ALERT-CODE-7741 ERR_SYNC_4092 OpenChatCut http://example.com"}]),
        encoding="utf-8",
    )
    hw = fdh.harvest_bundle_hotwords(bundle, extra_hotwords=["结算"])
    assert "结算" in hw
    assert "VLOOKUP" in hw
    assert "OpenChatCut" in hw
    assert "ALERT-CODE-7741" in hw
    assert "ERR_SYNC_4092" in hw
    assert "http" not in [x.lower() for x in hw]


def test_run_funasr_diarization_hotword_parses_speakers_and_strips_raw_file(tmp_path: Path, monkeypatch) -> None:
    bundle = tmp_path / "webui-bundle"
    bundle.mkdir()
    wav = tmp_path / "clip.wav"
    wav.write_bytes(b"RIFF")
    (bundle / "manifest.json").write_text(json.dumps({"media_path": str(wav)}), encoding="utf-8")
    (bundle / "timeline.json").write_text(json.dumps([{"index": 1, "visual_text": "OpenChatCut"}]), encoding="utf-8")

    def fake_run(cmd, **_kwargs):
        out_idx = cmd.index("--output") + 1
        raw_path = Path(cmd[out_idx])
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_text(
            json.dumps(
                {
                    "device": "cuda",
                    "result": [
                        {
                            "text": "大家好。欢迎来到OpenChatCut。",
                            "sentence_info": [
                                {"start": 0, "end": 1800, "spk": 0, "text": "大家好。"},
                                {"start": 2000, "end": 5200, "spk": 1, "text": "欢迎来到OpenChatCut。"},
                            ],
                        }
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        class _Done:
            returncode = 0
            stdout = '{"ok": true}'
            stderr = ""

        return _Done()

    monkeypatch.setattr(fdh.subprocess, "run", fake_run)
    res = fdh.run_funasr_diarization_hotword(bundle, python_executable="fake-conda-py.exe", write=True)
    assert res["ok"] is True
    assert res["speaker_count"] == 2
    assert res["segment_count"] == 2
    assert "OpenChatCut" in res["hotwords"]
    assert not (bundle / "exports" / "funasr-diarization-hotword.raw.json").exists()
    assert (bundle / "exports" / "funasr-diarization-hotword.json").is_file()
    assert (bundle / "exports" / "funasr-diarization-hotword.md").is_file()


def test_video_rag_search_vector_backend_builds_and_reuses_cache(tmp_path: Path, monkeypatch) -> None:
    bundle = tmp_path / "webui-bundle"
    exports = bundle / "exports"
    exports.mkdir(parents=True)
    (bundle / "manifest.json").write_text(json.dumps({"title": "demo"}), encoding="utf-8")
    chunks = [
        {"id": "c1", "text": "证书轮换告警 ALERT-CODE-7741", "metadata": {"chunk_kind": "moment", "start": 10.0, "end": 20.0, "start_time": "00:10", "end_time": "00:20"}},
        {"id": "c2", "text": "深蹲膝盖内扣动作纠正", "metadata": {"chunk_kind": "moment", "start": 30.0, "end": 40.0, "start_time": "00:30", "end_time": "00:40"}},
    ]
    (exports / "video-rag-chunks.jsonl").write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in chunks) + "\n", encoding="utf-8")

    fake_model = tmp_path / "mini"
    fake_model.mkdir()
    (fake_model / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(vrs, "_resolve_embedding_model_dir", lambda: fake_model)
    monkeypatch.setattr(vrs, "_resolve_embedding_python", lambda: Path("fake-py.exe"))

    calls: list[int] = []

    def fake_embed(texts, **_kwargs):
        calls.append(len(texts))
        out = []
        for t in texts:
            if "告警" in t or "证书" in t or "安全" in t:
                out.append([1.0, 0.0])
            else:
                out.append([0.0, 1.0])
        return out

    monkeypatch.setattr(vrs, "_embed_texts_local", fake_embed)

    r1 = vrs.search_video_rag(bundle, query="安全问题", top_k=2, ensure_pack=False, retrieval_backend="vector", write=True)
    assert r1["retrieval_backend"] == "vector"
    assert r1["backend_status"] == "ok"
    assert r1["summary"]["vector_index_built"] is True
    assert r1["hits"][0]["chunk_id"] == "c1"
    assert calls == [3]

    # Second query reuses cached chunk vectors and only embeds the 1 query!
    r2 = vrs.search_video_rag(bundle, query="安全问题", top_k=2, ensure_pack=False, retrieval_backend="vector", write=True)
    assert r2["summary"]["vector_index_built"] is False
    assert r2["hits"][0]["chunk_id"] == "c1"
    assert calls == [3, 1]
