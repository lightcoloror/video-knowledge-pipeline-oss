from hashlib import sha256
import json
from pathlib import Path

import pytest

from video_knowledge_pipeline import video_rag_search as rag
from video_knowledge_pipeline.cli import main as cli_main
from video_knowledge_pipeline.storage import read_json, write_json


DOCUMENTS = [{"id": "a", "text": "alpha"}, {"id": "b", "text": "beta"}]
GOOD = [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
BATCH_CASES = [
    ("complete", GOOD, ""),
    ("short", GOOD[:2], "embedding_count_mismatch"),
    ("long", [*GOOD, [1.0, 1.0]], "embedding_count_mismatch"),
    ("wrong_dimension", [*GOOD[:2], [1.0]], "embedding_dimension_mismatch"),
    ("nan", [*GOOD[:2], [0.0, float("nan")]], "embedding_non_finite_value"),
    ("infinity", [*GOOD[:2], [0.0, float("inf")]], "embedding_non_finite_value"),
]


def _files(root):
    return {
        file.relative_to(root).as_posix(): sha256(file.read_bytes()).hexdigest()
        for file in sorted(root.rglob("*"))
        if file.is_file()
    }


@pytest.fixture
def vector_search(tmp_path, monkeypatch, capsys):
    bundle = tmp_path / "bundle"
    exports = bundle / "exports"
    exports.mkdir(parents=True)
    write_json(bundle / "manifest.json", {"title": "vector integrity fixture"})
    (exports / "video-rag-chunks.jsonl").write_text(
        "".join(json.dumps(doc) + "\n" for doc in DOCUMENTS), encoding="utf-8"
    )
    model = tmp_path / "model"
    model.mkdir()
    write_json(model / "config.json", {"fixture": 1})
    monkeypatch.setattr(rag, "_resolve_embedding_model_dir", lambda: model)
    monkeypatch.setattr(rag, "_resolve_embedding_python", lambda: Path("not-executed.exe"))

    def invoke(vectors, *, rebuild=None):
        calls = []

        def embed(texts, **_kwargs):
            calls.append(texts)
            return rebuild if rebuild is not None and len(texts) > 1 else vectors

        monkeypatch.setattr(rag, "_embed_texts_local", embed)
        argv = ["--verbose", "video-rag-search", str(bundle), "--query", "alpha",
                "--top-k", "2", "--no-ensure-pack", "--retrieval-backend", "vector"]
        exit_code = cli_main(argv)
        return {"command": argv, "exit": exit_code, "result": json.loads(capsys.readouterr().out), "calls": calls}

    return bundle, model, invoke


def _check(bundle, before, observed, expected_error, record_property):
    after = _files(bundle)
    index = "exports/video-rag-vectors.json"
    record_property("evidence", json.dumps({"before": before, "after": after, **observed}))
    result = observed["result"]
    if expected_error:
        assert result["backend_status"] == "invalid_embedding" and result["ok"] is False
        assert expected_error in result["backend_warning"]
        assert result["hits"] == [] and observed["exit"] == 1
        assert after == before
    else:
        assert result["backend_status"] == "ok" and observed["exit"] == 0
        assert [hit["chunk_id"] for hit in result["hits"]] == ["a", "b"]
        assert index in after
        cache = read_json(bundle / index)
        assert cache["chunk_count"] == 2
        assert cache["vectors"] == GOOD[1:]


@pytest.mark.parametrize("cache", ["cold", "valid_previous_generation"])
@pytest.mark.parametrize("_case,vectors,error", BATCH_CASES, ids=[case[0] for case in BATCH_CASES])
def test_vector_search_batch_integrity(vector_search, record_property, cache, _case, vectors, error):
    bundle, model, invoke = vector_search
    if cache == "valid_previous_generation":
        seed = invoke(GOOD)
        assert seed["exit"] == 0 and seed["result"]["summary"]["vector_index_built"]
        # A new model fingerprint needs a full batch. Until then keep the previous valid index.
        write_json(model / "config.json", {"fixture": 2})
    before = _files(bundle)
    observed = invoke(vectors)
    _check(bundle, before, observed, error, record_property)
    assert observed["calls"] == [["alpha", "alpha", "beta"]]


@pytest.mark.parametrize("vectors,error", [
    ([[1.0, 0.0]], ""),
    ([], "embedding_count_mismatch"),
    ([[1.0, 0.0], [0.0, 1.0]], "embedding_count_mismatch"),
    ([[1.0]], "embedding_dimension_mismatch"),
    ([[1.0, float("-inf")]], "embedding_non_finite_value"),
], ids=["complete", "short", "long", "wrong_dimension", "nonfinite"])
def test_vector_search_cached_query_integrity(vector_search, record_property, vectors, error):
    bundle, _model, invoke = vector_search
    seed = invoke(GOOD)
    assert seed["exit"] == 0 and seed["result"]["summary"]["vector_index_built"]
    before = _files(bundle)
    rebuild = GOOD if error == "embedding_dimension_mismatch" else None
    observed = invoke(vectors, rebuild=rebuild)
    _check(bundle, before, observed, error, record_property)
    expected_calls = [["alpha"], ["alpha", "alpha", "beta"]] if rebuild else [["alpha"]]
    assert observed["calls"] == expected_calls
    if not error:
        assert not observed["result"]["summary"]["vector_index_built"]
