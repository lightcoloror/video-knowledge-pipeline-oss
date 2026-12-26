import json
import sys
from types import SimpleNamespace

import pytest

from video_knowledge_pipeline import campplus_embedding_runner as runner
from video_knowledge_pipeline import campplus_speaker_center_sidecar as sidecar
from video_knowledge_pipeline.cli import main


@pytest.mark.parametrize(
    ("reason", "message"),
    [
        ("model_missing", "implicit download is forbidden"),
        ("model_incomplete", "cache is incomplete"),
        ("runtime_unavailable", "runtime unavailable"),
        ("cuda_unavailable", "CUDA is required"),
    ],
)
def test_embedding_runner_skips_only_when_opted_in(
    tmp_path, monkeypatch, reason, message
):
    model = tmp_path / "cam++"
    monkeypatch.setattr(runner, "_resolve_local_model", lambda _: str(model))
    if reason != "model_missing":
        model.mkdir()
    if reason in {"runtime_unavailable", "cuda_unavailable"}:
        (model / "campplus_cn_common.bin").touch()
        (model / "config.yaml").touch()
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setitem(
        sys.modules,
        "funasr",
        None if reason == "runtime_unavailable" else SimpleNamespace(AutoModel=object),
    )

    with pytest.raises(RuntimeError, match=message):
        runner.extract_campplus_embeddings([], "cuda")
    assert runner.extract_campplus_embeddings(
        [], "cuda", optional_local_fallback=True
    ) == (
        [],
        {
            "status": "skipped",
            "component": "campplus_speaker_embedding",
            "reason": reason,
        },
    )


@pytest.fixture
def sidecar_inputs(tmp_path):
    source = tmp_path / "asr.json"
    source.write_text(
        json.dumps(
            {
                "duration_seconds": 3,
                "chunk_results": [
                    {
                        "chunk_index": 0,
                        "sentence_info": [
                            {"start": 0, "end": 2000, "text": "evidence", "spk": 0}
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    media = tmp_path / "media.wav"
    media.write_bytes(b"synthetic media")
    return source, media, tmp_path / "output"


def test_optional_runner_executes_when_ready_and_reports_invalid_output(
    tmp_path, monkeypatch
):
    clip = tmp_path / "clip.wav"
    monkeypatch.setattr(runner, "_resolve_local_model", lambda _: str(tmp_path))
    (tmp_path / "campplus_cn_common.bin").touch()
    (tmp_path / "config.yaml").touch()
    generated = {"spk_embedding": [[1, 0]]}
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True)),
    )
    monkeypatch.setitem(
        sys.modules,
        "funasr",
        SimpleNamespace(
            AutoModel=lambda **_: SimpleNamespace(generate=lambda **_: [generated])
        ),
    )

    vectors, model = runner.extract_campplus_embeddings(
        [clip], "cuda", optional_local_fallback=True
    )
    assert vectors == [[1.0, 0.0]]
    assert model["device"] == "cuda"

    generated.clear()
    with pytest.raises(RuntimeError, match="emitted no spk_embedding"):
        runner.extract_campplus_embeddings([clip], "cuda", optional_local_fallback=True)


def test_sidecar_cpu_fallback_preserves_strict_validation(sidecar_inputs):
    with pytest.raises(ValueError, match="requires explicit CUDA"):
        sidecar.build_campplus_speaker_center_sidecar(
            *sidecar_inputs, execute=True, device="cpu"
        )
    assert sidecar.build_campplus_speaker_center_sidecar(
        *sidecar_inputs,
        execute=True,
        device="cpu",
        optional_local_fallback=True,
    ) == {
        "status": "skipped",
        "component": "campplus_speaker_embedding",
        "reason": "cuda_unavailable",
    }
    assert not sidecar_inputs[2].exists()


def test_sidecar_cli_skips_without_isolated_runtime(
    sidecar_inputs, tmp_path, monkeypatch, capsys
):
    monkeypatch.setitem(sys.modules, "funasr", None)
    monkeypatch.setenv("LECTURE_ASR_PYTHON", str(tmp_path / "missing-python"))

    assert (
        main(
            [
                "speaker-center-sidecar",
                *map(str, sidecar_inputs),
                "--execute",
                "--optional-local-fallback",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out) == {
        "status": "skipped",
        "component": "campplus_speaker_embedding",
        "reason": "runtime_unavailable",
    }
    assert not sidecar_inputs[2].exists()


def test_sidecar_reads_skip_from_isolated_runner(sidecar_inputs, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "funasr", None)
    monkeypatch.setenv("LECTURE_ASR_PYTHON", sys.executable)
    monkeypatch.setenv("LECTURE_ASR_FORCE_REMOTE_MODEL", "1")
    monkeypatch.chdir(tmp_path)

    assert sidecar.build_campplus_speaker_center_sidecar(
        *sidecar_inputs,
        execute=True,
        optional_local_fallback=True,
    ) == {
        "status": "skipped",
        "component": "campplus_speaker_embedding",
        "reason": "model_missing",
    }
    assert not sidecar_inputs[2].exists()
