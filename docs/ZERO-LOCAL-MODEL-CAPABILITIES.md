# VKP without local model weights

Install the VKP Python package and its core dependencies. The workflows below
use existing input artifacts, local media utilities, or a separately configured
host agent or provider.

| Workflow | Inputs and requirements |
| --- | --- |
| Inspect the installation and run the synthetic evidence round trip | Use `video-knowledge-portable` with the clone root for `doctor`, `smoke`, and `validate-smoke`. The clone needs a matching portable lock and bundled fixture. |
| Probe media and extract frames for review | Supply local media and FFmpeg/ffprobe. Media probing, decoding, and frame export run on the machine. |
| Build and validate an evidence and material manifest | Use `video-knowledge material-manifest` and `video-knowledge material-manifest-validate` with an existing Bundle and its transcript, frame, and timeline artifacts. |
| Review or edit an existing timed transcript | Supply the transcript and review Bundle to the [targeted review and transcript editor](targeted-review-public-source.md). |
| Route text, vision, ASR, OCR, or non-biometric embeddings | The [universal routing guide](UNIVERSAL-CAPABILITY-ROUTING.md) lists host-agent and online routes. Execution needs a capable host or configured provider, and remote data use requires the relevant authorization. Local routes require their own runtimes and weights. |

## Optional local CAM++ speaker embeddings

CAM++ uses timed speaker labels from an existing chunked ASR result plus its
source media to create a speaker-alignment candidate. It needs the local
`campplus_cn_common.bin` and `config.yaml`, FunASR with CUDA-enabled PyTorch,
and FFmpeg for evidence clips. `LECTURE_ASR_PYTHON` can point to the isolated
FunASR interpreter. The voice embeddings stay on the machine as private data.

```sh
video-knowledge speaker-center-sidecar asr.json media.mp4 sidecar-out --execute --optional-local-fallback
```

In Python, pass `optional_local_fallback=True` to
`build_campplus_speaker_center_sidecar`. With the flag set, missing models,
incomplete weights, an unavailable FunASR runtime, or unavailable CUDA produce
a successful CLI exit with a structured result such as
`{"status":"skipped","component":"campplus_speaker_embedding","reason":"cuda_unavailable"}`.
The other reason codes are `model_missing`, `model_incomplete`, and
`runtime_unavailable`. On `skipped`, continue using the existing transcript and
speaker labels. This path performs no automatic downloads or CPU/cloud inference.
The default execution mode requires all CAM++ prerequisites. Invalid inputs and
extraction errors still fail explicitly.
