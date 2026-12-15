# AcousticXEUS

AcousticXEUS Phase 1 is a reproducible, inference-only baseline around the
unmodified [PhoneticXEUS](https://github.com/changelinglab/PhoneticXeus) model.
No acoustic augmentation, training, normalization, VAD, denoising, feature
extraction, or architecture change is present in this phase.

Phase 2 diagnostic implementation, protocols, and Bascom commands are documented
in [docs/phase2.md](docs/phase2.md) and
[docs/phase2_protocol.md](docs/phase2_protocol.md). Phase 2 does not modify or
fine-tune the pretrained architecture.

Phase 3A adds configurable post-hoc CTC calibration, intermediate-head
fusion, adaptive gates and cached decoding experiments. The
[Phase 3A guide](docs/phase3.md) covers synthetic verification, independent
development selection and explicit locked-test evaluation on Bascom.

Phase 4's opt-in encoder termination, numerical equivalence, precision checks,
distillation contracts, and live-audio efficiency benchmark are documented in
[docs/phase4.md](docs/phase4.md). Full FP32 execution remains the default.

The deployment pipeline's layer-12 B2 execution, equivalence workflow,
and end-to-end benchmark are documented in
[docs/optimized_inference.md](docs/optimized_inference.md).

The exact Hugging Face correction revision is
`3a8d860fa68f8936ceb4196651221215bab9dae4` (2026-09-20). It enables
self-conditioned CTC at layers 4, 8, and 12. The corresponding upstream source
revision is `42c114917e669d979252cb9c30eec186135d9d0b`. Loading first resolves a
complete immutable local snapshot and then invokes `AutoModel` from that path,
so vendored `pxeus` code cannot drift to a newer Hub revision.

## Setup

Python 3.11 and [uv](https://docs.astral.sh/uv/) are required.

```bash
uv python install 3.11
UV_CACHE_DIR=.cache/uv uv sync --frozen
```

The application creates writable Hugging Face and PyTorch caches beneath
`.cache/acousticxeus`. Override this on shared compute with
`ACOUSTICXEUS_CACHE_DIR=/writable/path`. The first real inference downloads the
2.3 GB safetensors checkpoint. CPU works on Linux/macOS; CUDA is selected by
setting `device.type = "cuda"` (or `cuda:N`). MPS requires an explicit
`device.type = "mps"`; availability is checked before loading and a real smoke
inference is the compatibility test because custom-operation coverage varies by
PyTorch release.

## Inference

Standalone Phase 3A/3B/3C bundle packing, long-audio transcription, resumable
directory processing, timestamps, TextGrid export, and multi-model comparison
are documented in [docs/inference_pipeline.md](docs/inference_pipeline.md).

Single file (WAV or FLAC):

```bash
uv run python -m src.inference.transcribe \
  --audio PATH --config configs/baseline.toml
```

Add `--logits output.npy` to export frame-level CTC logits. Inspect model
metadata, parameter counts, and optionally the complete vocabulary with:

```bash
uv run python -m src.inference.metadata \
  --config configs/baseline.toml --include-vocabulary
```

Dataset inference writes each successful record immediately and resumes only
when the model revision, full configuration fingerprint, and manifest SHA-256
match. Failed records are explicit and are retried on resume. The model is loaded
once per process.

```bash
uv run python -m src.inference.batch \
  --manifest PATH --config configs/baseline.toml --output outputs/first_baseline
```

`--export-logits` writes one `.npy` file per successful utterance. The pinned
upstream implementation does not accept per-item lengths in its public batch
transcription path: padding would be treated as signal. AcousticXEUS therefore
uses exact sequential single-utterance calls for variable-length data, even when
an experimental batch size is configured.

### Audio policy

SoundFile reads integer or floating-point PCM, channels are arithmetic-mean
downmixed, and `scipy.signal.resample_poly` resamples once to 16 kHz. Original
duration, rate, and channel count are retained. The upstream model receives raw
FP32 waveform samples and performs its learned convolutional/encoder processing.
There is no peak/loudness normalization, trimming, VAD, separation, pitch
change, denoising, or hand-engineered acoustic feature extraction.

## Dataset manifests

Each JSONL record has `utt_id`, `audio_path`, `dataset`, `language`,
`speaker_id`, `split`, `reference_ipa`, and `duration_sec`. Optional provenance
fields are `reference_type`, `source_revision`, `annotation_provenance`, and
`original_phone_tokens`. IDs and paths are validated and must be unique.

Convert an upstream Kaldi-style evaluation export:

```bash
uv run python -m src.datasets.kaldi \
  --wav-scp ROOT/wav.scp --text ROOT/text.good \
  --language ROOT/text.lang --dataset NAME --split test \
  --source-revision REVISION --output manifests/NAME.jsonl
```

Kaldi shell commands and archive specifiers are rejected rather than executed.
The DoReCo adapter reflects the actual upstream `test_doreco/{wav.scp,text.good,
text.lang}` layout:

```bash
uv run python -m src.datasets.doreco \
  --root /path/to/test_doreco --source-revision REVISION \
  --output manifests/doreco-test.jsonl
```

DoReCo data are distributed through individual deposit agreements and may have
language-specific access/licensing conditions. Obtain the corpus and the
IPAPack/PhoneticXEUS evaluation export from their official sources. The adapter
never reconstructs or randomly samples an alleged official split; `--limit N`
is a deterministic lexicographic subset of the supplied test export.
See [docs/DATASETS.md](docs/DATASETS.md) for provenance details.

## Evaluation

```bash
uv run python -m src.evaluation.evaluate \
  --predictions outputs/first_baseline/predictions.jsonl \
  --output outputs/first_baseline
```

Outputs keep two protocols separate:

- `upstream_compatible` exactly applies upstream ASCII-punctuation/space
  removal, NFD normalization, `g`→`ɡ`, PanPhon segmentation,
  `feature_edit_distance`, and reference-phone micro aggregation.
- `phone_aware` respects explicit slash/space token boundaries. For contiguous
  IPA, combining marks and modifier letters (including aspiration and length)
  attach to the preceding base, tie bars bind affricates, and stress attaches to
  the following phone. Unsupported PanPhon phones are reported; their feature
  metrics are `null`, never silently computed after dropping symbols.

Both report per-utterance S/I/D counts and rates, PER, PFER, FED, micro and macro
aggregates, and per-language/per-dataset groupings. Original references remain
in `predictions.jsonl`.

## Profiling

```bash
uv run python -m src.profiling.benchmark \
  --config configs/baseline.toml --output outputs/first_baseline
```

The profile separates model-only logits, preprocessing, inference+decoding, and
end-to-end latency; uses warmups/repeats and CUDA synchronization; and records
latency statistics, RTF, throughput, checkpoint size, parameters, peak CUDA
memory, peak process RSS, hardware, versions, precision, and revision. FLOPs and
MACs remain explicitly unavailable because no validated estimator supports the
custom architecture.

## Tests

```bash
uv run pytest -q
UV_CACHE_DIR=.cache/uv uv run ruff check .
```

Real-model tests are intentionally opt-in and report as skipped otherwise:

```bash
ACOUSTICXEUS_RUN_INTEGRATION=1 uv run pytest -q -m integration
ACOUSTICXEUS_RUN_CUDA=1 uv run pytest -q -m cuda
```

## First baseline experiment

```bash
UV_CACHE_DIR=.cache/uv uv sync --frozen
uv run python -m src.datasets.doreco \
  --root "$DORECO_EVAL_ROOT" --source-revision "$DORECO_REVISION" \
  --output manifests/doreco-test.jsonl
uv run python -m src.inference.batch \
  --manifest manifests/doreco-test.jsonl \
  --config configs/baseline.toml --output outputs/doreco-phase1
uv run python -m src.evaluation.evaluate \
  --predictions outputs/doreco-phase1/predictions.jsonl \
  --output outputs/doreco-phase1
uv run python -m src.profiling.benchmark \
  --config configs/baseline.toml --output outputs/doreco-phase1
```

Independently authored code is MIT licensed. PhoneticXEUS code/weights have
separate noncommercial share-alike terms; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
