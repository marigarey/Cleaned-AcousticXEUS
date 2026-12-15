# Standalone AcousticXEUS inference pipeline

The deployment command loads the frozen PhoneticXEUS backbone once, verifies its
revision/checkpoint/vocabulary/blank identity, and then loads a selected Phase
3B or Phase 3C prediction head. It never trains or modifies a run directory.
Bundles record the source checkpoint and configuration fingerprints.

## Bascom setup and packing

Run from a clone containing this branch. Keep bundles in a new deployment
directory, not inside the historical experiment run.

```bash
export AX=/path/to/AcousticXEUS
export ACOUSTICXEUS_CACHE_DIR=/path/to/scratch/acousticxeus-cache
cd "$AX"
UV_CACHE_DIR=.cache/uv uv sync --frozen
mkdir -p deployments

for model in B2 B3 B5; do
  uv run --offline --no-sync python -m src.inference.deployment pack \
    --run /path/to/phase3b/run --experiment "$model" \
    --config configs/phase3b/workflow.toml \
    --output "deployments/${model}.pt"
done

uv run --offline --no-sync python -m src.inference.deployment pack \
  --run /path/to/phase3c/run --experiment C7 \
  --output deployments/C7.pt
```

Phase 3B checkpoints moved after a run must first be made available at the path
recorded by `select.json` (or that artifact must be copied and its checkpoint
path updated in the deployment copy). Historical results themselves are never
overwritten. An A7-based residual model additionally needs
`--phase3a-experiment-json` containing the exact serialized `Experiment`.

Static Phase 3A fusion/decoding can be packed without a trained head:

```bash
uv run --offline --no-sync python -m src.inference.deployment pack \
  --phase3a-artifact /path/to/phase3a/select.json --experiment A7 \
  --output deployments/A7.pt
```

## Single files, directories, and resume

`original` selects the pinned unmodified PhoneticXEUS recognizer. Bundle paths
select Phase 3A/3B/3C. WAV and FLAC use libsndfile. MP3 and M4A first use
libsndfile and then the already-pinned torchaudio decoder; codec availability is
checked at runtime and failure is explicit.

```bash
# B2, B3, or B5; change only the bundle path.
uv run --offline --no-sync python -m src.inference.deployment transcribe \
  --model deployments/B2.pt --input /path/to/audio.wav \
  --settings configs/deployment.toml --device cuda \
  --output outputs/example.json --textgrid outputs/example.TextGrid

# Trained Phase 3C.
uv run --offline --no-sync python -m src.inference.deployment transcribe \
  --model deployments/C7.pt --input /path/to/audio.flac \
  --settings configs/deployment.toml --device cuda \
  --output outputs/example-c7.json

# A directory is deterministic and resumable. Add --recursive for subfolders.
uv run --offline --no-sync python -m src.inference.deployment batch \
  --model deployments/B5.pt --input /path/to/audio-directory --recursive \
  --settings configs/deployment.toml --device cuda \
  --output outputs/b5-directory --format jsonl

# Re-run the identical command to resume. Successful per-record JSON artifacts
# are skipped; failures are retried. A changed model, input byte fingerprint,
# preprocessing/configuration, diagnostics setting, or export format aborts.
uv run --offline --no-sync python -m src.inference.deployment batch \
  --model deployments/B5.pt --input /path/to/audio-directory --recursive \
  --settings configs/deployment.toml --device cuda \
  --output outputs/b5-directory --format jsonl
```

A JSONL input uses unique `recording_id` (or `utt_id`) and `audio_path`. Relative
paths resolve beside the manifest; all other fields are retained as provenance.
JSON, JSONL, CSV, and text exports are written atomically. Batch work is first
published as one atomic JSON file per recording, then materialized into the
requested aggregate and a separate `failures.jsonl`.

## Long recordings and comparison

Inference windows are bounded by `maximum_chunk_sec`. Each contains left/right
context, and overlapping cores receive disjoint midpoint ownership ranges. A
phone is retained by its estimated CTC interval midpoint, so identical phones
on opposite sides of a boundary are not deduplicated merely because their IPA
symbols match. Every interval carries its original recording offset and chunk
index.

```bash
uv run --offline --no-sync python -m src.inference.deployment compare \
  --model B2=deployments/B2.pt --model B5=deployments/B5.pt \
  --model C7=deployments/C7.pt --input /path/to/audio.wav \
  --settings configs/deployment.toml --device cuda \
  --output outputs/model-comparison.json
```

Comparison output includes deterministic phone alignments, pairwise phone edit
distance, PanPhon feature edit distance when every token is supported,
timestamped disagreement/manual-review regions, and explicitly thresholded
low-confidence regions.
Unsupported tokens are reported. Model agreement is explicitly not labeled as
correctness. Compatible models share frozen-backbone observations through a
two-entry LRU by default. `--observation-cache-entries N` changes that explicit
memory bound. Short recordings normally reuse their sole observation; long
comparisons may recompute evicted chunks rather than retaining representations
in proportion to recording duration.

## Interpretation and limitations

- Phone boundaries are CTC-derived estimates, not validated phonetic boundaries.
- Confidence is mean CTC posterior evidence for the emitted token, not a
  calibrated probability that the token is correct.
- Peak normalization is opt-in (`--normalize`) and is off by default. There is
  no trimming, VAD, denoising, or source separation in the default path.
- The inspected AcousticXEUS/wav2ipa adapter code exposes cached supervision and
  external inference, but no reusable, language-agnostic music separator.
  Accordingly, music removal is not enabled or silently substituted. Adding a
  separator requires a separately versioned adapter with evidence that it
  preserves atypical/nonlexical vocalizations.
- Long-audio stitching uses confidence-bearing token intervals. Frame-logit
  stitching across independently normalized backbone windows is not claimed
  equivalent to a single full-recording forward.
- Length-aware neural batching is not enabled: the pinned upstream path handles
  waveform normalization per item, and exact padded-batch equivalence has not
  been established. Models are nevertheless loaded only once per batch job.
- Real checkpoint equivalence and Phase 3C deployment tests remain opt-in on a
  host with the pinned checkpoint and actual run artifacts.

Run exact saved-prediction equivalence (the expected JSON supplies
`audio_duration_sec` and `phones`) with:

```bash
ACOUSTICXEUS_DEPLOYMENT_BUNDLE=deployments/B3.pt \
ACOUSTICXEUS_DEPLOYMENT_AUDIO=/exact/evaluation/audio.wav \
ACOUSTICXEUS_DEPLOYMENT_EXPECTED=/exact/saved/prediction.json \
uv run --offline --no-sync pytest -q tests/test_deployment.py -m integration
```

Pointing the same variables at a packed Phase 3C bundle exercises its strict
architecture/state/vocabulary/blank/backbone compatibility path.
