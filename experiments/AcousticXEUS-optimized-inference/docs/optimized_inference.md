# Optimized B2 inference

AcousticXEUS deployment defaults to the full FP32 encoder. With a passing
end-to-end receipt for the bundle and device, `fixed` runs layers 1–12 for a
Phase 3B replacement head whose only input is the layer-12 representation.
`auto` uses the same eligibility check and records a fallback reason when it
runs the full encoder. Existing deployment bundles remain readable.

The fixed path preserves the CNN frontend, upstream waveform normalization,
and the self-conditioning at layers 4 and 8. It captures the output of block
12 before posterior feedback and skips the unused layer-12 CTC projection.
The observation carries the original frame grid and feeds the same trained
head and frozen decoder as full execution. Choose `--decoder-mode greedy`
for uncalibrated greedy decoding or `--decoder-mode frozen` for the packed
calibration, including beam settings when present.

The branch starts at inference commit `30128d1` and incorporates Phase 4
commits `ac7ec63` and `84e6f4e`. It uses the Phase 3B frontend-intermediate
artifacts published in `5055f9f` and the shared token scoring interfaces
reviewed on the phonetic-evaluation branch at `96abcd8`. Phase 4 results
published in `cf7b24c` compared the pinned backbone and intermediate CTC
projection across three recordings. That study reported exact layer-12 and
intermediate-logit agreement, 574,999,596 resident backbone parameters,
368,317,484 executed backbone parameters, and mean speedups of about 1.51× on
CPU and 1.45× on CUDA. Trained B2 latency and equivalence are measured by the
commands below.

## Bascom setup

Point these variables at the existing worktree, completed Phase 3B run, and
Hugging Face Hub cache. The examples use the existing shared uv environment.
If the worktree has no environment symlink, set `UV_PROJECT_ENVIRONMENT` to
the absolute path of the shared environment. Reuse the same bundle file for
CPU and CUDA, since its byte digest is part of both receipts.

```bash
AX="/mnt/data1/guest/$USER/AcousticXEUS-optimized-inference"
B2_RUN="/mnt/data1/guest/$USER/AcousticXEUS-phase3b/experiments/phase3b/frontend-intermediate"
AX_HUB="$SCRATCH/acousticxeus/cache/huggingface/hub"
OUT="$SCRATCH/acousticxeus/optimized-b2"
cd "$AX"
mkdir -p "$OUT"
B2_BUNDLE="$OUT/B2.pt"
SETTINGS=configs/optimized_inference.toml
```

### 1. Regression tests

```bash
uv run --offline --no-sync pytest -q tests/test_optimized_inference.py \
  tests/test_deployment.py tests/test_phase4_efficiency.py \
  tests/test_phase3b.py tests/test_phase3c.py
```

### 2. Pack the existing B2 checkpoint

Supply the workflow TOML used by the completed run if it differs from the
repository default. Use a trusted local run because the original training
checkpoint contains serialized training and RNG state.

```bash
uv run --offline --no-sync python -m src.inference.deployment pack \
  --run "$B2_RUN" --experiment B2 --config configs/phase3b/workflow.toml \
  --output "$B2_BUNDLE"
```

### 3. Compare historical predictions with full deployment

The raw `prepare.json`, `evaluate.json`, selection and calibration files, and
`workflow_state.json` must be present. Historical mode verifies their hashes,
the selected trained state, calibration, reference tokens, recording clusters,
and source audio bytes. It restores native crops before resampling and uses a
single forward for each saved example. The default selection spans up to 24
development examples across durations, recording clusters, and supervision
types. Specify `--limit 0` for every eligible development example.

```bash
uv run --offline --no-sync python -m src.inference.validate_b2 \
  --stage historical --run "$B2_RUN" --bundle "$B2_BUNDLE" --cache-dir "$AX_HUB" \
  --device cpu --settings "$SETTINGS" --output "$OUT/equiv-cpu"
srun --gres=gpu:1 --cpus-per-task=8 --mem=32G \
  uv run --offline --no-sync python -m src.inference.validate_b2 \
  --stage historical --run "$B2_RUN" --bundle "$B2_BUNDLE" --cache-dir "$AX_HUB" \
  --device cuda --settings "$SETTINGS" --output "$OUT/equiv-cuda"
```

### 4. Compare full and fixed deployment

Repeat the historical selection on the same runtime. The validator checks
representations, trained and calibrated logits, confidence, masks, timestamps,
and phone intervals. FP32 tensors use `atol=1e-5` and `rtol=1e-5`. Interval and
confidence differences use the absolute tolerance. Tokens, masks, frame
timestamps, chunk ownership, and alternative-token ordering require exact
agreement. It reports PER and PFER on reference-bearing examples using mutual
feature support across all three paths. The context probe compares both paths
around a native known span without using its added context for reference
scoring. The chunk probe uses identical deployment windows and can take a long
development recording via `--chunk-input`.

```bash
uv run --offline --no-sync python -m src.inference.validate_b2 \
  --stage fixed --run "$B2_RUN" --bundle "$B2_BUNDLE" --cache-dir "$AX_HUB" \
  --device cpu --settings "$SETTINGS" --output "$OUT/equiv-cpu"
srun --gres=gpu:1 --cpus-per-task=8 --mem=32G \
  uv run --offline --no-sync python -m src.inference.validate_b2 \
  --stage fixed --run "$B2_RUN" --bundle "$B2_BUNDLE" --cache-dir "$AX_HUB" \
  --device cuda --settings "$SETTINGS" --output "$OUT/equiv-cuda"
```

`equivalence.json` authorizes fixed execution for the matching runtime and
bundle only. Keep `equivalence_rows.jsonl` local. Use the same execution flags
with `batch` and `compare`. For a mixed-model comparison, use `auto` to let
models requiring later layers use the full encoder. Batch resume requires the
same execution settings and validation receipt.

```bash
uv run --offline --no-sync python -m src.inference.deployment transcribe \
  --model "$B2_BUNDLE" --input /path/to/development.wav --cache-dir "$AX_HUB" \
  --device cpu --execution-mode fixed --exit-layer 12 \
  --validation "$OUT/equiv-cpu/equivalence.json" \
  --output "$OUT/example.json" --textgrid "$OUT/example.TextGrid"
```

`--revalidate-checkpoint` forces a fresh integrity check at startup. Warm
transcription reuses the verified identity. Execution metadata reports the
effective path, encoder layers, parameter counts, fallback reason, and receipt.

### 5. CPU end-to-end benchmark

```bash
uv run --offline --no-sync python -m src.inference.benchmark_b2 \
  --prepare "$B2_RUN/prepare.json" --bundle "$B2_BUNDLE" --cache-dir "$AX_HUB" \
  --validation "$OUT/equiv-cpu/equivalence.json" --device cpu --threads 8 \
  --settings "$SETTINGS" --output "$OUT/profile"
```

### 6. CUDA end-to-end benchmark

```bash
srun --gres=gpu:1 --cpus-per-task=8 --mem=32G \
  uv run --offline --no-sync python -m src.inference.benchmark_b2 \
  --prepare "$B2_RUN/prepare.json" --bundle "$B2_BUNDLE" --cache-dir "$AX_HUB" \
  --validation "$OUT/equiv-cuda/equivalence.json" --device cuda --threads 8 \
  --settings "$SETTINGS" --output "$OUT/profile"
```

The workers run sequentially in separate processes. The seed selects their
order and the recordings. Each worker measures initialization, checkpoint
verification, and the first recording separately from warm timing. Warm
timing includes loading, audio conversion, backbone, trained head, decoding,
timestamps, stitching, and atomic export. CUDA synchronization brackets
timing and encoder measurements. CPU RSS is the worker lifetime high-water
mark. CUDA warm allocator peaks start after warmups. The profiler saves
`profile-cpu.json`, `profile-cuda.json`, `execution_summary.json`, and
`optimized_inference_report.md`.

### 7. Optional CUDA resident-model validation

This stage requires a passing ordinary CUDA receipt. The experimental path
moves encoder blocks 13–19 and the encoder's final normalization to CPU
after loading the original checkpoint. Validation uses a dedicated CUDA
recognizer for this path. Production use requires both receipts. If the
resident receipt is unavailable or incompatible, fixed execution keeps the
full model resident and records the reason. Cold-start memory still reflects
initial loading of the full model.

```bash
srun --gres=gpu:1 --cpus-per-task=8 --mem=48G \
  uv run --offline --no-sync python -m src.inference.validate_b2 \
  --stage fixed --run "$B2_RUN" --bundle "$B2_BUNDLE" --cache-dir "$AX_HUB" \
  --device cuda --settings "$SETTINGS" --output "$OUT/equiv-resident-cuda" \
  --resident-model-reduction --fixed-validation "$OUT/equiv-cuda/equivalence.json"
srun --gres=gpu:1 --cpus-per-task=8 --mem=32G \
  uv run --offline --no-sync python -m src.inference.benchmark_b2 \
  --prepare "$B2_RUN/prepare.json" --bundle "$B2_BUNDLE" --cache-dir "$AX_HUB" \
  --validation "$OUT/equiv-cuda/equivalence.json" --device cuda --threads 8 \
  --settings "$SETTINGS" --output "$OUT/profile-resident" --resident-model-reduction \
  --resident-validation "$OUT/equiv-resident-cuda/equivalence.json"
```

### 8. Publish reviewed summaries

```bash
PUBLISH="$AX/results/optimized-b2"
mkdir -p "$PUBLISH"
cp "$OUT/profile/execution_summary.json" "$OUT/profile/optimized_inference_report.md" "$PUBLISH/"
cp "$OUT/equiv-cpu/equivalence.json" "$PUBLISH/equivalence-cpu.json"
cp "$OUT/equiv-cuda/equivalence.json" "$PUBLISH/equivalence-cuda.json"
```

Keep bundles, recording identifiers, local paths, and row-level predictions
outside published results.
