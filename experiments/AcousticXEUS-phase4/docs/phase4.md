# Phase 4 efficiency infrastructure

Phase 4 adds an opt-in, fail-closed inference optimization path. FP32 and the
complete frozen backbone remain the default. No training, protected evaluation,
model selection, checkpoint mutation, or external data download is performed by
these tools.

## Encoder termination

The pinned E-Branchformer already accepts `max_layer`, but the existing wrapper
did not use it. `src.efficiency.truncation.truncate_backbone` invokes the normal
CNN frontend, preencoder, positional encoding, and encoder with that parameter.
It captures the selected block and installs overrun sentinels on every later
block, failing if any block after the selected exit runs.

Checkpoint integrity is verified once while the recognizer is initialized. The
successful SHA-256 identity is retained on that recognizer and reused in output
metadata; timed inference never reads the checkpoint. `verify_checkpoint()` is
cached, while `revalidate_checkpoint()` explicitly clears the retained identity,
reads the complete checkpoint again, and fails closed on any mismatch.

The returned state is the selected block's output before intermediate-CTC
feedback. This exactly matches the Phase 3 `"12"` representation. Feedback at
layers before the selected exit is preserved. The CTC projection in a truncated
result is the shared head applied to that selected representation; it is not
mislabelled as the full encoder's final CTC output.

Only architectures whose inputs end at the selected layer are eligible. B2 can
use fixed layer 12 after equivalence validation. B1, B3, B5-B7, residual models,
and current Phase 3C models require `final` or full-backbone posterior evidence,
so they retain complete execution. The architecture map in the configuration is
an allow-list, not an automatic claim of compatibility.

Run equivalence on multiple development recordings and both CPU and the intended
CUDA device before enabling the fixed exit:

```bash
uv run --offline --no-sync python -m src.efficiency.equivalence \
  --config configs/phase4/efficiency.toml --audio "$AUDIO" --layer 12 \
  --output "$PHASE4_OUT/equivalence/$(basename "$AUDIO").json"
```

The command exits 2 unless hidden states, CTC logits, and collapsed predictions
meet the precision-specific tolerances. With `--reference-ipa`, it also reports
full and truncated PER and their difference. Without a reference, those fields
remain null rather than using predictions as truth.

Profile complete live-audio execution separately from cached prediction heads:

```bash
uv run --offline --no-sync python -m src.efficiency.benchmark \
  --config configs/phase4/efficiency.toml --audio "$AUDIO" --layer 12 \
  --warmups 2 --repetitions 5 \
  --output "$PHASE4_OUT/corrected/profile-cpu.json"
```

The report includes speedup, latency reduction, RTF, throughput, resident and
executed parameter counts, checkpoint/model/component timing, and per-record
equivalence. Full and truncated execution use matched preprocessing, encoder,
selected-layer CTC, and output-materialization paths. CPU RSS and CUDA allocator
peaks are measured in separate isolated worker processes for full and truncated
execution; a combined process high-water mark is never presented as memory
reduction evidence. Downstream PER, PFER, and ONNX fields are explicitly
unavailable when that evidence was not supplied.

The original Phase 4 benchmark artifacts are historical evidence and must not
be overwritten. Corrected reports go under the separate `corrected/` directory.
Positive speedup or memory-reduction conclusions require those corrected reports;
the code change by itself is not performance evidence.

## Bascom commands

Use the existing immutable model cache and a dedicated development output. Do
not point this workflow at protected evaluation manifests during calibration.

```bash
cd "$AX"
git switch feature/phase-4-efficiency
export ACOUSTICXEUS_CACHE_DIR="$SCRATCH/acousticxeus/cache"
export UV_CACHE_DIR="$SCRATCH/acousticxeus/cache/uv"
export HF_HOME="$ACOUSTICXEUS_CACHE_DIR/huggingface"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PHASE4_OUT="$SCRATCH/acousticxeus/phase4"
mkdir -p "$PHASE4_OUT/corrected/equivalence"

uv sync --frozen
uv run --offline --no-sync pytest -q tests/test_phase4_efficiency.py

# Set AUDIO_1..AUDIO_3 to short, medium, and long development recordings.
for AUDIO in "$AUDIO_1" "$AUDIO_2" "$AUDIO_3"; do
  uv run --offline --no-sync python -m src.efficiency.equivalence \
    --config configs/phase4/efficiency.toml --audio "$AUDIO" --layer 12 \
    --output "$PHASE4_OUT/corrected/equivalence/$(basename "$AUDIO").json"
done

# Corrected CPU benchmark. This also launches isolated full/truncated RSS workers.
uv run --offline --no-sync python -m src.efficiency.benchmark \
  --config configs/phase4/efficiency.toml \
  --audio "$AUDIO_1" --audio "$AUDIO_2" --audio "$AUDIO_3" --layer 12 \
  --warmups 2 --repetitions 5 \
  --output "$PHASE4_OUT/corrected/profile-cpu.json"

# Corrected CUDA benchmark. In a CUDA allocation, copy the config and set
# device.type = "cuda"; isolated workers reset allocator peaks per path.
uv run --offline --no-sync python -m src.efficiency.benchmark \
  --config "$PHASE4_CUDA_CONFIG" \
  --audio "$AUDIO_1" --audio "$AUDIO_2" --audio "$AUDIO_3" --layer 12 \
  --warmups 2 --repetitions 5 \
  --output "$PHASE4_OUT/corrected/profile-cuda.json"
```

## Early exit, precision, and distillation

`EarlyExitPolicy` supports full, fixed, architecture-mapped, and calibrated
confidence decisions. Confidence exit is rejected unless explicitly enabled
with a fingerprinted development calibration artifact. References are never an
inference input, and missing evidence falls back to the full backbone.

`src.efficiency.precision` checks FP16, BF16, and dynamic INT8 compatibility and
can create a CPU dynamic-INT8 copy. These modes are not selected by the baseline
loader and must not be enabled in deployment until accuracy, latency, memory,
and operator coverage are measured on the target device.

`src.efficiency.distillation` provides CTC, temperature-scaled posterior,
hidden-state, and optional articulatory loss composition plus teacher-cache
fingerprint checks. It accepts full-backbone, Phase 3B, or Phase 3C teacher
outputs through tensor interfaces. The configuration leaves training disabled;
no student architecture or budget is selected.

ONNX export is recorded as untested. No unsupported operator replacement is
introduced merely to make export succeed.
