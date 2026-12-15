# Standalone robustness evaluation

`src.robustness.evaluate` reads completed AcousticXEUS checkpoints and the
original frozen calibration. It is
based on `feature/inference-pipeline` commit `30128d1` and incorporates the
phonetic evaluation implementation through `feature/phonetic-evaluation`
commit `89bcfb7`. Published-result commit `96abcd8` is intentionally excluded.
The Phase 3B dispatch and representation filtering corrections follow
`feature/optimized-inference` at `dfbcd7e`.

The neural template uses the Phase 3B `frontend-intermediate` development
cohort. The acoustic template uses the Phase 3C `pilot-feature-ablation`
development cohort. A cohort fingerprint covers membership, references, audio,
native crop, and context. Never rank results whose cohort fingerprints differ.

## Configuration and contracts

Copy `configs/robustness/neural.toml` or
`configs/robustness/acoustic.toml` and replace every `/path/to` value. Inputs
may be verified deployment bundles or original completed run directories.
Run-directory inputs are packed into this evaluation's local directory; the
historical run remains read-only. Missing checkpoints, calibration, or clean
equivalence predictions fail closed. No alternate model is substituted.

For a completed run directory, clean equivalence reads its saved development
`evaluate.json` and checks calibrated predictions against the adjacent
`calibrate.json`. For B0 and standalone bundles, set
`equivalence_predictions` to the matching raw `evaluate.json` or an existing
prediction JSONL. Include the greedy and calibrated rows when both modes are
requested. Identity calibration reuses the saved greedy rows when the
historical evaluator omitted a separate calibrated result. Aggregate-only
published summaries cannot establish token equivalence.

Phase 3C robustness uses the historical crop offset and reliable speaker ID.
C-shuffled permutes valid acoustic frames using the original workflow seed
and utterance ID. Repack from the completed run to retain its seed, or set
`evaluation_seed` to the recorded workflow seed for an older standalone
bundle that lacks it.

Modes are `smoke` (8 examples), `pilot` (50), `intermediate` (500), and `full`
(all development examples). Full means full development evaluation, not
protected final testing. Selection is recording/language-stratified and
balances full-utterance with known-span examples instead of taking the first N.

Defaults are clean, pitch ±2 semitones, formant ratios 0.9/1.1, noise at 10 dB
SNR, 0.4 s reverberation, speaking rates 0.9/1.1, gain -6 dB, and a 4 kHz
low-pass filter. Formant and speaking-rate results are reference-conditioned
phonetic sensitivity, not automatic invariance failures. Optional music must
be local with license metadata; nothing is downloaded.

Known-span native crops and references stay unchanged. Duration changes apply
a linear boundary map. Emissions exclusively outside known intervals are
excluded, never turned into blank targets, silence, or deletion errors.

## Exact Bascom commands

Use the existing shared uv environment and a fresh output directory for this
implementation. Keep the failed output directory for diagnosis.

```bash
cd "$PROJECT/AcousticXEUS-robustness-evaluation"
ROBUST_CONFIG="$PROJECT/private/robustness-neural.toml"
ROBUST_ROOT="$PROJECT/experiments/robustness"
mkdir -p "$ROBUST_ROOT"
ROBUST_OUT="$(mktemp -d "$ROBUST_ROOT/neural-pilot-fixed.XXXXXX")"
```

1. Preflight and dry-run sizing:

```bash
uv run --offline --no-sync python -m src.robustness.evaluate \
  --config "$ROBUST_CONFIG" --output "$ROBUST_OUT" --dry-run
srun --gres=gpu:1 --cpus-per-task=8 --mem=48G \
  uv run --offline --no-sync python -m src.robustness.evaluate \
    --config "$ROBUST_CONFIG" --output "$ROBUST_OUT" --stage preflight
```

2. Synthetic smoke tests:

```bash
uv run --offline --no-sync pytest -q tests/test_robustness_evaluation.py \
  tests/test_robustness_model_compatibility.py tests/test_robustness_phase2.py \
  tests/test_phonetic_evaluation.py tests/test_deployment.py tests/test_phase3c.py
```

3. Prepare the cohort and run clean-only inference before checking equivalence:

```bash
uv run --offline --no-sync python -m src.robustness.evaluate \
  --config "$ROBUST_CONFIG" --output "$ROBUST_OUT" --stage cohort &&
srun --gres=gpu:1 --cpus-per-task=8 --mem=48G \
  uv run --offline --no-sync python -m src.robustness.evaluate \
    --config "$ROBUST_CONFIG" --output "$ROBUST_OUT" --stage clean-inference &&
uv run --offline --no-sync python -m src.robustness.evaluate \
  --config "$ROBUST_CONFIG" --output "$ROBUST_OUT" --stage equivalence
```

4. After equivalence passes, generate perturbations, run inference, and report:

```bash
uv run --offline --no-sync python -m src.robustness.evaluate \
  --config "$ROBUST_CONFIG" --output "$ROBUST_OUT" --stage perturb &&
srun --gres=gpu:1 --cpus-per-task=8 --mem=48G \
  uv run --offline --no-sync python -m src.robustness.evaluate \
    --config "$ROBUST_CONFIG" --output "$ROBUST_OUT" --stage inference &&
for STAGE in score analyze report; do
  uv run --offline --no-sync python -m src.robustness.evaluate \
    --config "$ROBUST_CONFIG" --output "$ROBUST_OUT" --stage "$STAGE" || break
done
```

5. For the acoustic pilot, set these paths and repeat preflight through reporting:

```bash
ROBUST_CONFIG="$PROJECT/private/robustness-acoustic.toml"
ROBUST_OUT="$(mktemp -d "$ROBUST_ROOT/acoustic-pilot-fixed.XXXXXX")"
```

6. Resume at the interrupted stage with the same configuration and output
directory. Existing complete shards are reused when the implementation,
configuration, model, cohort, and waveform-condition identities match.
Clean shards are reused for the full run. A changed implementation or
configuration requires a fresh output directory.

If inference, scoring, and analysis completed under the original fingerprint
but reporting stopped while generating the CSV, use the reporting-only
recovery stage with that run's unchanged config and output directory:

```bash
uv run --offline --no-sync python -m src.robustness.evaluate \
  --config "$ROBUST_CONFIG" --output "$ROBUST_OUT" --stage recover-report
```

This stage does not adopt the current implementation fingerprint or rewrite
the saved run identity. Before writing only the CSV, figures, Markdown, and
`readiness.json`, it verifies the original preflight and clean-equivalence
receipts, perturbation identities, complete prediction shards, scored rows,
metrics, and paired analysis. Any provenance, membership, waveform, model, or
score mismatch fails closed. It never runs inference, regenerates
perturbations, or trains a model.

7. Intermediate and full-development runs use reviewed config copies with
`run.mode` changed and new output directories. Never select `protected`.

```bash
srun --gres=gpu:1 --cpus-per-task=8 --mem=48G uv run --offline --no-sync python -m src.robustness.evaluate \
  --config "$PROJECT/private/robustness-neural-intermediate.toml" \
  --output "$PROJECT/experiments/robustness/neural-intermediate" --stage all
srun --gres=gpu:1 --cpus-per-task=8 --mem=48G uv run --offline --no-sync python -m src.robustness.evaluate \
  --config "$PROJECT/private/robustness-neural-full-development.toml" \
  --output "$PROJECT/experiments/robustness/neural-full-development" --stage all
```

8. Publish only reviewed summary artifacts:

```bash
PUBLISH="$PROJECT/results/robustness/neural-pilot"
mkdir -p "$PUBLISH"
cp "$ROBUST_OUT"/{readiness.json,paired_comparisons.json,robustness_summary.csv,robustness_report.md} "$PUBLISH/"
cp -R "$ROBUST_OUT/figures" "$PUBLISH/figures"
```

Keep `preflight.json`, `cohort_summary.json`, `metrics.json`, clean-equivalence
receipts, row files, prediction shards, caches, and profiles local. They
contain paths, recording strata, or model predictions.

## Statistics and outputs

The runner writes the requested preflight, cohort, perturbation, readiness,
prediction-shard, metric, paired-comparison, CSV, progress, profile, report, and
figure artifacts. PER/PFER/FED and edit rates use the repaired shared scorer.
Articulatory errors cover all supported dimensions.

Paired effects resample recording clusters. One sampled cluster set supplies
all four predictions in a difference-in-degradation contrast. PFER/FED use the
mutual four-way supported intersection. Reports include absolute perturbed
differences, difference in degradation, nominal 95% intervals, cluster counts,
warnings below 20 clusters, and Holm adjustment within configured families.
The default is 2,000 repetitions.

Real-model integration is opt-in on Bascom. Ordinary CI runs only the synthetic
and regression tests and never launches evaluation or training.
