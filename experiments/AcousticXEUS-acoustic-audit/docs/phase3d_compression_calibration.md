# CPU target compression and reliability calibration pilot

Use the separate acoustic-audit worktree, the original historical Phase 3D run,
and the completed `concurrent-audits-v1` directory. No new acoustic extraction,
GPU work, protected data, or writes to source artifacts. Use a new output directory.

```bash
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
uv run --offline --no-sync python -m pytest tests/test_phase3d_compression_calibration.py -q
uv run --offline --no-sync python -m src.phase3d.audit.compression_calibration \
  --reference-run "$REFERENCE" --config "$CONFIG" --concurrent-run "$CONCURRENT_OUT" \
  --output "$PILOT_OUT" --seed 3301 --frames-per-phone 3 --task all
```

## Compression

Training-only standardization, PCA and greedy feature selection, independently
refitted on every fold. Compare full 60 values, 60 missingness indicators,
120 values+indicators, joint PCA (23 and 32), group PCA (32), iterative
missing-value completion plus masked projection (23 joint / 32 group), and
coverage/redundancy-based group selection (32). Each compressed arm also has a
mask-augmented control (actual input dimension is latent dimension + 60).
Fixed group budgets match the historical PCA report; these are hypotheses,
not guaranteed variance or accuracy targets. Masked projection is regularized
and uses only observed coordinates; missing-value completion uses training data.
Selected-feature reconstruction fills dropped standardized coordinates with zero
(training mean); it is not a learned decoder. Reconstruction RMSE/MAE use observed
clipped standardized coordinates, not missing targets. Latent scaling is training-only.
The existing balanced ridge probes and label support rules are reused, with
recording-cluster isolation for each held-out training-language fold. Compare
paired macro recall deltas against matched full-dimensional controls; exclude
single-class folds from paired deltas. Development is exploratory; no test data.
The development-fold transforms are saved for inspection, not deployed.

## Reliability

Read the historical stability CSV, verify manifest identity and completion,
and recover integer stable counts using `baseline_measured` (not `paired`).
Success means retained AND absolute error <= 0.5 training standard deviations.
Fit monotonic feature-specific confidence-bin maps by weighted PAVA on training
aggregates only; compare with feature constant, global constant, global monotonic,
and original bin-mean confidence. Evaluate each perturbation on development;
also evaluate a pooled training map by condition. Gain and clean are excluded
from calibration (gain legitimately changes amplitude, clean is a reproducibility
control). Clean counts are recorded. Sparse feature maps fall back to global;
empty bins interpolate or extend nearest supported fitted values and are flagged.
Grouped Brier and log loss for constant predictions are exact from counts;
raw bin-mean confidence is a proxy, not exact per-frame Brier. The absolute
calibration error is weighted across language/feature/bin strata, not conventional
pooled ECE. Counts are correlated measurements; no IID significance claims.
Stability is not correctness. No deployment or recognition improvement is implied.

Use `--task compression` or `--task calibration` with distinct output directories
if desired. Reports: `compression_probes.csv`, `compression_paired_deltas.csv`,
`compression_reconstruction.csv`, `compression_models.json`, `reliability_maps.csv`,
`reliability_development.csv`, `reliability_development_bins.csv`, notes, manifest,
and status. Push reports only; never push caches or source audio.
