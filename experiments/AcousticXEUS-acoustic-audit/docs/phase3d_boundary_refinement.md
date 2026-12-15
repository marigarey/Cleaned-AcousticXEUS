# CPU-only boundary teacher refinement

Run in the acoustic-audit worktree, not the active training worktree. Requires the completed historical Phase 3D acoustic cache and exact historical TOML. No models are loaded or trained. No source cache writes or protected data access.

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
uv run --offline --no-sync python -m src.phase3d.audit.refinement \
  --reference-run "$REFERENCE" --config "$CONFIG" --output "$REFINE_OUT"
```

The 48-setting event grid varies minimum separation (10/15/20/30 ms), smoothing (5/10/15 ms), and peak threshold (.20/.25/.30/.35). Historical baseline is always included. Choose two training-only winners: maximum 20-ms event F1 and maximum short-phone recovery, both with precision no more than five percentage points below historical training baseline. Tie breaking is deterministic. Width (10/15/20 ms) affects soft target construction and alignment, not raw peak locations; select separately by training aligned-frame F1 using a fixed ±20 ms reference window and a 0.5 positive threshold, with historical reliability gating. Development only evaluates frozen winners and baseline. Development was examined in the previous audit, so this is exploratory, not an independent confirmation set.

Event scoring uses the same contiguous annotated spans, 40-ms outer guard, and one-to-one chronological matching as the audit. Short-phone recovery requires both endpoints matched. Paired recording-cluster bootstrap intervals are nominal and not multiplicity-adjusted. The timing metric is the mean absolute error among chronological matches, not necessarily minimum-distance matches. Aligned target scores measure operational pseudo-label coverage/positives and do not estimate recognition gains.

Outputs: `manifest.json`, `status.json`, `training_event_grid.csv`, `training_width_grid.csv`, `selected_configs.json`, `development_events.csv`, `development_aligned_targets.csv`, `development_paired.csv`, and `report.md`. Output must be new. No resume; use a new output if interrupted. The historical baseline development aggregate should reproduce the earlier audit (20 ms: TP 1395, FP 927, FN 1716 for the same source/config). Investigate disagreement before interpreting improvements.
