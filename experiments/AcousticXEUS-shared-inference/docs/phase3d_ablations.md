# Phase 3D controlled feature and boundary ablations

Keep reconstruction weight 0.02, verified-boundary weight 0.05, pseudo-boundary
weight 0.02 and articulatory weight 0.1. Use the exact completed original gradient
pilot configuration, not a higher-weight sweep configuration. No further weight
search. The `core` suite runs D0, D1–D9, D11–D13, D-shuffled and D-pm. D10 is
not included because adding articulatory supervision introduces another factor.
The `leave-out` suite reruns D0, D5 and D-shuffled and removes each of the six
acoustic groups in turn. Run only after inspecting core results.

From the Phase 3D worktree with the existing Python environment:

```sh
python scripts/phase3d_ablations.py --base-config "$CONFIG" \
  --reference-run "$REFERENCE" --output "$OUT" --device cuda --plan-only
python scripts/phase3d_ablations.py --base-config "$CONFIG" \
  --reference-run "$REFERENCE" --output "$OUT" --device cuda
```

Use a fresh output directory. `--resume` requires the same manifest and code.
The runner verifies source receipts, cohort, normalization, codec, planned and
actual update budgets, shared initial weights and diagnostic sampling. No protected
evaluation, Git writes or historical checkpoint modifications. The workflow has
its normal cache identity checks. The runner does not bypass these checks.

Reports: `ablation_summary.csv` (greedy and calibrated recognition),
`gradient_summary.csv` (support/status/ratio/cosine per task),
`auxiliary_metrics.json` (reconstruction and ordinary boundary metrics),
`paired_comparisons.json` (recording-cluster paired effects), and
`verified_boundary_metrics.json` (common annotated development subset for all
boundary heads, fixed 0.5 threshold, utterance-local event matching at 10/20/40 ms).
If no verified support exists, the latter reports unavailable scores rather than
claiming pseudo-label agreement as accuracy. Event recall excludes reference
edges without a verified valid frame within 20 ms; this is a conditional subset,
not a whole-corpus boundary recall estimate. Event matching uses the existing
nearest-first matcher. Training support is reported separately from diagnostic
sample support. Comparisons are exploratory, single-seed and unadjusted for
multiple comparisons; verify any positive finding with multiple seeds.

The leave-out objective averages over remaining supported groups, so removal
also redistributes relative group weight. Do not interpret this as an isolated
causal effect at identical effective per-group gradient scale. D-pm is an
approximate parameter-matched control for D5, not each individual auxiliary head.
