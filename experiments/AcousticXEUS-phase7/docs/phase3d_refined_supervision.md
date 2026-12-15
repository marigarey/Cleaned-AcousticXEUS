# Refined supervision pilot (no compression)

Historical arms are unchanged. Explicit variants D5-A (raw confidence with absolute
normalization), D5-C (pooled feature constant), D5-I (pooled feature isotonic),
D7-R, D8-R and D9-R are opt-in only. The latter three select the training-selected
best-F1 teacher; annotated labels retain priority under combined supervision.

The historical loss divides each feature's weighted Huber sum by confidence mass.
For the three calibrated/absolute arms it instead divides by measured-value count,
then averages supported features and groups as before. This preserves absolute
attenuation, including differences between feature constants. D5-A isolates the
normalization change. Calibrated confidence is a stability proxy, not measurement
accuracy; all maps are pooled over four historical perturbations, fitted on train.
No confidence calibration is applied to boundary cues, and no acoustic inference
input or target dimension changes. Invalid observations remain masked.

Use a new worktree and the exact historical pilot config in that worktree, with its
relative inherited config paths preserved. Use the completed compression/calibration
and boundary refinement output directories. The launcher defaults to plan-only and
checks historical receipts, audit manifests, artifact hashes/schema and frozen teacher.
It requires `--execute` for real training. It uses fresh acoustic sidecars when needed;
there is no historical cache fingerprint bypass. It requires a fresh output directory
and does not implement resume. Run CPU tests first:

```
CUDA_VISIBLE_DEVICES='' uv run --offline --no-sync python -m pytest \
  tests/test_phase3d_refined_supervision.py tests/test_phase3d.py -v
```

Plan (the device argument matches the historical pilot, but the plan trains nothing):

```
uv run --offline --no-sync python scripts/phase3d_refined_supervision.py \
  --base-config "$CONFIG" --reference-run "$REFERENCE" \
  --calibration-run "$PILOT_OUT" --refinement-run "$REFINE_OUT" \
  --output "$REFINED_OUT" --device cuda
```

After reviewing core results, restore GPU visibility and append `--execute` to the
same command. The matched suite retrains controls, checks readiness, initialization,
update budgets and gradient diagnostics, and reports PER/PFER/FED, paired development
comparisons and verified boundary metrics. Single-seed exploratory results only.
