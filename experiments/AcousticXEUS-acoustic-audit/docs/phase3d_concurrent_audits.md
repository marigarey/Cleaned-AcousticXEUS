# Concurrent CPU diagnostics

Run from the acoustic audit worktree, against the completed historical Phase 3D
reference and the frozen `selected_configs.json` from boundary refinement.
Use `CUDA_VISIBLE_DEVICES=""` and four BLAS threads, with `uv run --offline --no-sync`.

```
python -m src.phase3d.audit.concurrent --reference-run "$REFERENCE" --config "$CONFIG" \
  --selected-configs "$REFINE_OUT/selected_configs.json" --output "$CONCURRENT_OUT"
```

`--task probes|boundaries|stability|all` permits separate runs with unique output
folders. The source cache is read-only and checksum verified. No protected or
test rows are read. Output must not overlap the source. A shared historical lock
is held. No XEUS training, model download, or dependency addition is needed.

- Probes: up to three aligned frames per verified phone, fixed class-balanced
  ridge classifier, majority baseline, single groups, all groups, leave-one-group-out,
  observed values (mean-filled), missingness indicators and both. Normalization
  is fitted separately per fold. Training-only language holdouts exclude overlapping
  recording clusters. Development is scored with training only. Metrics are
  conditional on labels represented in the training fold; report label support.
  Empirical quantile-binned mutual information is descriptive, training-only,
  observed-case, uncorrected for finite sample bias. No causal inference.
- Boundary: fixed historical and refined teachers, common 40 ms span guard,
  maximum-cardinality matching at 20 ms. Recall by language, manner transition,
  voicing transition, shortest adjacent phone, and local span phone rate. Reference
  event rows permit subsequent paired cluster analysis. No transition-specific
  precision is claimed; false positives cannot be uniquely assigned to a reference.
- Stability: three utterances per partition/language by default, seeded. Verify
  original audio checksum, re-extract clean and five perturbed waveforms in memory.
  Compare aligned measurements with historical clean features. Gain is -6.02 dB,
  noise 15 dB SNR, synthetic echo/reverb, 16→12→16 kHz resampling, 3.5 kHz lowpass.
  Report retention, normalized absolute error (historical training standard scale),
  and fraction retained within 0.5 scale units, by original confidence bin.
  This measures consistency, not ground-truth accuracy; gain and filtering can
  intentionally alter acoustic quantities. Clean control detects implementation drift.
  Confidence-bin associations are descriptive, not a fitted calibration model.

Use fresh output folders for retries. The status file records failure or completion.
