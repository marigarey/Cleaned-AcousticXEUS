# Phase 3D acoustic supervision audit

Run in a separate checkout/worktree, CPU only, with exact historical TOML and a completed disk-backed cache. No training, network, GPU, or source writes. The historical cache identity is recovered from its stored namespace; each requested shard is checked against its exact geometry-derived key and checksum. Use a trusted cache from the specified run, not an unrelated cache. Missing shards fail closed. A shared run lock prevents concurrent historical workflow writes. Output must be new.

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
uv run --offline --no-sync python -m src.phase3d.audit.workflow \
  --reference-run "$REFERENCE" --config "$CONFIG" --output "$AUDIT_OUT"
```

Training-only bounded uniform frame reservoir (10,000 default) for pairwise Pearson/Spearman and complete-case PCA, including per-group PCA. Coverage uses all admitted training and development frames, separately, including annotated manner/place/voicing where supported. Teacher uses fixed historical settings and six leave-one-cue-out variants; events are matched per contiguous verified span with 40 ms outer guards, at 10/20/40 ms tolerances. Metrics are descriptive, not independent frame-level inference. No protected data. No mutual information or conditioned correlations in this version. Sparse support can produce empty reports. The audit does not measure neural model accuracy.
