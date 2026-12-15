# Phase 6B: frozen layer aggregation

Run from the Phase 6A branch with its successful local Phase 5 and Phase 6A outputs.

```
uv run --offline --no-sync python -m scripts.phase6b_layers \
  --phase5 "$PHASE5" --phase6a "$PHASE6A" --output "$OUTPUT" \
  --device cuda --epochs 5 --seed 3001
```

Five independent CTC heads: final, layer 12, uniform fusion, learned global
softmax scalar fusion, and frame-dependent softmax gating. Same projection,
training examples, optimizer, fixed epochs, and random initialization for shared
layers. Active parameter counts differ by the small gating parameters; allocated
counts include unused gates. Fusion includes only cached layers with the same
width as final; no encoder truncation or waveform inference is performed.

Head fitting uses the Phase 6A acoustic-fitting partition (217 utterances before
CTC target exclusions). Ranker fitting uses the disjoint 783 utterances from
Phase 6A. Evaluation uses its 183 utterances; 17 calibration utterances remain
unused. No protected-test evaluation. This conservative split reduces head
training data, but avoids training the ranker on in-sample head predictions.

Each head is scored with independent greedy and fixed width/prune 16 beam
inference; its exact CTC sequence likelihood is also appended to the unchanged
Phase 6A candidate pool. The same ranker and base features are used for every
fixed-pool arm. The Phase 6A neural-only ranker must reproduce. No acoustic
contrast is included. Report direct and rescored PER/PFER/FED using repository
metrics; paired PER against greedy and ranker-only bootstrap intervals. PFER
coverage may differ across arms; do not interpret unsupported rows as zero.
All direct PER metrics are percentages; fixed_pool PER and its CI are fractions.

Use a fresh output directory for each seed; no resume. Only publish summary.json
and code/tests/docs; checkpoints remain local. Results are exploratory and
cached-input performance does not measure encoder truncation speed. The
existing D7 candidate source was trained historically on the training cohort.
