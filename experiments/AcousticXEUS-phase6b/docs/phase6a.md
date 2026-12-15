# Phase 6A frozen-pool rescoring pilot

This is a downstream scorer, not an inference exporter. Supply JSONL from a
frozen decoder, one row per utterance, with explicit phone token lists:

```json
{"utt_id":"u1","dataset":"corpus","speaker_id":"s1","split":"fit","reference":["a"],"candidates":[{"phones":["b"],"scores":{"ctc":-2,"duration":-1}},{"phones":["a"],"scores":{"ctc":-3,"duration":0}}]}
```

Use `dev` for evaluation rows. Candidate zero must be the historical baseline;
include it even if absent from beam output. Deduplicate by phone sequence.
Scores must be reference-independent, finite and computed identically on both
splits. CTC scores, intermediate-head scores and uncertainty belong in the
neural control; duration and acoustic contrast likelihoods in acoustic features.
Fit any duration/contrast models exclusively on independent training data.
Never use reference alignment to compute candidate features. Keep protected test
out of these exports. Speaker identifiers must be stable within dataset.

```bash
uv run --offline --no-sync python scripts/phase6a_rescore.py --fit fit.jsonl --dev dev.jsonl --neural ctc --acoustic duration --output report.json
```

Fixed regularized listwise linear rankers use equal utterance weighting and
uniform targets over minimum-edit candidates. Feature scaling is fit-only.
Report micro token PER and paired speaker-cluster bootstrap for acoustic minus
neural PER. Negative delta is improvement. Bootstrap is conditional on fitted
rankers, not training uncertainty. Do not tune on dev. Seventeen fitting
utterances are insufficient for strong conclusions; expand fitting data first.
Historical PER is comparable only with identical phone tokenization and cohort.

## Corrective exporter (Phase 5 cache integration)

Use the original `consolidated-v1` local shards (not just the compact reports
committed to Git). No backbone inference or GPU is required. The original
Phase 5 `identity.json` must point to the intact historical workflow; the
exporter checks shard SHA256 receipts, cohort membership, and development-only
provenance. Run from repository root:

```bash
uv run --offline --no-sync python -m scripts.phase6a_export \
  --phase5 /mnt/data1/guest/mari/acousticxeus/phase5/consolidated-v1 \
  --output /mnt/data1/guest/mari/acousticxeus/phase6a/rescoring-v1 \
  --seed 3001 --repetitions 2000
```

The output directory may exist but must not contain an earlier export. Use a
fresh directory after interruption. This is a CPU pilot, not a resumable
workflow. Phase 5's greedy + width-16/prune-16 N-best pool is preserved exactly;
full-development greedy/oracle PER and per-utterance greedy error counts must
reproduce before ranker fitting. The primary comparison uses only the saved
Phase 5 evaluation subset, excluding calibration. The historical full-dev
numbers are reported separately, not treated as the subset baseline.

Training records are split by connected recording/reliable-speaker groups into
acoustic-model training and ranker fitting. The acoustic model uses shrinkage
phone prototypes and duration means from CTC forced alignments of the acoustic
training references. These are approximate timings, not annotated ground truth.
D7 itself was trained on the historical training cohort, so these are not
out-of-fold backbone predictions. No development references or boundaries
enter feature extraction or fitting. Candidate scores use exact CTC marginals,
Viterbi alignments, length, duration compatibility, and acoustic prototype
likelihood ratios relative to an unconditional prototype. Unseen phone types
contribute zero prototype evidence. Duration is available to every learned arm
because it derives from neural alignment rather than explicit acoustic tracks.

The neural-only and acoustic arms use the same ranker objective, regularization,
utterances, candidates and neural features. A matched-dimensional shuffled
acoustic control uses deterministic utterance-local frame permutation and the
same prototype model. It is a negative control for temporal correspondence,
not a complete control for all utterance-level acoustic information. The
bootstrap clusters are connected recording/reliable-speaker groups (despite
legacy `speaker` field names in the scorer). Results are conditional on this
frozen development cohort and model fit. No protected test claim is supported.

`fit.jsonl` and `dev.jsonl` are directly compatible with the original scorer.
For a manual repeat, use `--neural ctc length duration --acoustic contrast`.
`report.json` contains predictions; `summary.json` omits predictions and is the
compact report to commit. Keep JSONL exports and `export_identity.json` local.
The old scorer uses fractional PER while historical reproduction is percentage
PER; the report documents these units. Intermediate layer aggregation,
articulatory-specific scores, true duration annotations, PFER/FED reporting,
and higher-resolution recognition are not included in this pilot.
