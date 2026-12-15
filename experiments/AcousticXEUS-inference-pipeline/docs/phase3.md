# Phase 3A execution guide

Phase 3A tests whether post-hoc CTC calibration and complementary heads reduce
phone error rate (PER), especially deletions and empty predictions. Phase 2
found lower deletion rates at layer 12 on recovered spans, strong sensitivity
to real acoustic context, and an inverse association between nonblank support
and deletions. Those frozen-set observations motivate hypotheses about blank
calibration and head complementarity. Probe accessibility motivates testing
frontend and layer 12 skips in Phase 3B. It does not establish a recognition
benefit. The Phase 3A experiment uses a frozen backbone and independent
development targets.

## Design

- `PhoneticXEUSRecognizer.phase3_ctc_output` observes the ordinary conditioned
  forward through hooks at the frontend, encoder layers 4/8/12, encoder output,
  and shared CTC projection. The intermediate representations precede the
  corresponding conditioning updates. The interface checks the shared
  vocabulary, blank identity, one projection per expected call, tensor
  dimensions, frame count, and equality of the final projection to the
  ordinary model result. Timestamp centers are
  `(frame_index * stride + receptive_field / 2) / model_sample_rate`. They
  describe frontend geometry. Transformer context can exceed that receptive
  field. Native sample rate and duration are retained in the cohort records.
- `phase3_ctc_batch` trims binary right padding before per-utterance waveform
  normalization and uses one forward per utterance. A clip shorter than one
  receptive field has zero valid frames. Its output is an empty hypothesis.
  Clips at or above that size use their actual sample length.
- A0 uses the upstream greedy CTC path from cached final logits. It collapses
  adjacent repeats, removes blank, and follows upstream special-token cleanup
  for rendered IPA. Extraction checks the first configured valid examples
  against the original transcription API. The decoder keeps vocabulary IDs and
  token boundaries throughout, including affricates and diacritics. Prefix
  beam search tracks the blank and nonblank log probability of each prefix,
  merges paths with log-add-exp, and always keeps blank during token pruning.
  There is no lexicon, language inventory, or language model.

For logits \(z\), temperature \(T>0\), blank bias \(b_b\), nonblank bias
\(b_n\), and blank odds factor \(s>0\), the adjusted logits are
\(z'_b=z_b/T+b_b+\log s\) and \(z'_j=z_j/T+b_n\) for nonblank \(j\).
After softmax, the identifiable additive shift is \(b_b-b_n+\log s\).
Negative shifts reduce blank odds. Bias and odds scaling implement equivalent
parameterizations of that shift. Global calibration precedes head-specific
calibration. An omitted calibration is the identity. Temperature alone with a
single greedy head preserves the argmax, so A2 serves as a control for
recognition and can still change confidence or beam results.

For head posteriors \(p_h=\operatorname{softmax}(z'_h)\) and normalized
nonnegative weights \(w_h\):

- Probability fusion is the arithmetic pool \(\sum_h w_h p_h\).
- Log-probability fusion is the normalized geometric pool
  \(\operatorname{softmax}(\sum_h w_h\log p_h)\).
- Logit fusion computes \(\operatorname{softmax}(\sum_h w_hz'_h)\). For
  fixed weights and the same calibrated logits this equals the normalized
  geometric pool, because head softmax normalizers are token-independent.
  Both implementations are exposed. Treat them as one strategy in comparisons.

Adaptive arithmetic fusion varies the weights by utterance or frame. A8
defaults to a layer-12 preference when final blank posterior or normalized
entropy exceeds its configured threshold. It also accepts an OR of configured
signal thresholds. A9 uses a small tanh MLP with softmax weights. Its optional
utterance mode pools valid frames. Configurable inputs include log-scaled
duration and frame count, entropy, normalized entropy, blank posterior,
nonblank mass, the top-two margin, maximum nonblank posterior, argmax
agreement, generalized Jensen–Shannon divergence, and adjacent-frame
posterior total variation. Per-head features are available as `HEAD.FEATURE`.
A centered moving average optionally smooths frame weights. Inference uses
only audio duration, frame geometry, and posteriors. Language and recording
IDs are retained for scoring and isolation.

The greedy emitted-phone confidence proxy is the peak posterior over its
nonblank argmax run. Correctness means an exact match under the existing
deterministic token-level Levenshtein alignment. Insertions and substitutions
are incorrect for this event. Deletions lack an emitted event. Reliability
bins, ECE, Brier score, NLL, and risk–coverage describe that event on
development data. A confidence operating point maximizes coverage on
calibration subject to the configured selective risk limit. It flags low
confidence and leaves the primary recognition hypotheses intact. Beam
hypotheses have no greedy run correspondence, so decoded-phone calibration
is unavailable for beam. These posterior proxies may be poorly calibrated.
`include_frame_outputs=True` on `decode_experiment` returns frame uncertainty
and fusion weights for downstream architecture work.

## Corpus and selection

Use an existing wav2ipa train or validation manifest and its matching Phase 2
supervision export. The default recipe uses the Phase 2 validation export.
Multiple non-test `archive` entries may be added to a separate recipe. Use
the complete frozen parent manifest with its complete archived supervision,
including unlabeled members, and the recovered spans with their verified
lineage. The published Phase 2 frozen and span hashes are pinned in
`configs/phase3/corpus.toml`. The verifier requires a supervision row for every
archived manifest member and verifies the clip bytes and source timestamps.

Build linked components over recording ID, source-recording SHA-256, clip
SHA-256, decoded PCM fingerprint, reliable speaker ID, and utterance ID.
Remove components touching the frozen parents or spans before choosing
supervised examples. A declared test row is also protected. Sort the remaining
components by a seeded hash and allocate whole components to calibration and
independent development. Set `speaker_reliable = false` in a source only when
its IDs are documented placeholders. Unknown supervision stays in the
isolation graph. Fully labeled examples use explicit phone targets. Partial
examples use contiguous verified known runs, cropped at native sample
boundaries before resampling. Unscored gaps or unknown phones break a run.
Report full utterances and known spans separately. Full-mode limits apply
only if configured. The receipt records input hashes, corpus membership,
recording components, exclusions, seed, and declared pretrained exposure.
Pretraining exposure defaults to unknown.

The matrix stages fit on calibration and publish `select.json` before
independent development. Micro PER across eligible calibration examples is
the primary selection score, with insertion rate and a stable fingerprint as
tie breakers. Optional limits bound insertion-rate increases and measured
decoder cost relative to A0. With a latency constraint, hardware timing can
affect admissibility. Budgeted modes choose a seeded subset of the grid.
Gating uses only valid, vocabulary-expressible, CTC-feasible targets and
reports skipped examples. By default, A9 trains on fully supervised sequences.
Enable `gating.train_on_known_spans` to include verified independent crops.
Frozen computation is detached and the optimizer updates gate weights only.

| ID | Experiment | Stage |
| --- | --- | --- |
| A0 | Original final-head greedy | `baseline` |
| A1 | Final-head prefix beam | `calibrate` |
| A2 | Final-head temperature | `calibrate` |
| A3 | Final-head blank bias | `calibrate` |
| A4-4, A4-8, A4-12 | Individual intermediate heads | `static_fusion` |
| A5 | Layer 12 + final probability fusion | `static_fusion` |
| A6 | Four-head fusion | `static_fusion` |
| A7 | Calibrated pair fusion | `static_fusion` |
| A8 | Rule-based adaptive fusion | `adaptive_fusion` |
| A9 | Trained adaptive gate | `train_gate` |
| A10 | Best calibration beam configuration among shortlisted candidates | `select` |

Use `[experiments.ID]` for overrides and `[search.ID]` for grids. Use
`--experiment ID` repeatedly to restrict the matrix. `--experiment A4`
includes all three intermediate heads. A0 is included for all comparisons.
A10 shortlists only the requested and admissible candidates. Set
`fusion = "log_probability"` or `fusion = "logit"` in a separate experiment
configuration to run geometric pooling.
Optional `[experiments.ID.head_calibration.HEAD]` and
`[experiments.ID.calibration]` tables use the same parameters. Use a scoped
cache head list only with a compatible matrix. Keep a separate output root
when changing the extraction cohort, device, code, precision, or retained heads.

## Storage and profiles

Per-example compressed shards contain requested CTC logits, validity masks,
timestamps, and receipts with source identity and checksums. A same-directory
atomic write publishes each payload and its receipt. An interruption between
the two writes causes that item to be rebuilt. The pre-extraction estimate uses
duration, stride, vocabulary width, head count, dtype, and file overhead.
After model loading the extractor recalculates it with measured model geometry
and admits writes against a configurable cache cap and free-space reserve.
Budget for two files per example and check available inodes. FP32 is the
default. FP16 requires per-head numeric tolerances and exact raw greedy token
agreement against FP32 for every new item. Near decoder decision boundaries,
that check alone cannot establish FP16 equivalence for all fused or beam runs.
Use FP32 for primary results. The cache stores no hidden tensors or copied WAVs.

Metrics include micro and macro PER, feature edit distance and PFER on
supported IPA, substitutions, insertions, deletions, empty-prediction rate,
coverage, failures and phone counts. Unsupported token identities remain in
PER and are listed separately. A failed prediction counts as empty and
contributes deletions for its known reference. Strata include language,
recording, duration, phone, articulatory properties, and clip RMS/near-silence
groups. Paired intervals resample recording-linked components and report
percentage-point PER differences from A0. A small number of clusters limits
interval interpretation.

The profile separates cached decoder latency and added decoder cost vs A0,
encoder/audio loading time, estimated combined RTF, process peak RSS, CUDA
peak allocated bytes during extraction, extra trainable parameters, and
forward counts. Estimated end-to-end latency sums per-utterance extraction
and decoding measurements. Greedy and beam figures share extracted examples.
An independent, bounded development sample measures live audio-to-hypothesis
wall time for A0 and the selected configuration.
The full encoder runs on each uncached input. Neither fusion nor using an
intermediate head truncates its computation graph. Batch throughput and
production memory require measurement on the deployment host.

## Bascom

Run from the AcousticXEUS branch with its locked environment already installed.
The following commands assume that Phase 2 supervision exports and benchmark
artifacts already exist. If an export is missing, use the Phase 2 runbook's
“Export archived supervision” section to generate it from the matching
prepared wav2ipa data.

```bash
cd "$AX"
git switch feature/phase-3-decoding

# Set these to the host's existing paths before launching.
export PHASE3_DEV_MANIFEST="$PROBE_DEV_MANIFEST"
export PHASE3_DEV_SUPERVISION="$PROBE_DEV_SUPERVISION"
export FROZEN=/absolute/path/to/doreco-frozen.jsonl
export PROBE_FROZEN_SUPERVISION=/absolute/path/to/frozen-test-supervision.jsonl
export BENCHMARK=/absolute/path/to/recovered-benchmark
export HF_HOME=/absolute/path/to/existing/huggingface
export PHASE3_OUT="$SCRATCH/acousticxeus/phase3"
export UV_CACHE_DIR="$SCRATCH/acousticxeus/cache/uv"
export MPLCONFIGDIR="$SCRATCH/acousticxeus/cache/matplotlib"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$PHASE3_OUT"

phase3=(uv run --offline --no-sync python -m src.phase3.workflow
  --config configs/phase3/workflow.toml --recipe configs/phase3/corpus.toml
  --output "$PHASE3_OUT" --device cuda)

"${phase3[@]}" --mode pilot --dry-run
"${phase3[@]}" --mode pilot --stage preflight
"${phase3[@]}" --mode pilot --stage prepare --stage estimate --resume
jq . "$PHASE3_OUT/pilot/estimate.json"
df -h "$PHASE3_OUT"
df -i "$PHASE3_OUT"

# Offline integration checks. Run CPU and GPU checks on appropriate nodes.
ACOUSTICXEUS_RUN_PHASE3_CHECKPOINT=1 uv run --offline --no-sync pytest -q \
  tests/test_phase3.py -k real_checkpoint_cpu
ACOUSTICXEUS_RUN_PHASE3_CUDA=1 uv run --offline --no-sync pytest -q \
  tests/test_phase3.py -k real_checkpoint_cuda

# Model-free smoke, followed by real smoke, pilot, and full on Bascom.
uv run --offline --no-sync python -m src.phase3.workflow --synthetic \
  --output "$PHASE3_OUT/synthetic"
"${phase3[@]}" --mode smoke
"${phase3[@]}" --mode pilot --resume
"${phase3[@]}" --mode full

# Resume an interrupted full run with the same inputs and configuration.
"${phase3[@]}" --mode full --resume

tail -f "$PHASE3_OUT/full/progress.jsonl"
du -sh "$PHASE3_OUT/full/logits"
```

Run smoke and pilot before full to measure shard sizes, throughput, the
recording split, and available valid gating targets. To run on CPU, change the
command array to `--device cpu` and use a separate output root. Capture stdout
in your job log for extraction counters. Each mode has an exclusive output
lock. Stage hashes and dependencies are checked on resume, and extraction
rechecks shard checksums. `prepare.json` contains private paths and membership.
`baseline.json`, `calibrate.json`, `static_fusion.json`,
`adaptive_fusion.json`, and `train_gate.json` store calibration trials.
`select.json` stores the selected configuration and calibration identity.
`development.json`, `profile.json`, `synthesis.json`, and
`phase3_report.md` contain the independent report. `confidence.svg` shows
reliability and risk–coverage for A0 and the selected greedy configuration
when available. Synthetic results verify
execution and cannot establish a recognition gain.

### Explicit frozen test

Review the development report and lock the selected configuration in a
separate invocation. The lock binds the selected decoder and gate to the
checkpoint, code and workflow fingerprints, and protected benchmark inputs.
Review that file before authorizing the test run. Use a separate test output
root for its cache and report. The test only evaluates A0 and the locked
candidate.

```bash
locked_config="$PHASE3_OUT/full/locked-config.json"
"${phase3[@]}" --mode full --stage lock_test --locked-config "$locked_config"
locked_sha256="$(jq -r .sha256 "$PHASE3_OUT/full/lock_test.json")"

uv run --offline --no-sync python -m src.phase3.workflow \
  --config configs/phase3/workflow.toml --recipe configs/phase3/corpus.toml \
  --output "$PHASE3_OUT/held-out" --mode full --device cuda --stage locked_test \
  --locked-config "$locked_config" --locked-sha256 "$locked_sha256"
```

The exact same locked-test command reuses validated shards after interruption.

### Publish only reviewed summaries

Review and redact private recording IDs or sensitive provenance from any JSON
export before publication. Keep model caches, logits, supervision, membership,
private paths, progress logs and input audio in scratch. On a clean checkout of
the Phase 3 branch, publish the reviewed Markdown report explicitly.

```bash
git status -sb
mkdir -p experiments/phase3-published
cp "$PHASE3_OUT/full/phase3_report.md" experiments/phase3-published/phase3_report.md
git add -f -- experiments/phase3-published/phase3_report.md
git diff --cached --stat
git diff --cached -- experiments/phase3-published/phase3_report.md
git commit -m "Publish Phase 3A independent development summary"
git push -u origin feature/phase-3-decoding
```

## Phase 3B infrastructure and limitations

`RepresentationFusion` uses aligned `[batch, frame, dimension]` inputs and
projects configured layers into a common width. It supports final alone,
frontend/final, layer 12/final, frontend/layer 12/final, and all five
representations. Concatenation/projection, trainable static scalar weights and
a frame-wise gate share the same mask and residual interface. Configure
`residual_source`, `layer_norm`, and `detach_inputs` independently. The module
rejects incompatible frame dimensions. Inputs on a different time grid must
be aligned before fusion, using the checked extraction grid and existing
alignment helpers in `src/representations/alignment.py`. Activation estimates
cover logical forward tensor sizes. Training memory also includes gradients
and allocator overhead. No Phase 3B architecture is selected or trained here.
