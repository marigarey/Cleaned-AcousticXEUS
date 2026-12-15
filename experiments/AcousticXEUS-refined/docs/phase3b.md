# Phase 3B: trainable representation fusion

Phase 3B keeps the pinned PhoneticXEUS backbone frozen and trains only small
projection, fusion, and prediction heads. It tests whether acoustic frontend,
layer-12, and final-layer hidden states contain complementary information that
can improve language-agnostic CTC phone recognition. Phase 3A decoder results
motivate testing simple fusion and preserving pretrained recognition knowledge.
In the completed Phase 3A development study, calibration selected A10. A10
reached 46.64% full-utterance PER and 54.68% known-span PER, compared with
49.15% and 62.71% for A0. A4-12, A7, and A10 reduced known-span deletions by
12.37, 11.94, and 11.76 percentage points, respectively. These development
results have informed the architecture choices for Phase 3B.

## Architecture and experiments

Each selected hidden sequence is independently projected to a configurable
width (128, 256, or 512; 256 by default). The primary multi-input method
concatenates the projected sequences and learns a joint projection. Shared
alternatives are trainable scalar mixing and frame-dependent gating. A
compatible projected input supplies a residual, followed by layer
normalization. An optional depthwise-separable temporal convolution preserves
the frame count and zeros padded output; it is disabled in the primary matrix.

The unmodified B0 result is compared with B1 final, B2 layer 12, B3 layer
12/final, B4 frontend/final, and B5 frontend/layer 12/final CTC heads. B6 adds
masked articulatory losses and B7 also adds a masked boundary loss. The
objective is

```text
L = L_CTC + 0.1 L_articulatory + 0.05 L_boundary
```

These auxiliary weights are provisional. Every loss is divided by its valid
supervision count. Missing/inapplicable features use explicit masks rather
than negative labels. Internal contiguous phone boundaries are supervised;
utterance and crop edges are not treated as phone transitions. Boundary
evaluation includes 20 ms and 40 ms tolerances.

Optional named ablations are `B1-PM` (a final-only width chosen to minimize the
trainable-parameter difference from B5), `B5-SCALAR`, `B5-GATED`, and
`B8-ALL`. They run only when explicitly selected and are not part of the
primary B0–B7 matrix.

The primary B1–B7 heads use randomly initialized replacement CTC projections.
`B1-P` trains a copy of the pinned CTC projection directly on its original FP32
final-state input. `B1-R` and `B3-R` apply a trainable correction to the
original final logits using final states or layer-12 and final states.

```text
adapted_logits = frozen_final_logits + residual_scale * correction_logits
```

The correction projection starts at zero. The first backward pass can update
its output projection, and subsequent updates also train the fusion layers.
`architecture.residual_scale` defaults to 1. The workflow checks initial
predictions with the original vocabulary, blank index, and frame alignment.

`B3-R-KL` adds teacher KL to B3-R on valid frames. The KL is averaged over
frames and scaled by the square of the configured temperature. Logs include
supervised loss, raw KL, and weighted KL. The `[posterior_regularization]`
section accepts `source = "final"`, `"A7"`, or `"external"`. A7 uses the
original calibrated fusion to produce frame posteriors. A10 produces decoded
sequences. External teachers use one NPZ per example named by
`src.artifacts.sha256_json(utt_id)`, with fields named `probabilities`,
`utt_id`, `vocabulary`, `blank_id`, `timestamps`, and `valid_mask`. The
loader verifies these against the cached frames.

`B3-R-SPAN` trains the same architecture on fully supervised utterances plus
verified contiguous known spans from admitted training recordings. Unknown
phone intervals and unannotated gaps split known runs. Select the matching
control in the same run to get PER, deletion, and insertion deltas by cohort.
`B3-R-A7` uses the exact Phase 3A A7 fused frame log probabilities as its
residual base. The calculation stays in log space and retains FP64 precision
for frame scores, including initialization and decoding. CTC training uses
FP32. The zero correction reproduces A7's frame decisions and decoded
sequence. `B3-R-A7-SPAN` adds the same known-span supervision as
`B3-R-SPAN`. Select all four residual controls for the paired full-utterance
and known-span comparisons.

## Extraction and cache

`PhoneticXEUSRecognizer.phase3_ctc_output` observes the ordinary conditioned
backbone forward under inference mode. Frontend, layer 12, final state, and the
original layer-4, layer-8, layer-12, and final logits are captured together.
Real extraction compares final-logit decoding with upstream transcription on
a deterministic sample stratified by partition, language, cohort, and duration.
`cache.baseline_validation_examples` sets the sample size and defaults to 12.
A value of zero disables the check. Stage artifacts and `progress.jsonl` count
geometry probes, representation forwards, and baseline-validation forwards.
An unchanged, validated cache can reuse the baseline checks on resume.

Each utterance is an atomic compressed shard containing full frame sequences,
masks, timestamps, targets, source/checkpoint fingerprints, and a content
checksum. The workflow estimates

```text
valid frames × sum(representation dimensions) × bytes/value
+ frozen CTC logits + masks + timestamps + shard overhead
```

before extraction. The real run verifies the pinned checkpoint and probes it
once to measure every requested representation width and verify the CTC
vocabulary and convolution geometry. `estimate.json` reports uncompressed
bytes and available filesystem space after the reserve. `extract.json`
reports measured compressed shard bytes and remaining space.

`--storage auto` uses the disk cache when its uncompressed estimate fits the
configured byte budget, available space, and inode reserve. Otherwise, it
streams frozen representations in FP32 on demand for every admitted example.
`--storage stream` selects this mode explicitly. Streaming uses one data
loader process on the training device. It holds the current batch in memory
and repeats frozen backbone inference across epochs and decoder trials. The
normal training checkpoints and reports still require writable disk space.
`--storage disk` requires the persistent cache to fit.

FP32 is the default. FP16 is opt-in for disk caching. Inspect the reported maximum
error, exact representative decoding agreement, and short-training PER
equivalence before using it for a real run. Set `fp16_validation_artifact` to a
reviewed JSON containing `max_abs_representation_error`,
`decoding_agreement_fraction`, and `short_training_micro_per_difference`; FP16
extraction is refused when the artifact is absent or outside configured
tolerances.

## Data isolation and interpretation

The real workflow consumes the verified Phase 2 supervision recipe and builds
connected components over recording ID, source recording checksum, clip
checksum, decoded PCM fingerprint, utterance lineage, and reliable speaker
identity. Training, checkpoint selection, decoder calibration, independent
development, and protected cohorts are disjoint by component. Fully supervised
utterances are the default training cohort. Components spanning both archive
splits are eligible only on the development side, using development archive
examples. `training.sampling` supports `language` and `recording` for
equal-probability group draws with replacement and a fixed draw count per
epoch. Language labels are used for sampling and reporting.

For a separate transfer experiment, set `language_transfer.held_out` to
language IDs and use a separate output directory. The workflow removes every
component that touches those languages from training, checkpoint selection,
and calibration. Independent development scoring uses those languages and
requires the configured minimum recording-linked clusters per language.
Pretrained exposure to these languages is unknown.

`selection.json` records the architecture and checkpoints selected by micro
PER, plus macro PER, cohort metrics, insertion and deletion rates, per-language
regressions, trainable parameters, and cached inference latency. Set the optional
`selection.max_insertion_increase_pp` and `max_deletion_increase_pp` constraints
relative to B0 on selection data. Independent evaluation reports per-language
phone-inventory coverage and mean language PER changes by admitted training
example count. A group for languages with zero examples is reported separately.
`prepare.json` reports admitted and excluded parent utterances, example
counts by cohort, recording clusters, languages, phone counts, and hours by
partition. It also reports the training utterances and hours removed by links
to the development or protected cohorts.

### Training admission and optimization budget

The first pilot had only eight eligible full utterances and three optimizer
updates per model. Its high deletion rates are evidence of an inadequate
optimization budget for the replacement heads. The revised workflow checks
supervision, unique vocabulary mapping, and CTC frame feasibility, including
the blank separation required for repeated labels, before applying pilot
quotas. Sampling balances recording clusters within languages when quotas
bind. The split seed assigns recording components before any budget is
applied. Full utterance admission is shared by every configuration.

The archived annotation category identifies verified silence and other
non-phone intervals. A timestamp mismatch within the same rounded native
sample can be resolved on that grid. A gap spanning a native sample, an
unknown phone, or a conflicting transcript excludes the parent from primary
training. Its verified known runs may enter the span cohort. The audit
reconstructs the previous interval-coverage rule and counts the reasons
behind its exclusions. `training_admission` gives separate vocabulary,
CTC, language, recording, and phone coverage for the two cohorts before and
after quotas. `estimate.json` gives their storage separately and combined,
for the chosen budget and the full eligible pool. Training-span representations
are extracted only when a selected configuration uses them.

The expanded pilot admits up to 1,000 full utterances and 500 spans, with
up to 200 examples in each evaluation partition. Selection, calibration, and
development quotas retain both cohorts when available. The pilot allows
15 epochs at a 3,000-frame budget and patience of four epochs. `intermediate`
raises the training quotas to 4,000 and 2,000 and the evaluation limits to
500. `full` applies the same recording partitions with uncapped eligible
cohorts. An example exceeding the frame budget is placed in its own batch.
The run still needs enough device memory for that single example.

`training.known_spans_per_full` defaults to one span draw per full-utterance
draw for span configurations. Uniform span sampling rotates through the
admitted pool without replacement until it completes a pass. The reported
ratio is based on draws and can differ from the ratio of unique admitted
examples or frames. Group-balanced sampling uses replacement.

`readiness.json` records eligible data, rejection counts, batches by epoch,
and optimizer updates after gradient accumulation for each experiment.
The scientific pilot defaults require 100 full utterances, 10 independent
full-utterance recording clusters, and 100 planned updates. These configurable
thresholds are engineering checks. Early stopping also waits for
`min_optimizer_updates`. Strategy learning rates default to 0.001 for
replacement, 0.0001 for pretrained, and 0.0003 for residual heads.
`[optimization.experiments.<id>]` can override these and other optimizer
settings. Epoch zero is scored and saved before updates. It can win
checkpoint selection. Training logs record applied learning rates,
gradient norms, cumulative updates, blank posterior mass, empty predictions,
and deletions.

`diagnostic` fits B1 and B3 on a small verified training subset and reports
training-fit PER, loss, and blank statistics from epoch zero onward. It ends
at the training report and uses no independent development results.

### Exact Phase 3A comparisons

Pass the completed Phase 3A run directory with `--phase3a-artifact-dir` or
`PHASE3A_ARTIFACT_DIR`. It must contain `select.json`, which carries the
selected experiment and the full matrix. The optional `calibrate.json` and
`static_fusion.json` can supplement it. Individual TOML artifact paths are
also supported.
The workflow also checks for these JSON files in
`experiments/phase3-published/full`. It records their checksums and scores A0,
A4-12, A5, A7, and A10 on the same examples as the Phase 3B models.
Unavailable original configurations are identified in `evaluate.json`.
The published Markdown report supplies development metrics. The original JSON
artifacts supply the reproducible decoder settings.

Ordinary runs retain protected identities for recording-linked isolation
and exclude protected examples from the storage estimate, extraction, and
scoring. `--evaluate-protected` opts in to protected extraction and scoring
in a dedicated output directory. The frozen manifest, recovered-span
manifest, and partial-reference hashes match the pins used by Phase 3A.
The frozen benchmark informed Phase 2 diagnostics. Pretrained exposure to
these recordings is unknown.

## Bascom environment

```bash
export PHASE3B_RECIPE=/absolute/path/to/configs/phase3b/corpus.toml
export PHASE3B_TRAIN_MANIFEST=/absolute/path/to/train.jsonl
export PHASE3B_TRAIN_SUPERVISION=/absolute/path/to/train-supervision.jsonl
export PHASE3B_DEVELOPMENT_MANIFEST=/absolute/path/to/development.jsonl
export PHASE3B_DEVELOPMENT_SUPERVISION=/absolute/path/to/development-supervision.jsonl
export PHASE3B_FROZEN_SUPERVISION=/absolute/path/to/frozen-test-supervision.jsonl
export PHASE3B_BENCHMARK=/absolute/path/to/verified-known-span-benchmark
export FROZEN=/absolute/path/to/doreco-frozen.jsonl
export PHASE3B_OUT=/scratch/$USER/acousticxeus/phase3b
export PHASE3A_ARTIFACT_DIR=/scratch/$USER/acousticxeus/phase3/full
export ACOUSTICXEUS_CACHE_DIR=/scratch/$USER/acousticxeus/cache
export HF_HOME=$ACOUSTICXEUS_CACHE_DIR/huggingface
export TORCH_HOME=$ACOUSTICXEUS_CACHE_DIR/torch
```

The recipe should resolve the archived `train.jsonl`,
`train-supervision.jsonl`, `development.jsonl`,
`development-supervision.jsonl`, protected frozen supervision, and recovered
span lineage used by Phase 2/3A. Do not put audio, raw supervision, caches, or
checkpoints in Git.

## Commands

Install the locked environment and inspect the plan:

```bash
uv sync --frozen
uv run python -m src.phase3b.workflow --mode smoke --dry-run
```

Run individual smoke preflight, preparation, and storage estimation stages:

```bash
uv run python -m src.phase3b.workflow --mode smoke --stage preflight
uv run python -m src.phase3b.workflow --mode smoke --stage prepare --resume
uv run python -m src.phase3b.workflow --mode smoke --stage estimate --resume
```

Run the complete synthetic smoke workflow (B0–B7, CPU, no model download):

```bash
uv run python -m src.phase3b.workflow --mode smoke --resume
```

Run the additional controls and ablations with a fresh output directory. The
updated cache retains four frozen CTC heads for exact Phase 3A decoding.

```bash
uv run python -m src.phase3b.workflow --mode smoke \
  --output experiments/phase3b/smoke-refinements \
  --experiment B1-P --experiment B1-R --experiment B3-R \
  --experiment B3-R-KL --experiment B3-R-SPAN --resume
```

Run the real-checkpoint integration test using the pinned offline snapshot.
Use `cpu` or `cuda` for the test device:

```bash
ACOUSTICXEUS_RUN_PHASE3B_CHECKPOINT=1 ACOUSTICXEUS_PHASE3B_TEST_DEVICE=cuda \
  uv run pytest -q tests/test_phase3b.py -k real_checkpoint
```

Audit the archive and estimate readiness and storage before extracting. The
commands share a configuration and experiment list so that their artifacts
can be reused. Use a fresh output directory:

```bash
pilot_args=(
  --mode pilot --recipe "$PHASE3B_RECIPE"
  --output "$PHASE3B_OUT/pilot-eligibility" --device cuda --storage auto --resume
  --experiment B0 --experiment B1 --experiment B3 --experiment B1-P
  --experiment B3-R --experiment B3-R-SPAN
  --experiment B3-R-A7 --experiment B3-R-A7-SPAN
)
uv run python -m src.phase3b.workflow "${pilot_args[@]}" \
  --stage preflight --stage prepare --stage readiness --stage estimate
```

Run the small-corpus optimization diagnostic:

```bash
uv run python -m src.phase3b.workflow \
  --mode diagnostic --recipe "$PHASE3B_RECIPE" \
  --output "$PHASE3B_OUT/diagnostic-fit" --device cuda --storage auto --resume
```

When readiness passes, train and evaluate the expanded pilot:

```bash
uv run python -m src.phase3b.workflow "${pilot_args[@]}"
```

Use the same experiment list with `--mode intermediate` or `--mode full`
and a separate output directory to estimate larger budgets. For example,
this command audits the entire available training pool and estimates storage:

```bash
uv run python -m src.phase3b.workflow \
  --mode full --recipe "$PHASE3B_RECIPE" --output "$PHASE3B_OUT/full-audit" \
  --device cuda --storage auto --resume --experiment B3-R-SPAN \
  --stage preflight --stage prepare --stage readiness --stage estimate
```

Run selected stages or experiments with repeated `--stage`/`--experiment`:

```bash
uv run python -m src.phase3b.workflow --mode smoke --experiment B1 --experiment B5
uv run python -m src.phase3b.workflow --mode full --recipe "$PHASE3B_RECIPE" \
  --output "$PHASE3B_OUT/full-v2" --device cuda --storage auto --stage extract --resume
```

Explicit protected evaluation must be a reviewed run with a separate output:

```bash
uv run python -m src.phase3b.workflow --mode full --recipe "$PHASE3B_RECIPE" \
  --output "$PHASE3B_OUT/protected-review" --device cuda \
  --evaluate-protected --resume
```

The workflow writes `preflight.json`, `prepare.json`, `readiness.json`, `estimate.json`,
`extract.json`, `train.json`, `select.json`, `calibrate.json`,
`evaluate.json`, `robustness.json`, `profile.json`, `synthesis.json`, model
subdirectories with metrics/checkpoints, `progress.jsonl`, plots, and
`phase3b_report.md`. Failed stages append an actionable failure record and are
never marked complete. Resume validates config and dependency fingerprints.
The scheduler plans one step per accumulated update, including the final
partial group of each epoch. `latest.pt` records the current optimizer and
scheduler, sampler epoch and next batch, and Python, NumPy, and PyTorch RNG
states. Restart with the same command and `--resume`. Training resumes from
the last saved optimizer boundary, with checkpoints every
`training.checkpoint_every_optimizer_steps` updates and at epoch boundaries.

## Limitations

Local smoke results are synthetic and cannot support scientific claims. Real
training, robustness perturbations, live frozen-backbone latency/memory, FP16
equivalence, and protected evaluation require Bascom data/checkpoints. Phase
3A's final selection artifact must be supplied before its selected decoder can
be reported as a reference. Using layer 12 does not reduce encoder computation;
the entire frozen encoder still executes.
