# Phase 2 execution

## Remaining-diagnostics workflow

The consolidated runner is configuration-driven, locked, atomic, and resumable.
Smoke, pilot, and full outputs are isolated under
`experiments/phase2/remaining/<mode>`. It does not download data or checkpoints.
The commands below assume all protected data and model files have already been
provisioned on Bascom.

Set the Bascom identities and locations before running preflight:

```bash
export PHONETICXEUS_CHECKPOINT=/absolute/hf/snapshot/model.safetensors
export DORECO_FROZEN_MANIFEST=/absolute/benchmarks/doreco-frozen.jsonl
export DORECO_SPAN_MANIFEST=/absolute/benchmarks/known-spans.jsonl
export PHASE2_OUTPUT_ROOT=/absolute/scratch/acousticxeus-phase2
export ACOUSTICXEUS_CACHE_DIR=/absolute/scratch/acousticxeus-cache

# Optional comparisons. Leave unavailable models absent; preflight reports a
# warning and their independent workflow stages report blocked.
export ALLOSAURUS_PYTHON=/absolute/allosaurus/bin/python
export ALLOSAURUS_CHECKPOINT=/absolute/allosaurus/model
export WAV2IPA_PYTHON=/absolute/wav2ipa/bin/python
export WAV2IPA_CHECKPOINT=/absolute/wav2ipa/checkpoint
```

Run the offline preflight. It verifies locked package versions, the exact
PhoneticXEUS checkpoint hash, manifest membership and audio availability,
external interpreters, CUDA/runtime compatibility, writable directories, and
free disk/GPU memory. A required blocker exits with status 2 after writing the
report.

```bash
uv run --offline --no-sync python -m src.diagnostics.preflight \
  --config configs/phase2/preflight.toml \
  --output "$PHASE2_OUTPUT_ROOT/preflight.json"
```

Edit only the path variables in `configs/phase2/workflow.toml`, or override each
one with `--set NAME=/absolute/path`. Inspect the resolved plan before using a
GPU:

```bash
uv run --offline --no-sync python -m src.workflow \
  --config configs/phase2/workflow.toml --mode smoke --device cuda --dry-run
```

Run the consolidated smoke, pilot, and full experiments separately:

```bash
uv run --offline --no-sync python -m src.workflow \
  --config configs/phase2/workflow.toml --mode smoke --device cuda
uv run --offline --no-sync python -m src.workflow \
  --config configs/phase2/workflow.toml --mode pilot --device cuda
uv run --offline --no-sync python -m src.workflow \
  --config configs/phase2/workflow.toml --mode full --device cuda \
  --storage-budget-bytes 50000000000
```

Resume the same mode only after preserving its configuration and inputs. Resume
validates command, workflow configuration, input hashes, and output JSON/JSONL;
an existing filename alone is never considered complete.
Each stage streams combined output to `logs/<stage>.log` and appends durable
state transitions to `progress.jsonl`. Only one process can hold a mode's
workflow lock.

```bash
uv run --offline --no-sync python -m src.workflow \
  --config configs/phase2/workflow.toml --mode pilot --device cuda --resume
```

Run one or more independent stages with repeated `--stage` options:

```bash
uv run --offline --no-sync python -m src.workflow \
  --config configs/phase2/workflow.toml --mode smoke --stage preflight
uv run --offline --no-sync python -m src.workflow \
  --config configs/phase2/workflow.toml --mode pilot \
  --stage robustness --stage profiling --resume
uv run --offline --no-sync python -m src.workflow \
  --config configs/phase2/workflow.toml --mode full \
  --stage comparison_frozen --stage comparison_known_spans --resume
uv run --offline --no-sync python -m src.workflow \
  --config configs/phase2/workflow.toml --mode full \
  --stage inventory --stage provenance --resume
```

Profile CPU and CUDA in distinct output roots and exclusive allocations:

```bash
uv run --offline --no-sync python -m src.workflow \
  --config configs/phase2/workflow.toml --mode full --stage profiling \
  --device cpu --set output_root=experiments/phase2/remaining/profile-cpu
uv run --offline --no-sync python -m src.workflow \
  --config configs/phase2/workflow.toml --mode full --stage profiling \
  --device cuda --set output_root=experiments/phase2/remaining/profile-cuda
```

### External recognizers

AcousticXEUS never installs wav2ipa or Allosaurus into its locked environment.
Configure their provisioned interpreters, immutable checkpoint locations,
revisions, decoding settings, and commands in
`configs/phase2/external_models.toml`. The wav2ipa repository currently exposes
`multipa-evaluate` for its prepared Buckeye dataset rather than a stable generic
single-file CLI, so the configuration intentionally requires a locally
validated single-file wrapper from the checked-out repository. Its current
dependency pins (including a different Torch/Transformers stack) are the reason
for process isolation.

Generate canonical predictions for each benchmark separately:

```bash
uv run --offline --no-sync python -m src.evaluation.external_inference \
  --manifest "$DORECO_FROZEN_MANIFEST" \
  --adapter-config configs/phase2/external_models.toml --adapter allosaurus \
  --output "$PHASE2_OUTPUT_ROOT/external/frozen/allosaurus"
uv run --offline --no-sync python -m src.evaluation.external_inference \
  --manifest "$DORECO_SPAN_MANIFEST" \
  --adapter-config configs/phase2/external_models.toml --adapter wav2ipa \
  --output "$PHASE2_OUTPUT_ROOT/external/spans/wav2ipa"
```

Every adapter row contains the actual consumed-audio SHA-256, explicit phone
tokens, raw and normalized output, model/checkpoint identity, decoding settings,
latency, and any inference error. A missing model or checkpoint is a blocker;
the adapter never emits synthetic benchmark results. Import and compare the
3,359 frozen utterances and 3,894 known spans in distinct commands and reports.

### Final synthesis

Copy or link completed existing Phase 2 report artifacts to the paths declared
in `configs/phase2/synthesis.toml`, then generate the evidence ledger and Phase
3 priorities. Missing probe output remains `pending`, so synthesis can be rerun.

```bash
uv run --offline --no-sync python -m src.diagnostics.synthesis \
  --config configs/phase2/synthesis.toml \
  --set output_root=experiments/phase2/remaining/full \
  --output experiments/phase2/remaining/full/synthesis
```

Locally verified tests use synthetic audio, mock commands, and mock model
outputs. Real DoReCo membership, checkpoint loading, CUDA execution, external
recognizer inference, performance measurements, and benchmark values require
Bascom integration. No local test establishes those results.

Background music is intentionally absent from the default priority set because
no redistributable local music fixture is assumed. When a suitable provisioned
clip is available, add it without persisting transformed speech:

```bash
uv run --offline --no-sync python -m src.robustness.benchmark \
  --manifest "$DORECO_FROZEN_MANIFEST" --config configs/baseline_cuda.toml \
  --condition background_music=10 --background-audio /absolute/music.wav \
  --output "$PHASE2_OUTPUT_ROOT/robustness-music"
```

Install the locked environment on Bascom with writable caches:

```bash
export UV_CACHE_DIR="$SCRATCH/acousticxeus/uv"
export ACOUSTICXEUS_CACHE_DIR="$SCRATCH/acousticxeus/cache"
uv sync --frozen
```

Do not use the placeholder revision in `configs/phase2/prism.toml`. Record the
immutable dataset commit or Hub revision used to acquire the official PRiSM
export.

```bash
uv run python -m src.datasets.prism --root "$PRISM_ROOT" --dataset doreco \
  --source-revision "$PRISM_REVISION" \
  --output experiments/phase2/official_baseline/doreco.jsonl

uv run python -m src.inference.batch \
  --manifest experiments/phase2/official_baseline/doreco.jsonl \
  --config configs/baseline_cuda.toml \
  --output experiments/phase2/official_baseline/phoneticxeus

uv run python -m src.evaluation.evaluate \
  --predictions experiments/phase2/official_baseline/phoneticxeus/predictions.jsonl \
  --output experiments/phase2/official_baseline/phoneticxeus

uv run python -m src.profiling.benchmark --config configs/baseline.toml \
  --manifest experiments/phase2/official_baseline/doreco.jsonl \
  --output experiments/phase2/profiling/cpu
uv run python -m src.profiling.benchmark --config configs/baseline_cuda.toml \
  --manifest experiments/phase2/official_baseline/doreco.jsonl \
  --output experiments/phase2/profiling/cuda

uv run python -m src.datasets.annotation_audit \
  --manifest manifests/doreco-test.jsonl \
  --output experiments/phase2/annotation_audit/audit.json
uv run python -m src.datasets.annotation_recovery \
  --manifest manifests/doreco-test.jsonl \
  --output experiments/phase2/annotation_audit/doreco-corrected-v1.jsonl --dry-run

uv run python -m src.diagnostics.acoustic_features \
  --manifest experiments/phase2/official_baseline/doreco.jsonl \
  --output experiments/phase2/acoustic_diagnostics

uv run python -m src.representations.extraction \
  --manifest experiments/phase2/official_baseline/doreco.jsonl \
  --config configs/baseline_cuda.toml \
  --output experiments/phase2/representations --smoke-limit 2

uv run python -m src.probes.run --task regression \
  --layer layer4=PATH_TO_ALIGNED_LAYER4.npz \
  --layer layer12=PATH_TO_ALIGNED_LAYER12.npz \
  --output experiments/phase2/probes/f0.json

uv run python -m src.robustness.benchmark \
  --manifest experiments/phase2/official_baseline/doreco.jsonl \
  --config configs/baseline_cuda.toml --limit 2 \
  --condition gain=-6 --condition noise=10 \
  --output experiments/phase2/robustness
```

External wav2ipa and Allosaurus environments export canonical comparison JSONL;
they do not need to share this environment. Every row must contain `utt_id`,
`model`, `prediction_ipa`, `audio_sha256`, clip start/end, duration, reference,
dataset, split, language, recording or speaker identity, normalization protocol,
and metric protocol.

```bash
uv run python -m src.evaluation.import_predictions \
  --manifest experiments/phase2/official_baseline/doreco.jsonl \
  --predictions PATH_TO_EXTERNAL_PREDICTIONS.jsonl --model wav2ipa \
  --prediction-field prediction_ipa --training-exposure unknown \
  --output experiments/phase2/comparison/wav2ipa.jsonl

uv run python -m src.evaluation.comparison \
  --artifact phoneticxeus=PATH --artifact wav2ipa=PATH --artifact allosaurus=PATH \
  --output experiments/phase2/comparison/report.json

uv run python -m src.evaluation.phonetic_errors \
  --predictions experiments/phase2/comparison/phoneticxeus.jsonl \
  --output experiments/phase2/acoustic_diagnostics/phone_errors

uv run python -m src.datasets.inventory_audit \
  --manifest experiments/phase2/official_baseline/doreco.jsonl \
  --phoneticxeus-vocabulary PATH_TO_IPA_VOCAB.json \
  --allosaurus-vocabulary PATH_TO_ALLOSAURUS_PHONE_TXT \
  --predictions experiments/phase2/comparison/phoneticxeus.jsonl \
  --output experiments/phase2/inventory_audit/report.json

uv run python -m src.datasets.provenance_audit \
  --training-catalog PATH_TO_TRAINING_CATALOG.json \
  --evaluation-catalog PATH_TO_EVALUATION_CATALOG.json \
  --output experiments/phase2/provenance_audit/report.json

uv run python -m src.diagnostics.figures \
  --robustness-report experiments/phase2/robustness/robustness.json \
  --output experiments/phase2/robustness/curves
```

Workflow validation and smoke execution:

```bash
uv run python -m src.workflow --config configs/phase2/workflow.toml \
  --set prism_root="$PRISM_ROOT" --set prism_revision="$PRISM_REVISION" --dry-run
uv run python -m src.workflow --config configs/phase2/workflow.toml \
  --set prism_root="$PRISM_ROOT" --set prism_revision="$PRISM_REVISION" \
  --smoke --resume
```

Representation storage is estimated before extraction with `--estimate-only`.
The default six FP32 1024-dimensional layer set is approximately 1.23 MB per
second of audio at a 20 ms stride before compression. Acoustic archives vary
with duration but are usually much smaller. Full GPU inference and probes are
intentionally never started by setup or tests.

## Phase 2B DoReCo partial references

The archived audit inspected all 1,256 null-reference utterances in the internal
4,615-utterance split. It counted 41,978 recognized phone annotations, 2,883
`<unk>` annotations, 2,883 `unknown_marker` warnings, and 1,256
`audited_transcription` warnings. A single unknown interval can make wav2ipa's
CTC target sequence unavailable. The audit counts precede span selection.

Use the original frozen AcousticXEUS JSONL with its original audio paths on the
data host, the matching wav2ipa test model manifest and cache, the original
DoReCo annotation ZIPs containing `_ph.csv`, and the full source recordings
named by their DoReCo recording IDs. Set `AX`, `WAV2IPA`, `FROZEN`,
`WAV2IPA_TEST`, `WAV2IPA_CACHE`, `DORECO_ANNOTATION_DIR`, `DORECO_RECORDINGS`, and
`PARTIAL_ROOT` to absolute paths. `PARTIAL_ROOT` should be a new destination on
writable storage. Put only the required original annotation ZIPs in
`DORECO_ANNOTATION_DIR`. Run these commands in Bash with both projects' locked
environments already installed.

```bash
annotation_args=()
for zip in "$DORECO_ANNOTATION_DIR"/*.zip; do
  annotation_args+=(--source-annotations "$zip")
done

cd "$WAV2IPA"
PYTHONPATH="$WAV2IPA" uv run --offline --no-sync python \
  "$AX/scripts/export_wav2ipa_supervision.py" \
  --frozen-manifest "$FROZEN" --wav2ipa-manifest "$WAV2IPA_TEST" \
  --cache "$WAV2IPA_CACHE" --source-recordings "$DORECO_RECORDINGS" \
  "${annotation_args[@]}" --output "$PARTIAL_ROOT/supervision.jsonl"

cd "$AX"
uv run --offline --no-sync python -m src.datasets.partial_reference \
  --frozen-manifest "$FROZEN" \
  --frozen-sha256 221a4955d207fd761a458b82cb9b6cd830cfbf6aea6a0fd399f463beee5cd875 \
  --supervision-export "$PARTIAL_ROOT/supervision.jsonl" \
  --output "$PARTIAL_ROOT/benchmark" --min-duration 0.2 --min-phones 2 \
  --audio-encoding pcm16
```

The exporter matches the archived entry and frozen clip by ID and SHA-256. It
checks the original annotation bundle checksum, maps each archived phone to one
original tier row, and verifies the clip against the native-rate source slice.
The output retains the archive headers, warning details, raw tier rows, and
sample coordinates. The marker-origin field records either a literal `<unk>`
in the matched source row or a marker introduced before the archived phone tier.
An identity or timing mismatch stops publication with the affected example ID.

`coverage.json` includes the Phase 1 membership counts, unknown interval count
and duration, origin and warning counts, candidate and retained span counts,
known phones and recovered duration, and the same counts by language.
`partial.jsonl` covers the frozen null-reference membership. `spans.jsonl`
contains sample-sliced audio and explicit IPA tokens for each retained span.
`span_lineage.jsonl` links each span to its source recording, parent clip,
annotation bundle, and exact sample bounds. Unknown and nonphone intervals and
untimed gaps split spans. Sample boundaries round inward. The `lossless`
encoding option stores PCM16 when samples are exactly representable and uses
float WAV otherwise. The example uses one shared PCM16 benchmark for the
unmodified Allosaurus WAV reader. It retains native sample rate and channels,
uses nearest rounding where needed, and reports sample quantization per span.
[Allosaurus WAV reader](https://github.com/xinjli/allosaurus/blob/master/allosaurus/audio.py)

### Known-span PER

Run each recognizer on the files in the same `spans.jsonl` with its model-specific
front end. Resolve audio paths relative to that manifest. An external wav2ipa or
Allosaurus adapter should export one JSONL row
per input with `utt_id`, `model`, `audio_sha256` computed from the actual input,
and `prediction_phones` as explicit IPA tokens. Use an empty list for a valid
empty hypothesis. The evaluator reads reference tokens from the benchmark and
checks exact prediction membership and file identities. PhoneticXEUS batch
inference emits the required hash for these manifest records.

```bash
uv run --offline --no-sync python -m src.inference.batch \
  --manifest "$PARTIAL_ROOT/benchmark/spans.jsonl" \
  --config configs/baseline_cuda.toml --output "$PARTIAL_ROOT/phoneticxeus"

for model in phoneticxeus wav2ipa allosaurus; do
  uv run --offline --no-sync python -m src.evaluation.partial_reference \
    --mode spans --manifest "$PARTIAL_ROOT/benchmark/spans.jsonl" \
    --predictions "$PARTIAL_ROOT/$model/predictions.jsonl" \
    --output "$PARTIAL_ROOT/$model/known-span-per.json"
done
```

### Masked full-utterance PER

Use the full parent audio listed in `partial.jsonl` and supply timed hypotheses
from a validated model timing export or an aligner run on the model's hypothesis
alone. Keep hypothesis phones and timing on the frozen clip timeline. Each row
requires the same model, ID and audio identity fields as span scoring, plus
`timestamp_coordinate_system: "frozen_clip_seconds"`, `alignment_method`, and
`prediction_intervals`, a list of `{ "phone": "a", "start_sec": 0.1,
"end_sec": 0.18 }` objects in temporal order. An ordinary untimed transcription
does not supply these inputs.

```bash
uv run --offline --no-sync python -m src.evaluation.partial_reference \
  --mode masked --manifest "$PARTIAL_ROOT/benchmark/partial.jsonl" \
  --predictions "$PARTIAL_ROOT/timed-predictions.jsonl" \
  --boundary-tolerance 0.02 --output "$PARTIAL_ROOT/masked-per.json"
```

Masked PER scores each known run independently. The primary estimate includes
predictions fully contained in a known run. Predictions wholly inside unknown
or unannotated time are unscored. Boundary-crossing predictions are counted
separately and a midpoint assignment sensitivity score shows how attribution
changes the result. Timing accuracy still depends on the aligner. All-unknown
utterances have zero reference denominator and undefined per-utterance PER.
Span filters affect the span benchmark only. Frozen strict PER, known-span PER,
and masked full-utterance PER have distinct audio membership or segmentation.
Compare model scores within the same protocol and manifest hash.

## Acoustic context and CTC deletion diagnostic

Run from AcousticXEUS on the data host. Set `BENCHMARK` to the directory
containing the existing `spans.jsonl`, `span_lineage.jsonl` and `partial.jsonl`.
Set `FROZEN` to the byte-identical Phase 1 test manifest, `PADDING_PILOT` to the
archived membership of the balanced silence-padding pilot, and `CONTEXT_OUT` to
a writable output root. The membership file can be a JSON array of span IDs or
JSONL records with `utt_id` and, when available, `audio_sha256`. Preserve the
original pilot membership when exporting it from the pilot artifacts. The
checkpoint must already be in the configured Hugging Face cache. The run hashes
the loaded checkpoint and checks the frozen artifact digests pinned in the TOML.

```bash
context_args=(
  --config configs/phase2/context_ctc.toml
  --spans "$BENCHMARK/spans.jsonl"
  --lineage "$BENCHMARK/span_lineage.jsonl"
  --frozen-parent "$FROZEN"
  --partial-parent "$BENCHMARK/partial.jsonl"
  --pilot-membership "$PADDING_PILOT"
)

# Verify two pilot targets, their source clips, and lineage without a GPU.
uv run --offline --no-sync python -m src.diagnostics.context_experiment \
  "${context_args[@]}" --cohort pilot --smoke-limit 2 --verify-inputs-only \
  --output "$CONTEXT_OUT/smoke"

# CUDA smoke, using the first two archived pilot members.
uv run --offline --no-sync python -m src.diagnostics.context_experiment \
  "${context_args[@]}" --cohort pilot --smoke-limit 2 --device cuda \
  --output "$CONTEXT_OUT/smoke"

# Full balanced pilot and exploratory recovered-span population.
uv run --offline --no-sync python -m src.diagnostics.context_experiment \
  "${context_args[@]}" --cohort pilot --device cuda --output "$CONTEXT_OUT/pilot"
uv run --offline --no-sync python -m src.diagnostics.context_experiment \
  "${context_args[@]}" --cohort population --device cuda \
  --output "$CONTEXT_OUT/population"
```

Repeat a command with `--resume` to continue the same run. Add
`--original-predictions /path/to/phoneticxeus/predictions.jsonl` to verify the
original condition's audio identity and both transcription strings against the
archived run. Output includes `identity.json`, an incremental `progress.jsonl`,
atomic per-span diagnostic records, `report.json`, and SVG and PNG figures.
The population report labels the exact pilot subset separately. Full-parent
logits are shared by all target spans using identical parent audio. Enable
`archive_all_logits` in a fresh configuration to keep every condition's raw
logits. Four FP32 CTC heads at a 20 ms stride and 428 labels use about 0.34 MB per
input second before compression, summed over unique condition waveforms.

### Conditions and sample geometry

- Compare the original recovered span against matched silence and real context
  requested at 50, 100, 250 and 500 ms on each side. The runner caps both
  members of each pair by the actual available parent samples on each side.
  This can yield an asymmetric pair near an edge. `fixed_silence` is the
  separate historical two-second padding control for spans shorter than two
  seconds. `full_parent` uses the original parent waveform.
- The runner verifies frozen span and parent audio SHA-256s, source identity
  links, exact native-sample boundaries, and annotation timing. It reproduces
  the declared PCM16 rounding and checks the recorded error. The matched
  pair preserves the span's original model-input samples exactly, by resampling
  the target and each context side separately with the baseline conversion.
  Separate resampling may introduce seams. The per-span report measures how
  jointly resampling real context would change the target. Full-parent audio
  is resampled continuously and can differ from the recovered target in
  quantization, edge samples, or resampling phase.
- The pinned frontend applies whole-waveform LayerNorm. The report records
  RMS, peak, mean, variance, and the sample fraction within the configured
  near-zero amplitude threshold. It also estimates post-normalization target
  statistics and reports descriptive associations with paired blank changes.
  At the configured extension size (250 ms by default), `+target_stats`
  feeds the first CNN block using the original target's mean and variance for
  both matched inputs. This diagnostic changes the normalization statistics
  while retaining the loaded frontend, encoder, conditioning and CTC weights.

### CTC scoring and interpretation

The pinned model supplies the blank ID and convolution geometry. The runner
checks the predicted frame count and validates its greedy output against both
upstream transcription strings on the first configured spans. A head hook
captures the intermediate logits at layers 4, 8 and 12 before each conditioning
update, plus the final logits. Timed emissions are contiguous nonblank argmax
runs on frontend frame cells. Frame centers use the convolution's input stride
and receptive field. The cells estimate emission times, while encoder context
can extend beyond that frontend receptive field.

`full_contained` is the primary time-filtered score and the basis of the
figures. A full-context emission counts only if its frame cells fit within the
original target window. `full_midpoint` measures sensitivity to crossings.
`target_frames` crops the same condition's logits by frame center before CTC
collapse, which can retain part of a boundary-crossing run. The `original`
condition supplies target-waveform-only encoding. All scoring uses the
benchmark's reference tokens and existing phone-aware hypothesis tokenization.
Timed hypotheses are derived from logits alone. Reference intervals are used
afterward for scoring and posterior-support diagnostics. A reference phone
with no intersecting frame center or no matching vocabulary token has undefined
posterior support.

The report separates raw decoder emptiness, postprocessing-induced emptiness,
and scored target emptiness. It records emitted phones and errors by language,
duration, first/interior/last target position, and original prediction status.
Phone strata attach an insertion to the following aligned reference phone, or
the last one at the end. Emptiness in phone strata is weighted by reference
phones. Paired effects are left minus right. Error differences are percentage
points, posterior differences are on the unit scale, and uncertainty comes
from paired resampling of source recording fingerprints. An interval requires
at least two recording clusters.

Treat the recovered test benchmark and pilot as exploratory. Preselect any
inference intervention and scoring rule from this work, then validate it on an
independent development partition with a separately fingerprinted manifest and
configuration before claiming generalization.

## End-to-end DoReCo representation probes

Run on the data host with the pinned checkpoint already in the Hugging Face
cache and both repositories' locked environments installed. The workflow needs
an independent prepared wav2ipa training and validation export, the entire
archived frozen test manifest for split protection, and the recovered span
benchmark for held-out scoring. The published summaries in `experiments/`
do not contain these audio and supervision artifacts.

### Export archived supervision

Set `AX` and `WAV2IPA` to the two repository roots. Set `PROBE_PREPARED` to
the independent wav2ipa preparation root, `WAV2IPA_TRAIN` and `WAV2IPA_DEV` to
its native train and validation model-manifest JSONs, and `WAV2IPA_CACHE` to
its archive cache. `WAV2IPA_FROZEN_TEST` and `WAV2IPA_FROZEN_CACHE` are the
historical native test model manifest and cache. Set `DORECO_ANNOTATION_DIR`,
`DORECO_RECORDINGS`, `FROZEN`, and `BENCHMARK` to the original annotation ZIPs,
the source recording directory, the byte-identical Phase 1 JSONL, and the
recovered benchmark directory, respectively. Paths should be absolute.

In Bash, use a fresh writable directory `PROBE_EXPORT` for derived exports.

```bash
mkdir -p "$PROBE_EXPORT"
export PROBE_TRAIN_MANIFEST="$PROBE_EXPORT/train.jsonl"
export PROBE_DEV_MANIFEST="$PROBE_EXPORT/development.jsonl"
export PROBE_TRAIN_SUPERVISION="$PROBE_EXPORT/train-supervision.jsonl"
export PROBE_DEV_SUPERVISION="$PROBE_EXPORT/development-supervision.jsonl"
export PROBE_FROZEN_SUPERVISION="$PROBE_EXPORT/frozen-test-supervision.jsonl"
export FROZEN BENCHMARK

annotation_args=()
for zip in "$DORECO_ANNOTATION_DIR"/*.zip; do
  annotation_args+=(--source-annotations "$zip")
done

cd "$WAV2IPA"
uv run --offline --no-sync python "$AX/scripts/convert_wav2ipa_manifest.py" \
  --prepared-root "$PROBE_PREPARED" --input "$WAV2IPA_TRAIN" \
  --split train --output "$PROBE_TRAIN_MANIFEST"
uv run --offline --no-sync python "$AX/scripts/convert_wav2ipa_manifest.py" \
  --prepared-root "$PROBE_PREPARED" --input "$WAV2IPA_DEV" \
  --split validation --output "$PROBE_DEV_MANIFEST"

export_args=(--include-all --source-recordings "$DORECO_RECORDINGS" "${annotation_args[@]}")
PYTHONPATH="$WAV2IPA" uv run --offline --no-sync python \
  "$AX/scripts/export_wav2ipa_supervision.py" "${export_args[@]}" \
  --split train --frozen-manifest "$PROBE_TRAIN_MANIFEST" \
  --wav2ipa-manifest "$WAV2IPA_TRAIN" --cache "$WAV2IPA_CACHE" \
  --output "$PROBE_TRAIN_SUPERVISION"
PYTHONPATH="$WAV2IPA" uv run --offline --no-sync python \
  "$AX/scripts/export_wav2ipa_supervision.py" "${export_args[@]}" \
  --split validation --frozen-manifest "$PROBE_DEV_MANIFEST" \
  --wav2ipa-manifest "$WAV2IPA_DEV" --cache "$WAV2IPA_CACHE" \
  --output "$PROBE_DEV_SUPERVISION"
PYTHONPATH="$WAV2IPA" uv run --offline --no-sync python \
  "$AX/scripts/export_wav2ipa_supervision.py" "${export_args[@]}" \
  --split test --frozen-manifest "$FROZEN" \
  --wav2ipa-manifest "$WAV2IPA_FROZEN_TEST" --cache "$WAV2IPA_FROZEN_CACHE" \
  --output "$PROBE_FROZEN_SUPERVISION"
```

The corpus recipe takes verified `archive` sources for fitting and evaluation,
`protect` sources for frozen identities, and `recovered` span sources for test
only. Split assignment links reliable speakers, recording IDs, source file
SHA-256s, clip SHA-256s, and decoded native-rate PCM-equivalent clip hashes.
Conflicting explicit assignments fail with example IDs. A source can declare
`speaker_reliable = false` to use verified recording and audio identities when
its speaker tags cannot be trusted. The report counts these cases. An `archive`
source can use `partition = "auto"` for seeded component-level assignment.
The duplicate check covers known source overlap and native PCM-equivalent
clips. It cannot identify every lossy, time-shifted, or relabelled duplicate.

For a language-disjoint experiment, pass `--language-disjoint` and use a
separate corpus recipe and output root. Use `languages = [...]` on the archive
and recovered sources when selecting membership. Train and validation must
each have languages beyond those protected by the complete frozen test set.
The workflow fails if a language or another protected identity would cross
partitions.

### Smoke, pilot, and full runs

Set `PROBE_OUT` to a writable destination on the data host. The CLI estimates
storage before extraction and prints the estimate. To review the estimate
before allocating a GPU job, invoke the first two stages separately.

```bash
cd "$AX"
probe_args=(--config configs/phase2/probes.toml --corpus configs/phase2/probe_corpus.toml)

# Smoke with at most two clips from one recording per partition.
uv run --offline --no-sync python -m src.probes.workflow all "${probe_args[@]}" \
  --device cuda --pilot-recordings 1 --pilot-clips-per-recording 2 \
  --output "$PROBE_OUT/smoke"

# Recording-disjoint pilot with up to five recordings in each partition.
uv run --offline --no-sync python -m src.probes.workflow all "${probe_args[@]}" \
  --device cuda --pilot-recordings 5 --output "$PROBE_OUT/pilot"

# Full CPU preflight, with no checkpoint load.
uv run --offline --no-sync python -m src.probes.workflow build "${probe_args[@]}" \
  --output "$PROBE_OUT/full"
uv run --offline --no-sync python -m src.probes.workflow estimate "${probe_args[@]}" \
  --output "$PROBE_OUT/full"

# Run these separately if CUDA and CPU stages use different allocations.
uv run --offline --no-sync python -m src.probes.workflow extract "${probe_args[@]}" \
  --device cuda --output "$PROBE_OUT/full"
for stage in align fit report; do
  uv run --offline --no-sync python -m src.probes.workflow "$stage" "${probe_args[@]}" \
    --output "$PROBE_OUT/full"
done

# Add either or both sources of phone outcomes. The context directory needs its
# original per-span shards in addition to identity.json.
uv run --offline --no-sync python -m src.probes.workflow report "${probe_args[@]}" \
  --output "$PROBE_OUT/full" --error-alignments "$PHONE_ERRORS/alignments.jsonl" \
  --context-results "$CONTEXT_POPULATION"
```

Run the same command again to resume. Extraction and alignment are sharded by
utterance. Fitting uses memory-mapped matrices and batched linear sufficient
statistics. `storage_estimate.json` estimates extraction bytes from the actual
selected duration and the declared layer dimensions and stride. The earlier
11.58 GB FP32 estimate applies to the recovered test spans, so budget for the
additional train and validation audio, acoustic shards and temporary matrices.
Actual compute time depends on the device, duration, and probe support.

### Scoring and output assumptions

- Frame probes use an acoustic timestamp as an anchor and match each layer on
  its own frame grid. The extractor exposes the shared grid for the pinned
  layers. Alignment also accepts independent per-layer centers, stride,
  receptive field, and validity masks. Each comparison uses the intersection
  of valid layer and label memberships. Pooled probes compute the mean and
  standard deviation within each phone. The coverage report records lost frame
  and phone counts, invalid targets, unsupported IPA, and class support.
- Formants have a broad finite-value target and a stricter reliable-vowel
  target. The reliable target requires a conservative PanPhon vowel label and
  a Praat-derived reliability score of at least 0.50 by default. This is a
  diagnostic heuristic. Missing values remain masked. A boundary positive
  requires adjacent known phones. Frames near unknown or unannotated edges
  carry no negative boundary label.
- Linear probes use a fixed, seeded projection to match input width when
  needed, training-only feature and regression-target standardization, and
  validation selection of ridge regularization. The random and shuffled-label
  controls have matched representation width. The explicit acoustic baseline
  excludes the measured target and its directly related feature family and
  has its own input width. Missing baseline inputs use training column means.
  Paired intervals resample recording fingerprints and compare MAE for
  regression and accuracy for classification. The JSON also reports RMSE,
  R², correlations, macro F1, balanced accuracy, and class-level support.
- `reports/report.json`, `metrics.csv`, `paired_layer_effects.csv`, and
  layer-by-target SVG/PNG heatmaps contain aggregate results. The optional
  phone-error join uses held-out phone indices and verified reference sequences
  to link edits, acoustics, phone probes, and CTC posterior diagnostics. The
  CTC confidence measures are posterior summaries, not calibrated probabilities
  of correctness. Associations are stratified separately by language,
  speaker, phone identity, boundary position and utterance duration. They are
  exploratory and cannot establish causality or guide tuning on frozen test.

## Supervision export performance and resume

The exporter reads the original annotation bundles into a temporary or
persistent SQLite index. Each worker loads and sorts only the rows needed for
its current recording. A worker verifies one recording fingerprint at a time,
opens the recording once for each selected source file, and checks clips in
source-time order. Its read-ahead budget defaults to 8 MiB. Set
`--waveform-cache-mib 0` to measure sequential reads without read-ahead.

### Measured local benchmark

The baseline was commit `30ede1c49b0de7d07d75ed099304bb62b31ec9d2`. The
fixture used 600 clips from 12 FLAC recordings, 48,000 source phone rows,
both archived phone-identity formats, and the actual wav2ipa cache reader.
An initial `cProfile` run spent 26.68 of 31.64 seconds in prepared-manifest
fingerprinting, which ran 601 times. Annotation matching took 1.50 seconds,
cache metadata access 0.54 seconds, and clip verification 0.37 seconds.
The optimized exporter computes the prepared fingerprint once after loading
the manifest and reuses it in every output row.

These are single unprofiled runs on the local arm64 machine. Wall time includes
interpreter startup and final publication. Sampled peak RSS sums live processes
every 25 ms and can count shared pages more than once. Every optimized output
was byte-for-byte identical to the original, including frozen-manifest order.

| Exporter | Workers | Wall time (s) | Examples/s | Peak sampled tree RSS (MiB) | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 1 | 16.29 | 36.83 | 346 | 1.00× |
| Optimized | 1 | 4.62 | 129.91 | 357 | 3.53× |
| Optimized | 2 | 2.60 | 230.76 | 438 | 6.27× |
| Optimized | 4 | 2.86 | 209.94 | 526 | 5.70× |
| Optimized | 8 | 3.10 | 193.29 | 621 | 5.25× |

The 36,931-example Bascom export has a different manifest, recording layout and
storage system. Its throughput and memory use still need to be measured there.
On the local fixture, the two-worker read-ahead check recorded 0.125 and 0.159
summed worker seconds of audio verification at 0 and 8 MiB, respectively. The
clips were contiguous and these single runs do not demonstrate an isolated
read-ahead speedup.

### Reproduce the benchmark

Use the repository roots `AX` and `WAV2IPA` from the probe runbook. The sampler
runs in AcousticXEUS's locked environment and uses `psutil` to inspect the
exporter process tree. The actual export runs in wav2ipa's environment.

```bash
bench=$(mktemp -d)
wav2ipa_python="$WAV2IPA/.venv/bin/python"
cd "$WAV2IPA"
PYTHONPATH="$WAV2IPA" uv run --offline --no-sync python \
  "$AX/scripts/generate_supervision_benchmark.py" "$bench/input"

cd "$AX"
bench_args=(
  --frozen-manifest "$bench/input/frozen.jsonl"
  --wav2ipa-manifest "$bench/input/prepared.json"
  --cache "$bench/input/cache"
  --source-recordings "$bench/input/recordings"
  --source-annotations "$bench/input/source.zip"
  --split train --include-all
)
PYTHONPATH="$WAV2IPA" uv run --offline --no-sync python scripts/measure_supervision_export.py \
  --examples 600 --baseline-ref 30ede1c49b0de7d07d75ed099304bb62b31ec9d2 \
  -- "$wav2ipa_python" @exporter@ "${bench_args[@]}" --output "$bench/original.jsonl"

for workers in 1 2 4 8; do
  PYTHONPATH="$WAV2IPA" uv run --offline --no-sync python scripts/measure_supervision_export.py \
    --examples 600 -- "$wav2ipa_python" "$AX/scripts/export_wav2ipa_supervision.py" \
    "${bench_args[@]}" --workers "$workers" --profile "$bench/profile-$workers.json" \
    --output "$bench/optimized-$workers.jsonl"
  cmp "$bench/original.jsonl" "$bench/optimized-$workers.jsonl" || break
done
```

To benchmark the existing archive without publishing an export, pass the full
input arguments with `--benchmark-limit 600 --workers 2 --profile
"$PROBE_EXPORT/bascom-benchmark.json"`. This samples across recordings and uses
disposable shards. For a comparison against the original, point both commands
at the same separately prepared subset JSONL and leave the native wav2ipa model
manifest unchanged. Keep relative clip paths anchored as in the full input, or
resolve them to absolute paths when you create the subset. Write comparison
outputs inside a scratch directory.

### Full export and resume

Use the training inputs and `annotation_args` defined in the probe runbook.
Keep `supervision_shards` on writable storage that survives compute-job restarts.

```bash
cd "$WAV2IPA"
supervision_shards="$PROBE_EXPORT/train-supervision.shards"
train_export_args=(
  --split train --include-all
  --frozen-manifest "$PROBE_TRAIN_MANIFEST"
  --wav2ipa-manifest "$WAV2IPA_TRAIN"
  --cache "$WAV2IPA_CACHE"
  --source-recordings "$DORECO_RECORDINGS"
  "${annotation_args[@]}"
  --workers 2 --progress-every 60
  --shard-dir "$supervision_shards"
  --output "$PROBE_TRAIN_SUPERVISION"
)
PYTHONPATH="$WAV2IPA" uv run --offline --no-sync python \
  "$AX/scripts/export_wav2ipa_supervision.py" "${train_export_args[@]}" \
  --profile "$PROBE_EXPORT/train-timing.json"

# After interruption, reuse the same input paths and shard directory.
PYTHONPATH="$WAV2IPA" uv run --offline --no-sync python \
  "$AX/scripts/export_wav2ipa_supervision.py" "${train_export_args[@]}" \
  --resume --profile "$PROBE_EXPORT/train-resume-timing.json"
```

Progress is JSON on stderr. Counts advance when a recording shard is committed
or revalidated. The log includes elapsed and rolling throughput, ETA, remaining
examples, recording groups, failures, and cumulative phase times. Summed worker
phase times can exceed wall time. Completed shards retain their export bytes,
offsets, checksum and run identity. On resume, the exporter checks manifests,
annotation bundle hashes, exporter and indexer versions, archived headers, and
actual clip and recording hashes. It rejects a corrupt published shard and
ignores uncommitted staging directories. Worker count, progress cadence and
read-ahead budget can change between attempts. An interrupted older exporter
does not have these shard receipts. The final JSONL is published exclusively
after complete and unique membership has been checked in frozen order.

## Compact representation probing

Compact mode extracts, aligns, pools, and projects one utterance at a time.
It uses the reference alignment code, so mean and standard-deviation pooling
still happen at native representation width before the seeded projection.
Each committed shard holds the projected FP32 features, aligned targets and
acoustic summaries, and a checksum-bound receipt. Full-width representations
and final logits stay in memory for the current clip. Use `--retain-logits`
on a separate compact run if an analysis needs the final arrays. The first
configured clips still undergo exact logits-equivalence verification.

During `fit`, the projected shards are packed into a single temporary
memory-mapped matrix bank on the same filesystem. This preserves contiguous
CPU reads and the reference fitting order. The current invocation removes
its own temporary bank on exit. Probe results and aligned shards persist.
Random inputs are regenerated from the reference packer's per-utterance seed
and shape on each requested batch. Final and intermediate posterior diagnostics
still come from the verified CTC context shards supplied via `--context-results`.

### Smoke and pilot comparison

Run these commands from AcousticXEUS on Bascom. Use the same locked CPU/CUDA
environment for both modes. `PROBE_OUT` is a writable output root.
`PILOT_CORPUS` and `FULL_CORPUS` point to existing validated directories with
`corpus.jsonl`, `annotations.jsonl`, and `corpus_report.json`. Reuse reads those
files in place and verifies their recorded hashes. Choose fresh output roots
separate from the existing runs.

```bash
cd "$AX"
probe_config=configs/phase2/probes.toml
probe_limits=(--max-storage-gib 65 --min-free-gib 10 --progress-every 200)

# Small recording-disjoint smoke cohort. Build it once for both modes.
uv run --offline --no-sync python -m src.probes.workflow build \
  --config "$probe_config" --corpus configs/phase2/probe_corpus.toml \
  --pilot-recordings 1 --pilot-clips-per-recording 2 --output "$PROBE_OUT/smoke-corpus"
uv run --offline --no-sync python -m src.probes.workflow all \
  --config "$probe_config" --reuse-corpus "$PROBE_OUT/smoke-corpus" --device cuda \
  --compact "${probe_limits[@]}" --output "$PROBE_OUT/smoke-compact" --measure

# Fresh reference and compact measurements on the identical saved pilot.
uv run --offline --no-sync python -m src.probes.workflow all \
  --config "$probe_config" --reuse-corpus "$PILOT_CORPUS" --device cuda \
  --output "$PROBE_OUT/pilot-reference-check" --measure
uv run --offline --no-sync python -m src.probes.workflow all \
  --config "$probe_config" --reuse-corpus "$PILOT_CORPUS" --device cuda \
  --compact "${probe_limits[@]}" --output "$PROBE_OUT/pilot-compact" --measure
uv run --offline --no-sync python -m src.probes.equivalence \
  --config "$probe_config" --reference "$PROBE_OUT/pilot-reference-check" \
  --compact "$PROBE_OUT/pilot-compact"
```

For an exact smoke comparison, rerun the reference and comparison commands
with the saved smoke corpus and fresh smoke output names. To compare the error
correlations, supply the same `--error-alignments` and/or `--context-results`
paths to both workflows. The comparator verifies corpus bytes, aligned arrays
and dtypes, frame and phone membership, coverage, random inputs, predictions,
control metrics, paired layer effects, and the final phone-error report. It
requires exact equality and accepts matching missing values. Run both modes
with the same device, library versions, and BLAS threading settings.

`--measure` writes `resources-all.json` with wall time, persistent and peak
observed allocated storage, process-lifetime peak RSS, and CUDA allocator
peaks when the run uses CUDA. Run each command in a fresh process for
comparable RSS and wall time. Storage is sampled at artifact boundaries and
includes the temporary bank before it is removed. Reused inputs and external
read-only caches are outside the run footprint. For a fair extraction timing
comparison, compute acoustics in both runs. Optional `--acoustic-cache` takes
a checksum-bearing `features.index.json` from the current reference extractor
for the same corpus and acoustic configuration.

Local validation used a six-clip CPU pilot fixture with synthetic encoder
outputs and five FP32 layers. Reference and compact predictions and metrics
were exactly equal. Allocated storage was 3.69 MiB and 1.16 MiB, respectively
(68.5% lower); the measured peaks were the same as those final sizes on this
small fixture. The two calls took 1.90 s and 1.59 s. Their process RSS
high-water marks were 369 MiB and 380 MiB in the same test process, with no
CUDA allocation. These values describe the fixture and do not establish the
real pilot's resource use. The saved Bascom summaries are available locally;
the input clips, manifests and checkpoint for replay are on the data host.

### Full run and resume

The five-layer full corpus in the request gives a planning estimate of about
30 GiB durable storage and 57 GiB peak, including the temporary fit bank and
assuming the 3,894 recovered spans make up the test partition. The estimate
uses acoustic frame and known-phone upper bounds. Actual alignment coverage,
compression, and filesystem block allocation determine the final sizes. Use
`estimate` below to calculate the estimate from the saved corpus before any
checkpoint load. `storage_estimate.json` breaks out compact shards, acoustics,
logits, packed matrices, predictions, and temporary storage.

```bash
full_args=(
  --config "$probe_config" --reuse-corpus "$FULL_CORPUS" --compact
  "${probe_limits[@]}" --output "$PROBE_OUT/full-compact"
)
uv run --offline --no-sync python -m src.probes.workflow estimate "${full_args[@]}"
uv run --offline --no-sync python -m src.probes.workflow extract "${full_args[@]}" \
  --device cuda --measure
uv run --offline --no-sync python -m src.probes.workflow fit "${full_args[@]}" --measure
uv run --offline --no-sync python -m src.probes.workflow report "${full_args[@]}" \
  --context-results "$CONTEXT_POPULATION"

# For an interrupted extraction, repeat the extraction with --resume.
uv run --offline --no-sync python -m src.probes.workflow extract "${full_args[@]}" \
  --device cuda --resume --measure
```

In compact mode `extract` also completes alignment. Repeat `fit --resume` to
rebuild the temporary bank if needed and reuse completed probe predictions.
Completed aligned shards are verified and reused without an encoder forward.
On a storage stop, exit code 2 and a JSON message identify the exceeded limit.
The workflow logs completed clips, throughput, allocated storage, projected
final size, and filesystem availability. The budget includes the temporary
matrix bank. A shared filesystem can change between checks, so keep free-space
headroom. An abrupt process kill can leave an unpublished staging directory.
Its bytes count toward the budget, and existing files are left for the operator
to inspect. Resume accepts changed budget and logging flags with the original
corpus and numerical settings.

