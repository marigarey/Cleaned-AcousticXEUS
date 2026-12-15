# Phase 3C acoustic conditioning

Phase 3C adds explicit acoustic evidence to the frozen PhoneticXEUS
representations. B1, B2, and B3 select the final layer, layer 12, or their
Phase 3B fusion. The reference is configurable. CTC remains the sequence
objective. Optional articulatory and boundary heads use the Phase 3B
objectives. The models accept audio without transcripts, phone intervals,
language metadata, or known speakers.

## Measurements and reliability

The extractor shares the Phase 2 frame grid, Hann-spectrum calculation,
Praat autocorrelation pitch, Burg formants, and harmonicity. It uses the
same complete-window convention as the existing wav2ipa frontend. The
configured pitch and formant limits set the estimator's search domain.
Within that domain, unusual values are retained when valid. Silence has
valid RMS and digital intensity but no measured F0. An unvoiced frame
and a failed pitch estimate carry different states.

| Group | Measurements |
|---|---|
| Pitch | F0, log F0, median-relative log F0, first and second derivatives, voicing and candidate-strength proxies |
| Formants | F1–F4, bandwidths, log values, first and second derivatives, adjacent ratios and separations |
| Energy | RMS, log RMS, digital dBFS, relative dBFS, derivatives, local standard deviation and range |
| Spectral | Centroid, spread, 85% rolloff, flatness, flux, slope, skewness, kurtosis, and configurable band-energy ratios |
| Harmonicity | Autocorrelation periodicity proxy and Praat HNR |
| Temporal | Zero crossings, positive energy onset, absolute energy changes, spectral-flux change and periodicity change |

Optional log-mel bands are disabled by default. Digital intensity is in dBFS.
Feature vectors have shape `[frames, features]` in the order returned by
`feature_groups`. Centers are in seconds and can retain a native-crop
offset. Raw values use NaN for missing measurements. Feature states are
0 for unavailable or failed, 1 for physically inapplicable, and 2 for
measured. Reliability is a separate value in [0, 1]. It combines local
clipping, periodicity, bandwidth relative to formant frequency, tracking
continuity, and the amount of usable observation support. These values are
heuristics. Praat F0 and LPC estimates can be unreliable on atypical
vocalizations, silence, noise, and rapid transitions.

Alignment uses the measured PhoneticXEUS receptive field and frame centers.
Nearest, mask-aware linear, local Gaussian, and receptive-field pooling are
available. Missing observations break interpolation and pooling support.
The encoder receives normalized values and explicit masks and reliability.
Derivatives use contiguous valid observations. Waveform DSP is chunked
with overlap for estimator context. Output storage grows with the number
of frames, and live frozen-backbone inference still needs enough memory
for the input clip.

Use raw, log, global standard, robust median/IQR, utterance-relative,
or speaker-relative normalization. Global moments and the deterministic
bounded robust reservoir use admitted training frames exclusively. A
speaker-relative experiment uses speaker statistics only when the cohort
artifact carries reliable IDs with sufficient observations per feature.
Otherwise it uses utterance statistics. Arbitrary-audio inference takes
the same fallback. The normalization and ordering are saved in the bundle.

## Models and controls

Each enabled acoustic group has a small projection, with configurable width,
activation, dropout and layer normalization. The feature encoder supports
frame-wise MLP, ordinary or depthwise temporal CNN, and a small causal GRU.
Unavailable groups contribute zero. Continuous gates scale groups by
measurement confidence; learned gates use availability density and
confidence. Reports include gate means on valid frames.

The available fusion equations use neural state \(h\), acoustic state \(a\),
and trainable projection \(P\).

- Concatenation uses \(P([h,a])\).
- Additive conditioning uses \(h+P(a)\).
- Reliability-aware residual conditioning uses \(h+g(h,a,\text{evidence})P(a)\).
- Feature-wise modulation uses \((1+\gamma(a))h+\beta(a)\).

Zero-initialized residual and modulation projections preserve the initial
state. Continuation concatenation initializes its neural block to identity
and its acoustic block to zero. The workflow checks continued logits
against the loaded neural model, which also verifies greedy equivalence.
Pass a matching Phase 3B checkpoint to enter continuation mode, include C0
as the matched continuation control, and optionally use `--freeze-head`
for the IPA prediction head. Scratch and continuation runs use separate
outputs. When using a checkpoint with a different neural width, fusion
kind, or auxiliary schema, specify the matching Phase 3B workflow settings.

C0 is the matched neural-only control. C1–C5 test pitch, formants,
spectral evidence, energy/harmonicity/temporal evidence, and all groups.
C6 uses robust normalization, C7 learned gating, C8 depthwise temporal
encoding, C9 feature-wise modulation, and C10 deterministic waveform
augmentation of the specified acoustic architecture. C10 uses
length-preserving nuisance perturbations on training audio and recomputes
both branches. The same utterance receives the same variant across epochs.
Validation and independent evaluation use the clean waveform.

Additional controls include `C-add`, `C-pm`, `C-acoustic`, `C-zero`,
`C-mask`, `C-reliability`, `C-shuffled`, `C-raw`, and
`C-drop-<group>`. The parameter-matched neural control adds a bottleneck
chosen to approximate C5's parameter budget. The profile reports actual
counts. The shuffled control permutes acoustic observations and their masks
together within an utterance on the original neural time grid. Choose
experiment IDs with repeated `--experiment` flags. Settings can override
individual entries under `[experiments.<id>]`.

## Bascom workflow

Use the project's locked environment in a dedicated checkout if environment
setup is needed. An existing compatible interpreter can run the workflow
directly. The Phase 3C configuration inherits Phase 3B budgets through
`base_workflow`; point it at reviewed settings when intermediate results
are available. Matched optimizer updates are enabled by default. Disabling
that setting permits Phase 3B early stopping with the usual minimum update
budget.

```bash
uv sync --frozen
uv run python -m src.phase3c.workflow --mode smoke --output /scratch/$USER/phase3c-smoke
uv run python -m src.phase3c.workflow --mode diagnostic --synthetic \
  --output /scratch/$USER/phase3c-tone-diagnostic
```

The synthetic diagnostic gives every example the same single neural frame
and encodes its CTC token in the waveform's pitch. It compares training
fit against C0 under an identical update budget. It is an acoustic learning
check. The smoke workflow exercises multi-frame CTC and independent
synthetic evaluation. The existing Phase 3B small-corpus diagnostic remains
available separately.

Provide the Phase 3B cohort run that contains the verified admitted
partitions. Use a sufficiently broad source run for intermediate or full
experiments. Phase 3C samples within that supplied pool. It retains
recording clusters, rechecks training CTC feasibility, and keeps separate
full utterance and span quotas. For a language-held-out experiment, use
the Phase 3B cohort prepared with the same held-out languages. Those
languages may have been represented in backbone pretraining. Phase 3C
reads only the Phase 3B cohort metadata
and processes protected audio only with explicit authorization. A supplied
`--neural-run` attaches existing compatible Phase 3B disk shards read-only.
It checks the checkpoint, vocabulary, dimensions, source audio, crop, and
partition of each reused record.

```bash
export PHASE3B_COHORT_RUN=/scratch/$USER/acousticxeus/phase3b/full-audit
export PHASE3C_OUT=/scratch/$USER/acousticxeus/phase3c/pilot

pilot=(
  --mode pilot --reference B3 --cohort-run "$PHASE3B_COHORT_RUN"
  --output "$PHASE3C_OUT" --device cuda --resume
  --experiment C0 --experiment C1 --experiment C5 --experiment C7
)

# Review cohort readiness, storage, and expected optimizer updates.
uv run python -m src.phase3c.workflow "${pilot[@]}" \
  --stage preflight --stage prepare --stage readiness --stage estimate

# Extract CPU acoustic evidence and fit training normalization.
uv run python -m src.phase3c.workflow "${pilot[@]}" --stage acoustic --stage normalize

# After Phase 3B architecture review, extract/reuse neural features and train.
uv run python -m src.phase3c.workflow "${pilot[@]}" --reviewed

# Resume or repeat independent scoring from saved selection and calibration.
uv run python -m src.phase3c.workflow "${pilot[@]}" --stage evaluate
```

A CPU-only acoustic run can use `--device cpu` and the same preparation,
estimate and acoustic stages. The pinned checkpoint is used to verify the
neural geometry. For a separate CUDA run, specify the same
`--acoustic-cache-dir` in both runs to reuse source- and grid-compatible
acoustics. Acoustic sidecars contain raw and aligned arrays, states,
reliability, metadata, and checksums. They have independent limits and a
streaming fallback. Real-data training requires an explicit `--reviewed`.
Saved selection and calibration remain separate from independent evaluation.
Pass `--phase3a-artifact-dir /path/to/phase3a/full` on each stage if the
exact Phase 3A selection and calibration artifacts live outside the
checkout. The original calibrated A7 artifacts are required for an
A7-based residual reference. Use `--reference B3-R-SPAN` to train on both
known spans and full utterances when that Phase 3B reference is selected.

Enable `robustness.enabled` in a run configuration to rerun both branches
on the Phase 2 perturbations on matched independent development examples.
The robustness report uses uncalibrated greedy decoding for all models.
It includes the transformation's reference policy, PER, PFER,
deletion changes, reliability changes, and degradation relative to C0.
For phonetic-sensitivity transformations such as formant or rate changes,
the original reference may no longer describe the transformed signal.

Evaluation uses normalized, explicit IPA tokens and the existing PanPhon
inventory. When a token has no validated vector, the utterance still
contributes to PER. Its FED and PFER are unavailable. Reports expose the
number of examples and reference phones scored. Paired feature differences
use only examples supported for both models. Confidence intervals resample
recording-linked clusters. Phone-duration strata require verified interval
ordering. Profile reports distinguish cached heads from live inference,
and include encoder and fusion time, checkpoint and cache size, peak
memory, and total parameters. Layer 12 still uses the full frozen backbone.

## Arbitrary audio

```bash
uv run python -m src.phase3c.inference pack --run "$PHASE3C_OUT" \
  --experiment C7 --output "$PHASE3C_OUT/C7.bundle.pt"
uv run python -m src.phase3c.inference transcribe example.wav \
  --bundle "$PHASE3C_OUT/C7.bundle.pt" --device cpu --diagnostics
```

WAV and FLAC use the existing audio loader. Use `--greedy` to override the
saved decoder. Greedy times use CTC runs. Beam times use the highest-scoring
path constrained to the decoded token sequence. They are frame-cell
estimates. The beam backtrace uses memory proportional to frame count times
decoded-token count.

## Local verification

```bash
uv run pytest -q tests/test_phase3.py tests/test_phase3b.py tests/test_phase3c.py
ACOUSTICXEUS_RUN_PHASE3C_CHECKPOINT=1 \
  uv run pytest -q tests/test_phase3c.py -k pinned_frozen
```

The second command requires the pinned PhoneticXEUS files in the local
model cache. It tests waveform inference and frozen-frame alignment on
CPU. Run the pilot and its profile stages on Bascom to measure real-data
recognition and GPU cost after the Phase 3B architecture review.
