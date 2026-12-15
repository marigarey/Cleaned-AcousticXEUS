# Phonetic evaluation and offline repair

Phase 3B previously called `token_metrics(..., features=False)` in both the
candidate and control evaluators. PER was valid, but this deliberately skipped
PanPhon and made FED/PFER `null`. Evaluation now requests feature scoring,
preserves every token, and reports coverage rather than dropping unsupported
IPA. No published-score reproduction or external benchmark investigation is
part of this change.

## Metric definitions

- PER is `(substitutions + insertions + deletions) / reference phones`.
- FED is PanPhon's feature edit distance for an utterance. A phone-aware
  utterance receives no FED if any reference or prediction token lacks an exact
  PanPhon mapping.
- PFER is `FED / reference phones`. Micro PFER pools FED and reference phones
  only over feature-supported utterances. Macro PFER averages their utterance
  rates. Reports include supported utterance and phone counts and both coverage
  fractions.
- Substitution, insertion, and deletion rates use the complete PER reference
  denominator, including utterances without feature mappings.
- Feature-specific error rates use changed comparable substitutions, deletions
  with a defined reference value, and insertions with a defined predicted value,
  divided by defined reference values. Undefined dimensions and unsupported
  phones remain explicit.

Unicode is NFD-normalized; ASCII `g` becomes IPA `ɡ`. Combining marks and
modifier letters attach to their base, tie bars join affricates, and explicit
slash/space boundaries are authoritative. Unsupported clicks, uncommon symbols,
or other tokens are reported verbatim and never approximated or removed.

## Offline reevaluation

Recompute Phase 1/3A prediction JSONL or a full Phase 3B/3C `evaluate.json`
without loading a model:

```bash
uv run python -m src.evaluation.reevaluate \
  --predictions /path/to/predictions.jsonl \
  --output /scratch/$USER/acousticxeus/reevaluated/B2
```

The output directory must not exist. It contains `metrics.json`, `summary.csv`,
`comparison.md`, and one scored JSONL per discovered model. Pass repeated
`--experiment B2 --experiment B3` arguments to select groups; omit them to
score every compatible group in the artifact. A run directory is accepted and
resolves its full `evaluate.json` or `predictions.jsonl`. Published
`evaluate_summary.json` files omit
per-utterance tokens, so FED/PFER cannot be recovered from those summaries;
use the original full evaluation artifact or prediction rows.

Compare any two greedy or calibrated row artifacts on identical membership:

```bash
uv run python -m src.evaluation.paired \
  --left reevaluated/B2/rows/B2.jsonl --left-name B2 \
  --right reevaluated/B3/rows/B3.jsonl --right-name B3 \
  --bootstrap-repetitions 2000 --seed 0 \
  --output comparisons/B2-vs-B3.json
```

The command refuses membership or reference-identity mismatches. PER and
substitution/insertion/deletion rates use the
complete matched cohort. PFER uses only examples supported in both systems and
reports that count separately; FED is compared over that same mutual-support
set. Bootstrap units are independent recordings,
falling back to recorded clusters or speakers when necessary. Results include
absolute and relative error reduction and warn below 20 clusters. Add
`--cohort known_span` or `--cohort full_utterance` when a matched artifact
contains both. The same command supports B2/B3, B3/B5, B5/B1-PM, B5/B6,
B6/B7, B3/B3-R-SPAN, every requested C-series comparison, and
calibrated/greedy comparisons by changing the two row artifacts.

## Partial manual references

Annotation JSONL records require `utt_id`, `duration_sec`, and `intervals`.
Known intervals contain `phone`, `reference_tokens`, or `reference_ipa`.
Intervals with `kind = "unknown"`, `"uncertain"`, or `"unscored"` are excluded.
Optional fields include `audio_path`, `audio_sha256`, `recording_id`,
`speaker_id`, `language`, and `annotation_confidence`. Prediction JSONL uses the
same `utt_id` and a `prediction_intervals` array of `phone`, `start_sec`, and
`end_sec`.

```bash
uv run python -m src.evaluation.annotated \
  --annotations manual/annotations.jsonl \
  --predictions transcriptions/predictions.jsonl \
  --output evaluation/manual-known-spans.json
```

Only predictions wholly contained in a known interval are scored. Unknown
regions and boundary-crossing phones are diagnostics, never deletions, silence,
or incorrect phones. This supports nonlexical and atypical vocalizations without
orthographic transcripts.

## Bascom verification

```bash
cd "$ACOUSTICXEUS_ROOT"
UV_CACHE_DIR="$SCRATCH/.cache/uv" uv sync --frozen
uv run pytest -q tests/test_metrics.py tests/test_phonetic_evaluation.py \
  tests/test_phase2_evaluation.py tests/test_partial_reference.py
uv run pytest -q tests/test_phase3b.py tests/test_phase3b_eligibility.py
uv run ruff check src/evaluation src/phase3b tests/test_phonetic_evaluation.py
```

Real completed runs should be reevaluated into new directories. Historical
results are never overwritten, and protected evaluation data must not be used
for calibration, architecture selection, or threshold choice.

Use these exact commands for the four Phase 3B development runs once their full
`evaluate.json` artifacts are present (the published summary-only copies are
intentionally insufficient):

```bash
export ACOUSTICXEUS_ROOT=/path/to/AcousticXEUS
export PHASE3B_OUT=/path/to/scratch/phase3b
export REEVAL_ROOT=/path/to/scratch/phonetic-reevaluation
cd "$ACOUSTICXEUS_ROOT"
UV_CACHE_DIR="$SCRATCH/.cache/uv" uv sync --frozen

uv run --offline --no-sync python -m src.evaluation.reevaluate \
  --predictions "$PHASE3B_OUT/pilot-v3" \
  --output "$REEVAL_ROOT/pilot-v3"
uv run --offline --no-sync python -m src.evaluation.reevaluate \
  --predictions "$PHASE3B_OUT/intermediate-v3" \
  --output "$REEVAL_ROOT/intermediate-v3"
uv run --offline --no-sync python -m src.evaluation.reevaluate \
  --predictions "$PHASE3B_OUT/frontend-pilot" \
  --output "$REEVAL_ROOT/frontend-pilot"
uv run --offline --no-sync python -m src.evaluation.reevaluate \
  --predictions "$PHASE3B_OUT/frontend-intermediate" \
  --output "$REEVAL_ROOT/frontend-intermediate"
```
