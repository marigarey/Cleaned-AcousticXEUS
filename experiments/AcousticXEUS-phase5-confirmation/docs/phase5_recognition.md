# Phase 5 recognition screen (replacement)

Run from repository root using the existing environment and the exact historical
configuration. Use `--baseline auto` to select the best calibrated local trained
checkpoint in the supplied run; this does not compare unrelated historical runs.
Historical greedy/calibrated error counts must reproduce before any head training.
Training/development are read-only; protected records are not opened. Development
is split by connected recording and reliable-speaker groups; historical results
already used this development cohort, so neither subset is an untouched test set.
Reliable speaker overlap across original training/development fails closed.

The script writes historical/decoder-only results, pruned beam oracle PER, timed
phone ranks, confusion counts, target coverage and independent reference-segment
classification probes (layer, acoustic, combined, shuffled, feature groups,
absolute vs utterance-normalized and trajectory controls). The multilayer probe
learns from concatenated layer inputs, not a learned scalar layer mixture. Probe
metrics use training-supported phone classes and report excluded coverage.
The reference boundaries are diagnostic only, never an input to CTC recognition.

Residual heads optimize CTC directly; the final-layer neural-only, combined,
shuffled and acoustic-only arms have identical parameter counts. All use identical
admitted utterances, order, fixed epochs and optimizer; other layer dimensions
may differ. Greedy, historical calibration and small matched decoder-only grid
are scored. Grid selection uses calibration components only. Learning curves use
that subset too. PER is primary; the repository's token_metrics(features=True)
computes FED/PFER where supported, with coverage and common-support paired
comparisons. Oracle candidates are scored for PER only. Cached-input correction
latency is not complete audio-to-IPA latency. Extraction time includes cache I/O.

Use `--resume` with identical arguments and unchanged code/commit. Derived shards
have SHA256 receipts and CTC heads have atomic epoch checkpoints and completed-arm
reports. Probe stage restarts if interrupted. Local shards duplicate the neural
arrays for simplicity and require disk capacity; no new backbone extraction is
performed. `--screen-report /path/to/decision.json --seed 3002 --split-seed 3001`
repeats screen-passing arms plus matched final-layer controls in a fresh output.
Repeat with seed 3003 for confirmation; same development split is not independent
test validation. A negative or unsupported probe is explicitly reported.

Use `python -m scripts.phase5_recover_metrics --run RUN --output NEW_DIR` to
recompute metrics from saved token rows with no model inference. Do not commit
local shards, optimizer/model checkpoints or per-utterance rows unless separately
approved. Publish only compact summary JSONs. A complete marker means the screen
finished, not that the model improved or that all metrics have full coverage.
