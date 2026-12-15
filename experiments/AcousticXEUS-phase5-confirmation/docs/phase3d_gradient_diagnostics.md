# Phase 3D shared-adapter gradient diagnostics

Opt in for a **new** Phase 3D run with the following settings in the effective
`[training]` table (or a mode-specific override):

```toml
gradient_diagnostics = true
gradient_diagnostics_interval = 5
gradient_diagnostics_max_batches = 16
```

The original Phase 3D configuration and historical run must stay unchanged.
Create a new configuration copy in the same directory to preserve relative
`base_workflow` paths. Keep the original cohort, cache identities, seed, model
IDs, loss weights, epochs, and optimizer schedule for a matched diagnostic run.
Use a new output directory; do not resume historical checkpoints under a changed
workflow fingerprint. The diagnostics are disabled by default and only affect
Phase 3D when enabled. Existing Phase 3B gradient logging is unchanged.

The sampler uses zero-based epoch microbatch indices 0, interval, 2*interval,
... up to the cap. No extra forward pass, optimizer step, gradient clipping,
loss modification, or random sample is introduced. Each task's raw loss gradient
is measured on trainable `fusion.*` and `capacity.*` parameters using
`torch.autograd.grad(..., retain_graph=True, allow_unused=True)`, before gradient
accumulation scaling or clipping. Task-specific heads are excluded. The weighted
norm is the raw norm multiplied by the actual nonnegative objective coefficient.
These are microbatch diagnostics, not accumulated optimizer-update gradients.

The per-epoch `task_gradient_diagnostics` object in `training_metrics.jsonl`
contains the samples, task target/reliability support, raw/weighted norms,
weighted auxiliary-to-CTC ratios, pairwise cosine summaries, and the fraction of
valid cosines below zero. Missing support, disabled losses, disconnected gradients,
and zero gradients are distinguished; undefined ratios and cosines are null.
Samples are included in epoch-progress checkpoints for same-implementation resume.
The legacy Phase 3D `task_gradient_norms` field is a first-sample weighted norm
view of the shared adapter (not the old all-trainable-parameter scope).

Compare D5, D-shuffled and D0 at the same sampled microbatch positions and seeds.
D-pm is an optional capacity control. Examine early, middle and late epochs.
A small ratio suggests low effective auxiliary weight; negative cosine indicates
local conflict, but near-zero or positive cosine cannot by itself establish
redundancy or a causal improvement in recognition. Do not tune on protected data.

Local tests:

```bash
uv run --offline --no-sync pytest -q tests/test_phase3d_gradient_diagnostics.py
```

Run a fresh synthetic smoke workflow with diagnostics enabled before using real
cached data. Verify optimizer steps, selected cohort identities, nonempty sample
counts, and finite measured quantities. Do not publish raw prediction rows.
