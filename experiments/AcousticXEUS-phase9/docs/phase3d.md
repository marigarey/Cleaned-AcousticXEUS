# Phase 3D — acoustic auxiliary supervision

Phase 3D tests whether acoustic measurements help phone recognition when they are
used only as training targets. It preserves the frozen PhoneticXEUS backbone and
the Phase 3B neural adapter. No acoustic measurements enter the adapter, IPA head,
articulatory heads, or retained boundary head at inference time.

## Objectives

The training objective is

`CTC + λart Lart + λboundary Lboundary + λacoustic Lacoustic + λdistill Ldistill`.

CTC remains primary. Reconstruction uses reliability-weighted Huber loss. Invalid,
unavailable, physically inapplicable, padded, and non-finite targets are masked
before arithmetic. Every feature is normalized by its reliability support, then
features are averaged within a group and supported groups are averaged so that a
wide feature group cannot dominate merely because it has more columns.

The acoustic boundary teacher combines spectral flux, energy change, periodicity
change, formant motion, voicing transitions, and onset evidence on the original
high-resolution acoustic grid. Its outputs are transition candidates, not verified
phone boundaries. Threshold calibration accepts training/development data only.
Verified annotations always take precedence; pseudo-labels fill only otherwise
unsupported, reliable regions. The supervised and distillation losses remain
separate in logs.

## Experiments

| ID | Configuration |
|---|---|
| D0 | Matched neural-only baseline |
| D1–D4 | Individual acoustic reconstruction groups |
| D5 | All reconstruction groups |
| D6 | Annotated boundaries |
| D7 | Acoustic boundary distillation |
| D8 | Combined boundaries |
| D9 | Reconstruction and combined boundaries |
| D10 | Reconstruction, boundaries, and articulatory supervision |
| D-shuffled | Deterministically shuffled acoustic targets |
| D-pm | Parameter-matched neural-only control |

Run a synthetic smoke workflow with:

```bash
.venv/bin/python -m src.phase3d.workflow --synthetic --mode smoke \
  --output experiments/phase3d-smoke --experiment D0 --experiment D5
```

Real runs must point to reviewed Phase 3B cohort artifacts. Neural and acoustic
caches may be attached read-only only after source audio, crop, checkpoint, frame
grid, feature schema, normalization, and partition membership identities match.
Phase 3D writes only beneath its configured output directory.

## Deployment

`src.phase3d.inference.pack` can omit all acoustic reconstruction parameters.
Bundle metadata declares `requires_external_acoustic_extraction = false`.
IPA, articulatory, and retained boundary logits are bit-identical before and after
removing the reconstruction heads. Arbitrary-audio inference needs only a waveform,
the frozen neural checkpoint, and the Phase 3D neural model.

## Profiling a completed pilot

Run from the repository checkout on the host holding the full pilot run and
the pinned PhoneticXEUS backbone cache.

```bash
.venv/bin/python -m src.phase3d.post_training \
  --run /mnt/data1/guest/mari/acousticxeus/phase3d/pilot-reconstruction-v2 \
  --output /mnt/data1/guest/mari/acousticxeus/phase3d/pilot-reconstruction-v2-profile \
  --config configs/phase3d/workflow.toml --mode pilot --device cuda
```

Use the exact config recorded in the run's `preflight.json` if the pilot used a
custom config. Use `--device cpu` to measure CPU deployment, with a distinct
output directory. For a relocated external neural cache, pass its run directory
with `--neural-run`.

The command validates historical artifact checksums and cross-checks each selected
checkpoint against the training and recognition artifacts. It records the current
checkpoint digests in the new `profile.json`. Historical receipts did not capture
those checkpoint digests. The command treats the source run as read-only and writes
`profile.json`, `synthesis.json`, and `phase3d_report.md` in the new directory.

Cached timing covers the adapter and retained heads. Live timing starts from the
resampled waveform and includes the frozen backbone and greedy decoding. Both
paths use the stripped deployment model. Synthetic runs supply cached-head timing.
The CPU RSS field is a cumulative process peak. CUDA allocated and reserved peaks
are sampled separately for the cached and live measurements. Robustness, when
enabled in a regular Phase 3D workflow, applies waveform perturbations to the same
stripped deployment path on development audio.

This phase does not add compositional decoding, cosine or contrastive objectives,
open-inventory recognition, or student-backbone compression.
