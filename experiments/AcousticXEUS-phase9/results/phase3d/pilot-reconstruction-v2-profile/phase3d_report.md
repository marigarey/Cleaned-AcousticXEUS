# Phase 3D acoustic auxiliary supervision

Recognition scores use the saved development evaluation.

| Experiment | Micro PER (%) | PFER (%) | Trainable parameters | Deployment parameters | Cached RTF | Live RTF |
|---|---:|---:|---:|---:|---:|---:|
| B0 | 51.05 | — | — | — | — | — |
| D-pm | 41.63 | — | 782282 | 782282 | 0.4100 | 0.1518 |
| D-shuffled | 41.77 | — | 782056 | 766636 | 0.0002 | 0.0058 |
| D0 | 41.74 | — | 766636 | 766636 | 0.0002 | 0.0058 |
| D5 | 41.80 | — | 782056 | 766636 | 0.0002 | 0.0058 |

Timing, memory, checkpoint sizes, and equivalence checks are in `profile.json`.
