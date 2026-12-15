# AcousticXEUS standalone robustness evaluation

- Mode: **pilot** (development data; not protected final testing)
- Cohort fingerprint: `a8341683bf6bc31f4008fac06c8d8c93c52afeebcde181e0cdfd784d01832eca`
- Examples / independent recording clusters: 50 / 16
- Languages: {"evn": 3, "fnb": 3, "gow": 2, "kke": 9, "ngk": 9, "ptv": 2, "svs": 3, "tci": 8, "x-sadu1234": 8, "x-tsim1256": 3}
- Models: B0, B1, B2, B3, B3-R-SPAN
- Phonetic-sensitivity transformations are reference-conditioned sensitivity results, not invariance claims.
- Absolute perturbed performance and degradation are both included in `robustness_summary.csv`.

## Warnings

- Fewer than 20 independent clusters; confidence intervals may be unstable.
- Results from different cohort fingerprints must not be directly ranked.

## Figures

- `figures/per_degradation.png`
- `figures/pfer_degradation.png`
- `figures/deletion_rate_degradation.png`
- `figures/paired_robustness_effects.png`
- `figures/absolute_perturbed_performance.png`
- `figures/full_utterance_vs_known_span.png`
- `figures/articulatory_error_breakdown.png`

## Artifact policy

The report, summary CSV, paired comparisons, and figures are publication-safe summaries. Metrics with recording strata, paths, waveform caches, deployment bundles, scored rows, and raw predictions require local handling.
