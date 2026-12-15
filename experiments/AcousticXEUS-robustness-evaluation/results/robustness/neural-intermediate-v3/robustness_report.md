# AcousticXEUS standalone robustness evaluation

- Mode: **intermediate** (development data; not protected final testing)
- Cohort fingerprint: `0c821ba73ead30cddcb556c7232e042924c01ca0da64085cb04bf7aa9f3c1772`
- Examples / independent recording clusters: 500 / 17
- Languages: {"evn": 27, "fnb": 28, "gow": 28, "kke": 48, "ngk": 38, "ptv": 28, "svs": 27, "tci": 138, "x-sadu1234": 111, "x-tsim1256": 27}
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
