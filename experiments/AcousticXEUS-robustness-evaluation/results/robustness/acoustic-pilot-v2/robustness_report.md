# AcousticXEUS standalone robustness evaluation

- Mode: **pilot** (development data; not protected final testing)
- Cohort fingerprint: `ac3f5db24cb04a0d439885dd72eca3de771ae4e494be8f6c9db8f40007ca788a`
- Examples / independent recording clusters: 50 / 14
- Languages: {"evn": 2, "fnb": 3, "gow": 3, "kke": 9, "ngk": 9, "ptv": 3, "svs": 2, "tci": 10, "x-sadu1234": 7, "x-tsim1256": 2}
- Models: C0, C5, C7, C-shuffled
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
