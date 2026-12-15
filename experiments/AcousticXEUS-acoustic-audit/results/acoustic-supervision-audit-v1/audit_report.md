# Acoustic supervision audit

Historical records: 1200; sampled training frames: 10000.

## Development boundary F1 (20 ms)
- all: 0.5135284373274434 (TP=1395, FP=927, FN=1716)
- minus_energy: 0.49589490968801314 (TP=1359, FP=1011, FN=1752)
- minus_formant: 0.4975499434602337 (TP=1320, FP=875, FN=1791)
- minus_onset: 0.5180340123341431 (TP=1386, FP=854, FN=1725)
- minus_periodicity: 0.5193713450292398 (TP=1421, FP=940, FN=1690)
- minus_spectral: 0.5080174927113703 (TP=1394, FP=983, FN=1717)
- minus_voicing: 0.51780171626803 (TP=1418, FP=948, FN=1693)

Correlations are descriptive, pairwise complete, and frame-weighted; not causal evidence. PCA uses complete cases only. Boundary metrics exclude ambiguous intervals and a 40 ms outer guard. Cue ablations use unchanged thresholds; no development tuning. Short-phone recovery requires both endpoints to be matched. Empty CSVs mean no eligible support. Cache namespace recovered from stored shards, not independently reconstructed from historical source code.
