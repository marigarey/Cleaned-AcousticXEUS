# Phase 2 experimental protocol

Phase 2 is diagnostic. It does not fine-tune or modify the 574,999,596-parameter
PhoneticXEUS backbone, its self-conditioned CTC path, or its decoder.

## Locked identities

- Model: `changelinglab/PhoneticXeus`
- Hub revision: `3a8d860fa68f8936ceb4196651221215bab9dae4`
- Upstream source revision: `42c114917e669d979252cb9c30eec186135d9d0b`
- Intermediate CTC layers: upstream one-based layers 4, 8, and 12
- Precision: FP32
- Official PRiSM layout: `test_doreco`, `test_voxangeles`, and
  `test_tusom2021`, each with `wav.scp`, `text.good`, and its declared language
  file.

An official result is comparable to a published number only when the dataset
revision and complete manifest fingerprint, checkpoint revision, source audio
identity, clip boundaries, reference transcription, normalization, and metric
aggregation all match. The adapter will not reconstruct an alleged official
split.

The pinned upstream evaluator removes ASCII punctuation and spaces, applies NFD,
maps ASCII `g` to IPA `ɡ`, lets PanPhon segment both strings, uses ordinary phone
edit distance for PER, and PanPhon feature edit distance divided by reference
phone count for PFER. Corpus PER and PFER are reference-phone micro aggregates.
The phone-aware protocol remains a separate AcousticXEUS diagnostic.

## Isolation and uncertainty

Probe normalization is fitted only on training partitions. Speakers must be
disjoint across train, validation, and test. Language-disjoint results are
reported where the data permit them. Unknown acoustic, articulatory, and
training-exposure values remain unknown and are masked rather than imputed.

Paired comparisons resample recordings, falling back to speakers only when
recording identities are unavailable. Full-coverage reports are separate from
the strict membership intersection. Unsupported reference phones remain in
strict PER denominators; feature-metric coverage has a separate denominator.

Robustness transformations store their seed, method, strength, source identity,
and measured acoustic effect. Aggressive rate/formant modifications are
phonetic-sensitivity tests, not automatically reference-preserving tests.

Representation hooks observe the ordinary forward call. Upstream encoder layer
numbers are one-based; the layer hook fires before the outer encoder applies the
CTC-conditioning update. `return_all_hs=True` is deliberately not used because
that upstream branch bypasses intermediate conditioning. A second ordinary
forward must produce bit-identical logits.

## Phase 1 dependencies and known gaps

The frozen Phase 1 result has 4,615 utterances but its predictions and source
manifest are not retained under `experiments/baseline/doreco`; only summary
artifacts are present. Consequently, missing-label classification and metric
regression can validate schemas and the recorded aggregates, but the 1,256
individual unlabelled examples cannot be audited until the exact frozen manifest
is supplied. The Phase 1 wav2ipa-derived 25-language membership must not be
treated as the official 45-language PRiSM DoReCo benchmark.

Training exposure can be reported as confirmed, potential, ruled out, or unknown.
No evaluation dataset is called unseen unless source membership can actually be
established.

