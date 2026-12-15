# AcousticXEUS

A language-agnostic phonetic recognition research project
investigating pretrained XEUS representations, acoustic
supervision, and multi-task learning.

## Research Objectives

- Improve language-agnostic phonetic transcription.
- Investigate explicit acoustic and articulatory supervision.
- Evaluate representation fusion and gradient optimization.
- Explore phonetic properties of Minionese through automated
  transcription.

## Repository Organization

The experiments directory contains 21 research snapshots.
Each snapshot preserves its implementation, configurations,
available results, and original Git commit identifier.

## Recommended Reading Order

| Directory | Purpose |
|---|---|
| AcousticXEUS | PhoneticXEUS baseline |
| AcousticXEUS-phase3b | Representation fusion |
| AcousticXEUS-phase3c | Acoustic conditioning |
| AcousticXEUS-phase3d | Acoustic supervision |
| AcousticXEUS-refined | Refined supervision |
| AcousticXEUS-phase4 | Computational efficiency |
| AcousticXEUS-robustness-evaluation | Robustness analysis |
| AcousticXEUS-phase5-consolidated | Consolidated recognition |
| AcousticXEUS-phase6a | Candidate rescoring |
| AcousticXEUS-phase6b | Layer aggregation |
| AcousticXEUS-phase7 | Unified models |
| AcousticXEUS-phase8 | Adaptive loss weighting |
| AcousticXEUS-phase9 | Gradient optimization and fusion |
| AcousticXEUS-shared-inference | Comparative transcription |
| AcousticXEUS-universal-audio | Audio preprocessing |

All directories listed above are located under experiments/.

## Experimental Results

RESULTS_INDEX.txt provides an index of available research
artifacts, including evaluation metrics, phonetic predictions,
statistical comparisons, and figures.

Historical experimental implementations are preserved to
support research transparency and reproducibility.

## Reproducibility

See the individual experiment documentation, configuration
files, dependencies, and execution scripts.

Python 3.11, uv, and PyTorch are used throughout the project.
GPU acceleration is recommended for training.

## Data Availability

Original and processed Minionese audio are excluded from
this distribution.

Derived phonetic transcriptions and analytical results are
retained where appropriate.

External datasets and model checkpoints must be obtained
separately under their original licensing conditions.

Minionese transcription comparisons are exploratory.
Model agreement does not establish transcription accuracy
without validated reference annotations.

## Licensing

Independently authored code and third-party components
remain subject to their respective licenses and notices.

## Compressed Research Artifacts

Large JSON and JSONL result files may be stored using lossless
gzip compression to reduce repository size.

To inspect a compressed artifact:

    gzip -dc path/to/results.json.gz

To restore an uncompressed copy:

    gzip -dk path/to/results.json.gz

Compression preserves the original experimental data.
Some historical evaluation scripts require decompression
before execution.
