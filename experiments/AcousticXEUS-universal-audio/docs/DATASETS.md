# Evaluation dataset provenance

AcousticXEUS does not redistribute evaluation audio or annotations.

The upstream PhoneticXEUS source revision
`42c114917e669d979252cb9c30eec186135d9d0b` configures out-of-domain evaluation
through IPAPack-prepared directories. DoReCo specifically is named
`test_doreco` and contains `wav.scp`, `text.good`, and `text.lang`; the upstream
dataset loader labels these records `split = "test"`.

Obtain DoReCo from <https://doreco.huma-num.fr/> and follow each deposit's
access and license terms. Obtain or reproduce the exact PhoneticXEUS/IPAPack
evaluation export from the upstream authors. Record its immutable revision in
every generated manifest. An original DoReCo archive alone is not enough to
claim reproduction of the paper's evaluation split, and this project will not
infer that split.

The generic Kaldi adapter supports direct `.wav` and `.flac` paths. It refuses
shell pipelines, `ark:`/`scp:` specifiers, and missing files. `--limit` takes the
first N sorted utterance IDs, providing a repeatable smoke subset without
changing membership of the supplied split.
