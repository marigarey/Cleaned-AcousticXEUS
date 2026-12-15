import pytest

from src.evaluation.metrics import aggregate, edit_counts, utterance_metrics


def test_manually_verified_edit_counts() -> None:
  counts = edit_counts(["a", "b", "c"], ["a", "x", "c", "d"])
  assert (counts.substitutions, counts.insertions, counts.deletions) == (1, 1, 0)


def test_phone_aware_affricate_is_one_phone() -> None:
  result = utterance_metrics("t͡ʃʰ aː", "t͡ʃ aː", "phone_aware")
  assert result["reference_phone_count"] == 2
  assert result["substitutions"] == 1
  assert result["per"] == pytest.approx(50.0)


def test_micro_and_macro_are_distinct() -> None:
  short = utterance_metrics("a", "", "phone_aware")
  long = utterance_metrics("a a a", "a a a", "phone_aware")
  result = aggregate([short, long])
  assert result["micro"]["per"] == pytest.approx(25.0)
  assert result["macro"]["per"] == pytest.approx(50.0)


def test_upstream_protocol_known_per() -> None:
  result = utterance_metrics("b iː ð", "b̥ i ð", "upstream_compatible")
  assert result["reference_phone_count"] == 3
  # PanPhon's upstream ipa_segs collapses b̥ to b in this version; only i/iː
  # remains an exact-phone mismatch. This locks the actual upstream behavior.
  assert result["per"] == pytest.approx(100 / 3)
