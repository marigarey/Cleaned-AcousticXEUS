import unicodedata

from src.evaluation.ipa import segment_phones, upstream_clean


def test_phone_segmentation_multicodepoint_symbols() -> None:
  assert segment_phones("t͡ʃʰaːn̥") == ["t͡ʃʰ", "aː", "n̥"]
  assert segment_phones("t͡ʃʰ/aː/n̥") == ["t͡ʃʰ", "aː", "n̥"]
  assert segment_phones("t͡ʃʰ aː n̥") == ["t͡ʃʰ", "aː", "n̥"]


def test_upstream_normalization_is_nfd_and_script_g() -> None:
  assert upstream_clean("g, é") == unicodedata.normalize("NFD", "ɡé")
