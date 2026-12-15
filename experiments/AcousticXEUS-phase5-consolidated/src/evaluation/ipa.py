"""IPA normalization, explicit phone segmentation, and symbol reporting."""

from __future__ import annotations

import string
import unicodedata

TIE_BARS = {"\u0361", "\u035c"}
PREFIX_MARKS = {"ˈ", "ˌ"}


def upstream_clean(text: str) -> str:
  """Exactly reproduce PhoneticXEUS's September-2026 evaluator cleanup."""
  text = text.replace(" ", "").translate(str.maketrans("", "", string.punctuation))
  return unicodedata.normalize("NFD", text).replace("g", "ɡ").strip()


def phone_aware_normalize(text: str) -> str:
  """NFD-normalize IPA and standardize ASCII g without discarding symbols."""
  return unicodedata.normalize("NFD", text.strip()).replace("g", "ɡ")


def segment_phones(text: str) -> list[str]:
  """Segment IPA using explicit delimiters plus IPA attachment rules.

  Slash- or whitespace-delimited sequences are authoritative. Otherwise,
  combining diacritics, length/aspiration/modifier letters attach to the
  preceding base; tie bars bind the following base into the same affricate.
  Primary/secondary stress marks attach to the following phone.
  """
  normalized = phone_aware_normalize(text)
  if "/" in normalized:
    return [part.strip() for part in normalized.split("/") if part.strip()]
  if any(char.isspace() for char in normalized):
    return [part for part in normalized.split() if part]

  phones: list[str] = []
  prefix = ""
  bind_next = False
  for char in normalized:
    if char in PREFIX_MARKS:
      prefix += char
      continue
    category = unicodedata.category(char)
    if char in TIE_BARS:
      if not phones:
        prefix += char
      else:
        phones[-1] += char
        bind_next = True
    elif category.startswith("M") or category in {"Lm", "Sk"}:
      if phones:
        phones[-1] += char
      else:
        prefix += char
    elif category.startswith(("L", "S")):
      if bind_next and phones:
        phones[-1] += char
        bind_next = False
      else:
        phones.append(prefix + char)
        prefix = ""
    elif not char.isspace():
      # Preserve rather than silently discard an unsupported character.
      if phones:
        phones[-1] += char
      else:
        prefix += char
  if prefix:
    phones.append(prefix)
  return phones


def panphon_segmentation(text: str) -> list[str]:
  import panphon

  return list(panphon.FeatureTable().ipa_segs(upstream_clean(text)))


def unsupported_phones(tokens: list[str]) -> list[str]:
  import panphon

  table = panphon.FeatureTable()
  return sorted({token for token in tokens if table.ipa_segs(token) != [token]})
