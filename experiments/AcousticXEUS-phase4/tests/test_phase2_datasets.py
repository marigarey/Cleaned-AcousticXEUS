import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.config import file_sha256
from src.datasets.annotation_audit import classify_missing
from src.datasets.annotation_recovery import recover_manifest, recover_record
from src.datasets.manifest import ManifestRecord
from src.datasets.prism import build_prism_manifest
from src.evaluation.ipa import segment_phones


def _record(**changes) -> ManifestRecord:
  values = dict(
    utt_id="u",
    audio_path="missing.wav",
    dataset="doreco",
    language="eng",
    speaker_id="s",
    split="test",
    reference_ipa=None,
    duration_sec=1.0,
  )
  values.update(changes)
  return ManifestRecord(**values)


def test_official_prism_adapter_and_membership_fingerprint(tmp_path: Path) -> None:
  root = tmp_path / "test_doreco"
  root.mkdir()
  sf.write(root / "u.wav", np.zeros(160, dtype=np.float32), 16_000)
  (root / "wav.scp").write_text("u u.wav\n", encoding="utf-8")
  (root / "text.good").write_text("u t ɛ s t\n", encoding="utf-8")
  (root / "text.lang").write_text("u <eng>\n", encoding="utf-8")
  output = tmp_path / "official.jsonl"
  identity = build_prism_manifest(
    tmp_path, output, dataset="doreco", source_revision="abc123"
  )
  assert identity.utterances == 1
  assert identity.manifest_sha256 == file_sha256(output)
  row = json.loads(output.read_text())
  assert row["audio_sha256"]
  assert row["source_annotation"] == "t ɛ s t"
  with pytest.raises(ValueError, match="fingerprint mismatch"):
    build_prism_manifest(
      tmp_path,
      tmp_path / "bad.jsonl",
      dataset="doreco",
      source_revision="abc123",
      expected_membership_sha256="0" * 64,
    )


def test_missing_annotation_classification_is_evidence_based() -> None:
  assert classify_missing(_record())[0] == "missing_source_annotation"
  category, evidence = classify_missing(_record(source_annotation="ʡ"))
  assert category == "unsupported_ipa_symbol"
  assert evidence == ["ʡ"]
  assert (
    classify_missing(_record(source_annotation="a", annotation_type="translation"))[0]
    == "nonphonetic_annotation"
  )


def test_recovery_preserves_unsupported_ipa_and_provenance(tmp_path: Path) -> None:
  record = recover_record(_record(source_annotation="ʡ g"))
  assert record.reference_ipa == "ʡ ɡ"
  assert segment_phones(record.reference_ipa) == ["ʡ", "ɡ"]
  assert record.recovery_rule == "source_annotation_exact+unicode_nfd_ascii_g"
  assert "AcousticXEUS recovery" in record.annotation_provenance

  source = tmp_path / "frozen.jsonl"
  source.write_text(json.dumps(_record(source_annotation="a").to_dict()) + "\n")
  before = file_sha256(source)
  output = tmp_path / "corrected.jsonl"
  summary = recover_manifest(source, output)
  assert file_sha256(source) == before
  assert summary["source_manifest_sha256"] == before
  assert summary["corrected_manifest_sha256"] == file_sha256(output)
