import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.datasets import validate_manifest
from src.datasets.doreco import main as doreco_main
from src.datasets.kaldi import build_kaldi_manifest
from src.datasets.manifest import ManifestError, load_manifest


def _audio(path: Path) -> None:
  sf.write(path, np.zeros(160, dtype=np.float32), 16_000)


def test_manifest_validation_and_duplicates(tmp_path: Path) -> None:
  audio = tmp_path / "a.wav"
  _audio(audio)
  record = {
    "utt_id": "u1",
    "audio_path": str(audio),
    "dataset": "toy",
    "language": "eng",
    "speaker_id": None,
    "split": "test",
    "reference_ipa": "tɛst",
    "duration_sec": 0.01,
  }
  manifest = tmp_path / "manifest.jsonl"
  manifest.write_text(json.dumps(record) + "\n" + json.dumps(record) + "\n")
  with pytest.raises(ManifestError, match="Duplicate"):
    load_manifest(manifest)


def test_kaldi_adapter_rejects_shell_commands(tmp_path: Path) -> None:
  (tmp_path / "wav.scp").write_text("u1 sox a.wav -t wav - |\n")
  (tmp_path / "text.good").write_text("u1 t ɛ s t\n")
  (tmp_path / "text.lang").write_text("u1 <eng>\n")
  with pytest.raises(ManifestError, match="Refusing"):
    build_kaldi_manifest(
      wav_scp=tmp_path / "wav.scp",
      text=tmp_path / "text.good",
      language=tmp_path / "text.lang",
      output=tmp_path / "out.jsonl",
      dataset="toy",
      split="test",
      source_revision="abc",
      dataset_root=tmp_path,
    )


def test_doreco_cli_writes_a_valid_test_manifest(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  root = tmp_path / "test_doreco"
  root.mkdir()
  _audio(root / "a.wav")
  _audio(root / "b.wav")
  (root / "wav.scp").write_text("u2 b.wav\nu1 a.wav\n", encoding="utf-8")
  (root / "text.good").write_text("u2 a\nu1 t ɛ s t\n", encoding="utf-8")
  (root / "text.lang").write_text("u2 <eng>\nu1 <eng>\n", encoding="utf-8")
  output = tmp_path / "manifests" / "doreco.jsonl"
  monkeypatch.setattr(
    sys,
    "argv",
    [
      "doreco",
      "--root",
      str(root),
      "--output",
      str(output),
      "--source-revision",
      "fixture-revision",
    ],
  )
  doreco_main()

  assert validate_manifest(output, allowed_splits=iter(["test"])) == 2
  records = load_manifest(output)
  assert [record.utt_id for record in records] == ["u1", "u2"]
  assert records[0].dataset == "doreco"
  assert records[0].source_revision == "fixture-revision"
  assert records[0].original_phone_tokens == ["t", "ɛ", "s", "t"]
