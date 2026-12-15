"""Safe adapter for the upstream Kaldi-style evaluation layout."""

from __future__ import annotations

import argparse
from pathlib import Path

import soundfile as sf

from .manifest import ManifestError, ManifestRecord, audio_sha256, write_manifest


def _read_map(path: Path) -> dict[str, str]:
  result: dict[str, str] = {}
  for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
    if not line.strip():
      continue
    parts = line.split(maxsplit=1)
    if len(parts) != 2:
      raise ManifestError(f"{path}:{line_number}: expected '<utt_id> <value>'")
    if parts[0] in result:
      raise ManifestError(f"{path}:{line_number}: duplicate utt_id {parts[0]!r}")
    result[parts[0]] = parts[1].strip()
  return result


def _safe_audio_path(value: str, root: Path) -> Path:
  # Kaldi permits arbitrary shell pipelines ending in '|'. Phase 1 intentionally
  # accepts only direct files and never executes manifest-provided commands.
  if value.endswith("|") or any(char in value for char in "\n\r\0"):
    raise ManifestError(f"Refusing Kaldi audio command: {value!r}")
  if "|" in value or value.startswith(("ark:", "scp:")):
    raise ManifestError(f"Only direct WAV/FLAC paths are supported: {value!r}")
  candidate = Path(value).expanduser()
  if not candidate.is_absolute():
    candidate = root / candidate
  candidate = candidate.resolve()
  if candidate.suffix.lower() not in {".wav", ".flac"} or not candidate.is_file():
    raise ManifestError(f"Invalid direct WAV/FLAC path: {candidate}")
  return candidate


def build_kaldi_manifest(
  *,
  wav_scp: str | Path,
  text: str | Path,
  language: str | Path,
  output: str | Path,
  dataset: str,
  split: str,
  source_revision: str,
  dataset_root: str | Path | None = None,
  limit: int | None = None,
) -> list[ManifestRecord]:
  wav_path, text_path, lang_path = Path(wav_scp), Path(text), Path(language)
  audio_map, refs, languages = (
    _read_map(wav_path),
    _read_map(text_path),
    _read_map(lang_path),
  )
  if set(audio_map) - set(refs):
    raise ManifestError("text file is missing utterances present in wav.scp")
  if set(audio_map) - set(languages):
    raise ManifestError("language file is missing utterances present in wav.scp")
  root = Path(dataset_root) if dataset_root else wav_path.parent
  records: list[ManifestRecord] = []
  # Sorting provides a stable subset. No random or inferred split reconstruction.
  for utt_id in sorted(audio_map)[:limit]:
    audio = _safe_audio_path(audio_map[utt_id], root)
    info = sf.info(audio)
    language_value = languages[utt_id]
    if language_value.startswith("<"):
      language_value = language_value[1:].split("><", 1)[0].rstrip(">")
    records.append(
      ManifestRecord(
        utt_id=utt_id,
        audio_path=str(audio),
        dataset=dataset,
        language=language_value,
        speaker_id=None,
        split=split,
        reference_ipa=refs[utt_id],
        duration_sec=info.frames / info.samplerate,
        reference_type="upstream_text.good",
        source_revision=source_revision,
        annotation_provenance="PhoneticXEUS/IPAPack Kaldi evaluation export",
        original_phone_tokens=refs[utt_id].split(),
        recording_id=utt_id,
        clip_start_sec=0.0,
        clip_end_sec=info.frames / info.samplerate,
        audio_sha256=audio_sha256(audio),
        source_annotation=refs[utt_id],
        annotation_type="phonetic_transcription",
      )
    )
  write_manifest(records, output)
  return records


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--wav-scp", required=True)
  parser.add_argument("--text", required=True)
  parser.add_argument("--language", required=True)
  parser.add_argument("--output", required=True)
  parser.add_argument("--dataset", required=True)
  parser.add_argument("--split", default="test")
  parser.add_argument("--source-revision", required=True)
  parser.add_argument("--dataset-root")
  parser.add_argument("--limit", type=int)
  args = parser.parse_args()
  records = build_kaldi_manifest(**vars(args))
  print(f"Wrote {len(records)} records to {args.output}")


if __name__ == "__main__":
  main()
