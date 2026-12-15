"""Adapter for the official PRiSM phone-recognition evaluation exports.

The adapter never reconstructs membership. It consumes the exact Kaldi files
declared by the pinned PhoneticXEUS/PRiSM configuration and fingerprints both
the source index files and the resulting manifest.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from src.artifacts import atomic_write_json
from src.config import file_sha256
from src.datasets.kaldi import build_kaldi_manifest

PINNED_UPSTREAM_REVISION = "42c114917e669d979252cb9c30eec186135d9d0b"
PRISM_DATASETS = {
  "doreco": ("test_doreco", "text.lang", "changelinglab/doreco-pr"),
  "voxangeles": ("test_voxangeles", "text", "changelinglab/voxangeles-pr"),
  "tusom2021": ("test_tusom2021", "text", "changelinglab/tusom2021-pr"),
}


@dataclass(frozen=True)
class PrismIdentity:
  dataset: str
  source_repository: str
  source_revision: str
  upstream_code_revision: str
  wav_scp_sha256: str
  text_good_sha256: str
  language_sha256: str
  utterances: int
  manifest_sha256: str


def build_prism_manifest(
  root: str | Path,
  output: str | Path,
  *,
  dataset: str,
  source_revision: str,
  expected_membership_sha256: str | None = None,
  limit: int | None = None,
) -> PrismIdentity:
  if dataset not in PRISM_DATASETS:
    raise ValueError(
      f"Unsupported PRiSM dataset {dataset!r}; choose {sorted(PRISM_DATASETS)}"
    )
  if not source_revision or source_revision.lower() in {"main", "latest", "unknown"}:
    raise ValueError("PRiSM source_revision must be an immutable dataset revision")
  directory, language_name, repository = PRISM_DATASETS[dataset]
  dataset_root = Path(root) / directory
  wav_scp = dataset_root / "wav.scp"
  text = dataset_root / "text.good"
  language = dataset_root / language_name
  for path in (wav_scp, text, language):
    if not path.is_file():
      raise FileNotFoundError(f"Official PRiSM export is missing {path}")
  records = build_kaldi_manifest(
    wav_scp=wav_scp,
    text=text,
    language=language,
    output=output,
    dataset=dataset,
    split="test",
    source_revision=source_revision,
    dataset_root=dataset_root,
    limit=limit,
  )
  manifest_hash = file_sha256(output)
  if (
    expected_membership_sha256 is not None
    and manifest_hash != expected_membership_sha256
  ):
    Path(output).unlink(missing_ok=True)
    raise ValueError(
      "PRiSM membership fingerprint mismatch: "
      f"expected {expected_membership_sha256}, generated {manifest_hash}"
    )
  identity = PrismIdentity(
    dataset=dataset,
    source_repository=repository,
    source_revision=source_revision,
    upstream_code_revision=PINNED_UPSTREAM_REVISION,
    wav_scp_sha256=file_sha256(wav_scp),
    text_good_sha256=file_sha256(text),
    language_sha256=file_sha256(language),
    utterances=len(records),
    manifest_sha256=manifest_hash,
  )
  atomic_write_json(Path(output).with_suffix(".identity.json"), asdict(identity))
  return identity


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--root", required=True, help="Root containing test_<dataset>")
  parser.add_argument("--dataset", required=True, choices=sorted(PRISM_DATASETS))
  parser.add_argument("--source-revision", required=True)
  parser.add_argument("--output", required=True)
  parser.add_argument("--expected-membership-sha256")
  parser.add_argument("--limit", type=int)
  args = parser.parse_args()
  identity = build_prism_manifest(
    args.root,
    args.output,
    dataset=args.dataset,
    source_revision=args.source_revision,
    expected_membership_sha256=args.expected_membership_sha256,
    limit=args.limit,
  )
  print(json.dumps(asdict(identity), indent=2, sort_keys=True))


if __name__ == "__main__":
  main()
