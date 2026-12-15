"""DoReCo adapter for the actual upstream PhoneticXEUS evaluation export.

Upstream evaluates an IPAPack-prepared directory named ``test_doreco`` with
``wav.scp``, ``text.good``, and ``text.lang``. This adapter deliberately does
not invent a test split from the public DoReCo archive; users must provide that
official/prepared export and its revision.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .kaldi import build_kaldi_manifest


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--root", required=True)
  parser.add_argument("--output", required=True)
  parser.add_argument("--source-revision", required=True)
  parser.add_argument("--limit", type=int)
  args = parser.parse_args()
  root = Path(args.root)
  records = build_kaldi_manifest(
    wav_scp=root / "wav.scp",
    text=root / "text.good",
    language=root / "text.lang",
    output=args.output,
    dataset="doreco",
    split="test",
    source_revision=args.source_revision,
    dataset_root=root,
    limit=args.limit,
  )
  print(f"Wrote {len(records)} DoReCo test records to {args.output}")


if __name__ == "__main__":
  main()
