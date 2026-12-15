"""Inspect pinned model configuration, vocabulary, and parameter counts."""

from __future__ import annotations

import argparse
import json

from src.config import configure_caches, load_config
from src.models.phoneticxeus import recognizer_from_config


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--config", required=True)
  parser.add_argument("--include-vocabulary", action="store_true")
  args = parser.parse_args()
  config = load_config(args.config)
  configure_caches(config)
  recognizer = recognizer_from_config(config)
  result = recognizer.metadata.to_dict()
  if args.include_vocabulary:
    result["vocabulary"] = list(recognizer.vocabulary)
  print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
  main()
