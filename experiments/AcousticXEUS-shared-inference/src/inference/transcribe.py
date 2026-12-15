"""Transcribe one local WAV/FLAC file with pinned PhoneticXEUS."""

from __future__ import annotations

import argparse
import json
import time

from src.audio import load_audio
from src.config import configure_caches, load_config
from src.models.phoneticxeus import recognizer_from_config


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--audio", required=True)
  parser.add_argument("--config", required=True)
  parser.add_argument("--logits", help="Optional .npy destination for frame logits")
  args = parser.parse_args()
  config = load_config(args.config)
  configure_caches(config)
  audio = load_audio(args.audio, config["model"].get("sampling_rate", 16_000))
  recognizer = recognizer_from_config(config)
  started = time.perf_counter()
  prediction = recognizer.transcribe(audio.samples, audio.sample_rate)
  latency = time.perf_counter() - started
  result = {
    **prediction.to_dict(),
    "audio": {
      "path": audio.path,
      "duration_sec": audio.duration_sec,
      "original_sample_rate": audio.original_sample_rate,
      "original_channels": audio.original_channels,
    },
    "inference_latency_sec": latency,
    "model": recognizer.metadata.to_dict(),
  }
  if args.logits:
    import numpy as np

    logits = recognizer.frame_logits(audio.samples, audio.sample_rate)
    np.save(args.logits, logits, allow_pickle=False)
    result["logits_path"] = args.logits
    result["logits_shape"] = list(logits.shape)
  print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
  main()
