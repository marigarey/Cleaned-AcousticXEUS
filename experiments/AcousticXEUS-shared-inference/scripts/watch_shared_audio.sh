#!/usr/bin/env bash

set -uo pipefail

cd "$BASE/AcousticXEUS-shared-inference" || exit 1

mkdir -p "$READY" "$OUTPUT"

exec 9>"$READY/.watcher.lock"
flock -n 9 || exit 1

while true; do
    echo "===== $(date) ====="

    uv run --offline --no-sync python - <<'PY'
import os
import json
import time
import hashlib
from pathlib import Path

import soundfile as sf

source = Path(os.environ["PREPROCESSED"])
queue = Path(os.environ["READY"])
state = queue / ".scan_state.json"

previous = json.loads(state.read_text()) if state.exists() else {}
current = {}

CHUNK_SECONDS = 20
added = 0

for path in sorted(source.rglob("processed.wav")):
    try:
        stat = path.stat()
        signature = [stat.st_size, stat.st_mtime_ns]
        current[str(path)] = signature

        if time.time() - stat.st_mtime < 120:
            continue

        if previous.get(str(path)) != signature:
            continue

        key = hashlib.sha256(
            json.dumps([
                str(path.relative_to(source)),
                signature
            ]).encode()
        ).hexdigest()[:24]

        destination = queue / key
        receipt = destination / "complete.json"

        if receipt.exists():
            continue

        temporary = queue / f".{key}.partial"
        temporary.mkdir(exist_ok=True)

        chunks = []

        with sf.SoundFile(path) as audio:
            rate = audio.samplerate
            total = len(audio)
            chunk_frames = int(rate * CHUNK_SECONDS)

            if total <= 0:
                continue

            offset = 0
            index = 0

            while offset < total:
                count = min(chunk_frames, total - offset)
                samples = audio.read(count, dtype="float32")

                if len(samples) != count:
                    raise RuntimeError("Incomplete audio read")

                filename = f"chunk_{index:05d}.wav"

                sf.write(
                    temporary / filename,
                    samples,
                    rate,
                    subtype="FLOAT"
                )

                chunks.append({
                    "file": filename,
                    "start_sec": offset / rate,
                    "end_sec": (offset + len(samples)) / rate
                })

                offset += len(samples)
                index += 1

        after = path.stat()

        if signature != [after.st_size, after.st_mtime_ns]:
            continue

        (temporary / "complete.json").write_text(
            json.dumps({
                "source": str(path),
                "source_signature": signature,
                "sample_rate": rate,
                "chunks": chunks
            }, indent=2)
        )

        temporary.rename(destination)

        added += len(chunks)

        print(
            f"SEGMENTED {path}: {len(chunks)} chunks",
            flush=True
        )

    except (OSError, RuntimeError, ValueError) as exc:
        print(f"SKIPPED {path}: {exc}", flush=True)

temp_state = state.with_suffix(".tmp")
temp_state.write_text(json.dumps(current))
temp_state.replace(state)

print(f"New chunks: {added}", flush=True)
PY

    COUNT=$(find "$READY" -type f \
        -name 'chunk_*.wav' \
        -not -path '*/.*' | wc -l)

    echo "Available chunks: $COUNT"

    if [ "$COUNT" -gt 0 ]; then
        uv run --offline --no-sync python \
            scripts/shared_audio_compare.py \
            --input "$READY" \
            --phase7-run "$PHASE7" \
            --output "$OUTPUT" \
            --cache-dir "$HF_HUB_CACHE" \
            --device "${INFERENCE_DEVICE:-cuda}" \
            --max-seconds 30 \
        || echo "Inference failed; will retry."
    fi

    sleep 120
done
