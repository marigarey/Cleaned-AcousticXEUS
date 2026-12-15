"""Verify and export archived DoReCo supervision in the wav2ipa environment."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import signal
import sqlite3
import sys
from collections import Counter, OrderedDict, defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import soundfile as sf

if __package__:
  from . import wav2ipa_supervision_index as source
  from .wav2ipa_supervision_index import (
    index_source_tiers,
    match_source_phones,
    verify_clip,
  )
else:
  import wav2ipa_supervision_index as source
  from wav2ipa_supervision_index import (
    index_source_tiers,
    match_source_phones,
    verify_clip,
  )

__all__ = ["export", "index_source_tiers", "match_source_phones", "verify_clip"]

PHASES = (
  "annotation_lookup",
  "hashing",
  "audio_verification",
  "metadata_access",
  "serialization",
)


def key(value: str) -> str:
  return hashlib.sha256(value.encode()).hexdigest()


@contextmanager
def measured(timings: Counter, phase: str):
  start = perf_counter()
  try:
    yield
  finally:
    timings[phase] += perf_counter() - start


def _json(path: Path, data: dict, *, exclusive: bool = False) -> None:
  with TemporaryDirectory(dir=path.parent) as temporary:
    pending = Path(temporary) / "receipt"
    with pending.open("w", encoding="utf-8") as stream:
      json.dump(data, stream, ensure_ascii=False, sort_keys=True)
      stream.write("\n")
      stream.flush()
      os.fsync(stream.fileno())
    if exclusive:
      path.hardlink_to(pending)
    else:
      pending.replace(path)


@dataclass(frozen=True)
class Example:
  position: int
  utt_id: str
  clip: Path
  clip_sha: str
  metadata: dict
  supervision: dict
  annotation_sha: str

  @property
  def segment(self) -> dict:
    return self.metadata["provenance"]["segment"]


@dataclass(frozen=True)
class Recording:
  name: str
  candidates: tuple[Path, ...]
  examples: list[Example]


@dataclass(frozen=True)
class WorkerConfig:
  cache: Path
  root: Path
  frozen_sha: str
  prepared_sha: str
  identity: str
  resume: bool
  window_bytes: int


def _prepare(args, timings: Counter) -> tuple[dict, dict, list[Recording], list[str]]:
  from src.datasets.model_manifest import load_model_manifest
  from src.preprocessing import cache as wav2ipa_cache

  # Relative clip paths are anchored at the supplied manifest's directory.
  frozen_path = Path(args.frozen_manifest).expanduser().absolute()
  prepared = Path(args.wav2ipa_manifest).resolve()
  cache = Path(args.cache).resolve()
  with measured(timings, "hashing"):
    immutable = {path: source.file_identity(path) for path in (frozen_path, prepared)}
    frozen_sha, prepared_file_sha = (source.digest(path) for path in immutable)
    archives = {
      path: (source.file_identity(path), source.digest(path))
      for path in dict.fromkeys(
        Path(name).resolve() for name in args.source_annotations
      )
    }
    if len(archives) != len(args.source_annotations) or len(
      {v[1] for v in archives.values()}
    ) != len(archives):
      raise ValueError("Duplicate source annotation archives")
  frozen = []
  seen = set()
  with measured(timings, "metadata_access"):
    with frozen_path.open(encoding="utf-8") as stream:
      for line in stream:
        if not line.strip():
          continue
        row = json.loads(line)
        if row["utt_id"] in seen:
          raise ValueError("Duplicate frozen utterance ID")
        seen.add(row["utt_id"])
        if args.include_all or row["reference_ipa"] is None:
          frozen.append(row)
    manifest = load_model_manifest(prepared)
    if manifest.split != args.split or not seen:
      raise ValueError(f"Expected nonempty prepared {args.split} manifests")
    if not frozen:
      raise ValueError("Frozen manifest has no references selected for export")
    entries = {entry.example_id: entry for entry in manifest.entries}
    # wav2ipa's property serializes the entire model manifest. Do this once.
    prepared_sha = manifest.fingerprint
    if any(
      source.file_identity(path) != signature for path, signature in immutable.items()
    ):
      raise ValueError("A frozen manifest changed during verification")
  originals = defaultdict(list)
  if args.benchmark_limit is not None:
    # Pick from multiple recordings when possible while retaining the original
    # relative output order. The full prepared manifest stays in the measured path.
    by_recording = defaultdict(deque)
    for position, row in enumerate(frozen):
      entry = entries.get(row["utt_id"])
      if entry is None:
        raise ValueError(f"No prepared example: {row['utt_id']}")
      name = entry.metadata["provenance"]["segment"]["parent_recording_id"]
      by_recording[name].append(position)
    queue = deque(by_recording.values())
    selected = []
    while queue and len(selected) < args.benchmark_limit:
      group = queue.popleft()
      selected.append(group.popleft())
      if group:
        queue.append(group)
    frozen = [frozen[i] for i in sorted(selected)]
  ids = []
  available_archives = {value[1] for value in archives.values()}
  for position, row in enumerate(frozen):
    utt_id = row["utt_id"]
    entry = entries.get(utt_id)
    if entry is None:
      raise ValueError(f"No prepared example: {utt_id}")
    meta = entry.metadata
    parent = meta["provenance"]["segment"]["parent_recording_id"]
    name = parent.removeprefix("doreco:")
    if (
      parent == name
      or (meta["dataset_id"], row["dataset"], row["split"])
      != ("doreco", "doreco", args.split)
      or row["reference_ipa"]
      != (" ".join(meta["reference_tokens"]) if meta["reference_tokens"] else None)
      or entry.supervision is None
    ):
      raise ValueError(f"{utt_id}: inconsistent frozen DoReCo identity")
    archive_sha = meta["dataset_provenance"].get("annotation_sha256")
    if archive_sha is None and len(str(meta["dataset_version"])) == 64:
      archive_sha = meta["dataset_version"]
    if archive_sha is None:
      raise ValueError(f"{utt_id}: no frozen original annotation archive fingerprint")
    if archive_sha not in available_archives:
      raise ValueError(
        f"{utt_id}: missing original annotation ZIP with SHA-256 {archive_sha}"
      )
    ids.append(utt_id)
    originals[name].append(
      Example(
        position,
        utt_id,
        frozen_path.parent / Path(row["audio_path"]).expanduser(),
        entry.source_fingerprint,
        meta,
        entry.supervision.to_dict(),
        archive_sha,
      )
    )
  records = defaultdict(list)
  recording_root = Path(args.source_recordings).resolve()
  if not recording_root.is_dir():
    raise ValueError(f"Missing source recording directory: {recording_root}")
  with measured(timings, "metadata_access"):
    for path in recording_root.rglob("*"):
      if (
        path.suffix.lower() in {".wav", ".flac"}
        and path.stem in originals
        and path.is_file()
      ):
        records[path.stem].append(path)
  groups = [
    Recording(name, tuple(sorted(records[name])), examples)
    for name, examples in originals.items()
  ]
  with measured(timings, "hashing"):
    identity = {
      "schema": "wav2ipa-supervision-export-shards-v1",
      "exporter_sha256": source.digest(Path(__file__)),
      "indexer_sha256": source.digest(Path(source.__file__)),
      "wav2ipa_cache_reader_sha256": source.digest(Path(wav2ipa_cache.__file__)),
      "frozen_manifest_sha256": frozen_sha,
      "prepared_manifest_sha256": prepared_file_sha,
      "wav2ipa_manifest_fingerprint": prepared_sha,
      "source_archive_sha256": sorted(available_archives),
      "cache": str(cache),
      "source_recordings": str(recording_root),
      "split": args.split,
      "include_all": args.include_all,
      "benchmark_limit": args.benchmark_limit,
      "membership_sha256": key(json.dumps(ids)),
      "python": list(sys.version_info[:2]),
      "numpy": np.__version__,
      "soundfile": sf.__version__,
      "libsndfile": sf.__libsndfile_version__,
    }
  return identity, archives, groups, ids


def _annotation_database(root: Path, archives, groups, timings: Counter) -> Path:
  database = root / "annotations.sqlite"
  receipt = root / "annotations.json"
  _verify_sources_unchanged(archives)
  if receipt.exists():
    with measured(timings, "hashing"):
      if not database.is_file() or json.loads(receipt.read_text())[
        "sha256"
      ] != source.digest(database):
        raise ValueError("Corrupted annotation index in the shard directory")
    return database
  with TemporaryDirectory(dir=root) as temporary:
    pending = Path(temporary) / "annotations.sqlite"
    with measured(timings, "annotation_lookup"):
      source.write_index(
        pending,
        {path: sha for path, (_, sha) in archives.items()},
        {group.name for group in groups},
      )
    _verify_sources_unchanged(archives)
    with measured(timings, "hashing"):
      checksum = source.digest(pending)
    pending.replace(database)
    _json(receipt, {"sha256": checksum})
  return database


def _resolve_recordings(group: Recording, timings: Counter) -> tuple[dict, dict]:
  with measured(timings, "hashing"):
    signatures = {
      path: (source.file_identity(path), source.digest(path))
      for path in group.candidates
    }
  by_sha = defaultdict(list)
  for path, (_, sha) in signatures.items():
    by_sha[sha].append(path)
  assigned = {}
  for example in group.examples:
    expected = example.metadata["provenance"].get("source_recording_sha256")
    choices = by_sha[expected] if expected else group.candidates
    if len(choices) != 1:
      raise ValueError(
        f"{example.utt_id}: missing, changed or ambiguous source recording"
      )
    assigned[example.utt_id] = choices[0]
  return assigned, signatures


def _read_target(cache, ref_cls, example: Example, timings: Counter) -> dict:
  with measured(timings, "metadata_access"):
    target = cache.read_metadata(ref_cls(**example.supervision))
  if (target["example_id"], target["recording_id"]) != (
    example.utt_id,
    example.metadata["recording_id"],
  ):
    raise ValueError("Archived supervision identity mismatch")
  with measured(timings, "hashing"):
    if source.digest(example.clip) != example.clip_sha:
      raise ValueError("Frozen clip bytes differ from the prepared fingerprint")
  return target


def _row(
  example: Example,
  target: dict,
  audio: source.RecordingAudio,
  recording_sha: str,
  tier: source.SourcePhoneIndex,
  config: WorkerConfig,
  timings: Counter,
) -> dict:
  with measured(timings, "audio_verification"):
    rate, first, last, recording_frames = source.verify_open_clip(
      example.clip, audio, example.segment
    )
  frames = last - first
  if any(
    abs(length - frames / rate) > 1e-8
    for length in (
      example.metadata["duration_seconds"],
      target["source_duration_seconds"],
    )
  ):
    raise ValueError("Archived durations differ from the frozen clip")
  with measured(timings, "annotation_lookup"):
    evidence = match_source_phones(
      example.metadata, target, tier, first / rate, frames, rate
    )
  return {
    "schema": "wav2ipa-doreco-supervision-v1",
    "frozen_manifest_sha256": config.frozen_sha,
    "wav2ipa_manifest_fingerprint": config.prepared_sha,
    "utt_id": example.utt_id,
    "audio_sha256": example.clip_sha,
    "recording_id": example.segment["parent_recording_id"],
    "source_recording_sha256": recording_sha,
    "source_start_sample": first,
    "source_end_sample": last,
    "source_recording_frames": recording_frames,
    "sample_rate": rate,
    "timestamp_coordinate_system": "frozen_clip_seconds",
    "source_annotation_sha256": example.annotation_sha,
    "source_phone_rows": evidence,
    "speaker_id": example.metadata.get("speaker_id"),
    "language": example.metadata.get("language") or "unknown",
    "supervision_ref": example.supervision,
    "supervision": target,
  }


def _resume_shard(
  directory: Path,
  group: Recording,
  config: WorkerConfig,
  assigned: dict,
  signatures: dict,
  cache,
  ref_cls,
  timings: Counter,
) -> list:
  meta = directory / "receipt.json"
  data = directory / "rows.jsonl"
  if not meta.is_file() or not data.is_file():
    raise ValueError(f"{group.name}: incomplete published recording shard: {directory}")
  receipt = json.loads(meta.read_text())
  if (receipt["identity"], receipt["recording"]) != (config.identity, group.name):
    raise ValueError(f"{group.name}: recording shard run identity mismatch")
  with measured(timings, "hashing"):
    if receipt["sha256"] != source.digest(data):
      raise ValueError(f"{group.name}: corrupted recording shard: {directory}")
  examples = {example.position: example for example in group.examples}
  locations = receipt["locations"]
  if (
    len(locations) != len(examples) or {row[0] for row in locations} != examples.keys()
  ):
    raise ValueError(f"{group.name}: recording shard membership mismatch")
  with data.open("rb") as handle:
    for position, offset in locations:
      example = examples[position]
      try:
        target = _read_target(cache, ref_cls, example, timings)
        handle.seek(offset)
        with measured(timings, "serialization"):
          row = json.loads(handle.readline())
        if (
          row["utt_id"],
          row["audio_sha256"],
          row["source_recording_sha256"],
          row["source_annotation_sha256"],
          row["supervision_ref"],
          row["supervision"],
        ) != (
          example.utt_id,
          example.clip_sha,
          signatures[assigned[example.utt_id]][1],
          example.annotation_sha,
          example.supervision,
          target,
        ):
          raise ValueError("Reused shard disagrees with verified inputs")
      except (KeyError, TypeError, ValueError, OSError) as exc:
        raise ValueError(f"{example.utt_id}: {exc}") from exc
  return locations


_WORKER = None


def _init_worker(configuration: WorkerConfig, database: Path, stop) -> None:
  from src.preprocessing.cache import ArtifactCache, ArtifactRef

  global _WORKER
  signal.signal(signal.SIGINT, signal.SIG_IGN)
  _WORKER = (
    configuration,
    ArtifactCache(configuration.cache, policy="readonly"),
    ArtifactRef,
    sqlite3.connect(database.as_uri() + "?mode=ro", uri=True),
    stop,
  )


def _process_recording(group: Recording) -> tuple[str, list, dict, bool]:
  config, cache, ref_cls, db, stop = _WORKER
  timings = Counter()
  directory = config.root / key(group.name)
  assigned, signatures = _resolve_recordings(group, timings)
  reused = directory.exists()
  if reused:
    if not config.resume:
      raise ValueError(f"Recording shard already exists: {directory}")
    locations = _resume_shard(
      directory, group, config, assigned, signatures, cache, ref_cls, timings
    )
  else:
    indexes = {}
    locations = []
    checksum = hashlib.sha256()
    ordered = sorted(
      group.examples,
      key=lambda example: (
        str(assigned[example.utt_id]),
        example.segment["start_seconds"],
        example.position,
      ),
    )
    with TemporaryDirectory(prefix=".pending-", dir=config.root) as tmp:
      staged = Path(tmp) / "recording"
      staged.mkdir()
      with (staged / "rows.jsonl").open("wb") as stream, ExitStack() as audio_stack:
        current_recording = None
        for example in ordered:
          if stop.is_set():
            raise RuntimeError("Recording export cancelled")
          try:
            path = assigned[example.utt_id]
            if current_recording != path:
              with measured(timings, "audio_verification"):
                audio_stack.close()
                audio = source.RecordingAudio(
                  audio_stack.enter_context(sf.SoundFile(path)), config.window_bytes
                )
                current_recording = path
            target = _read_target(cache, ref_cls, example, timings)
            if example.annotation_sha not in indexes:
              with measured(timings, "annotation_lookup"):
                tier = source.read_index(db, example.annotation_sha, group.name)
              if not tier.size:
                raise ValueError("Missing recording in the original annotation ZIP")
              indexes[example.annotation_sha] = tier
            row = _row(
              example,
              target,
              audio,
              signatures[path][1],
              indexes[example.annotation_sha],
              config,
              timings,
            )
            with measured(timings, "serialization"):
              packed = (json.dumps(row, ensure_ascii=False) + "\n").encode()
              locations.append((example.position, stream.tell()))
              stream.write(packed)
              checksum.update(packed)
          except Exception as exc:
            raise ValueError(f"{example.utt_id}: {exc}") from exc
        with measured(timings, "serialization"):
          stream.flush()
          os.fsync(stream.fileno())
      _verify_sources_unchanged(signatures)
      _json(
        staged / "receipt.json",
        {
          "identity": config.identity,
          "recording": group.name,
          "sha256": checksum.hexdigest(),
          "locations": locations,
        },
      )
      staged.rename(directory)
  _verify_sources_unchanged(signatures)
  return group.name, locations, dict(timings), reused


def _verify_sources_unchanged(signatures: dict) -> None:
  for path, (identity, _) in signatures.items():
    if source.file_identity(path) != identity:
      raise ValueError(f"Source input changed during verification: {path}")


def _merge(
  output: Path,
  root: Path,
  locations: dict,
  ids: list[str],
  timings: Counter,
  *,
  publish: bool,
) -> None:
  if locations.keys() != set(range(len(ids))):
    raise ValueError("Cannot publish an incomplete or nonunique export")
  for group in {value[0] for value in locations.values()}:
    directory = root / key(group)
    receipt = json.loads((directory / "receipt.json").read_text())
    with measured(timings, "hashing"):
      if receipt["sha256"] != source.digest(directory / "rows.jsonl"):
        raise ValueError(f"Recording shard changed before final publication: {group}")
  with measured(timings, "serialization"), TemporaryDirectory(dir=output.parent) as tmp:
    staged = Path(tmp) / "supervision.jsonl"
    handles = OrderedDict()
    try:
      with staged.open("wb") as stream:
        for position, utt_id in enumerate(ids):
          group, offset = locations[position]
          handle = handles.pop(group, None)
          if handle is None:
            if len(handles) >= 32:
              handles.popitem(last=False)[1].close()
            handle = (root / key(group) / "rows.jsonl").open("rb")
          handles[group] = handle
          handle.seek(offset)
          line = handle.readline()
          if not line.endswith(b"\n") or json.loads(line)["utt_id"] != utt_id:
            raise ValueError(
              f"Recording shard membership or ordering mismatch: {utt_id}"
            )
          stream.write(line)
        stream.flush()
        os.fsync(stream.fileno())
    finally:
      for handle in handles.values():
        handle.close()
    if publish:
      output.hardlink_to(staged)


class Progress:
  def __init__(self, started: float, total: int, groups: int, timings: Counter):
    self.started, self.total, self.groups = started, total, groups
    self.timings = timings
    self.completed = self.group_count = self.reused = self.failed = 0
    self.recent = deque([(started, 0)])

  def snapshot(self, event: str) -> dict:
    now = perf_counter()
    while len(self.recent) > 1 and self.recent[1][0] <= now - 60:
      self.recent.popleft()
    oldest, previously = self.recent[0]
    duration = now - self.started
    average = self.completed / duration if duration > 0 else 0
    rolling = (self.completed - previously) / (now - oldest) if now > oldest else 0
    remaining = self.total - self.completed
    throughput = rolling or average
    result = {
      "event": event,
      "completed_examples": self.completed,
      "remaining_examples": remaining,
      "percent_completed": 100 * self.completed / self.total,
      "examples_per_sec": average,
      "rolling_examples_per_sec": rolling,
      "rolling_window_sec": 60,
      "eta_sec": remaining / throughput if throughput else None,
      "completed_recording_groups": self.group_count,
      "total_recording_groups": self.groups,
      "failed_examples": self.failed,
      "resumed_examples": self.reused,
      "elapsed_sec": duration,
      "phase_seconds": {phase: self.timings[phase] for phase in PHASES},
    }
    self.recent.append((now, self.completed))
    return result

  def emit(self, event: str) -> dict:
    result = self.snapshot(event)
    print(json.dumps(result), file=sys.stderr, flush=True)
    return result


def _run_groups(
  groups: list[Recording],
  config: WorkerConfig,
  database: Path,
  workers: int,
  interval: float,
  progress: Progress,
) -> dict:
  locations = {}
  pending = iter(groups)
  active = set()
  deadline = perf_counter() + interval
  # Spawn keeps SQLite connections and libsndfile handles worker-local.
  context = mp.get_context("spawn")
  capacity = min(workers, len(groups))
  stop = context.Event()
  pool = ProcessPoolExecutor(
    max_workers=capacity,
    mp_context=context,
    initializer=_init_worker,
    initargs=(config, database, stop),
  )
  try:
    for _ in range(capacity):
      active.add(pool.submit(_process_recording, next(pending)))
    while active:
      done, active = wait(
        active, timeout=max(0, deadline - perf_counter()), return_when=FIRST_COMPLETED
      )
      for job in done:
        name, rows, timings, resumed = job.result()
        for position, offset in rows:
          if position in locations:
            raise ValueError(f"Duplicate completed example position: {position}")
          locations[position] = name, offset
        progress.completed += len(rows)
        progress.group_count += 1
        progress.reused += len(rows) if resumed else 0
        progress.timings.update(timings)
        group = next(pending, None)
        if group is not None:
          active.add(pool.submit(_process_recording, group))
      if perf_counter() >= deadline:
        progress.emit("progress")
        deadline = perf_counter() + interval
  finally:
    stop.set()
    pool.shutdown(cancel_futures=True)
  return locations


def _execute(args, output: Path, root: Path, *, benchmark: bool) -> dict:
  started = perf_counter()
  timings = Counter()
  identity, archives, groups, ids = _prepare(args, timings)
  root.mkdir(parents=True, exist_ok=True)
  with (root / ".lock").open("a") as lock:
    flock(lock, LOCK_EX | LOCK_NB)
    identity_path = root / "identity.json"
    if identity_path.exists():
      if not args.resume or json.loads(identity_path.read_text()) != identity:
        raise ValueError(
          "Resume requires matching manifests, archives, configuration and code"
        )
    elif any(path.name != ".lock" for path in root.iterdir()):
      raise ValueError("Use a fresh shard directory")
    else:
      _json(identity_path, identity)
    group_root = root / "recordings"
    group_root.mkdir(exist_ok=True)
    progress = Progress(started, len(ids), len(groups), timings)
    progress.emit("indexing")
    database = _annotation_database(root, archives, groups, timings)
    config = WorkerConfig(
      Path(identity["cache"]),
      group_root,
      identity["frozen_manifest_sha256"],
      identity["wav2ipa_manifest_fingerprint"],
      key(json.dumps(identity, sort_keys=True)),
      args.resume,
      int(args.waveform_cache_mib * 2**20),
    )
    try:
      locations = _run_groups(
        groups, config, database, args.workers, args.progress_every, progress
      )
      _verify_sources_unchanged(archives)
      _merge(output, group_root, locations, ids, timings, publish=not benchmark)
    except KeyboardInterrupt:
      progress.emit("interrupted")
      raise
    except Exception:
      progress.failed += 1
      progress.emit("failed")
      raise
    return {
      **progress.emit("complete"),
      "workers": min(args.workers, len(groups)),
      "benchmark": benchmark,
      "published": not benchmark,
    }


def export(args) -> dict:
  benchmark = args.benchmark_limit is not None
  profile = Path(args.profile).resolve() if args.profile else None
  if profile is not None and profile.exists():
    raise FileExistsError(f"Use a fresh profiling output: {profile}")
  if benchmark:
    if args.resume or args.shard_dir is not None:
      raise ValueError(
        "Benchmark mode uses temporary shards and cannot resume production work"
      )
    with TemporaryDirectory(prefix="wav2ipa-export-benchmark-") as tmp:
      scratch = Path(tmp)
      report = _execute(
        args, scratch / "discarded.jsonl", scratch / "shards", benchmark=True
      )
  else:
    output = Path(args.output).resolve()
    if output.exists():
      raise FileExistsError(f"Export already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    root = (
      Path(args.shard_dir).resolve()
      if args.shard_dir
      else output.with_name(output.name + ".shards")
    )
    report = _execute(args, output, root, benchmark=False)
  if profile is not None:
    profile.parent.mkdir(parents=True, exist_ok=True)
    _json(profile, report, exclusive=True)
  return report


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  for name in ("frozen-manifest", "wav2ipa-manifest", "cache", "source-recordings"):
    parser.add_argument(f"--{name}", required=True)
  parser.add_argument("--output")
  parser.add_argument("--source-annotations", action="append", required=True)
  parser.add_argument(
    "--split", choices=("train", "validation", "test"), default="test"
  )
  parser.add_argument(
    "--include-all", action="store_true", help="Include complete tiers"
  )
  parser.add_argument("--workers", type=int, default=1)
  parser.add_argument("--resume", action="store_true")
  parser.add_argument("--progress-every", type=float, default=30, metavar="SECONDS")
  parser.add_argument("--profile", type=Path, help="Write aggregate timing JSON")
  parser.add_argument("--benchmark-limit", type=int, metavar="EXAMPLES")
  parser.add_argument("--shard-dir", type=Path)
  parser.add_argument(
    "--waveform-cache-mib", type=float, default=8, help="Per-worker read-ahead budget"
  )
  args = parser.parse_args()
  if args.output is None and args.benchmark_limit is None:
    parser.error("--output is required for a production export")
  if args.workers < 1 or not 0 < args.progress_every < float("inf"):
    parser.error("--workers and --progress-every must be positive")
  if (
    args.benchmark_limit is not None and args.benchmark_limit < 1
  ) or not 0 <= args.waveform_cache_mib < float("inf"):
    parser.error("Invalid benchmark limit or waveform cache budget")
  if (
    args.profile
    and args.output
    and args.profile.resolve() == Path(args.output).resolve()
  ):
    parser.error("--profile and --output must be different paths")
  export(args)


if __name__ == "__main__":
  main()
