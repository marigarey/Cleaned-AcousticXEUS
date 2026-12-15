#!/usr/bin/env python3
"""Run matched Phase 3D acoustic loss-weight pilots using existing workflow APIs.

Run from the Phase 3D worktree with its Python environment. Historical data is
read only; each weight gets a separate config and output directory.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import subprocess
import sys
import tomllib
from pathlib import Path

WEIGHTS = {"w010": 0.10, "w050": 0.50, "w100": 1.00}
MODELS = ("D5", "D-shuffled")
PREP = ("preflight", "prepare", "readiness", "estimate", "extract", "acoustic", "normalize")
FIT = ("train", "select", "calibrate", "evaluate")


def read_json(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_receipt(run, stage):
    receipt = read_json(run / "workflow_state.json").get(stage, {})
    path = run / f"{stage}.json"
    require(path.is_file() and receipt.get("fingerprint") and
            receipt.get("sha256") == digest(path), f"Invalid {stage} receipt: {run}")
    return read_json(path)


def config_text(base, weight):
    """Change exactly one scalar in the top-level losses table, preserving paths."""
    original = tomllib.loads(base)
    require(original.get("losses", {}).get("acoustic_weight") == 0.02,
            "Expected the historical 0.02 acoustic weight in [losses]")
    header = re.search(r"(?m)^\s*\[losses\]\s*$", base)
    require(header is not None, "Missing [losses] table")
    end = re.search(r"(?m)^\s*\[", base[header.end():])
    stop = header.end() + end.start() if end else len(base)
    part = base[header.end():stop]
    part, n = re.subn(r"(?m)^(\s*acoustic_weight\s*=\s*)[^\n#]+", 
                      lambda m: m.group(1) + f"{weight:.2f}", part)
    require(n == 1, "Expected exactly one acoustic_weight assignment")
    updated = base[:header.end()] + part + base[stop:]
    expected = tomllib.loads(base)
    expected["losses"]["acoustic_weight"] = weight
    require(tomllib.loads(updated) == expected, "Unexpected configuration change")
    return updated


def validate_config(workflow, config, original, weight):
    old = workflow.load_workflow_config(original)
    new = workflow.load_workflow_config(config)
    old["losses"]["acoustic_weight"] = weight
    require(old == new, "Effective configuration differs beyond acoustic weight")
    pilot = new.get("pilot", {})
    for model in MODELS:
        settings = {**new["training"], **pilot, **new.get("selection", {}),
                    **new.get("optimization", {}).get("strategies", {}).get("replacement", {}),
                    **new.get("optimization", {}).get("experiments", {}).get(model, {})}
        require(settings.get("gradient_diagnostics") is True,
                f"Gradient diagnostics disabled for {model}")
        require(settings.get("gradient_diagnostics_interval") == 5 and
                settings.get("gradient_diagnostics_max_batches") == 16,
                "Diagnostic sampling differs from the completed pilot (5, 16)")


def assert_matched(run, reference):
    a, b = check_receipt(run, "prepare"), check_receipt(reference, "prepare")
    for key in ("records", "dataset_fingerprint", "partitions", "training_frame_counts",
                "admission_vocabulary", "admission_blank_id", "articulatory_schema",
                "phase3b_cohort_sha256", "held_out_languages"):
        require(key in a and key in b and a[key] == b[key],
                f"Cohort mismatch for {key}: {run}")
    require(not a["partitions"].get("protected"), "Protected examples in sweep")
    ea, eb = check_receipt(run, "extract"), check_receipt(reference, "extract")
    for key in ("identity", "dtype", "dimensions", "vocabulary", "blank_id"):
        require(ea["codec"][key] == eb["codec"][key], f"Neural codec mismatch: {key}")
    na, nb = check_receipt(run, "normalize"), check_receipt(reference, "normalize")
    # Ignore only per-invocation execution bookkeeping, not normalization statistics.
    ignore = {"backbone_forward_counts", "forward_calls_this_invocation"}
    require({k:v for k,v in na.items() if k not in ignore} ==
            {k:v for k,v in nb.items() if k not in ignore}, "Normalization mismatch")
    ready, old = check_receipt(run, "readiness"), check_receipt(reference, "readiness")
    require(ready["ready"], f"Training not ready: {run}")
    for name in MODELS:
        require(ready["experiments"][name]["planned_optimizer_updates"] ==
                old["experiments"][name]["planned_optimizer_updates"],
                f"Update budget mismatch: {name}")


def call(cmd, cwd):
    print("+", subprocess.list2cmdline([str(x) for x in cmd]), flush=True)
    subprocess.run([str(x) for x in cmd], cwd=cwd, check=True)


def read_metrics(run):
    return [json.loads(line) for line in (run / "training_metrics.jsonl").read_text().splitlines() if line.strip()]


def summarize(run, weight, models, *, evaluated=True):
    training = check_receipt(run, "train")["experiments"]
    evaluation = check_receipt(run, "evaluate") if evaluated else None
    if evaluation:
        require(evaluation["partition"] == "development" and
                not evaluation["protected_evaluation_explicitly_enabled"], "Unexpected evaluation partition")
    logs = read_metrics(run)
    out = []
    for name in models:
        train = training[name]
        epochs = [r for r in logs if r["experiment"] == name and r["epoch"] > 0]
        require(len(epochs) == train["epochs_completed"], f"Incomplete epoch logs: {name}")
        samples = [s for r in epochs for s in r.get("task_gradient_diagnostics", {}).get("samples", [])]
        require(samples and all(r.get("task_gradient_diagnostics", {}).get("samples") for r in epochs),
                f"Missing gradient diagnostics: {name}")
        expected = weight if name in MODELS else 0.0
        require(all(s["tasks"]["acoustic"]["weight"] == expected for s in samples),
                f"Logged acoustic weight mismatch: {name}")
        ratios = [s["tasks"]["acoustic"]["weighted_to_ctc_ratio"] for s in samples]
        cos = [s["cosines"]["ctc__acoustic"] for s in samples]
        ratios = [v for v in ratios if v is not None and math.isfinite(v)]
        cos = [v for v in cos if v is not None and math.isfinite(v)]
        if name in MODELS:
            require(ratios and cos, f"No valid acoustic gradient measurements: {name}")
        statuses = {}
        for sample in samples:
            status = sample["tasks"]["acoustic"]["status"]
            statuses[status] = statuses.get(status, 0) + 1
        g = evaluation["primary_greedy_results"][name] if evaluation else None
        c = evaluation["decoder_calibrated_results"].get(name) if evaluation else None
        # The evaluator only writes calibrated rows when calibration differs from greedy.
        if evaluation and c is None:
            decoder = check_receipt(run, "calibrate")["experiments"][name]["selected"]
            require(decoder["decoder"] != "beam" and decoder["blank_bias"] == 0 and
                    decoder["temperature"] == 1, f"Missing nondefault calibrated rows: {name}")
            c = g
        out.append({"weight": expected, "model": name, "epochs": len(epochs),
                    "updates": train["optimizer_steps"], "best_epoch": train["best_epoch"],
                    "selection_per": train["best_validation_micro_per"],
                    "greedy_per": g["summary"]["micro"]["per"] if g else None,
                    "calibrated_per": c["summary"]["micro"]["per"] if c else None,
                    "gradient_samples": len(samples), "valid_acoustic_samples": len(ratios),
                    "valid_cosine_samples": len(cos), "acoustic_status_counts": json.dumps(statuses, sort_keys=True),
                    "mean_gradient_ratio": statistics.fmean(ratios) if ratios else None,
                    "median_gradient_ratio": statistics.median(ratios) if ratios else None,
                    "mean_cosine": statistics.fmean(cos) if cos else None,
                    "negative_cosine_fraction": sum(v < 0 for v in cos)/len(cos) if cos else None})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--reference-run", type=Path, required=True,
                        help="Completed 0.02 gradient diagnostic pilot")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true", help="Same code/config only")
    parser.add_argument("--plan-only", action="store_true", help="Write configs and validate source, do not run")
    args = parser.parse_args()
    repo = Path.cwd().resolve()
    require((repo / "src/phase3d/gradient_diagnostics.py").is_file(), "Run from Phase 3D worktree")
    sys.path.insert(0, str(repo))
    from src.phase3d.workflow import Workflow
    reference, base, output = (p.resolve() for p in (args.reference_run, args.base_config, args.output))
    require(output != reference and reference not in output.parents and output not in reference.parents,
            "Sweep output must be separate from historical run")
    pre = check_receipt(reference, "preflight")
    require(not pre["synthetic"] and not pre["protected_evaluation_enabled"], "Expected nonprotected real pilot")
    require(args.device == pre["device"], "Use the same device setting as the diagnostic pilot")
    require(digest(base) == pre["config_sha256"], "Use exact config of completed diagnostic pilot")
    prepared = check_receipt(reference, "prepare")
    extracted = check_receipt(reference, "extract")
    check_receipt(reference, "normalize")
    check_receipt(reference, "readiness")
    # The diagnostic pilot stopped after training. Its gradient data is a baseline,
    # not a replacement for the earlier, separately evaluated 0.02 pilot.
    baseline = summarize(reference, .02, ("D0", "D5", "D-shuffled", "D-pm"), evaluated=False)
    cohort = Path(prepared["source_run"]).resolve()
    neural = Path(extracted["neural_cache_reused"]).resolve()
    require(output not in cohort.parents and cohort not in output.parents and output != cohort and
            output not in neural.parents and neural not in output.parents and output != neural,
            "Output overlaps a source run")
    require((cohort / "prepare.json").is_file() and (neural / "extract.json").is_file(), "Missing original source run")
    require(read_json(reference / "deployment.json")["reference"] == "B3", "Expected historical B3 reference")
    configs = {}
    for tag, weight in WEIGHTS.items():
        config = base.with_name(f"{base.stem}-sweep-{tag}.toml")
        desired = config_text(base.read_text(), weight)
        if config.exists():
            require(config.read_text() == desired, f"Refusing to overwrite changed config: {config}")
        else:
            with config.open("x") as handle:
                handle.write(desired)
        validate_config(Workflow, config, base, weight)
        configs[tag] = config
    manifest = {"base_config_sha256": digest(base), "reference_run": str(reference),
                "cohort_run": str(cohort), "neural_run": str(neural), "device": args.device,
                "weights": WEIGHTS, "models": MODELS, "configs": {k:digest(v) for k,v in configs.items()},
                "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()}
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "sweep_manifest.json"
    if manifest_path.exists():
        require(read_json(manifest_path) == json.loads(json.dumps(manifest)), "Sweep manifest changed; use new output")
    else:
        with manifest_path.open("x") as handle:
            json.dump(manifest, handle, indent=2)
    if args.plan_only:
        print(json.dumps(manifest, indent=2)); return
    rows = baseline[:]
    for tag, weight in WEIGHTS.items():
        run = output / tag
        cmd = [sys.executable, "-m", "src.phase3d.workflow", "--config", configs[tag],
               "--mode", "pilot", "--device", args.device, "--reference", "B3",
               "--cohort-run", cohort, "--neural-run", neural, "--output", run,
               "--reviewed", "--experiment", "D5", "--experiment", "D-shuffled"]
        # The first new run builds a cache under the current implementation.
        # Later weights can attach that cache read-only if extraction was complete.
        if tag != "w010":
            first = output / "w010"
            acoustic = check_receipt(first, "acoustic")
            if (acoustic.get("examples", 0) > 0 and acoustic.get("streamed_examples") == 0
                    and acoustic.get("cache_hits", 0) + acoustic.get("shards_written", 0) == acoustic["examples"]
                    and (first / "acoustics").is_dir()):
                cmd += ["--acoustic-cache-dir", first / "acoustics"]
        # No historical cache identity bypass.
        if run.exists() and not args.resume:
            raise FileExistsError(f"Run already exists: {run}; use --resume only with unchanged code/config")
        if args.resume:
            cmd += ["--resume"]
        if not (args.resume and (run / "evaluate.json").is_file()):
            call(cmd + [arg for stage in PREP for arg in ("--stage", stage)], repo)
            assert_matched(run, reference)
            call(cmd + [arg for stage in FIT for arg in ("--stage", stage)], repo)
        assert_matched(run, reference)
        new = summarize(run, weight, MODELS)
        # Verify actual initialization and training plan, not merely nominal seed.
        import torch
        current = check_receipt(run, "train")["experiments"]
        original = check_receipt(reference, "train")["experiments"]
        for name in MODELS:
            for field in ("planned_batches_per_epoch", "planned_optimizer_steps",
                          "trainable_parameters", "sampling", "admitted_training_examples_by_language",
                          "admitted_training_examples_by_cohort", "rejected_ctc_targets"):
                require(current[name][field] == original[name][field], f"Training mismatch: {name} {field}")
            a = torch.load(run / name / "checkpoints/initial.pt", map_location="cpu", weights_only=False)["model"]
            b = torch.load(reference / name / "checkpoints/initial.pt", map_location="cpu", weights_only=False)["model"]
            require(a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a),
                    f"Initial model tensors differ: {name}")
        for row in new:
            old = next(r for r in baseline if r["model"] == row["model"])
            require(row["epochs"] == old["epochs"] and row["updates"] == old["updates"], "Actual update budget mismatch")
        rows.extend(new)
        # Rebuild summary on every completed weight; never mix incomplete models.
        tmp = output / "sweep_summary.csv.tmp"
        with tmp.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        tmp.replace(output / "sweep_summary.csv")
    print(f"Completed: {output / 'sweep_summary.csv'}")


if __name__ == "__main__":
    main()
