import csv
import json
import os
from pathlib import Path
from collections import Counter

from src.evaluation.metrics import token_metrics, aggregate

source = Path(os.environ["REFINED_OUT"])
output = Path(os.environ["FED_OUT"])

evaluation = json.loads(
    (source / "workflow/evaluate.json").read_text()
)
calibration = json.loads(
    (source / "workflow/calibrate.json").read_text()
)["experiments"]
manifest = json.loads(
    (source / "manifest.json").read_text()
)

output.mkdir(parents=True, exist_ok=False)

reports = {}
summary = []
scored_rows = {}

for model in (manifest.get("models") or manifest["arms"]):
    for decoder in ("greedy", "calibrated"):
        greedy = evaluation["primary_greedy_results"][model]

        if decoder == "greedy":
            result = greedy
        else:
            result = evaluation["decoder_calibrated_results"].get(model)

            if result is None:
                selected = calibration[model]["selected"]
                assert selected["decoder"] == "greedy"
                assert selected["blank_bias"] == 0
                assert selected["temperature"] == 1
                result = greedy

        rows = []
        unsupported = Counter()

        for row in result["rows"]:
            metrics = token_metrics(
                row["reference_tokens"],
                row["hypothesis_tokens"],
                features=True,
            )

            for key in (
                "reference_phone_count",
                "substitutions",
                "insertions",
                "deletions",
            ):
                assert metrics[key] == row[key], (
                    model, decoder, row["utt_id"], key
                )

            rows.append({**row, **metrics})
            unsupported.update(metrics["unsupported_ipa"])

        report = aggregate(rows)

        assert abs(
            report["micro"]["per"]
            - result["summary"]["micro"]["per"]
        ) < 1e-8

        coverage = report["feature_metric_utterances"] / len(rows)

        entry = {
            "model": model,
            "decoder": decoder,
            "per": report["micro"]["per"],
            "pfer": report["micro"]["pfer"],
            "fed": report["micro"]["fed"],
            "utterances": len(rows),
            "feature_metric_utterances":
                report["feature_metric_utterances"],
            "feature_coverage": coverage,
            "reference_phones": report["reference_phones"],
            "feature_reference_phones": sum(
                r["reference_phone_count"]
                for r in rows if r["fed"] is not None
            ),
        }

        key = f"{model}__{decoder}"
        summary.append(entry)
        scored_rows[key] = rows

        reports[key] = {
            "summary": report,
            "unsupported_ipa_counts": dict(unsupported),
        }

        print(json.dumps(entry), flush=True)

        with (output / "scored_rows.jsonl").open("a") as f:
            for row in rows:
                f.write(json.dumps({
                    "model": model,
                    "decoder": decoder,
                    **row
                }, ensure_ascii=False) + "\n")

# Use an identical feature-scorable cohort for all models.
common_ids = None

for rows in scored_rows.values():
    ids = {
        row["utt_id"] for row in rows
        if row["fed"] is not None
    }
    common_ids = ids if common_ids is None else common_ids & ids

common_summary = []

if common_ids:
    for key, rows in scored_rows.items():
        model, decoder = key.split("__")
        matched = [
            row for row in rows
            if row["utt_id"] in common_ids
        ]
        report = aggregate(matched)

        common_summary.append({
            "model": model,
            "decoder": decoder,
            "utterances": len(matched),
            "reference_phones": report["reference_phones"],
            **report["micro"],
        })

def write_csv(name, rows):
    if rows:
        with (output / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

write_csv("phonetic_summary.csv", summary)
write_csv("phonetic_common_cohort.csv", common_summary)

(output / "phonetic_details.json").write_text(
    json.dumps(reports, indent=2, ensure_ascii=False)
)

(output / "status.json").write_text(
    json.dumps({
        "status": "complete",
        "source": str(source),
        "models": len((manifest.get("models") or manifest["arms"])),
        "evaluations": len(summary),
        "common_cohort_utterances": len(common_ids or []),
        "retrained": False,
        "development_only": True,
    }, indent=2)
)

print("Recovery complete:", output, flush=True)
