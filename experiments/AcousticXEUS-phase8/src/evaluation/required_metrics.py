"""Required phonetic scoring for recognition experiments."""

import math

from src.evaluation.metrics import token_metrics
from src.phase3c.evaluation import summarize


REQUIRED_METRICS = (
    "per",
    "pfer",
    "fed",
    "deletion_rate",
    "insertion_rate",
    "substitution_rate",
)


def ensure_phonetic_metrics(result):
    """Score saved IPA sequences and preserve recognition counts."""

    rows = []

    if not result.get("rows"):
        raise ValueError("Evaluation contains no scored examples")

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
            if metrics[key] != row[key]:
                raise ValueError(
                    f"Recognition counts changed: "
                    f"{row['utt_id']} / {key}"
                )

        rows.append({**row, **metrics})

    summary = summarize(rows)
    micro = summary["micro"]

    previous_per = result["summary"]["micro"]["per"]

    if not math.isclose(
        micro["per"],
        previous_per,
        rel_tol=0,
        abs_tol=1e-8,
    ):
        raise ValueError("PER changed during feature scoring")

    for key in REQUIRED_METRICS:
        value = micro.get(key)

        if value is None or not math.isfinite(value):
            raise ValueError(
                f"Required metric missing or invalid: {key}"
            )

    return {
        **result,
        "rows": rows,
        "summary": {
            **result["summary"],
            **summary,
        },
    }
