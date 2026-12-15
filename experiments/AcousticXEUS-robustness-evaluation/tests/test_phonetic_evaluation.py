import json

import pytest

from src.evaluation.annotated import evaluate_annotations
from src.evaluation.articulatory_errors import feature_error_analysis
from src.evaluation.metrics import aggregate, token_metrics, utterance_metrics
from src.evaluation.paired import compare
from src.evaluation.reevaluate import reevaluate


def _write_jsonl(path, rows):
  path.write_text(
    "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
    encoding="utf-8",
  )


def _prediction(utt_id, prediction, *, model="B2"):
  return {
    "utt_id": utt_id,
    "model": model,
    "recording_id": f"recording-{utt_id}",
    "language": "toy",
    "reference_tokens": ["a", "n"],
    "prediction_phones": prediction,
  }


def test_feature_coverage_is_explicit() -> None:
  supported = token_metrics(["a"], ["b"])
  unsupported = token_metrics(["a"], ["☃"])
  result = aggregate([supported, unsupported])
  assert supported["feature_metric_status"] == "available"
  assert unsupported["feature_metric_status"] == "unsupported_ipa"
  assert result["feature_metric_utterances"] == 1
  assert result["feature_metric_reference_phones"] == 1
  assert result["feature_metric_phone_coverage"] == pytest.approx(0.5)
  assert result["unsupported_ipa"] == ["☃"]
  assert result["unsupported_hypothesis_frequencies"] == {"☃": 1}
  assert result["unsupported_reference_frequencies"] == {}
  assert result["feature_metric_exclusions"][0]["reason"] == "unsupported_ipa"


@pytest.mark.parametrize("ipa", ["t͡ʃʰ aː n̥", "ǃ ǂ", "kʰ ã d͡z"])
def test_multicodepoint_and_uncommon_supported_ipa_retains_features(ipa) -> None:
  result = utterance_metrics(ipa, ipa, "phone_aware")
  assert result["unsupported_ipa"] == []
  assert result["fed"] == 0
  assert result["pfer"] == 0


def test_feature_errors_include_edits_and_undefined_values() -> None:
  result = feature_error_analysis([(["a", "n"], ["i", "m", "s"])])
  assert result["phone_alignment_operations"]["insertion"] == 1
  assert result["dimensions"]["manner"]["errors"] >= 1
  assert result["dimensions"]["voicing"]["reference_values"] == 2
  assert result["phone_confusion_matrix"]
  assert result["category_transitions"]
  assert "continuancy" in result["dimensions"]


def test_offline_reevaluation_and_paired_comparison(tmp_path) -> None:
  left_source, right_source = tmp_path / "left.jsonl", tmp_path / "right.jsonl"
  _write_jsonl(
    left_source,
    [_prediction("u1", ["a", "n"]), _prediction("u2", ["a", "n"])],
  )
  _write_jsonl(
    right_source,
    [
      _prediction("u1", ["a"], model="B3"),
      _prediction("u2", ["a"], model="B3"),
    ],
  )
  left_output, right_output = tmp_path / "left", tmp_path / "right"
  left = reevaluate(left_source, left_output)
  right = reevaluate(right_source, right_output)
  assert left["groups"]["B2"]["overall"]["micro"]["pfer"] == 0
  assert (left_output / "summary.csv").is_file()
  assert (left_output / "comparison.md").is_file()
  report = compare(
    left_output / left["row_artifacts"][0]["rows"],
    right_output / right["row_artifacts"][0]["rows"],
    left_name="B2",
    right_name="B3",
    repetitions=20,
  )
  assert report["membership_verified"]
  assert report["independent_recording_clusters"] == 2
  assert report["effects"]["per"]["absolute_error_reduction"] == 50
  assert report["effects"]["deletion_rate"]["absolute_error_reduction"] == 50
  assert report["effects"]["fed"] is not None
  assert report["cluster_warning"] is not None
  with pytest.raises(FileExistsError):
    reevaluate(left_source, left_output)


def test_paired_comparison_rejects_membership_mismatch(tmp_path) -> None:
  left, right = tmp_path / "left.jsonl", tmp_path / "right.jsonl"
  _write_jsonl(left, [_prediction("u1", ["a", "n"])])
  _write_jsonl(right, [_prediction("u2", ["a", "n"])])
  with pytest.raises(ValueError, match="identical membership"):
    compare(left, right, left_name="B2", right_name="B3", repetitions=2)


def test_manual_known_spans_exclude_unknown_regions(tmp_path) -> None:
  annotations, predictions = tmp_path / "annotations.jsonl", tmp_path / "pred.jsonl"
  _write_jsonl(
    annotations,
    [
      {
        "utt_id": "u",
        "recording_id": "r",
        "language": "toy",
        "duration_sec": 3.0,
        "intervals": [
          {"start_sec": 0.0, "end_sec": 1.0, "phone": "a"},
          {"start_sec": 1.0, "end_sec": 2.0, "kind": "uncertain"},
          {
            "start_sec": 2.0,
            "end_sec": 3.0,
            "reference_tokens": ["n"],
            "annotation_confidence": 0.8,
          },
        ],
      }
    ],
  )
  _write_jsonl(
    predictions,
    [
      {
        "utt_id": "u",
        "prediction_intervals": [
          {"start_sec": 0.1, "end_sec": 0.9, "phone": "a"},
          {"start_sec": 1.1, "end_sec": 1.9, "phone": "x"},
          {"start_sec": 2.1, "end_sec": 2.9, "phone": "n"},
        ],
      }
    ],
  )
  result = evaluate_annotations(annotations, predictions)
  assert result["known_intervals"] == 2
  assert result["overall"]["micro"]["per"] == 0
  assert result["diagnostics"]["excluded_unknown_or_uncertain_intervals"] == 1
  assert result["diagnostics"]["excluded_unknown_or_unannotated_predictions"] == 1
