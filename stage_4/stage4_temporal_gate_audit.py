"""Audit Stage-3 temporal predictions with and without Stage-2 endpoint gating.

Uses existing Stage 3 prediction JSONL, the validation-fitted temporal temperature /
class gates, and the GT tables attached to the Stage-4 test report. It does not
retrain or infer. Test comparisons are exploratory because this test cohort has
already been inspected in Stage-4 development.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STAGE3_PRED = ROOT / "data/m5_full_test_kl0025_dist0500/stage3_pred.test.full.jsonl"
DEFAULT_REPORTS = ROOT / "data/m5_stage4_policy_trial/m5_reports.stage4_policy.test.full.jsonl"
DEFAULT_CALIBRATION = ROOT / "data/m5_full_test_kl0025_dist0500/m5_temporal_temperature.final_detector.json"
DEFAULT_OUT = ROOT / "data/m5_stage4_policy_dedup_v2"
STAGE3_CLASSES = ("stable", "improved", "worsened")
EXCLUDED = {"No Finding", "Support Devices"}


def _calibrated_probs(probs: list[float], temperature: float) -> list[float]:
    t = max(float(temperature), 1e-6)
    logits = np.log(np.maximum(np.asarray(probs, dtype=np.float64), 1e-8)) / t
    logits -= float(logits.max())
    values = np.exp(logits)
    return (values / values.sum()).tolist()


def _read_stage3(path: Path, calibration: dict) -> tuple[dict[str, dict[str, str]], int]:
    temps = calibration.get("per_class") or {}
    gates = calibration.get("confidence_gates") or {}
    result = {}
    rows = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            rows += 1
            image_id = str(row.get("image_id"))
            if image_id in result:
                raise ValueError(f"Duplicate Stage 3 current image ID: {image_id}")
            pred = {}
            for disease, item in (row.get("diseases") or {}).items():
                if disease in EXCLUDED:
                    continue
                raw_probs = item.get("probs") or []
                if len(raw_probs) != 3:
                    continue
                calibrated = _calibrated_probs(raw_probs, temps.get(disease, 1.0))
                cls_index = int(np.argmax(calibrated))
                cls = STAGE3_CLASSES[cls_index]
                gate = ((gates.get(disease) or {}).get(cls) or {}).get("threshold")
                if gate is not None and calibrated[cls_index] >= float(gate):
                    pred[disease] = cls
            result[image_id] = pred
    return result, rows


def _add_counts(destination: dict, prefix: str, reference: set[str], predicted: set[str]) -> None:
    matched = len(reference & predicted)
    destination[f"{prefix}_gt_states"] += len(reference)
    destination[f"{prefix}_predicted_states"] += len(predicted)
    destination[f"{prefix}_matched_states"] += matched
    destination[f"{prefix}_missed_gt_states"] += len(reference - predicted)
    destination[f"{prefix}_extra_predicted_states"] += len(predicted - reference)
    destination[f"{prefix}_annotated_pairs"] += int(bool(reference))
    destination[f"{prefix}_exact_state_set_matches"] += int(bool(reference) and reference == predicted)


def _finalize(item: dict, prefix: str) -> dict:
    gt = item[f"{prefix}_gt_states"]
    predicted = item[f"{prefix}_predicted_states"]
    matched = item[f"{prefix}_matched_states"]
    pairs = item[f"{prefix}_annotated_pairs"]
    return {
        "gt_states": gt,
        "predicted_states_on_annotated_pairs": predicted,
        "matched_states": matched,
        "missed_gt_states": item[f"{prefix}_missed_gt_states"],
        "extra_predicted_states": item[f"{prefix}_extra_predicted_states"],
        "precision": matched / predicted if predicted else None,
        "recall": matched / gt if gt else None,
        "annotated_pairs": pairs,
        "exact_state_set_matches": item[f"{prefix}_exact_state_set_matches"],
        "exact_state_set_match_rate": item[f"{prefix}_exact_state_set_matches"] / pairs if pairs else None,
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage3-pred", type=Path, default=DEFAULT_STAGE3_PRED)
    parser.add_argument("--reports", type=Path, default=DEFAULT_REPORTS)
    parser.add_argument("--temporal-calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    calibration = json.loads(args.temporal_calibration.read_text(encoding="utf-8"))
    stage3_by_image, stage3_rows = _read_stage3(args.stage3_pred, calibration)
    metrics: dict[str, dict] = {}
    # Add aggregate buckets explicitly; the per-disease buckets are created as
    # soon as a GT-annotated disease appears.
    aggregate = {f"{prefix}_{field}": 0 for prefix in ("stage4_current_direct", "stage3_gate_only_direct")
                 for field in ("gt_states", "predicted_states", "matched_states", "missed_gt_states",
                               "extra_predicted_states", "annotated_pairs", "exact_state_set_matches")}
    pair_counts = {"reports": 0, "reports_with_previous_image": 0,
                   "reports_with_stage3_prediction": 0, "gt_annotated_disease_pairs": 0,
                   "gt_direct_3class_disease_pairs": 0, "gt_endpoint_only_disease_pairs": 0,
                   "stage3_direct_predictions_all_pairs": 0, "current_stage4_direct_predictions_all_pairs": 0,
                   "stage3_direct_predictions_on_endpoint_only_pairs": 0}
    with args.reports.open(encoding="utf-8") as stream:
        for line in stream:
            report = json.loads(line)
            pair_counts["reports"] += 1
            if report.get("has_prior"):
                pair_counts["reports_with_previous_image"] += 1
            image_id = str(report.get("image_id"))
            stage3_pred = stage3_by_image.get(image_id)
            if stage3_pred is not None:
                pair_counts["reports_with_stage3_prediction"] += 1
                pair_counts["stage3_direct_predictions_all_pairs"] += len(stage3_pred)

            gt_rows = ((report.get("ground_truth") or {}).get("interval_table") or [])
            pred_rows = report.get("interval_changes") or []
            gt_by_disease: dict[str, set[str]] = {}
            current_by_disease: dict[str, set[str]] = {}
            for row in gt_rows:
                disease, state = str(row.get("disease")), str(row.get("change"))
                gt_by_disease.setdefault(disease, set()).add(state)
            for row in pred_rows:
                disease, state = str(row.get("disease")), str(row.get("change"))
                if state in STAGE3_CLASSES:
                    current_by_disease.setdefault(disease, set()).add(state)
            pair_counts["current_stage4_direct_predictions_all_pairs"] += sum(
                len(x) for x in current_by_disease.values())

            for disease, all_gt in gt_by_disease.items():
                gt_direct = all_gt & set(STAGE3_CLASSES)
                if not gt_direct:
                    pair_counts["gt_endpoint_only_disease_pairs"] += 1
                    if stage3_pred and disease in stage3_pred:
                        pair_counts["stage3_direct_predictions_on_endpoint_only_pairs"] += 1
                    continue
                pair_counts["gt_annotated_disease_pairs"] += 1
                pair_counts["gt_direct_3class_disease_pairs"] += 1
                current_direct = current_by_disease.get(disease, set())
                direct_stage3 = {stage3_pred[disease]} if stage3_pred and disease in stage3_pred else set()
                bucket = metrics.setdefault(disease, {
                    f"{prefix}_{field}": 0 for prefix in ("stage4_current_direct", "stage3_gate_only_direct")
                    for field in ("gt_states", "predicted_states", "matched_states", "missed_gt_states",
                                  "extra_predicted_states", "annotated_pairs", "exact_state_set_matches")})
                _add_counts(bucket, "stage4_current_direct", gt_direct, current_direct)
                _add_counts(bucket, "stage3_gate_only_direct", gt_direct, direct_stage3)
                _add_counts(aggregate, "stage4_current_direct", gt_direct, current_direct)
                _add_counts(aggregate, "stage3_gate_only_direct", gt_direct, direct_stage3)

    out = {
        "status": "exploratory counterfactual; no Stage 3 retraining or inference",
        "policy": "same validation-fitted temporal temperature and class-specific confidence gates; remove only the Stage-2 present/absent endpoint requirement for the three Stage-3 classes",
        "test_caveat": "test cohort was previously inspected; do not treat as confirmatory",
        "stage3_classes": list(STAGE3_CLASSES),
        "stage3_prediction_rows": stage3_rows,
        "stage3_unique_current_image_ids": len(stage3_by_image),
        "counts": pair_counts,
        "aggregate": {
            "current_stage4_direct": _finalize(aggregate, "stage4_current_direct"),
            "stage3_gate_only_direct": _finalize(aggregate, "stage3_gate_only_direct"),
        },
        "per_disease": {
            disease: {
                "current_stage4_direct": _finalize(item, "stage4_current_direct"),
                "stage3_gate_only_direct": _finalize(item, "stage3_gate_only_direct"),
            } for disease, item in metrics.items()
        },
        "interpretation": "new/resolved are endpoint-derived transition labels and are excluded from this Stage-3 three-class comparison; their separate exact-match audit remains in report_gt_temporal_mismatch.csv",
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "stage4_temporal_gate_audit.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    rows = []
    for disease, item in out["per_disease"].items():
        row = {"disease": disease}
        for policy, stats in item.items():
            row.update({f"{policy}_{key}": value for key, value in stats.items()})
        rows.append(row)
    _write_csv(args.out_dir / "stage4_temporal_gate_audit.csv", rows)
    print(json.dumps({"counts": pair_counts, "aggregate": out["aggregate"]}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
