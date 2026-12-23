"""Compare baseline and Stage-4 trial reports against explicit MIMIC test labels.

The NPZ prediction dump supplies the image-level 0/1/-100 targets. Attached GT
tables supply regional, concept, and temporal annotations. Unknown image labels
are excluded from all primary classification metrics.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE = ROOT / "data/m5_full_test_kl0025_dist0500/m5_reports.final_calibrated.full.jsonl"
DEFAULT_TRIAL = ROOT / "data/m5_stage4_policy_trial/m5_reports.stage4_policy.test.full.jsonl"
DEFAULT_DUMP = ROOT / "LOGS/local_paper_b64_w8/diagnostics/stage2/stage2v2_vera_graph_lse_det.test.pred.npz"
DEFAULT_OUT = ROOT / "data/m5_stage4_policy_trial"
NO_FINDING = "No Finding"
SUPPORT_DEVICES = "Support Devices"


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _states(report: dict) -> dict[str, str]:
    rows = report.get("regional_states") or report.get("disease_states", [])
    return {str(row["disease"]): str(row["state"]) for row in rows}


def _state_counts(y: np.ndarray, state: np.ndarray) -> dict:
    known = (y == 0) | (y == 1)
    present = state == "present"
    absent = state == "absent"
    review = state == "review"
    decided = present | absent
    wrong = (present & (y == 0)) | (absent & (y == 1))
    tp = int((present & (y == 1) & known).sum())
    fp = int((present & (y == 0) & known).sum())
    rev_tp = int((review & (y == 1) & known).sum())
    rev_fp = int((review & (y == 0) & known).sum())
    alert = present | review
    return {
        "known": int(known.sum()), "gt_positive": int((y == 1).sum()),
        "gt_negative": int((y == 0).sum()),
        "present_calls": int((present & known).sum()), "present_tp": tp, "present_fp": fp,
        "present_precision": tp / (tp + fp) if tp + fp else None,
        "present_sensitivity": tp / int((y == 1).sum()) if (y == 1).any() else None,
        "absent_calls": int((absent & known).sum()),
        "absent_correct": int((absent & (y == 0) & known).sum()),
        "absent_npv": (int((absent & (y == 0) & known).sum()) / int((absent & known).sum())
                       if (absent & known).any() else None),
        "review_calls": int((review & known).sum()), "review_tp": rev_tp, "review_fp": rev_fp,
        "review_precision": rev_tp / (rev_tp + rev_fp) if rev_tp + rev_fp else None,
        "review_sensitivity": rev_tp / int((y == 1).sum()) if (y == 1).any() else None,
        "strict_decision_calls": int((decided & known).sum()),
        "strict_mismatches": int((wrong & known).sum()),
        "strict_mismatch_rate": (int((wrong & known).sum()) / int((decided & known).sum())
                                 if (decided & known).any() else None),
        "strict_accuracy": (1 - int((wrong & known).sum()) / int((decided & known).sum())
                            if (decided & known).any() else None),
        "any_alert_calls": int((alert & known).sum()),
        "any_alert_precision": (int((alert & (y == 1) & known).sum())
                                 / int((alert & known).sum()) if (alert & known).any() else None),
        "any_alert_sensitivity": (int((alert & (y == 1) & known).sum())
                                  / int((y == 1).sum()) if (y == 1).any() else None),
        "unresolved_known": int((~(present | absent | review) & known).sum()),
        "unresolved_rate": (int((~(present | absent | review) & known).sum()) / int(known.sum())
                            if known.any() else None),
    }


def _sum_metrics(rows: list[dict]) -> dict:
    count_keys = ("known", "gt_positive", "gt_negative", "present_calls", "present_tp",
                  "present_fp", "absent_calls", "absent_correct", "review_calls", "review_tp",
                  "review_fp", "strict_decision_calls", "strict_mismatches", "any_alert_calls",
                  "unresolved_known")
    total = {key: sum(int(row[key]) for row in rows) for key in count_keys}
    div = lambda n, d: n / d if d else None
    total.update({
        "present_precision": div(total["present_tp"], total["present_calls"]),
        "present_sensitivity": div(total["present_tp"], total["gt_positive"]),
        "absent_npv": div(total["absent_correct"], total["absent_calls"]),
        "review_precision": div(total["review_tp"], total["review_calls"]),
        "review_sensitivity": div(total["review_tp"], total["gt_positive"]),
        "strict_mismatch_rate": div(total["strict_mismatches"], total["strict_decision_calls"]),
        "strict_accuracy": (1 - div(total["strict_mismatches"], total["strict_decision_calls"])
                            if total["strict_decision_calls"] else None),
        "any_alert_precision": div(total["present_tp"] + total["review_tp"], total["any_alert_calls"]),
        "any_alert_sensitivity": div(total["present_tp"] + total["review_tp"], total["gt_positive"]),
        "unresolved_rate": div(total["unresolved_known"], total["known"]),
    })
    return total


def _region_and_evidence(report: dict) -> tuple[dict, dict]:
    gt = report.get("ground_truth") or {}
    gt_rows = (gt.get("classification") or {}).get("table") or []
    pred_rows = (report.get("classification") or {}).get("table") or []
    pred = {(str(row.get("disease")), str(row.get("region"))): row
            for row in pred_rows if row.get("region") != "Image-level only"}
    region = {}
    evidence = {}
    for row in gt_rows:
        disease, region_name = str(row.get("disease")), str(row.get("region"))
        if not region_name:
            continue
        stats = region.setdefault(disease, {"gt_cells": 0, "predicted_cells": 0,
                                            "matched_cells": 0, "correct_cells": 0,
                                            "mismatched_cells": 0})
        stats["gt_cells"] += 1
        match = pred.get((disease, region_name))
        if match is not None:
            stats["predicted_cells"] += 1
            stats["matched_cells"] += 1
            if str(match.get("state")) == str(row.get("state")):
                stats["correct_cells"] += 1
            else:
                stats["mismatched_cells"] += 1
        gt_concepts = ({str(x.get("concept")) for x in row.get("evidence", []) if x.get("concept")}
                       if row.get("state") == "present" else set())
        pred_concepts = ({str(x.get("concept")) for x in (match or {}).get("evidence", [])
                          if x.get("concept")}
                         if match is not None and match.get("state") == "present" else set())
        ev = evidence.setdefault(disease, {"gt_positive_region_cells": 0, "matched_region_cells": 0,
                                           "gt_concepts": 0, "pred_concepts": 0,
                                           "concept_tp": 0, "concept_fp": 0, "concept_fn": 0})
        ev["gt_positive_region_cells"] += int(row.get("state") == "present")
        ev["gt_concepts"] += len(gt_concepts)
        if row.get("state") == "present" and match is not None:
            ev["matched_region_cells"] += 1
        ev["pred_concepts"] += len(pred_concepts)
        ev["concept_tp"] += len(gt_concepts & pred_concepts)
        ev["concept_fp"] += len(pred_concepts - gt_concepts)
        ev["concept_fn"] += len(gt_concepts - pred_concepts)
    for row in region.values():
        row["region_coverage"] = row["matched_cells"] / row["gt_cells"] if row["gt_cells"] else None
        row["region_accuracy_when_emitted"] = (row["correct_cells"] / row["matched_cells"]
                                                 if row["matched_cells"] else None)
    for row in evidence.values():
        p = row["concept_tp"] / (row["concept_tp"] + row["concept_fp"]) if row["concept_tp"] + row["concept_fp"] else None
        r = row["concept_tp"] / row["gt_concepts"] if row["gt_concepts"] else None
        row["concept_precision"] = p
        row["concept_recall"] = r
        row["concept_f1"] = (2 * p * r / (p + r) if p is not None and r is not None and p + r
                              else 0.0 if row["gt_concepts"] > 0 else None)
    return region, evidence


def _temporal(report: dict) -> dict[str, dict]:
    gt_rows = ((report.get("ground_truth") or {}).get("interval_table") or [])
    pred_rows = report.get("interval_changes") or []
    gt_by_disease: dict[str, set[str]] = {}
    pred_by_disease: dict[str, set[str]] = {}
    for row in gt_rows:
        gt_by_disease.setdefault(str(row.get("disease")), set()).add(str(row.get("change")))
    for row in pred_rows:
        disease, change = str(row.get("disease")), str(row.get("change"))
        pred_by_disease.setdefault(disease, set()).add(change)
    out = {}
    for disease, reference in gt_by_disease.items():
        predicted = pred_by_disease.get(disease, set())
        tp = len(reference & predicted)
        ref_direct = reference & {"stable", "improved", "worsened"}
        pred_direct = predicted & {"stable", "improved", "worsened"}
        ref_endpoint = reference & {"new", "resolved"}
        pred_endpoint = predicted & {"new", "resolved"}
        out[disease] = {"gt_annotated_states": len(reference),
                        "predicted_states": len(predicted), "matched_states": tp,
                        "missed_gt_states": len(reference - predicted),
                        "extra_predicted_states": len(predicted - reference),
                        "direct_gt_states": len(ref_direct),
                        "direct_predicted_states": len(pred_direct),
                        "direct_matched_states": len(ref_direct & pred_direct),
                        "direct_missed_gt_states": len(ref_direct - pred_direct),
                        "direct_extra_predicted_states": len(pred_direct - ref_direct),
                        "direct_annotated_pairs": int(bool(ref_direct)),
                        "direct_exact_state_set_match": int(ref_direct == pred_direct) if ref_direct else 0,
                        "endpoint_gt_states": len(ref_endpoint),
                        "endpoint_predicted_states": len(pred_endpoint),
                        "endpoint_matched_states": len(ref_endpoint & pred_endpoint),
                        "endpoint_missed_gt_states": len(ref_endpoint - pred_endpoint),
                        "endpoint_extra_predicted_states": len(pred_endpoint - ref_endpoint),
                        "endpoint_annotated_pairs": int(bool(ref_endpoint)),
                        "endpoint_exact_state_set_match": int(ref_endpoint == pred_endpoint) if ref_endpoint else 0,
                        "new_predicted_states": len(predicted & {"new"}),
                        "resolved_predicted_states": len(predicted & {"resolved"}),
                        "state_recall": tp / len(reference) if reference else None,
                        "exact_change_set_match": int(reference == predicted)}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--trial", type=Path, default=DEFAULT_TRIAL)
    parser.add_argument("--test-pred-dump", type=Path, default=DEFAULT_DUMP)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    with np.load(args.test_pred_dump, allow_pickle=False) as dump:
        source_image_ids = dump["image_id"].astype(str)
        source_targets = dump["image_target"]
        source_probs = dump["image_prob"]
    first_row: dict[str, int] = {}
    unique_indices = []
    for i, image_id in enumerate(source_image_ids):
        if image_id not in first_row:
            first_row[image_id] = i
            unique_indices.append(i)
        else:
            j = first_row[image_id]
            if (not np.array_equal(source_targets[i], source_targets[j])
                    or not np.array_equal(source_probs[i], source_probs[j])):
                raise SystemExit(f"non-identical duplicate Stage 2 diagnostic rows for {image_id}")
    unique_indices = np.asarray(unique_indices, dtype=np.int64)
    image_ids = source_image_ids[unique_indices]
    targets = source_targets[unique_indices]
    duplicate_rows = int(len(source_image_ids) - len(image_ids))
    image_index = {image_id: i for i, image_id in enumerate(image_ids)}
    names = [str(x) for x in json.loads((ROOT / "data/mimic_label_map.json").read_text(encoding="utf-8")).values()]
    disease_rows: dict[str, dict] = {}
    regional: dict[str, dict] = {}
    evidence: dict[str, dict] = {}
    temporal: dict[str, dict] = {}
    image_only: dict[str, dict] = {}
    changed = {"known_disease_states": 0, "present_to_review_or_unknown": 0,
               "unknown_to_present": 0, "review_added": 0}
    transitions: dict[str, int] = {}
    changed_examples = []
    report_n = 0
    report_ids = set()

    with args.baseline.open(encoding="utf-8") as old_f, args.trial.open(encoding="utf-8") as new_f:
        for line_no, (old_line, new_line) in enumerate(zip(old_f, new_f), 1):
            old, new = json.loads(old_line), json.loads(new_line)
            iid = str(new.get("image_id"))
            if iid != str(old.get("image_id")):
                raise SystemExit(f"report order mismatch on row {line_no}: {old.get('image_id')} vs {iid}")
            ix = image_index.get(iid)
            if ix is None:
                raise SystemExit(f"image {iid} absent from the Stage 2 test label dump")
            report_ids.add(iid)
            y = targets[ix]
            old_states, new_states = _states(old), _states(new)
            local_changed = []
            for table_row in (new.get("classification") or {}).get("table", []):
                if table_row.get("region") != "Image-level only":
                    continue
                disease = str(table_row.get("disease"))
                if disease not in names or disease == NO_FINDING:
                    continue
                label = int(y[names.index(disease)])
                if label not in (0, 1):
                    continue
                item = image_only.setdefault(disease, {"gt_positive": 0, "gt_negative": 0,
                                                        "image_only_present": 0,
                                                        "image_only_review": 0,
                                                        "present_gt_positive": 0,
                                                        "present_gt_negative": 0,
                                                        "review_gt_positive": 0,
                                                        "review_gt_negative": 0})
                item["gt_positive" if label == 1 else "gt_negative"] += 1
                if table_row.get("state") == "present":
                    item["image_only_present"] += 1
                    item["present_gt_positive" if label == 1 else "present_gt_negative"] += 1
                elif table_row.get("state") == "review":
                    item["image_only_review"] += 1
                    item["review_gt_positive" if label == 1 else "review_gt_negative"] += 1
            for j, disease in enumerate(names):
                if disease == NO_FINDING:
                    continue
                gt = int(y[j])
                if gt not in (0, 1):
                    continue
                old_state = old_states.get(disease, "unknown")
                new_state = new_states.get(disease, "unknown")
                transition = f"{old_state} -> {new_state}"
                transitions[transition] = transitions.get(transition, 0) + 1
                for bucket, state in (("baseline", old_state), ("trial", new_state)):
                    row = disease_rows.setdefault(disease, {"baseline": [], "trial": []})
                    row[bucket].append((np.asarray([gt]), np.asarray([state])))
                if old_state != new_state:
                    changed["known_disease_states"] += 1
                    if old_state == "present" and new_state in {"review", "unknown"}:
                        changed["present_to_review_or_unknown"] += 1
                    if old_state == "unknown" and new_state == "present":
                        changed["unknown_to_present"] += 1
                    if old_state != "review" and new_state == "review":
                        changed["review_added"] += 1
                    local_changed.append({"disease": disease, "gt": gt,
                                          "baseline": old_state, "trial": new_state})
            if local_changed and len(changed_examples) < 500:
                changed_examples.append({"image_id": iid, "changes": local_changed})

            reg, ev = _region_and_evidence(new)
            for disease, item in reg.items():
                dest = regional.setdefault(disease, {k: 0 for k in item if not k.endswith("coverage") and not k.endswith("when_emitted")})
                for key, value in item.items():
                    if key in dest:
                        dest[key] += int(value)
            for disease, item in ev.items():
                dest = evidence.setdefault(disease, {k: 0 for k in item if k not in {"concept_precision", "concept_recall", "concept_f1"}})
                for key, value in item.items():
                    if key in dest:
                        dest[key] += int(value)
            for disease, item in _temporal(new).items():
                dest = temporal.setdefault(disease, {k: 0 for k in item if k not in {
                    "state_recall", "exact_change_set_match", "direct_exact_state_set_match",
                    "endpoint_exact_state_set_match"}})
                for key, value in item.items():
                    if key in dest:
                        dest[key] += int(value)
                dest["annotated_pairs"] = dest.get("annotated_pairs", 0) + 1
                dest["exact_change_set_matches"] = (
                    dest.get("exact_change_set_matches", 0) + int(item["exact_change_set_match"]))
                dest["direct_exact_state_set_matches"] = (
                    dest.get("direct_exact_state_set_matches", 0)
                    + int(item["direct_exact_state_set_match"]))
                dest["endpoint_exact_state_set_matches"] = (
                    dest.get("endpoint_exact_state_set_matches", 0)
                    + int(item["endpoint_exact_state_set_match"]))
            report_n += 1

        if old_f.readline() or new_f.readline():
            raise SystemExit("baseline and trial report files contain different numbers of rows")

    if len(report_ids) != report_n:
        raise SystemExit(f"duplicate image IDs in report stream: rows={report_n}, unique={len(report_ids)}")
    test_ids = set(image_ids.tolist())

    classification = []
    for disease, groups in disease_rows.items():
        item = {"disease": disease}
        for bucket in ("baseline", "trial"):
            yy = np.concatenate([x[0] for x in groups[bucket]]) if groups[bucket] else np.array([], dtype=np.int8)
            ss = np.concatenate([x[1] for x in groups[bucket]]) if groups[bucket] else np.array([], dtype=str)
            metrics = _state_counts(yy, ss)
            item.update({f"{bucket}_{k}": v for k, v in metrics.items()})
        classification.append(item)

    for disease, item in regional.items():
        item["disease"] = disease
        item["region_coverage"] = item["matched_cells"] / item["gt_cells"] if item["gt_cells"] else None
        item["region_accuracy_when_emitted"] = item["correct_cells"] / item["matched_cells"] if item["matched_cells"] else None
    for disease, item in evidence.items():
        item["disease"] = disease
        p = item["concept_tp"] / (item["concept_tp"] + item["concept_fp"]) if item["concept_tp"] + item["concept_fp"] else None
        r = item["concept_tp"] / item["gt_concepts"] if item["gt_concepts"] else None
        item.update({"concept_precision": p, "concept_recall": r,
                     "concept_f1": (2*p*r/(p+r) if p is not None and r is not None and p+r
                                    else 0.0 if item["gt_concepts"] > 0 else None)})
    for disease, item in temporal.items():
        item["disease"] = disease
        item["state_recall"] = item["matched_states"] / item["gt_annotated_states"] if item["gt_annotated_states"] else None
        item["state_precision"] = item["matched_states"] / item["predicted_states"] if item["predicted_states"] else None
        item["exact_change_set_match_rate"] = item["exact_change_set_matches"] / item["annotated_pairs"] if item["annotated_pairs"] else None
        item["direct_state_precision"] = item["direct_matched_states"] / item["direct_predicted_states"] if item["direct_predicted_states"] else None
        item["direct_state_recall"] = item["direct_matched_states"] / item["direct_gt_states"] if item["direct_gt_states"] else None
        item["direct_exact_state_set_match_rate"] = (
            item["direct_exact_state_set_matches"] / item["direct_annotated_pairs"]
            if item["direct_annotated_pairs"] else None)
        item["endpoint_state_precision"] = item["endpoint_matched_states"] / item["endpoint_predicted_states"] if item["endpoint_predicted_states"] else None
        item["endpoint_state_recall"] = item["endpoint_matched_states"] / item["endpoint_gt_states"] if item["endpoint_gt_states"] else None
        item["endpoint_exact_state_set_match_rate"] = (
            item["endpoint_exact_state_set_matches"] / item["endpoint_annotated_pairs"]
            if item["endpoint_annotated_pairs"] else None)
    for disease, item in image_only.items():
        item["disease"] = disease
        item["present_precision"] = (item["present_gt_positive"] / item["image_only_present"]
                                      if item["image_only_present"] else None)
        item["review_precision"] = (item["review_gt_positive"] / item["image_only_review"]
                                     if item["image_only_review"] else None)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(args.out_dir / "report_gt_image_mismatch_by_disease.csv", classification)
    _write_csv(args.out_dir / "report_gt_region_mismatch.csv", list(regional.values()))
    _write_csv(args.out_dir / "report_gt_evidence_overlap.csv", list(evidence.values()))
    _write_csv(args.out_dir / "report_gt_temporal_mismatch.csv", list(temporal.values()))
    _write_csv(args.out_dir / "report_gt_image_only_calls.csv", list(image_only.values()))
    (args.out_dir / "report_gt_changed_examples.json").write_text(
        json.dumps(changed_examples, indent=2, ensure_ascii=False), encoding="utf-8")

    pathology_rows = [r for r in classification if r["disease"] != SUPPORT_DEVICES]
    device_rows = [r for r in classification if r["disease"] == SUPPORT_DEVICES]
    def aggregate(rows: list[dict], prefix: str) -> dict:
        y, state = [], []
        for row in rows:
            y.extend([row[f"{prefix}_gt_positive"], row[f"{prefix}_gt_negative"]])
        # Reconstruct aggregate from raw counts rather than averaging disease metrics.
        count = lambda key: sum(int(row[f"{prefix}_{key}"]) for row in rows)
        pos, neg = count("gt_positive"), count("gt_negative")
        calls = count("present_calls") + count("absent_calls")
        mismatch = count("strict_mismatches")
        alert_calls = count("present_calls") + count("review_calls")
        alert_tp = count("present_tp") + count("review_tp")
        alert_fp = count("present_fp") + count("review_fp")
        return {"known": count("known"), "positive_labels": pos, "negative_labels": neg,
                "present_calls": count("present_calls"), "present_precision": count("present_tp")/count("present_calls") if count("present_calls") else None,
                "present_sensitivity": count("present_tp")/pos if pos else None,
                "review_calls": count("review_calls"), "review_precision": count("review_tp")/count("review_calls") if count("review_calls") else None,
                "review_sensitivity": count("review_tp")/pos if pos else None,
                "combined_alert_calls": alert_calls,
                "combined_alert_precision": alert_tp / alert_calls if alert_calls else None,
                "combined_alert_sensitivity": alert_tp / pos if pos else None,
                "combined_alert_specificity": (neg - alert_fp) / neg if neg else None,
                "strict_decisions": calls, "strict_mismatches": mismatch,
                "strict_mismatch_rate": mismatch/calls if calls else None,
                "strict_decision_coverage": calls / count("known") if count("known") else None,
                "strict_accuracy": 1-mismatch/calls if calls else None,
                "unresolved": count("unresolved_known"), "unresolved_rate": count("unresolved_known")/count("known") if count("known") else None}

    summary = {
        "report_rows": report_n,
        "test_dump_source_rows": int(len(source_image_ids)),
        "test_dump_unique_images": int(len(image_ids)),
        "test_dump_duplicate_rows_removed": duplicate_rows,
        "test_images_missing_from_report_jsonl": int(len(test_ids - report_ids)),
        "report_ids_missing_from_test_dump": int(len(report_ids - test_ids)),
        "report_coverage_of_test_diagnostic_unique_images": report_n / len(image_ids) if len(image_ids) else None,
        "explicit_label_protocol": "image target 0/1 only; -100 excluded; No Finding excluded from disease metrics",
        "groups": {
            "12_pathologies": {"baseline": aggregate(pathology_rows, "baseline"),
                               "trial": aggregate(pathology_rows, "trial")},
            "support_devices_separate": {"baseline": aggregate(device_rows, "baseline"),
                                         "trial": aggregate(device_rows, "trial")},
        },
        "changed_known_disease_states_baseline_to_trial": changed,
        "state_transition_counts": transitions,
        "region_metrics_trial": regional,
        "evidence_metrics_trial": evidence,
        "temporal_metrics_trial": temporal,
        "image_only_calls_trial": image_only,
        "caveat": "Image-level labels are explicit CheXpert report labels, not independent radiologist adjudication. The report-side GT region/concept/progression tables inherit the local MIMIC label construction and should not be interpreted as independent clinical review.",
    }
    (args.out_dir / "report_gt_mismatch_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"reports": report_n, "image_metrics": summary["groups"],
                      "state_changes": changed,
                      "region_diseases": len(regional), "evidence_diseases": len(evidence),
                      "temporal_diseases": len(temporal)}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
