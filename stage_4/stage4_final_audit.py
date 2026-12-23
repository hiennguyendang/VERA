"""Offline Stage-4 evidence and loader audits from saved predictions only.

This script does not train a model or run inference. It compares stored Stage 2/Stage 3/M5
artifacts, excludes masked concept labels from metrics, and writes auditable CSV/JSON
summaries under data/m5_stage4_policy_dedup_v2/final_audit/.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "m5_stage4_policy_dedup_v2" / "final_audit"
sys.path.insert(0, str(ROOT / "stage_2" / "src"))
import constants as STAGE2C  # noqa: E402


VAL_DUMP = ROOT / "LOGS/local_paper_b64_w8/diagnostics/stage2/stage2v2_vera_graph_lse_det.val.pred.npz"
TEST_DUMP = ROOT / "LOGS/local_paper_b64_w8/diagnostics/stage2/stage2v2_vera_graph_lse_det.test.pred.npz"
CONCEPT_GATE = ROOT / "data/stage2_concept_gate.json"
DISEASE_THRESHOLDS = ROOT / "data/m5_disease_thresholds.json"
TEST_REPORTS = ROOT / "data/m5_full_test_kl0025_dist0500/m5_reports.final_calibrated.full.jsonl"
STAGE3_MANIFEST = ROOT / "data/stage3_labels/manifest.jsonl"
PAIRS = ROOT / "data/stage3_labels/stage2_pairs.jsonl"
STAGE2_LABELS = ROOT / "data/stage2_labels_detector_v2"
STAGE3_OUTPUT = ROOT / "data/m5_full_test_kl0025_dist0500/stage3_pred.test.full.jsonl"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def unique_image_rows(ids: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    first: dict[str, int] = {}
    for i, image_id in enumerate(ids.astype(str)):
        first.setdefault(str(image_id), i)
    keep = np.zeros(len(ids), dtype=bool)
    keep[list(first.values())] = True
    return keep, first


def concept_audit() -> None:
    with np.load(TEST_DUMP, allow_pickle=False) as dump:
        image_ids = dump["image_id"].astype(str)
        unique_images, first = unique_image_rows(image_ids)
        probs = dump["concept_prob"]
        targets = dump["concept_target"]
        image_index = dump["concept_image_index"]
        region_index = dump["concept_region_index"]

    concepts = read_json(ROOT / "data/stage2_concept_space.json")["concepts"]
    names = [item["name"] for item in concepts]
    name_to_index = {name: i for i, name in enumerate(names)}
    mapped_indices = {int(item["idx"]) for item in concepts if item.get("chexpert")}
    region_names = STAGE2C.REGION_NAMES

    # Region/concept targets are aligned with the row indices in the NPZ dump.
    unique_region_rows = unique_images[image_index]
    row_lookup: dict[tuple[str, int], int] = {}
    rows_by_region: dict[int, np.ndarray] = {}
    region_index_arr = np.asarray(region_index)
    for region in range(len(region_names)):
        rows_by_region[region] = np.flatnonzero(unique_region_rows & (region_index_arr == region))
        for row in rows_by_region[region]:
            image_id = str(image_ids[int(image_index[row])])
            row_lookup[(image_id, region)] = int(row)

    # Evaluate every validation-supported region/concept display gate on test labels.
    gate = read_json(CONCEPT_GATE)["region_by_name"]
    gate_summary: dict[str, dict] = {}
    gate_rows: list[dict] = []
    for group, selected in (
        ("crosswalk-mapped (47 concepts)", mapped_indices),
        ("outside crosswalk (22 concepts)", set(range(len(names))) - mapped_indices),
    ):
        totals = defaultdict(int)
        for region_name, entries in gate.items():
            region = region_names.index(region_name)
            region_rows = rows_by_region[region]
            for concept_name, item in entries.items():
                concept = name_to_index[concept_name]
                if concept not in selected or not item.get("allowed_for_why"):
                    continue
                threshold = item.get("present_threshold")
                if threshold is None:
                    continue
                y = targets[region_rows, concept]
                p = probs[region_rows, concept]
                known = (y == 0) | (y == 1)
                call = p >= float(threshold)
                tp = int((call & (y == 1)).sum())
                fp = int((call & (y == 0)).sum())
                fn = int(((~call) & (y == 1)).sum())
                tn = int(((~call) & (y == 0)).sum())
                vals = {
                    "supported_region_concept_pairs": 1,
                    "eligible_region_image_cells": len(y),
                    "explicit_positive_labels": int((y == 1).sum()),
                    "explicit_negative_labels": int((y == 0).sum()),
                    "unknown_labels_excluded": int((~known).sum()),
                    "calls_all_labels": int(call.sum()),
                    "calls_on_known_labels": int((call & known).sum()),
                    "calls_on_unknown_labels_excluded": int((call & ~known).sum()),
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "tn": tn,
                }
                for key, value in vals.items():
                    totals[key] += value
                gate_rows.append({
                    "crosswalk_group": group,
                    "region": region_name,
                    "concept": concept_name,
                    "validation_cutoff": threshold,
                    **vals,
                    "known_label_precision": tp / (tp + fp) if tp + fp else "",
                    "known_label_sensitivity": tp / (tp + fn) if tp + fn else "",
                    "known_label_specificity": tn / (tn + fp) if tn + fp else "",
                })
        tp, fp, fn, tn = (totals[k] for k in ("tp", "fp", "fn", "tn"))
        totals["known_label_precision"] = tp / (tp + fp) if tp + fp else None
        totals["known_label_sensitivity"] = tp / (tp + fn) if tp + fn else None
        totals["known_label_specificity"] = tn / (tn + fp) if tn + fp else None
        gate_summary[group] = dict(totals)
    write_csv(OUT / "concept_gate_test_by_pair.csv", gate_rows)

    # Check concepts actually emitted in the saved reports against their exact
    # region/concept targets. -100 is counted as unknown, never as a false positive.
    claim_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    disease_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    seen: set[tuple[str, str, str, str]] = set()
    report_count = 0
    missing_target_rows = 0
    for line in TEST_REPORTS.open(encoding="utf-8"):
        report = json.loads(line)
        report_count += 1
        image_id = str(report["image_id"])
        for finding in report.get("current_findings", []):
            disease = str(finding.get("disease", ""))
            for region_row in finding.get("regions", []):
                region_name = str(region_row.get("region", ""))
                if region_name not in region_names:
                    continue
                region = region_names.index(region_name)
                for evidence in region_row.get("concepts", []):
                    concept_name = str(evidence.get("concept", ""))
                    if concept_name not in name_to_index:
                        continue
                    key = (image_id, disease, region_name, concept_name)
                    if key in seen:
                        continue
                    seen.add(key)
                    concept = name_to_index[concept_name]
                    group = "crosswalk-mapped (47 concepts)" if concept in mapped_indices else "outside crosswalk (22 concepts)"
                    row = row_lookup.get((image_id, region))
                    if row is None:
                        missing_target_rows += 1
                        claim_counts[group]["missing_target_row"] += 1
                        disease_counts[disease]["missing_target_row"] += 1
                        continue
                    target = int(targets[row, concept])
                    claim_counts[group]["claims"] += 1
                    disease_counts[disease]["claims"] += 1
                    if target == 1:
                        claim_counts[group]["matched_positive"] += 1
                        disease_counts[disease]["matched_positive"] += 1
                    elif target == 0:
                        claim_counts[group]["explicit_negative"] += 1
                        disease_counts[disease]["explicit_negative"] += 1
                    else:
                        claim_counts[group]["unknown_excluded"] += 1
                        disease_counts[disease]["unknown_excluded"] += 1

    evidence_rows = []
    for disease, values in disease_counts.items():
        matched = values["matched_positive"]
        negative = values["explicit_negative"]
        unknown = values["unknown_excluded"]
        known = matched + negative
        evidence_rows.append({
            "disease": disease,
            "report_evidence_instances": values["claims"],
            "matched_explicit_positive": matched,
            "explicit_negative_conflicts": negative,
            "unknown_minus100_excluded": unknown,
            "known_label_coverage": known / values["claims"] if values["claims"] else "",
            "precision_on_known_labels_only": matched / known if known else "",
        })
    write_csv(OUT / "report_concept_evidence_by_disease.csv", evidence_rows)

    actual_summary = {}
    for group, values in claim_counts.items():
        matched = values["matched_positive"]
        negative = values["explicit_negative"]
        unknown = values["unknown_excluded"]
        known = matched + negative
        actual_summary[group] = {
            **dict(values),
            "known_label_instances": known,
            "known_label_coverage": known / values["claims"] if values["claims"] else None,
            "precision_on_known_labels_only": matched / known if known else None,
            "unknown_fraction_excluded": unknown / values["claims"] if values["claims"] else None,
        }
    save_json(OUT / "report_concept_evidence_summary.json", {
        "report_records": report_count,
        "deduplicated_evidence_instances_by_image_disease_region_concept": len(seen),
        "claims_missing_target_row": missing_target_rows,
        "crosswalk_concepts": len(mapped_indices),
        "outside_crosswalk_concepts": len(names) - len(mapped_indices),
        "report_claims_by_crosswalk_group": actual_summary,
        "validation_gate_test_diagnostic_by_crosswalk_group": gate_summary,
        "label_contract": "concept_target 1/0 evaluated; -100 excluded from precision/recall/specificity",
        "test_status": "exploratory; test split previously inspected",
    })


def regional_gate_audit() -> None:
    thresholds = read_json(DISEASE_THRESHOLDS)
    gate_by_region = thresholds["thresholds"]["region_by_name"]
    with np.load(VAL_DUMP, allow_pickle=False) as dump:
        ids = dump["image_id"].astype(str)
        unique_images, _ = unique_image_rows(ids)
        row_images = dump["region_image_index"]
        keep = unique_images[row_images]
        regions = dump["region_index"][keep]
        probabilities = dump["region_prob"][keep]
        targets = dump["region_target"][keep]
        patients = dump["region_patient_id"][keep].astype(str)

    cell_rows = []
    summary = []
    threshold_grid = np.linspace(0.01, 0.99, 99)
    for disease_index, disease in enumerate(STAGE2C.CHEX_NAMES):
        disease_totals = {"positive": 0, "negative": 0, "unknown": 0}
        present_pairs = absent_pairs = 0
        deduplicated_present_pairs = 0
        deduplicated_absent_pairs = 0
        for region_index, region in enumerate(STAGE2C.REGION_NAMES):
            mask = regions == region_index
            y = targets[mask, disease_index]
            p = probabilities[mask, disease_index]
            patient = patients[mask]
            known = (y == 0) | (y == 1)
            positives = int((y == 1).sum())
            negatives = int((y == 0).sum())
            unknown = int((~known).sum())
            unique_patients = int(np.unique(patient[known]).size)
            y_known = y[known]
            p_known = p[known]
            patient_known = patient[known]
            fitted_threshold = None
            fitted_stats = None
            fitted_absent_threshold = None
            fitted_absent_stats = None
            if negatives >= 30 and unique_patients >= 30:
                for candidate in threshold_grid:
                    call = p_known >= candidate
                    n_call = int(call.sum())
                    call_patients = int(np.unique(patient_known[call]).size)
                    if n_call < 30 or call_patients < 30:
                        continue
                    tp = int((call & (y_known == 1)).sum())
                    fp = int((call & (y_known == 0)).sum())
                    tn = int(((~call) & (y_known == 0)).sum())
                    ppv = tp / (tp + fp) if tp + fp else 0.0
                    specificity = tn / negatives if negatives else 0.0
                    if ppv >= 0.90 and specificity >= 0.90:
                        fitted_threshold = float(candidate)
                        fitted_stats = {
                            "calls": n_call,
                            "call_patients": call_patients,
                            "ppv": ppv,
                            "specificity": specificity,
                        }
                        break
            if fitted_threshold is not None:
                deduplicated_present_pairs += 1
                for candidate in threshold_grid:
                    if candidate >= fitted_threshold:
                        break
                    absent_call = p_known <= candidate
                    n_absent = int(absent_call.sum())
                    absent_patients = int(np.unique(patient_known[absent_call]).size)
                    if n_absent < 30 or absent_patients < 30:
                        continue
                    tn_absent = int((absent_call & (y_known == 0)).sum())
                    npv = tn_absent / n_absent if n_absent else 0.0
                    if npv >= 0.95:
                        fitted_absent_threshold = float(candidate)
                        fitted_absent_stats = {
                            "calls": n_absent,
                            "call_patients": absent_patients,
                            "npv": npv,
                        }
                if fitted_absent_threshold is not None:
                    deduplicated_absent_pairs += 1
            if negatives < 30:
                fit_reason = "fewer_than_30_explicit_negatives"
            elif unique_patients < 30:
                fit_reason = "fewer_than_30_patients_with_known_labels"
            elif fitted_threshold is None:
                fit_reason = "no_cutoff_passed_joint_quality_and_call_support"
            else:
                fit_reason = "supported"
            if fitted_threshold is None:
                absent_fit_reason = "present_gate_not_supported"
            elif fitted_absent_threshold is None:
                absent_fit_reason = "no_cutoff_passed_npv_and_call_support"
            else:
                absent_fit_reason = "supported"
            item = gate_by_region.get(region, {}).get(disease, {})
            present_supported = bool(item.get("present_supported"))
            absent_supported = bool(item.get("absent_supported"))
            present_pairs += present_supported
            absent_pairs += absent_supported
            disease_totals["positive"] += positives
            disease_totals["negative"] += negatives
            disease_totals["unknown"] += unknown
            cell_rows.append({
                "disease": disease,
                "region": region,
                "deduplicated_val_positive": positives,
                "deduplicated_val_negative": negatives,
                "deduplicated_val_unknown": unknown,
                "deduplicated_val_unique_patients_with_known_label": unique_patients,
                "saved_gate_fit_n": item.get("n", 0),
                "saved_gate_fit_positive": item.get("positive_labels", 0),
                "saved_gate_fit_negative": item.get("negative_labels", 0),
                "present_supported": present_supported,
                "present_threshold": item.get("present_threshold"),
                "deduplicated_refit_present_supported": fitted_threshold is not None,
                "deduplicated_refit_present_threshold": fitted_threshold,
                "deduplicated_refit_present_calls": (fitted_stats or {}).get("calls"),
                "deduplicated_refit_present_call_patients": (fitted_stats or {}).get("call_patients"),
                "deduplicated_refit_present_ppv": (fitted_stats or {}).get("ppv"),
                "deduplicated_refit_present_specificity": (fitted_stats or {}).get("specificity"),
                "deduplicated_refit_status": fit_reason,
                "absent_supported": absent_supported,
                "absent_threshold": item.get("absent_threshold"),
                "deduplicated_refit_absent_supported": fitted_absent_threshold is not None,
                "deduplicated_refit_absent_threshold": fitted_absent_threshold,
                "deduplicated_refit_absent_calls": (fitted_absent_stats or {}).get("calls"),
                "deduplicated_refit_absent_call_patients": (fitted_absent_stats or {}).get("call_patients"),
                "deduplicated_refit_absent_npv": (fitted_absent_stats or {}).get("npv"),
                "deduplicated_refit_absent_status": absent_fit_reason,
            })
        summary.append({
            "disease": disease,
            "regions_with_present_threshold": present_pairs,
            "regions_with_absent_threshold": absent_pairs,
            "deduplicated_refit_regions_with_present_threshold": deduplicated_present_pairs,
            "deduplicated_refit_regions_with_absent_threshold": deduplicated_absent_pairs,
            "possible_region_disease_cells": len(STAGE2C.REGION_NAMES),
            "deduplicated_val_region_positive_labels": disease_totals["positive"],
            "deduplicated_val_region_negative_labels": disease_totals["negative"],
            "deduplicated_val_region_unknown_labels": disease_totals["unknown"],
        })
    write_csv(OUT / "regional_gate_validation_by_cell.csv", cell_rows)
    write_csv(OUT / "regional_gate_validation_by_disease.csv", summary)


def stage3_zero_common_region_audit() -> None:
    stage2_manifest = []
    stage2_index: dict[str, int] = {}
    for i, line in enumerate((STAGE2_LABELS / "manifest.jsonl").open(encoding="utf-8")):
        item = json.loads(line)
        stage2_manifest.append(item)
        if item.get("ok", True):
            stage2_index[str(item["image_id"])] = i
    present_mask = np.load(STAGE2_LABELS / "present_mask_det.npy", mmap_mode="r")

    prior_by_image = {}
    for line in PAIRS.open(encoding="utf-8"):
        item = json.loads(line)
        prior_by_image[str(item["image_id"])] = (
            str(item["prior_image_id"]), bool(item.get("same_view", True)))

    skipped = defaultdict(int)
    dataset_rows = []
    for manifest_index, line in enumerate(STAGE3_MANIFEST.open(encoding="utf-8")):
        item = json.loads(line)
        if not item.get("ok", True):
            continue
        if str(item.get("split", "")).lower() != "test":
            skipped["other_split"] += 1
            continue
        if int(item.get("n_cued", 0) or 0) <= 0:
            skipped["no_temporal_cue"] += 1
            continue
        current_id = str(item["image_id"])
        pair = prior_by_image.get(current_id)
        if pair is None:
            skipped["no_previous_pair"] += 1
            continue
        previous_id, same_view = pair
        current_row = stage2_index.get(current_id)
        previous_row = stage2_index.get(previous_id)
        if current_row is None or previous_row is None:
            skipped["missing_detector_mask_row"] += 1
            continue
        current_n = int(np.asarray(present_mask[current_row]).sum())
        previous_n = int(np.asarray(present_mask[previous_row]).sum())
        shared_n = int((np.asarray(present_mask[current_row]) * np.asarray(present_mask[previous_row])).sum())
        dataset_rows.append({
            "manifest_index": manifest_index,
            "current_image_id": current_id,
            "previous_image_id": previous_id,
            "n_cued": int(item.get("n_cued", 0) or 0),
            "same_view": same_view,
            "current_detected_regions": current_n,
            "previous_detected_regions": previous_n,
            "shared_detector_regions": shared_n,
        })

    # This mirrors 4-infer.py: keep one deterministic manifest row per current ID,
    # then skip rows with no shared present regions before serializing predictions.
    by_current = {row["current_image_id"]: row for row in dataset_rows}
    expected_output_ids = {iid for iid, row in by_current.items() if row["shared_detector_regions"] > 0}
    saved_output_ids = {
        str(json.loads(line)["image_id"])
        for line in STAGE3_OUTPUT.open(encoding="utf-8")
    }
    if expected_output_ids != saved_output_ids:
        raise RuntimeError(
            "Reconstructed Stage 3 inference IDs do not match saved output: "
            f"expected-only={len(expected_output_ids - saved_output_ids)}, "
            f"saved-only={len(saved_output_ids - expected_output_ids)}")

    zero_rows = [row for row in by_current.values() if row["shared_detector_regions"] == 0]
    write_csv(OUT / "stage3_zero_common_detector_region_pairs.csv", zero_rows)
    save_json(OUT / "stage3_loader_reconstruction.json", {
        "candidate_rows_after_manifest_pair_and_detector_mask_checks": len(dataset_rows),
        "unique_candidate_current_images": len(by_current),
        "unique_candidates_with_zero_shared_detector_regions": len(zero_rows),
        "expected_serialized_current_images": len(expected_output_ids),
        "saved_stage3_output_current_images": len(saved_output_ids),
        "expected_and_saved_id_sets_identical": expected_output_ids == saved_output_ids,
        "filter_counts_before_candidate_rows": dict(skipped),
        "inference_behavior": "4-infer.py skips a pair when region_mask has no valid shared regions",
    })


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    concept_audit()
    regional_gate_audit()
    stage3_zero_common_region_audit()
    print(f"Wrote final saved-artifact audits to {OUT}")


if __name__ == "__main__":
    main()
