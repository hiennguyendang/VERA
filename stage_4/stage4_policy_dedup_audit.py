"""Deduplicate Stage-4 calibration rows and evaluate a risk-tier image policy.

This is a post-hoc policy audit using the frozen Stage 2 probability dump. It does
not retrain or infer Stage 2/Stage 3. Thresholds are selected on unique validation image
IDs, with patient-grouped folds used to audit support, then evaluated on the
unique test IDs. Test results are exploratory because this test cohort has
already been inspected in earlier Stage-4 trials.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VAL = ROOT / "LOGS/local_paper_b64_w8/diagnostics/stage2/stage2v2_vera_graph_lse_det.val.pred.npz"
DEFAULT_TEST = ROOT / "LOGS/local_paper_b64_w8/diagnostics/stage2/stage2v2_vera_graph_lse_det.test.pred.npz"
DEFAULT_METADATA = ROOT / "data/mimic-cxr-2.0.0-metadata.csv"
DEFAULT_TEST_IDS = ROOT / "data/m5_full_test/test_image_ids.txt"
DEFAULT_BASELINE_SUMMARY = ROOT / "data/m5_stage4_policy_trial/report_gt_mismatch_summary.json"
DEFAULT_BASELINE_DISEASES = ROOT / "data/m5_stage4_policy_trial/report_gt_image_mismatch_by_disease.csv"
DEFAULT_LABEL_MAP = ROOT / "data/mimic_label_map.json"
DEFAULT_OUT = ROOT / "data/m5_stage4_policy_dedup_v2"
NO_FINDING = "No Finding"
SUPPORT_DEVICES = "Support Devices"
PATHOLOGIES = None


def _load_dump(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        ids = archive["image_id"].astype(str)
        probs = archive["image_prob"].astype(np.float32)
        targets = archive["image_target"].astype(np.int8)
        patients = archive["patient_id"].astype(str)
    groups: dict[str, list[int]] = defaultdict(list)
    for i, image_id in enumerate(ids):
        groups[image_id].append(i)
    first = []
    duplicate_rows = 0
    for image_id, indices in groups.items():
        base = indices[0]
        for other in indices[1:]:
            if (not np.array_equal(probs[other], probs[base])
                    or not np.array_equal(targets[other], targets[base])
                    or patients[other] != patients[base]):
                raise ValueError(f"Non-identical duplicate prediction rows for {image_id} in {path}")
        first.append(base)
        duplicate_rows += len(indices) - 1
    first = np.asarray(first, dtype=np.int64)
    return {
        "image_id": ids[first], "prob": probs[first], "target": targets[first],
        "patient_id": patients[first], "source_rows": int(len(ids)),
        "duplicate_rows_removed": int(duplicate_rows),
    }


def _load_views(path: Path, wanted_ids: set[str]) -> dict[str, str]:
    views = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            image_id = (f"MIMIC_p{row['subject_id']}_s{row['study_id']}_"
                        f"{row['dicom_id']}")
            if image_id in wanted_ids:
                views[image_id] = str(row.get("ViewPosition") or "").strip().upper()
    return views


def _auc(prob: np.ndarray, target: np.ndarray) -> float | None:
    known = (target == 0) | (target == 1)
    p = np.asarray(prob[known], dtype=np.float64)
    y = np.asarray(target[known], dtype=np.int8)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if not n_pos or not n_neg:
        return None
    order = np.argsort(p, kind="mergesort")
    sorted_p = p[order]
    ranks = np.empty(len(p), dtype=np.float64)
    start = 0
    while start < len(p):
        stop = start + 1
        while stop < len(p) and sorted_p[stop] == sorted_p[start]:
            stop += 1
        ranks[order[start:stop]] = (start + 1 + stop) / 2.0
        start = stop
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _metrics(prob: np.ndarray, target: np.ndarray, patient: np.ndarray,
             threshold: float, direction: str = "high") -> dict:
    known = (target == 0) | (target == 1)
    p = prob[known]
    y = target[known]
    people = patient[known]
    call = p >= threshold if direction == "high" else p > threshold
    positive = y == 1
    negative = ~positive
    tp = int((call & positive).sum())
    fp = int((call & negative).sum())
    tn = int((~call & negative).sum())
    fn = int((~call & positive).sum())
    calls = tp + fp if direction == "high" else tn + fn
    neg_calls = tn + fn
    called_patients = people[p >= threshold] if direction == "high" else people[p <= threshold]
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "calls": calls,
        "patients": int(np.unique(called_patients).size),
        "precision": tp / calls if calls else None,
        "sensitivity": tp / (tp + fn) if tp + fn else None,
        "specificity": tn / (tn + fp) if tn + fp else None,
        "npv": tn / neg_calls if neg_calls else None,
        "n_positive": int(positive.sum()), "n_negative": int(negative.sum()),
    }


def _sweep(prob: np.ndarray, target: np.ndarray) -> dict:
    known = (target == 0) | (target == 1)
    p = np.asarray(prob[known], dtype=np.float64)
    y = np.asarray(target[known], dtype=np.int8)
    order = np.argsort(p, kind="mergesort")
    p, y = p[order], y[order]
    cutoffs, starts = np.unique(p, return_index=True)
    group_pos = np.add.reduceat((y == 1).astype(np.int64), starts)
    group_neg = np.add.reduceat((y == 0).astype(np.int64), starts)
    tp = np.cumsum(group_pos[::-1])[::-1]
    fp = np.cumsum(group_neg[::-1])[::-1]
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    fn, tn = n_pos - tp, n_neg - fp
    calls = tp + fp
    precision = np.divide(tp, calls, out=np.zeros_like(tp, dtype=float), where=calls > 0)
    sensitivity = tp / n_pos if n_pos else np.zeros_like(tp, dtype=float)
    specificity = tn / n_neg if n_neg else np.zeros_like(tn, dtype=float)
    pos_low, neg_low = np.cumsum(group_pos), np.cumsum(group_neg)
    npv_low = np.divide(neg_low, neg_low + pos_low,
                        out=np.zeros_like(neg_low, dtype=float), where=(neg_low + pos_low) > 0)
    return {"cutoffs": cutoffs, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "calls": calls, "precision": precision, "sensitivity": sensitivity,
            "specificity": specificity, "pos_low": pos_low, "neg_low": neg_low,
            "npv_low": npv_low, "n_positive": n_pos, "n_negative": n_neg}


def _fit_present(prob: np.ndarray, target: np.ndarray, patient: np.ndarray,
                 ppv_floor: float, specificity_floor: float,
                 min_support: int, min_calls: int, min_patients: int) -> tuple[float | None, dict | None]:
    known = (target == 0) | (target == 1)
    p, y, people = prob[known], target[known], patient[known]
    if (int((y == 1).sum()) < min_support or int((y == 0).sum()) < min_support
            or int(np.unique(people).size) < min_patients):
        return None, None
    sweep = _sweep(prob, target)
    candidates = np.flatnonzero((sweep["calls"] >= min_calls)
                                & (sweep["precision"] >= ppv_floor)
                                & (sweep["specificity"] >= specificity_floor))
    if len(candidates):
        i = int(candidates[0])
        threshold = float(sweep["cutoffs"][i])
        stats = _metrics(prob, target, patient, threshold)
        if stats["patients"] >= min_patients:
            return threshold, stats
    return None, None


def _fit_absent(prob: np.ndarray, target: np.ndarray, patient: np.ndarray,
                present_threshold: float | None, npv_floor: float,
                min_support: int, min_calls: int, min_patients: int) -> tuple[float | None, dict | None]:
    if present_threshold is None:
        return None, None
    known = (target == 0) | (target == 1)
    p, y, people = prob[known], target[known], patient[known]
    if int((y == 1).sum()) < min_support or int((y == 0).sum()) < min_support:
        return None, None
    sweep = _sweep(prob, target)
    cutoffs = sweep["cutoffs"]
    candidates = np.flatnonzero((cutoffs < present_threshold)
                                & ((sweep["pos_low"] + sweep["neg_low"]) >= min_calls)
                                & (sweep["npv_low"] >= npv_floor))
    if not len(candidates):
        return None, None
    threshold = float(cutoffs[int(candidates[-1])])
    stats = _metrics(prob, target, patient, threshold, direction="low")
    if stats["patients"] >= min_patients:
        return threshold, stats
    return None, None


def _fit_review(prob: np.ndarray, target: np.ndarray, patient: np.ndarray,
                present_threshold: float | None, absent_threshold: float | None,
                specificity_floor: float, min_support: int, min_calls: int,
                min_patients: int) -> tuple[float | None, dict | None]:
    known = (target == 0) | (target == 1)
    p, y, people = prob[known], target[known], patient[known]
    if (int((y == 1).sum()) < min_support or int((y == 0).sum()) < min_support
            or int(np.unique(people).size) < min_patients):
        return None, None
    sweep = _sweep(prob, target)
    cutoffs = sweep["cutoffs"]
    eligible = ((sweep["calls"] >= min_calls)
                & (sweep["specificity"] >= specificity_floor))
    if present_threshold is not None:
        eligible &= cutoffs < present_threshold
    if absent_threshold is not None:
        eligible &= cutoffs > absent_threshold
    candidates = np.flatnonzero(eligible)
    if len(candidates):
        threshold = float(cutoffs[int(candidates[0])])
        stats = _metrics(prob, target, patient, threshold)
        band = p >= threshold
        if present_threshold is not None:
            band &= p < present_threshold
        band_calls = int(band.sum())
        band_patients = int(np.unique(people[band]).size)
        if (stats["patients"] >= min_patients
                and band_calls >= min_calls and band_patients >= min_patients):
            return threshold, {**stats, "incremental_band_calls": band_calls,
                               "incremental_band_patients": band_patients,
                               "specificity_floor": specificity_floor}
    return None, None


def _fit_screen_only(prob: np.ndarray, target: np.ndarray, patient: np.ndarray,
                     sensitivity_target: float, min_positive: int) -> tuple[float | None, dict | None]:
    known_positive = target == 1
    p = prob[known_positive]
    people = patient[known_positive]
    if len(p) < min_positive or not len(p):
        return None, None
    required = max(1, int(np.ceil(sensitivity_target * len(p))))
    selected = float(np.sort(p)[-required])
    all_stats = _metrics(prob, target, patient, selected)
    all_stats["positive_patient_support"] = int(np.unique(people[p >= selected]).size)
    return selected, {**all_stats, "sensitivity_target_on_positives_only": sensitivity_target}


def _states(prob: np.ndarray, thresholds: dict) -> np.ndarray:
    n, c = prob.shape
    out = np.full((n, c), "unknown", dtype=object)
    for j, item in enumerate(thresholds):
        present = item.get("present")
        absent = item.get("absent")
        review = item.get("review")
        if absent is not None:
            out[prob[:, j] <= float(absent), j] = "absent"
        if present is not None:
            out[prob[:, j] >= float(present), j] = "present"
        if review is not None:
            mask = prob[:, j] >= float(review)
            if present is not None:
                mask &= prob[:, j] < float(present)
            if absent is not None:
                mask &= prob[:, j] > float(absent)
            out[mask, j] = "review"
    return out


def _group_metrics(target: np.ndarray, states: np.ndarray, class_indices: list[int]) -> dict:
    known = np.isin(target[:, class_indices], [0, 1])
    y = target[:, class_indices][known]
    s = states[:, class_indices][known]
    present = s == "present"
    absent = s == "absent"
    review = s == "review"
    decided = present | absent
    alert = present | review
    positive = y == 1
    negative = y == 0
    wrong = (present & negative) | (absent & positive)
    tp = int((present & positive).sum())
    fp = int((present & negative).sum())
    rev_tp = int((review & positive).sum())
    rev_fp = int((review & negative).sum())
    alert_tp = tp + rev_tp
    alert_fp = fp + rev_fp
    return {
        "known_labels": int(known.sum()), "positive_labels": int(positive.sum()),
        "negative_labels": int(negative.sum()),
        "confirmed_present_calls": int(present.sum()),
        "confirmed_present_tp": tp,
        "confirmed_present_fp": fp,
        "confirmed_present_precision": tp / (tp + fp) if tp + fp else None,
        "confirmed_present_sensitivity": tp / int(positive.sum()) if positive.any() else None,
        "review_flags": int(review.sum()),
        "review_tp": rev_tp,
        "review_fp": rev_fp,
        "review_precision": rev_tp / (rev_tp + rev_fp) if rev_tp + rev_fp else None,
        "review_sensitivity_added": rev_tp / int(positive.sum()) if positive.any() else None,
        "combined_alert_tp": alert_tp,
        "combined_alert_fp": alert_fp,
        "combined_alert_precision": alert_tp / (alert_tp + alert_fp) if alert_tp + alert_fp else None,
        "combined_alert_sensitivity": alert_tp / int(positive.sum()) if positive.any() else None,
        "combined_alert_specificity": (int((negative & ~alert).sum()) / int(negative.sum())
                                       if negative.any() else None),
        "strict_decisions": int(decided.sum()),
        "strict_mismatches": int(wrong.sum()),
        "strict_mismatch_rate": int(wrong.sum()) / int(decided.sum())
                                if decided.any() else None,
        "strict_decision_coverage": int(decided.sum()) / int(known.sum())
                                    if known.any() else None,
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-dump", type=Path, default=DEFAULT_VAL)
    parser.add_argument("--test-dump", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--metadata-csv", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--test-image-ids", type=Path, default=DEFAULT_TEST_IDS)
    parser.add_argument("--baseline-summary", type=Path, default=DEFAULT_BASELINE_SUMMARY)
    parser.add_argument("--baseline-diseases", type=Path, default=DEFAULT_BASELINE_DISEASES)
    parser.add_argument("--label-map", type=Path, default=DEFAULT_LABEL_MAP)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--min-support", type=int, default=30)
    parser.add_argument("--min-calls", type=int, default=30)
    parser.add_argument("--min-patients", type=int, default=30)
    parser.add_argument("--review-specificity", type=float, default=0.75)
    parser.add_argument("--screen-sensitivity", type=float, default=0.80)
    args = parser.parse_args()

    val, test = _load_dump(args.val_dump), _load_dump(args.test_dump)
    all_ids = set(val["image_id"].tolist()) | set(test["image_id"].tolist())
    views = _load_views(args.metadata_csv, all_ids)
    missing_views = sorted(all_ids - set(views))
    nonfrontal = {image_id: view for image_id, view in views.items() if view not in {"AP", "PA"}}
    if missing_views or nonfrontal:
        raise ValueError(f"Unexpected metadata views: missing={len(missing_views)}, non-AP/PA={len(nonfrontal)}")

    label_map = json.loads(args.label_map.read_text(encoding="utf-8"))
    names = [str(label_map[str(i)]) for i in range(len(label_map))]
    pathology_indices = [i for i, name in enumerate(names) if name not in {NO_FINDING, SUPPORT_DEVICES}]
    device_index = names.index(SUPPORT_DEVICES)
    val_ids, test_ids = set(val["image_id"].tolist()), set(test["image_id"].tolist())
    listed_test = set(args.test_image_ids.read_text(encoding="utf-8").splitlines())
    if listed_test != test_ids:
        raise ValueError(f"test_image_ids mismatch: list={len(listed_test)}, unique dump IDs={len(test_ids)}")

    prior_base = 0.90
    prior_spec = 0.90
    absent_npv = 0.95
    review_floors = (0.70, args.review_specificity, 0.80)
    threshold_table: dict[str, dict] = {}
    cv_rows: list[dict] = []
    patient_names = np.unique(val["patient_id"])
    rng = np.random.default_rng(args.seed)
    rng.shuffle(patient_names)
    folds = [np.asarray(x) for x in np.array_split(patient_names, args.folds) if len(x)]

    for j, disease in enumerate(names):
        if disease == NO_FINDING:
            continue
        p, y, people = val["prob"][:, j], val["target"][:, j], val["patient_id"]
        present_t, present_stats = _fit_present(
            p, y, people, prior_base, prior_spec,
            args.min_support, args.min_calls, args.min_patients)
        absent_t, absent_stats = _fit_absent(
            p, y, people, present_t, absent_npv,
            args.min_support, args.min_calls, args.min_patients)
        review_candidates = {}
        for floor in review_floors:
            t, stats = _fit_review(
                p, y, people, present_t, absent_t, floor,
                args.min_support, args.min_calls, args.min_patients)
            review_candidates[f"{floor:.2f}"] = {"threshold": t, "validation": stats}

        screen_t, screen_stats = _fit_screen_only(
            p, y, people, args.screen_sensitivity, args.min_support)
        threshold_table[disease] = {
            "n_positive": int((y == 1).sum()), "n_negative": int((y == 0).sum()),
            "validation_auc": _auc(p, y),
            "confirmed_present": {"threshold": present_t, "validation": present_stats},
            "confirmed_absent": {"threshold": absent_t, "validation": absent_stats},
            "review_candidates_by_specificity": review_candidates,
            "screen_only_positive_sensitivity_target": {"threshold": screen_t,
                                                         "validation": screen_stats,
                                                         "status": "unvalidated; do not emit as confirmed"},
        }

        # Patient-grouped out-of-fold audit. Each cutoff is fitted without the
        # held patients. Candidate availability and held-fold performance are
        # recorded separately; a candidate meeting the training-fold floor
        # does not imply that the floor transfers to held-out patients.
        for fold_index, held_patients in enumerate(folds, 1):
            held = np.isin(people, held_patients)
            train = ~held
            strict_cv, _ = _fit_present(
                p[train], y[train], people[train], prior_base, prior_spec,
                args.min_support, args.min_calls, args.min_patients)
            absent_cv, _ = _fit_absent(
                p[train], y[train], people[train], strict_cv, absent_npv,
                args.min_support, args.min_calls, args.min_patients)
            for floor in review_floors:
                review_cv, _ = _fit_review(
                    p[train], y[train], people[train], strict_cv, absent_cv, floor,
                    args.min_support, args.min_calls, args.min_patients)
                held_state = np.full(int(held.sum()), "unknown", dtype=object)
                ph = p[held]
                if strict_cv is not None:
                    held_state[ph >= strict_cv] = "present"
                if absent_cv is not None:
                    held_state[ph <= absent_cv] = "absent"
                if review_cv is not None:
                    rmask = ph >= review_cv
                    if strict_cv is not None:
                        rmask &= ph < strict_cv
                    if absent_cv is not None:
                        rmask &= ph > absent_cv
                    held_state[rmask] = "review"
                fold_stats = _group_metrics(y[held, None], held_state[:, None], [0])
                cv_rows.append({
                    "disease": disease, "specificity_floor": floor,
                    "fold": fold_index,
                    "threshold_supported": review_cv is not None,
                    "held_known_labels": fold_stats["known_labels"],
                    "held_positive_labels": fold_stats["positive_labels"],
                    "held_negative_labels": fold_stats["negative_labels"],
                    "held_confirmed_present_calls": fold_stats["confirmed_present_calls"],
                    "held_confirmed_present_precision": fold_stats["confirmed_present_precision"],
                    "held_confirmed_present_sensitivity": fold_stats["confirmed_present_sensitivity"],
                    "held_review_flags": int((held_state == "review").sum()),
                    "held_review_precision": fold_stats["review_precision"],
                    "held_review_sensitivity_added": fold_stats["review_sensitivity_added"],
                    "held_confirmed_calls": int(np.isin(held_state, ["present", "absent"]).sum()),
                    "held_combined_alert_sensitivity": fold_stats["combined_alert_sensitivity"],
                    "held_combined_alert_precision": fold_stats["combined_alert_precision"],
                    "held_combined_alert_specificity": fold_stats["combined_alert_specificity"],
                    "held_decision_coverage": fold_stats["strict_decision_coverage"],
                    "held_strict_mismatch_rate": fold_stats["strict_mismatch_rate"],
                    "held_alert_tp": fold_stats["combined_alert_tp"],
                    "held_alert_fp": fold_stats["combined_alert_fp"],
                })

    # Retain one row per fold and disease with stable fold numbering.
    for disease in threshold_table:
        by_floor = {}
        for floor in review_floors:
            rows = [r for r in cv_rows if r["disease"] == disease
                    and r["specificity_floor"] == floor]
            pooled_tp = sum(int(r["held_alert_tp"] or 0) for r in rows)
            pooled_fp = sum(int(r["held_alert_fp"] or 0) for r in rows)
            pooled_positive = sum(int(r["held_positive_labels"] or 0) for r in rows)
            pooled_negative = sum(int(r["held_negative_labels"] or 0) for r in rows)
            by_floor[f"{floor:.2f}"] = {
                "candidate_folds": sum(int(r["threshold_supported"]) for r in rows),
                "folds": len(rows),
                "pooled_held_alert_precision": pooled_tp / (pooled_tp + pooled_fp)
                    if pooled_tp + pooled_fp else None,
                "pooled_held_alert_sensitivity": pooled_tp / pooled_positive
                    if pooled_positive else None,
                "pooled_held_alert_specificity": 1.0 - pooled_fp / pooled_negative
                    if pooled_negative else None,
                "mean_held_alert_sensitivity": float(np.mean([
                    r["held_combined_alert_sensitivity"] for r in rows
                    if r["held_combined_alert_sensitivity"] is not None]))
                    if any(r["held_combined_alert_sensitivity"] is not None for r in rows) else None,
                "mean_held_alert_precision": float(np.mean([
                    r["held_combined_alert_precision"] for r in rows
                    if r["held_combined_alert_precision"] is not None]))
                    if any(r["held_combined_alert_precision"] is not None for r in rows) else None,
            }
        threshold_table[disease]["review_oof_by_specificity"] = by_floor
        threshold_table[disease]["review_oof_candidate_folds"] = by_floor[
            f"{args.review_specificity:.2f}"]["candidate_folds"]
        # Retain this key for compatibility with the first audit artifact.
        threshold_table[disease]["review_oof_supported_folds"] = by_floor[
            f"{args.review_specificity:.2f}"]["candidate_folds"]
        threshold_table[disease]["review_oof"] = by_floor[f"{args.review_specificity:.2f}"]

    pathology_names = {name for name in names if name not in {NO_FINDING, SUPPORT_DEVICES}}
    validation_oof_metrics = {}
    for floor in review_floors:
        validation_oof_metrics[f"{floor:.2f}"] = {}
        for group, group_names in (("12_pathologies", pathology_names),
                                   ("Support Devices", {SUPPORT_DEVICES})):
            rows = [r for r in cv_rows if r["specificity_floor"] == floor
                    and r["disease"] in group_names]
            tp = sum(int(r["held_alert_tp"] or 0) for r in rows)
            fp = sum(int(r["held_alert_fp"] or 0) for r in rows)
            positives = sum(int(r["held_positive_labels"] or 0) for r in rows)
            negatives = sum(int(r["held_negative_labels"] or 0) for r in rows)
            validation_oof_metrics[f"{floor:.2f}"][group] = {
                "candidate_cutoff_folds": sum(int(r["threshold_supported"]) for r in rows),
                "folds": len(rows),
                "known_labels": positives + negatives,
                "positive_labels": positives,
                "negative_labels": negatives,
                "combined_alert_precision": tp / (tp + fp) if tp + fp else None,
                "combined_alert_sensitivity": tp / positives if positives else None,
                "combined_alert_specificity": 1.0 - fp / negatives if negatives else None,
            }

    baseline_summary = json.loads(args.baseline_summary.read_text(encoding="utf-8"))
    if int(baseline_summary.get("report_rows", -1)) != len(test_ids):
        raise ValueError("Baseline mismatch summary does not cover the unique test report cohort")
    with args.baseline_diseases.open("r", encoding="utf-8", newline="") as stream:
        baseline_by_disease = {row["disease"]: row for row in csv.DictReader(stream)}
    metrics_by_group = {}
    review_floor_metrics = {}
    floor_states = {}
    for floor in review_floors:
        policy_rows = []
        for disease in names:
            if disease == NO_FINDING:
                policy_rows.append({"disease": disease, "present": None,
                                    "absent": None, "review": None})
                continue
            item = threshold_table[disease]
            review_candidate = item["review_candidates_by_specificity"].get(f"{floor:.2f}", {})
            policy_rows.append({
                "disease": disease,
                "present": item["confirmed_present"]["threshold"],
                "absent": item["confirmed_absent"]["threshold"],
                "review": review_candidate.get("threshold"),
            })
        floor_states[f"{floor:.2f}"] = _states(test["prob"], policy_rows)
        review_floor_metrics[f"{floor:.2f}"] = {
            "12_pathologies": _group_metrics(test["target"], floor_states[f"{floor:.2f}"], pathology_indices),
            "Support Devices": _group_metrics(test["target"], floor_states[f"{floor:.2f}"], [device_index]),
        }
    test_states = floor_states[f"{args.review_specificity:.2f}"]
    for group in ("12_pathologies", "Support Devices"):
        metrics_by_group[group] = {
            "baseline": baseline_summary["groups"][
                "support_devices_separate" if group == "Support Devices" else "12_pathologies"]["baseline"],
            "deduplicated_review_policy": review_floor_metrics[f"{args.review_specificity:.2f}"][group],
        }
    metrics_by_group["review_specificity_floor_sweep"] = review_floor_metrics
    disease_rows = []
    floor_rows = []
    for j, disease in enumerate(names):
        if disease == NO_FINDING:
            continue
        trial_m = _group_metrics(test["target"], test_states, [j])
        baseline_m = baseline_by_disease[disease]
        threshold = threshold_table[disease]
        chosen_review = threshold["review_candidates_by_specificity"].get(f"{args.review_specificity:.2f}", {})
        screen_t = threshold["screen_only_positive_sensitivity_target"]["threshold"]
        screen_m = (_metrics(test["prob"][:, j], test["target"][:, j], test["patient_id"], screen_t)
                    if screen_t is not None else None)
        disease_rows.append({
            "disease": disease,
            "val_n_positive": threshold["n_positive"], "val_n_negative": threshold["n_negative"],
            "val_auc": threshold["validation_auc"],
            "confirmed_present_threshold": threshold["confirmed_present"]["threshold"],
            "confirmed_absent_threshold": threshold["confirmed_absent"]["threshold"],
            "review_threshold_spec_075": chosen_review.get("threshold"),
            "review_cv_candidate_folds": threshold["review_oof_candidate_folds"],
            "review_oof_alert_precision": threshold["review_oof"]["pooled_held_alert_precision"],
            "review_oof_alert_sensitivity": threshold["review_oof"]["pooled_held_alert_sensitivity"],
            "review_oof_alert_specificity": threshold["review_oof"]["pooled_held_alert_specificity"],
            "screen_only_threshold_unvalidated": screen_t,
            "screen_only_test_known_calls_unvalidated": screen_m["calls"] if screen_m else None,
            "screen_only_test_ppv_unvalidated": screen_m["precision"] if screen_m else None,
            "screen_only_test_sensitivity_unvalidated": screen_m["sensitivity"] if screen_m else None,
            "screen_only_test_specificity_unvalidated": screen_m["specificity"] if screen_m else None,
            "baseline_test_present_precision": float(baseline_m["baseline_present_precision"])
                                                if baseline_m["baseline_present_precision"] else None,
            "baseline_test_present_sensitivity": float(baseline_m["baseline_present_sensitivity"])
                                                  if baseline_m["baseline_present_sensitivity"] else None,
            "baseline_test_strict_mismatch_rate": float(baseline_m["baseline_strict_mismatch_rate"])
                                                  if baseline_m["baseline_strict_mismatch_rate"] else None,
            "baseline_test_strict_decision_coverage": (
                float(baseline_m["baseline_strict_decision_calls"])
                / float(baseline_m["baseline_known"]) if float(baseline_m["baseline_known"]) else None),
            "trial_test_present_precision": trial_m["confirmed_present_precision"],
            "trial_test_present_sensitivity": trial_m["confirmed_present_sensitivity"],
            "trial_test_review_flags": trial_m["review_flags"],
            "trial_test_review_precision": trial_m["review_precision"],
            "trial_test_combined_alert_precision": trial_m["combined_alert_precision"],
            "trial_test_combined_alert_sensitivity": trial_m["combined_alert_sensitivity"],
            "trial_test_strict_mismatch_rate": trial_m["strict_mismatch_rate"],
            "trial_test_strict_decision_coverage": trial_m["strict_decision_coverage"],
            "trial_test_review_flags_all_images": int((test_states[:, j] == "review").sum()),
        })
        for floor in review_floors:
            state_at_floor = floor_states[f"{floor:.2f}"][:, j]
            fm = _group_metrics(test["target"], floor_states[f"{floor:.2f}"], [j])
            candidate = threshold["review_candidates_by_specificity"][f"{floor:.2f}"]
            floor_rows.append({
                "disease": disease, "validation_specificity_floor": floor,
                "review_threshold": candidate["threshold"],
                "validation_review_incremental_calls": (candidate["validation"].get("incremental_band_calls")
                                                         if candidate["validation"] else None),
                "review_oof_candidate_folds": threshold["review_oof_by_specificity"][f"{floor:.2f}"]["candidate_folds"],
                "review_oof_alert_precision": threshold["review_oof_by_specificity"][f"{floor:.2f}"]["pooled_held_alert_precision"],
                "review_oof_alert_sensitivity": threshold["review_oof_by_specificity"][f"{floor:.2f}"]["pooled_held_alert_sensitivity"],
                "review_oof_alert_specificity": threshold["review_oof_by_specificity"][f"{floor:.2f}"]["pooled_held_alert_specificity"],
                "test_review_flags_known_labels": fm["review_flags"],
                "test_review_flags_all_images": int((state_at_floor == "review").sum()),
                "test_review_precision": fm["review_precision"],
                "test_combined_alert_precision": fm["combined_alert_precision"],
                "test_combined_alert_sensitivity": fm["combined_alert_sensitivity"],
                "test_combined_alert_specificity": fm["combined_alert_specificity"],
                "test_strict_mismatch_rate": fm["strict_mismatch_rate"],
                "test_strict_decision_coverage": fm["strict_decision_coverage"],
            })

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "stage4_policy_dedup_v2.json").write_text(
        json.dumps({
            "status": "post-hoc exploratory policy audit; no retraining or inference",
            "score_source": "unrounded float32 sigmoid probabilities in evaluation NPZ; not raw logits",
            "deduplication": "one row per image_id; duplicates were required to have identical scores, targets, and patient IDs",
            "view_check": "every unique validation/test ID maps to AP or PA in the MIMIC metadata CSV",
            "label_policy": "only explicit image labels 0/1; -100 excluded; No Finding excluded; Support Devices reported separately",
            "thresholds": {
                "confirmed_present": {"ppv_min": prior_base, "specificity_min": prior_spec,
                                       "min_each_class": args.min_support, "min_calls": args.min_calls,
                                       "min_called_patients": args.min_patients},
                "confirmed_absent": {"npv_min": absent_npv, "min_each_class": args.min_support,
                                     "min_calls": args.min_calls, "min_called_patients": args.min_patients},
                "review": {"specificity_floors_audited": list(review_floors),
                           "reported_floor": args.review_specificity,
                           "minimum_incremental_review_calls_and_patients": args.min_calls,
                           "cv": "5-fold patient-grouped cutoff-candidate and held-fold performance audit"},
                "screen_only": {"positive_sensitivity_target": args.screen_sensitivity,
                                "status": "unvalidated signal only; excluded from report-policy metrics"},
            },
            "split_counts": {
                "validation_source_rows": val["source_rows"],
                "validation_duplicate_rows_removed": val["duplicate_rows_removed"],
                "validation_unique_images": len(val_ids),
                "test_source_rows": test["source_rows"],
                "test_duplicate_rows_removed": test["duplicate_rows_removed"],
                "test_unique_images": len(test_ids),
                "view_counts": {"validation": {v: sum(views[i] == v for i in val_ids) for v in ("AP", "PA")},
                                "test": {v: sum(views[i] == v for i in test_ids) for v in ("AP", "PA")}},
            },
            "class_thresholds": threshold_table,
            "test_aggregate_metrics": metrics_by_group,
            "test_review_floor_sweep": review_floor_metrics,
            "validation_oof_review_floor_metrics": validation_oof_metrics,
            "baseline_reference": "report-vs-GT summary from the prior audit; report_rows equals unique test IDs",
            "test_cohort": "one row per ID in test_image_ids.txt; all IDs matched the Stage 2 dump's unique IDs",
            "test_caveat": "test was inspected in prior trials; use these values as exploratory, not confirmatory",
        }, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    _write_csv(args.out_dir / "stage4_policy_dedup_v2_per_disease.csv", disease_rows)
    _write_csv(args.out_dir / "stage4_policy_dedup_v2_review_oof.csv", cv_rows)
    _write_csv(args.out_dir / "stage4_policy_dedup_v2_review_floors.csv", floor_rows)

    print(json.dumps({
        "validation_unique": len(val_ids), "validation_duplicates_removed": val["duplicate_rows_removed"],
        "test_unique": len(test_ids), "test_duplicates_removed": test["duplicate_rows_removed"],
        "view_validation": {v: sum(views[i] == v for i in val_ids) for v in ("AP", "PA")},
        "view_test": {v: sum(views[i] == v for i in test_ids) for v in ("AP", "PA")},
        "metrics": metrics_by_group,
        "missing_confirmed_present": [d for d, x in threshold_table.items()
                                       if x["confirmed_present"]["threshold"] is None],
        "missing_review_spec_075": [d for d, x in threshold_table.items()
                                    if x["review_candidates_by_specificity"][f"{args.review_specificity:.2f}"]["threshold"] is None],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
