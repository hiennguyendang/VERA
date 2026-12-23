"""Fit and audit an experimental Stage-4 review tier without retraining Stage 2/Stage 3.

Primary calibration uses only explicit image labels (0/1); -100 remains unknown.
Review cutoffs are selected on validation at fixed sensitivity/specificity goals,
then evaluated once on test. Outputs are an experiment artifact, not clinical
cutoffs. Run from the repository root.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import constants as C  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VAL = ROOT / "LOGS/local_paper_b64_w8/diagnostics/stage2/stage2v2_vera_graph_lse_det.val.pred.npz"
DEFAULT_TEST = ROOT / "LOGS/local_paper_b64_w8/diagnostics/stage2/stage2v2_vera_graph_lse_det.test.pred.npz"
DEFAULT_BASE = ROOT / "data/m5_disease_thresholds.json"
DEFAULT_OUT = ROOT / "data/m5_stage4_policy_trial"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_dump(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        wanted = {
            "image_prob", "image_target", "patient_id", "meta_split",
            "meta_checkpoint_sha256", "meta_manifest_sha256", "meta_box_source",
            "region_prob", "region_index", "region_image_index",
        }
        data = {key: np.asarray(archive[key]) for key in wanted if key in archive.files}
    for key in ("image_prob", "image_target", "patient_id"):
        if key not in data:
            raise ValueError(f"{path} lacks {key}")
    # Match the Stage 2 JSONL contract used by report assembly (image scores are
    # serialized to four decimal places).
    data["image_prob"] = np.round(data["image_prob"].astype(np.float64), 4)
    return data


def _known(prob: np.ndarray, target: np.ndarray,
           patient: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mask = (target == 0) | (target == 1)
    return (np.asarray(prob[mask], dtype=np.float64),
            np.asarray(target[mask], dtype=np.int8),
            np.asarray(patient[mask], dtype=str))


def _counts(prob: np.ndarray, target: np.ndarray, threshold: float) -> dict:
    positive_call = prob >= threshold
    positive_label = target == 1
    return {
        "tp": int((positive_call & positive_label).sum()),
        "fp": int((positive_call & ~positive_label).sum()),
        "tn": int((~positive_call & ~positive_label).sum()),
        "fn": int((~positive_call & positive_label).sum()),
    }


def _metrics(counts: dict) -> dict:
    tp, fp, tn, fn = (int(counts[k]) for k in ("tp", "fp", "tn", "fn"))
    div = lambda n, d: n / d if d else None
    return {
        **counts,
        "precision": div(tp, tp + fp),
        "sensitivity": div(tp, tp + fn),
        "specificity": div(tn, tn + fp),
        "npv": div(tn, tn + fn),
        "positive_calls": tp + fp,
        "negative_calls": tn + fn,
    }


def _call_patients(prob: np.ndarray, patient: np.ndarray, threshold: float,
                   positive: bool) -> int:
    called = prob >= threshold if positive else prob <= threshold
    return int(np.unique(patient[called]).size)


def _threshold_sweep(prob: np.ndarray, target: np.ndarray,
                     patient: np.ndarray) -> dict:
    """Confusion counts and distinct-patient support at every empirical cutoff."""
    order = np.argsort(prob, kind="mergesort")
    p = np.asarray(prob, dtype=np.float64)[order]
    y = np.asarray(target, dtype=np.int8)[order]
    patient = np.asarray(patient, dtype=str)[order]
    cutoffs, starts = np.unique(p, return_index=True)
    group_pos = np.add.reduceat((y == 1).astype(np.int64), starts)
    group_neg = np.add.reduceat((y == 0).astype(np.int64), starts)
    tp = np.cumsum(group_pos[::-1])[::-1]
    fp = np.cumsum(group_neg[::-1])[::-1]
    fn = int((y == 1).sum()) - tp
    tn = int((y == 0).sum()) - fp

    _, inverse = np.unique(patient, return_inverse=True)
    pmax = np.full(int(inverse.max()) + 1 if len(inverse) else 0, -np.inf)
    pmin = np.full_like(pmax, np.inf)
    np.maximum.at(pmax, inverse, p)
    np.minimum.at(pmin, inverse, p)
    sorted_max = np.sort(pmax)
    sorted_min = np.sort(pmin)
    positive_patients = len(sorted_max) - np.searchsorted(sorted_max, cutoffs, side="left")
    negative_patients = np.searchsorted(sorted_min, cutoffs, side="right")
    return {"cutoffs": cutoffs, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "positive_patients": positive_patients,
            "negative_patients": negative_patients}


def _sweep_stats(sweep: dict, index: int) -> dict:
    return _metrics({key: int(sweep[key][index]) for key in ("tp", "fp", "tn", "fn")})


def fit_present(prob: np.ndarray, target: np.ndarray, patient: np.ndarray,
                ppv: float, specificity: float, min_support: int,
                min_calls: int, min_patients: int) -> tuple[float | None, dict | None]:
    prob, target, patient = _known(prob, target, patient)
    if (int((target == 1).sum()) < min_support
            or int((target == 0).sum()) < min_support
            or len(np.unique(patient)) < min_patients):
        return None, None
    sweep = _threshold_sweep(prob, target, patient)
    # Exact empirical breakpoints; first passing point preserves the most coverage.
    for i, threshold in enumerate(sweep["cutoffs"]):
        stats = _sweep_stats(sweep, i)
        if (stats["positive_calls"] >= min_calls
                and int(sweep["positive_patients"][i]) >= min_patients
                and (stats["precision"] or 0.0) >= ppv
                and (stats["specificity"] or 0.0) >= specificity):
            return float(threshold), stats
    return None, None


def fit_absent(prob: np.ndarray, target: np.ndarray, patient: np.ndarray,
               present_threshold: float | None, npv_target: float,
               min_support: int, min_calls: int,
               min_patients: int) -> tuple[float | None, dict | None]:
    prob, target, patient = _known(prob, target, patient)
    if (present_threshold is None
            or int((target == 1).sum()) < min_support
            or int((target == 0).sum()) < min_support):
        return None, None
    sweep = _threshold_sweep(prob, target, patient)
    selected = None
    for i, threshold in enumerate(sweep["cutoffs"]):
        threshold = float(threshold)
        if threshold >= present_threshold:
            break
        tp, fp = int(sweep["tp"][i]), int(sweep["fp"][i])
        tn, fn = int(sweep["tn"][i]), int(sweep["fn"][i])
        npv = tn / (tn + fn) if tn + fn else 0.0
        calls = tn + fn
        patients = int(sweep["negative_patients"][i])
        if calls >= min_calls and patients >= min_patients and npv >= npv_target:
            selected = (threshold, {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
                                    "npv": npv, "negative_calls": calls})
    return selected if selected is not None else (None, None)


def fit_review(prob: np.ndarray, target: np.ndarray, patient: np.ndarray,
               present_threshold: float | None, absent_threshold: float | None,
               sensitivity: float, specificity: float, min_support: int,
               min_calls: int, min_patients: int) -> tuple[float | None, dict | None]:
    prob, target, patient = _known(prob, target, patient)
    if (int((target == 1).sum()) < min_support
            or int((target == 0).sum()) < min_support
            or len(np.unique(patient)) < min_patients):
        return None, None
    sweep = _threshold_sweep(prob, target, patient)
    passing = []
    for i, threshold in enumerate(sweep["cutoffs"]):
        threshold = float(threshold)
        if present_threshold is not None and threshold >= present_threshold:
            continue
        if absent_threshold is not None and threshold <= absent_threshold:
            continue
        stats = _sweep_stats(sweep, i)
        if (stats["positive_calls"] >= min_calls
                and int(sweep["positive_patients"][i]) >= min_patients
                and (stats["sensitivity"] or 0.0) >= sensitivity
                and (stats["specificity"] or 0.0) >= specificity):
            passing.append((threshold, stats))
    # Highest score satisfying the recall and false-positive constraints is the
    # most selective review cutoff. It must remain below the strict cutoff.
    return max(passing, key=lambda pair: pair[0]) if passing else (None, None)


def _patient_folds(patient: np.ndarray, folds: int, seed: int) -> list[np.ndarray]:
    names = np.unique(patient.astype(str))
    rng = np.random.default_rng(seed)
    rng.shuffle(names)
    return [part for part in np.array_split(names, folds) if len(part)]


def _auc(prob: np.ndarray, target: np.ndarray) -> float | None:
    pos = target == 1
    neg = target == 0
    if not pos.any() or not neg.any():
        return None
    order = np.argsort(prob, kind="mergesort")
    sorted_scores = prob[order]
    ranks = np.empty(len(prob), dtype=np.float64)
    start = 0
    while start < len(prob):
        stop = start + 1
        while stop < len(prob) and sorted_scores[stop] == sorted_scores[start]:
            stop += 1
        ranks[order[start:stop]] = (start + 1 + stop) / 2.0
        start = stop
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _cv_review_audit(data: dict, names: list[str], args) -> list[dict]:
    patient = data["patient_id"].astype(str)
    folds = _patient_folds(patient, args.folds, args.seed)
    rows = []
    for disease_idx, disease in enumerate(names):
        if disease == "No Finding":
            continue
        prob = data["image_prob"][:, disease_idx]
        target = data["image_target"][:, disease_idx]
        known = (target == 0) | (target == 1)
        oof = []
        supported = 0
        for held_patients in folds:
            held = known & np.isin(patient, held_patients)
            train = known & ~np.isin(patient, held_patients)
            train_prob, train_target, train_patient = prob[train], target[train], patient[train]
            strict, _ = fit_present(
                train_prob, train_target, train_patient, args.target_ppv,
                args.target_specificity, args.min_support, args.min_calls,
                args.min_patients)
            absent, _ = fit_absent(
                train_prob, train_target, train_patient, strict, args.target_npv,
                args.min_support, args.min_calls, args.min_patients)
            review, _ = fit_review(
                train_prob, train_target, train_patient, strict, absent,
                args.review_sensitivity, args.review_specificity,
                args.min_support, args.min_calls, args.min_patients)
            if not held.any():
                continue
            supported += int(review is not None)
            hp = prob[held]
            hy = target[held].astype(np.int8)
            in_review = (hp >= review) if review is not None else np.zeros(len(hp), dtype=bool)
            if strict is not None and review is not None:
                in_review &= hp < strict
            if absent is not None and review is not None:
                in_review &= hp > absent
            strict_call = ((hp >= strict) if strict is not None
                           else np.zeros(len(hp), dtype=bool))
            review_call = in_review
            combined_call = strict_call | review_call
            fold_counts = {
                "review_tp": int((review_call & (hy == 1)).sum()),
                "review_fp": int((review_call & (hy == 0)).sum()),
                "alert_tp": int((combined_call & (hy == 1)).sum()),
                "alert_fp": int((combined_call & (hy == 0)).sum()),
                "alert_tn": int((~combined_call & (hy == 0)).sum()),
                "alert_fn": int((~combined_call & (hy == 1)).sum()),
                "n": int(held.sum()),
                "n_pos": int((hy == 1).sum()),
                "n_neg": int((hy == 0).sum()),
            }
            oof.append(fold_counts)
        total_keys = ("review_tp", "review_fp", "alert_tp", "alert_fp", "alert_tn",
                      "alert_fn", "n", "n_pos", "n_neg")
        total = {k: sum(item[k] for item in oof) for k in total_keys}
        review_calls = total["review_tp"] + total["review_fp"]
        review_precision = total["review_tp"] / review_calls if review_calls else None
        review_sensitivity = total["review_tp"] / total["n_pos"] if total["n_pos"] else None
        review_fpr = total["review_fp"] / total["n_neg"] if total["n_neg"] else None
        alert_calls = total["alert_tp"] + total["alert_fp"]
        alert_precision = total["alert_tp"] / alert_calls if alert_calls else None
        alert_sensitivity = (total["alert_tp"] / total["n_pos"]
                             if total["n_pos"] else None)
        alert_specificity = (total["alert_tn"] / total["n_neg"]
                             if total["n_neg"] else None)
        rows.append({
            "disease": disease,
            "folds": len(folds),
            "review_supported_folds": supported,
            "oof_review_calls": review_calls,
            "oof_review_tp": total["review_tp"],
            "oof_review_fp": total["review_fp"],
            "oof_review_precision": review_precision,
            "oof_review_sensitivity": review_sensitivity,
            "oof_review_fpr": review_fpr,
            "oof_combined_alert_calls": alert_calls,
            "oof_combined_alert_precision": alert_precision,
            "oof_combined_alert_sensitivity": alert_sensitivity,
            "oof_combined_alert_specificity": alert_specificity,
            "oof_n_known": total["n"],
            "oof_n_positive": total["n_pos"],
            "oof_n_negative": total["n_neg"],
        })
    return rows


def _region_gate_pass(data: dict, image_thresholds: dict,
                      names: list[str]) -> np.ndarray:
    n_images, n_diseases = data["image_prob"].shape
    passed = np.zeros((n_images, n_diseases), dtype=bool)
    required = ("region_prob", "region_index", "region_image_index")
    if any(key not in data for key in required):
        return passed
    region_index = np.asarray(data["region_index"], dtype=np.int64)
    image_index = np.asarray(data["region_image_index"], dtype=np.int64)
    region_prob = np.round(np.asarray(data["region_prob"], dtype=np.float64), 3)
    for region_idx, region in enumerate(C.REGION_NAMES):
        selected = region_index == region_idx
        if not selected.any():
            continue
        image_rows = image_index[selected]
        scores = region_prob[selected]
        region_map = image_thresholds.get("region_by_name", {}).get(region, {})
        for disease_idx, disease in enumerate(names):
            item = region_map.get(disease, {})
            tau = item.get("present_threshold")
            if tau is not None:
                hits = scores[:, disease_idx] >= float(tau)
                passed[image_rows[hits], disease_idx] = True
    return passed


def _bootstrap_metrics(patient: np.ndarray, target: np.ndarray,
                       confirmed: np.ndarray, review: np.ndarray,
                       n_bootstrap: int, seed: int) -> dict:
    if n_bootstrap <= 0:
        return {}
    known = (target == 0) | (target == 1)
    patient, target = patient[known].astype(str), target[known]
    confirmed, review = confirmed[known], review[known]
    names, inverse = np.unique(patient, return_inverse=True)
    per_patient = np.zeros((len(names), 6), dtype=np.int64)
    labels_pos = target == 1
    masks = [confirmed & labels_pos, confirmed & ~labels_pos,
             review & labels_pos, review & ~labels_pos,
             labels_pos, ~labels_pos]
    for col, mask in enumerate(masks):
        per_patient[:, col] = np.bincount(inverse, weights=mask.astype(np.int64), minlength=len(names))
    rng = np.random.default_rng(seed)
    vals = {"confirmed_precision": [], "review_precision": [], "combined_alert_precision": [],
            "combined_alert_recall": [], "combined_alert_fpr": []}
    for _ in range(n_bootstrap):
        sample = per_patient[rng.integers(0, len(names), size=len(names))].sum(axis=0)
        ctp, cfp, rtp, rfp, positives, negatives = sample
        if ctp + cfp:
            vals["confirmed_precision"].append(ctp / (ctp + cfp))
        if rtp + rfp:
            vals["review_precision"].append(rtp / (rtp + rfp))
        if ctp + cfp + rtp + rfp:
            vals["combined_alert_precision"].append((ctp + rtp) / (ctp + cfp + rtp + rfp))
        if positives:
            vals["combined_alert_recall"].append((ctp + rtp) / positives)
        if negatives:
            vals["combined_alert_fpr"].append((cfp + rfp) / negatives)
    out = {}
    for name, values in vals.items():
        out[name] = ([float(x) for x in np.percentile(values, [2.5, 97.5])]
                     if values else None)
    return out


def _test_rows(test: dict, names: list[str], image_thresholds: dict,
               base_thresholds: dict, region_pass: np.ndarray,
               args) -> list[dict]:
    rows = []
    for j, disease in enumerate(names):
        if disease == "No Finding":
            continue
        prob, target = test["image_prob"][:, j], test["image_target"][:, j]
        known = (target == 0) | (target == 1)
        p, y, patients = _known(prob, target, test["patient_id"])
        if not len(y):
            continue
        final = image_thresholds[disease]
        old = base_thresholds["image"].get(disease, {})
        final_present, final_absent = final.get("present_threshold"), final.get("absent_threshold")
        review_tau = final.get("review_threshold")
        old_present, old_absent = old.get("present_threshold"), old.get("absent_threshold")

        old_pos = (prob >= float(old_present)) if old_present is not None else np.zeros(len(prob), bool)
        old_neg = (prob <= float(old_absent)) if old_absent is not None else np.zeros(len(prob), bool)
        new_pos = (prob >= float(final_present)) if final_present is not None else np.zeros(len(prob), bool)
        new_neg = (prob <= float(final_absent)) if final_absent is not None else np.zeros(len(prob), bool)
        new_review = ((prob >= float(review_tau)) if review_tau is not None
                      else np.zeros(len(prob), bool))
        if final_present is not None:
            new_review &= prob < float(final_present)
        if final_absent is not None:
            new_review &= prob > float(final_absent)

        old_confirm_counts = (_counts(p, y, float(old_present)) if old_present is not None else
                              {"tp": 0, "fp": 0, "tn": int((y == 0).sum()), "fn": int((y == 1).sum())})
        new_confirm_counts = (_counts(p, y, float(final_present)) if final_present is not None else
                              {"tp": 0, "fp": 0, "tn": int((y == 0).sum()), "fn": int((y == 1).sum())})
        old_pos &= known
        old_neg &= known
        new_pos &= known
        new_neg &= known
        new_review &= known
        alert = new_pos | new_review
        gt_pos, gt_neg = target == 1, target == 0
        review_tp, review_fp = int((new_review & gt_pos & known).sum()), int((new_review & gt_neg & known).sum())
        alert_tp, alert_fp = int((alert & gt_pos & known).sum()), int((alert & gt_neg & known).sum())
        alert_fn, alert_tn = int((~alert & gt_pos & known).sum()), int((~alert & gt_neg & known).sum())
        strict_absent_tp = int((new_neg & gt_neg & known).sum())
        strict_absent_fp = int((new_neg & gt_pos & known).sum())
        strict_decision = new_pos | new_neg
        strict_mismatch = int((((new_pos & gt_neg) | (new_neg & gt_pos)) & known).sum())
        strict_decision_n = int((strict_decision & known).sum())
        unresolved = known & ~(new_pos | new_neg | new_review)
        # Report suppression caused solely by the old regional threshold gate.
        reg_pass = region_pass[:, j]
        old_emitted_pos = old_pos & reg_pass
        suppressed_pos = old_pos & ~reg_pass
        rows.append({
            "disease": disease,
            "test_known": int(known.sum()), "test_positive": int(gt_pos.sum()),
            "test_negative": int(gt_neg.sum()),
            "old_grid_present_threshold": old_present,
            "exact_present_threshold": final_present,
            "review_threshold": review_tau,
            "absent_threshold": final_absent,
            "old_grid_confirmed_calls": int((old_pos & known).sum()),
            "old_grid_confirmed_precision": _metrics(old_confirm_counts)["precision"],
            "exact_confirmed_calls": int((new_pos & known).sum()),
            "exact_confirmed_tp": int((new_pos & gt_pos & known).sum()),
            "exact_confirmed_fp": int((new_pos & gt_neg & known).sum()),
            "exact_confirmed_precision": _metrics(new_confirm_counts)["precision"],
            "exact_confirmed_sensitivity": _metrics(new_confirm_counts)["sensitivity"],
            "exact_absent_calls": int((new_neg & known).sum()),
            "exact_absent_npv": (strict_absent_tp / (strict_absent_tp + strict_absent_fp)
                                 if strict_absent_tp + strict_absent_fp else None),
            "exact_absent_label_accuracy": (strict_absent_tp / int((new_neg & known).sum())
                                            if (new_neg & known).any() else None),
            "strict_decision_calls": strict_decision_n,
            "strict_decision_mismatches": strict_mismatch,
            "strict_decision_accuracy": ((strict_decision_n - strict_mismatch) / strict_decision_n
                                          if strict_decision_n else None),
            "review_band_calls": int((new_review & known).sum()),
            "review_band_tp": review_tp, "review_band_fp": review_fp,
            "review_band_precision": (review_tp / (review_tp + review_fp)
                                      if review_tp + review_fp else None),
            "combined_alert_calls": int((alert & known).sum()),
            "combined_alert_precision": (alert_tp / (alert_tp + alert_fp)
                                         if alert_tp + alert_fp else None),
            "combined_alert_sensitivity": (alert_tp / (alert_tp + alert_fn)
                                            if alert_tp + alert_fn else None),
            "combined_alert_specificity": (alert_tn / (alert_tn + alert_fp)
                                           if alert_tn + alert_fp else None),
            "unresolved_known_labels": int((unresolved & known).sum()),
            "unresolved_known_label_rate": (int((unresolved & known).sum()) / int(known.sum())
                                             if known.any() else None),
            "region_gate_suppressed_image_present_calls": int((suppressed_pos & known).sum()),
            "suppressed_gt_positive": int((suppressed_pos & gt_pos & known).sum()),
            "suppressed_gt_negative": int((suppressed_pos & gt_neg & known).sum()),
            "exact_present_without_region_support": int((new_pos & ~reg_pass & known).sum()),
            "exact_present_without_region_support_gt_positive": int(
                (new_pos & ~reg_pass & gt_pos & known).sum()),
            "exact_present_without_region_support_gt_negative": int(
                (new_pos & ~reg_pass & gt_neg & known).sum()),
            "regional_gate_emitted_present_calls": int((old_emitted_pos & known).sum()),
            "review_patient_bootstrap95": _bootstrap_metrics(
                test["patient_id"], target, new_pos, new_review,
                args.bootstrap, args.seed + j),
        })
    return rows


def _normal_proxy_counts(data: dict, names: list[str]) -> list[dict]:
    target = data["image_target"]
    nf_idx = names.index("No Finding")
    pathology = [i for i, name in enumerate(names)
                 if name not in {"No Finding", "Support Devices"}]
    rows = []
    for idx, disease in enumerate(names):
        if disease in {"No Finding", "Support Devices"}:
            continue
        no_finding = target[:, nf_idx] == 1
        no_other_positive = ~np.any(target[:, pathology] == 1, axis=1)
        candidate = no_finding & no_other_positive & (target[:, idx] == -100)
        rows.append({"disease": disease,
                     "explicit_negative": int((target[:, idx] == 0).sum()),
                     "unknown_labels": int((target[:, idx] == -100).sum()),
                     "additional_no_finding_proxy_negatives": int(candidate.sum())})
    return rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-pred-dump", type=Path, default=DEFAULT_VAL)
    parser.add_argument("--test-pred-dump", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--base-thresholds", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--target-ppv", type=float, default=0.90)
    parser.add_argument("--target-specificity", type=float, default=0.90)
    parser.add_argument("--target-npv", type=float, default=0.95)
    parser.add_argument("--review-sensitivity", type=float, default=0.80)
    parser.add_argument("--review-specificity", type=float, default=0.80)
    parser.add_argument("--min-support", type=int, default=30)
    parser.add_argument("--min-calls", type=int, default=30)
    parser.add_argument("--min-patients", type=int, default=30)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    val, test = load_dump(args.val_pred_dump), load_dump(args.test_pred_dump)
    base = json.loads(args.base_thresholds.read_text(encoding="utf-8"))
    names = list(base.get("thresholds", {}).get("image", {}).keys())
    if not names:
        raise SystemExit("base threshold artifact has no image disease names")
    if names != C.CHEX_NAMES:
        raise SystemExit("disease order in threshold artifact does not match stage_4/constants.py")
    if val["image_prob"].shape[1] != len(names) or test["image_prob"].shape[1] != len(names):
        raise SystemExit("prediction class count does not match threshold artifact")
    if str(val.get("meta_split", "")).lower() != "val":
        raise SystemExit("calibration dump must have meta_split=val")
    if str(test.get("meta_split", "")).lower() != "test":
        raise SystemExit("evaluation dump must have meta_split=test")
    val_sha = str(val.get("meta_checkpoint_sha256", ""))
    test_sha = str(test.get("meta_checkpoint_sha256", ""))
    base_sha = str((base.get("provenance") or {}).get("checkpoint_sha256", ""))
    if not val_sha or val_sha != test_sha or val_sha != base_sha:
        raise SystemExit("Stage 2 checkpoint hashes do not match across val, test, and base thresholds")

    final_thresholds = {"image": {}, "region_by_name": base["thresholds"].get("region_by_name", {})}
    for j, disease in enumerate(names):
        if disease == "No Finding":
            continue
        p, y, patients = _known(val["image_prob"][:, j], val["image_target"][:, j],
                                val["patient_id"].astype(str))
        present, present_stats = fit_present(
            p, y, patients, args.target_ppv, args.target_specificity,
            args.min_support, args.min_calls, args.min_patients)
        absent, absent_stats = fit_absent(
            p, y, patients, present, args.target_npv,
            args.min_support, args.min_calls, args.min_patients)
        review, review_stats = fit_review(
            p, y, patients, present, absent, args.review_sensitivity,
            args.review_specificity, args.min_support, args.min_calls,
            args.min_patients)
        final_thresholds["image"][disease] = {
            "present_threshold": present,
            "present_supported": present is not None,
            "present_stats_validation": present_stats,
            "review_threshold": review,
            "review_supported": review is not None,
            "review_stats_validation": review_stats,
            "absent_threshold": absent,
            "absent_supported": absent is not None,
            "absent_stats_validation": absent_stats,
            "validation_n": len(y),
            "validation_positive": int((y == 1).sum()),
            "validation_negative": int((y == 0).sum()),
            "validation_auc": _auc(p, y),
        }

    cv_rows = _cv_review_audit(val, names, args)
    cv_by_disease = {row["disease"]: row for row in cv_rows}
    for disease, item in final_thresholds["image"].items():
        cv = cv_by_disease.get(disease) or {}
        eligible = (
            item["review_threshold"] is not None
            and int(cv.get("review_supported_folds", 0)) == args.folds
            and (cv.get("oof_combined_alert_sensitivity") or 0.0) >= args.review_sensitivity
            and (cv.get("oof_combined_alert_specificity") or 0.0) >= args.review_specificity
        )
        item["review_cv_eligible"] = bool(eligible)
        item["review_cv_metrics"] = cv or None
        if not eligible:
            item["review_threshold_validation_candidate"] = item["review_threshold"]
            item["review_threshold"] = None
            item["review_supported"] = False
            item["review_stats_validation"] = None
    region_pass = _region_gate_pass(test, base["thresholds"], names)
    test_rows = _test_rows(test, names, final_thresholds["image"],
                           base["thresholds"], region_pass, args)
    proxy_rows = _normal_proxy_counts(val, names)

    def _aggregate(rows: list[dict]) -> dict:
        totals = {key: int(sum(row[key] for row in rows)) for key in (
            "test_known", "test_positive", "test_negative", "exact_confirmed_calls",
            "exact_confirmed_tp", "exact_confirmed_fp", "exact_absent_calls",
            "review_band_calls", "review_band_tp", "review_band_fp",
            "combined_alert_calls", "region_gate_suppressed_image_present_calls",
            "exact_present_without_region_support", "strict_decision_calls",
            "strict_decision_mismatches", "unresolved_known_labels")}
        totals["strict_decision_accuracy"] = (
            (totals["strict_decision_calls"] - totals["strict_decision_mismatches"])
            / totals["strict_decision_calls"] if totals["strict_decision_calls"] else None)
        totals["exact_confirmed_precision"] = (
            totals["exact_confirmed_tp"] / totals["exact_confirmed_calls"]
            if totals["exact_confirmed_calls"] else None)
        totals["exact_confirmed_sensitivity"] = (
            totals["exact_confirmed_tp"] / totals["test_positive"]
            if totals["test_positive"] else None)
        totals["review_band_precision"] = (
            totals["review_band_tp"] / totals["review_band_calls"]
            if totals["review_band_calls"] else None)
        totals["combined_alert_precision"] = (
            (totals["exact_confirmed_tp"] + totals["review_band_tp"])
            / totals["combined_alert_calls"] if totals["combined_alert_calls"] else None)
        totals["combined_alert_sensitivity"] = (
            (totals["exact_confirmed_tp"] + totals["review_band_tp"])
            / totals["test_positive"] if totals["test_positive"] else None)
        return totals

    pathology_rows = [row for row in test_rows if row["disease"] != "Support Devices"]
    device_rows = [row for row in test_rows if row["disease"] == "Support Devices"]
    totals = _aggregate(test_rows)
    pathology_totals = _aggregate(pathology_rows)
    device_totals = _aggregate(device_rows)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    policy_artifact = {
        "schema_version": 1,
        "description": "Exploratory Stage-4 policy trial; do not describe as clinical cutoffs.",
        "stage2_checkpoint_sha256": val_sha,
        "validation_dump": str(args.val_pred_dump),
        "validation_dump_sha256": _sha256(args.val_pred_dump),
        "test_dump": str(args.test_pred_dump),
        "test_dump_sha256": _sha256(args.test_pred_dump),
        "base_threshold_artifact": str(args.base_thresholds),
        "base_threshold_artifact_sha256": _sha256(args.base_thresholds),
        "label_protocol": "explicit image targets 0/1 only; -100 remains unknown; No Finding is not thresholded",
        "threshold_selection": {
            "candidate_values": "all unique validation score breakpoints",
            "present": {"ppv": args.target_ppv, "specificity": args.target_specificity,
                        "min_known_positives": args.min_support,
                        "min_known_negatives": args.min_support,
                        "min_calls": args.min_calls, "min_call_patients": args.min_patients},
            "review": {"sensitivity": args.review_sensitivity,
                       "specificity": args.review_specificity,
                       "min_known_positives": args.min_support,
                       "min_known_negatives": args.min_support,
                       "min_calls": args.min_calls, "min_call_patients": args.min_patients},
            "absent": {"npv": args.target_npv,
                       "min_known_positives": args.min_support,
                       "min_known_negatives": args.min_support,
                       "min_calls": args.min_calls,
                       "min_call_patients": args.min_patients},
        },
        "image_review_thresholds": {
            disease: item["review_threshold"]
            for disease, item in final_thresholds["image"].items()
            if item["review_threshold"] is not None
        },
        "image_thresholds": final_thresholds["image"],
        "report_policy": {
            "decouple_image_region": True,
            "review_flag_is_not_confirmed_finding": True,
            "evidence_gate_is_display_only": True,
        },
    }
    (args.out_dir / "stage4_policy.json").write_text(
        json.dumps(policy_artifact, indent=2, ensure_ascii=False), encoding="utf-8")
    # Keep the report runner's existing threshold schema and region gates. Only
    # replace image-level cutoffs for the calibrated diseases; region cutoffs
    # remain byte-for-byte values from the current validated artifact.
    merged = dict(base)
    merged["schema_version"] = int(base.get("schema_version", 2)) + 1
    merged["source"] = "Stage-4 exploratory exact-breakpoint calibration on validation"
    merged["provenance"] = dict(base.get("provenance") or {})
    merged["provenance"].update({
        "split": "val",
        "policy_artifact": str(args.out_dir / "stage4_policy.json"),
        "policy_artifact_sha256": _sha256(args.out_dir / "stage4_policy.json"),
    })
    merged["policy"] = {
        "threshold_grid": "all unique validation score breakpoints",
        "present": "lowest breakpoint satisfying PPV and specificity with label/call/patient support",
        "absent": "largest breakpoint below present satisfying NPV with label/call/patient support",
        "unknown_labels": "excluded (-100)",
        "unsupported_pair": "abstain; no pooled fallback",
        "stage4_trial": "see policy_artifact",
    }
    merged_thresholds = dict(base.get("thresholds") or {})
    merged_thresholds["image"] = dict(merged_thresholds.get("image") or {})
    merged_thresholds["image"].update(final_thresholds["image"])
    merged["thresholds"] = merged_thresholds
    merged_path = args.out_dir / "m5_disease_thresholds.exact.json"
    merged_path.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_csv(args.out_dir / "validation_patient_cv.csv", cv_rows)
    _write_csv(args.out_dir / "test_image_level_mismatch.csv", test_rows)
    _write_csv(args.out_dir / "validation_no_finding_proxy_counts.csv", proxy_rows)
    summary = {
        "validation_rows": int(len(val["image_target"])),
        "test_rows": int(len(test["image_target"])),
        "validation_review_supported": [d for d, x in final_thresholds["image"].items()
                                         if x["review_supported"]],
        "validation_present_supported_exact": [d for d, x in final_thresholds["image"].items()
                                               if x["present_supported"]],
        "validation_absent_supported_exact": [d for d, x in final_thresholds["image"].items()
                                              if x["absent_supported"]],
        "review_support_cv_folds": {row["disease"]: row["review_supported_folds"]
                                    for row in cv_rows},
        "test_known_disease_image_labels": int(sum(row["test_known"] for row in test_rows)),
        "test_review_band_calls": int(sum(row["review_band_calls"] for row in test_rows)),
        "test_review_band_true_positive": int(sum(row["review_band_tp"] for row in test_rows)),
        "test_review_band_false_positive": int(sum(row["review_band_fp"] for row in test_rows)),
        "test_combined_alert_calls": int(sum(row["combined_alert_calls"] for row in test_rows)),
        "test_exact_present_calls": int(sum(row["exact_confirmed_calls"] for row in test_rows)),
        "test_region_gate_suppressed_image_present_calls": int(
            sum(row["region_gate_suppressed_image_present_calls"] for row in test_rows)),
        "test_aggregate_disease_image_metrics": totals,
        "test_aggregate_pathology_image_metrics": pathology_totals,
        "test_support_devices_image_metrics": device_totals,
        "note": "Test metrics use the locked validation policy. Do not tune thresholds from test results.",
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Policy artifact: {args.out_dir / 'stage4_policy.json'}")
    print(f"Merged report thresholds: {merged_path}")
    print(f"Review cutoffs supported on validation: {summary['validation_review_supported']}")
    print(f"Exact strict-present cutoffs supported: {summary['validation_present_supported_exact']}")
    print(f"Test audit: {args.out_dir / 'test_image_level_mismatch.csv'}")
    print(f"Test labels/calls summary: {totals}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
