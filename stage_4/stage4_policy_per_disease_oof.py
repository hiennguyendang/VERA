"""Per-disease patient-grouped OOF audit for Stage-4 image policy tiers.

Uses saved Stage 2 validation probabilities, explicit 0/1 labels, and the exact
empirical-threshold helpers from stage4_policy_dedup_audit.py. No inference or
training is performed.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from stage4_policy_dedup_audit import (
    DEFAULT_LABEL_MAP,
    DEFAULT_VAL,
    NO_FINDING,
    SUPPORT_DEVICES,
    _fit_absent,
    _fit_present,
    _fit_review,
    _group_metrics,
    _load_dump,
    _states,
    _write_csv,
)


def _rates(tp: int, fp: int, positives: int, negatives: int) -> dict:
    fn = positives - tp
    tn = negatives - fp
    sensitivity = tp / positives if positives else None
    specificity = tn / negatives if negatives else None
    precision = tp / (tp + fp) if tp + fp else None
    lr_plus = (sensitivity / (1.0 - specificity)
               if sensitivity is not None and specificity is not None and specificity < 1.0
               else (float("inf") if sensitivity and specificity == 1.0 else None))
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision, "sensitivity": sensitivity,
        "specificity": specificity, "lr_plus": lr_plus,
    }


def _auc(scores: np.ndarray, targets: np.ndarray) -> float | None:
    known = np.isin(targets, [0, 1])
    p = np.asarray(scores[known], dtype=np.float64)
    y = np.asarray(targets[known], dtype=np.int8)
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    if not n_pos or not n_neg:
        return None
    order = np.argsort(p, kind="mergesort")
    ps, ys = p[order], y[order]
    _, starts = np.unique(ps, return_index=True)
    ends = np.r_[starts[1:], len(ps)]
    pos_by_score = np.add.reduceat((ys == 1).astype(np.int64), starts)
    rank_mean = (starts + 1 + ends) / 2.0
    positive_rank_sum = float(np.sum(pos_by_score * rank_mean))
    return (positive_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _macro(rows: list[dict], keys: tuple[str, ...]) -> dict:
    out = {}
    for key in keys:
        values = [row[key] for row in rows if row.get(key) is not None
                  and np.isfinite(row[key])]
        out[key] = float(np.mean(values)) if values else None
    out["diseases_with_confirmed_calls"] = sum(int(row.get("confirmed_oof_calls", 0) > 0)
                                                 for row in rows)
    out["pathologies"] = len(rows)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-dump", type=Path, default=DEFAULT_VAL)
    parser.add_argument("--label-map", type=Path, default=DEFAULT_LABEL_MAP)
    parser.add_argument("--out-dir", type=Path,
                        default=Path(__file__).resolve().parents[1] / "data/m5_stage4_policy_dedup_v2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--min-support", type=int, default=30)
    parser.add_argument("--min-calls", type=int, default=30)
    parser.add_argument("--min-patients", type=int, default=30)
    parser.add_argument("--review-specificity", type=float, default=0.75)
    parser.add_argument("--confirmed-min-lr-plus", type=float, default=5.0)
    args = parser.parse_args()

    data = _load_dump(args.val_dump)
    label_map = json.loads(args.label_map.read_text(encoding="utf-8"))
    names = [str(label_map[str(i)]) for i in range(len(label_map))]
    pathology_indices = [i for i, name in enumerate(names)
                         if name not in {NO_FINDING, SUPPORT_DEVICES}]
    patients = data["patient_id"]
    patient_names = np.unique(patients)
    rng = np.random.default_rng(args.seed)
    rng.shuffle(patient_names)
    folds = [np.asarray(fold) for fold in np.array_split(patient_names, args.folds) if len(fold)]

    # Accumulate held-out predictions per disease. A missing threshold in a
    # training fold means abstain for that fold; it is not silently backfilled.
    accum: dict[str, dict] = {}
    fold_rows = []
    for j in pathology_indices:
        disease = names[j]
        accum[disease] = {
            "positive": 0, "negative": 0,
            "confirmed_tp": 0, "confirmed_fp": 0,
            "confirmed_supported_folds": 0, "confirmed_calls": 0,
            "review_tp": 0, "review_fp": 0, "review_calls": 0,
            "combined_tp": 0, "combined_fp": 0,
            "review_candidate_folds": 0,
            "review_candidate_full_val_cutoff": None,
            "confirmed_full_val_cutoff": None,
            "full_val_review_incremental_calls": None,
            "full_val_review_incremental_patients": None,
            "validation_auc": None,
        }

    for j in pathology_indices:
        disease = names[j]
        p, y = data["prob"][:, j], data["target"][:, j]
        full_present, _ = _fit_present(p, y, patients, 0.90, 0.90,
                                       args.min_support, args.min_calls, args.min_patients)
        full_absent, _ = _fit_absent(p, y, patients, full_present, 0.95,
                                     args.min_support, args.min_calls, args.min_patients)
        full_review, full_review_stats = _fit_review(
            p, y, patients, full_present, full_absent, args.review_specificity,
            args.min_support, args.min_calls, args.min_patients)
        state = _states(p[:, None], [{"present": full_present, "absent": full_absent,
                                      "review": full_review}])[:, 0]
        mask = (y == 0) | (y == 1)
        a = accum[disease]
        a["confirmed_full_val_cutoff"] = full_present
        a["review_candidate_full_val_cutoff"] = full_review
        a["full_val_review_incremental_calls"] = (
            full_review_stats.get("incremental_band_calls") if full_review_stats else 0)
        a["full_val_review_incremental_patients"] = (
            full_review_stats.get("incremental_band_patients") if full_review_stats else 0)
        a["validation_auc"] = None
        a["validation_auc"] = _auc(p, y)

    for fold_id, held_patients in enumerate(folds, start=1):
        held = np.isin(patients, held_patients)
        train = ~held
        for j in pathology_indices:
            disease = names[j]
            p, y = data["prob"][:, j], data["target"][:, j]
            strict_t, strict_stats = _fit_present(
                p[train], y[train], patients[train], 0.90, 0.90,
                args.min_support, args.min_calls, args.min_patients)
            absent_t, _ = _fit_absent(
                p[train], y[train], patients[train], strict_t, 0.95,
                args.min_support, args.min_calls, args.min_patients)
            review_t, review_stats = _fit_review(
                p[train], y[train], patients[train], strict_t, absent_t,
                args.review_specificity, args.min_support, args.min_calls,
                args.min_patients)

            held_state = _states(p[held, None], [{"present": strict_t,
                                                  "absent": absent_t,
                                                  "review": review_t}])[:, 0]
            known = (y[held] == 0) | (y[held] == 1)
            yh = y[held][known]
            sh = held_state[known]
            positive = yh == 1
            negative = yh == 0
            confirmed = sh == "present"
            review = sh == "review"
            tp = int((confirmed & positive).sum())
            fp = int((confirmed & negative).sum())
            rtp = int((review & positive).sum())
            rfp = int((review & negative).sum())
            ctp = tp + rtp
            cfp = fp + rfp
            a = accum[disease]
            a["positive"] += int(positive.sum())
            a["negative"] += int(negative.sum())
            a["confirmed_tp"] += tp
            a["confirmed_fp"] += fp
            a["confirmed_calls"] += int(confirmed.sum())
            a["review_tp"] += rtp
            a["review_fp"] += rfp
            a["review_calls"] += int(review.sum())
            a["combined_tp"] += ctp
            a["combined_fp"] += cfp
            a["confirmed_supported_folds"] += int(strict_t is not None)
            a["review_candidate_folds"] += int(review_t is not None)

            combined_rates = _rates(ctp, cfp, int(positive.sum()), int(negative.sum()))
            review_precision = rtp / (rtp + rfp) if rtp + rfp else None
            review_sensitivity = rtp / int(positive.sum()) if positive.any() else None
            fold_rows.append({
                "disease": disease, "fold": fold_id,
                "confirmed_cutoff_supported": strict_t is not None,
                "review_cutoff_candidate": review_t is not None,
                "held_positive": int(positive.sum()), "held_negative": int(negative.sum()),
                "confirmed_calls": int(confirmed.sum()), "confirmed_tp": tp, "confirmed_fp": fp,
                "confirmed_precision": tp / (tp + fp) if tp + fp else None,
                "confirmed_sensitivity": tp / int(positive.sum()) if positive.any() else None,
                "confirmed_specificity": (int((negative & ~confirmed).sum()) / int(negative.sum())
                                          if negative.any() else None),
                "review_incremental_calls": int(review.sum()), "review_tp": rtp,
                "review_fp": rfp, "review_precision": review_precision,
                "review_sensitivity_added": review_sensitivity,
                "combined_alert_precision": combined_rates["precision"],
                "combined_alert_sensitivity": combined_rates["sensitivity"],
                "combined_alert_specificity": combined_rates["specificity"],
                "combined_alert_lr_plus": combined_rates["lr_plus"],
            })

    disease_rows = []
    for disease, a in accum.items():
        conf = _rates(a["confirmed_tp"], a["confirmed_fp"], a["positive"], a["negative"])
        review = _rates(a["review_tp"], a["review_fp"], a["positive"], a["negative"])
        combined = _rates(a["combined_tp"], a["combined_fp"], a["positive"], a["negative"])
        prevalence = a["positive"] / (a["positive"] + a["negative"])
        row = {
            "disease": disease,
            "validation_positive": a["positive"], "validation_negative": a["negative"],
            "explicit_positive_prevalence": prevalence, "validation_auc": a["validation_auc"],
            "confirmed_cutoff_full_val": a["confirmed_full_val_cutoff"],
            "confirmed_cutoff_oof_folds": a["confirmed_supported_folds"],
            "confirmed_oof_calls": a["confirmed_calls"],
            "confirmed_oof_tp": a["confirmed_tp"],
            "confirmed_oof_fp": a["confirmed_fp"],
            "confirmed_oof_precision": conf["precision"],
            "confirmed_oof_sensitivity": conf["sensitivity"],
            "confirmed_oof_specificity": conf["specificity"],
            "confirmed_oof_lr_plus": conf["lr_plus"],
            "review_cutoff_full_val": a["review_candidate_full_val_cutoff"],
            "review_incremental_calls_full_val": a["full_val_review_incremental_calls"],
            "review_incremental_patients_full_val": a["full_val_review_incremental_patients"],
            "review_cutoff_candidate_oof_folds": a["review_candidate_folds"],
            "review_oof_incremental_calls": a["review_calls"],
            "review_oof_tp": a["review_tp"], "review_oof_fp": a["review_fp"],
            "review_oof_precision": review["precision"],
            "review_oof_sensitivity_added": (a["review_tp"] / a["positive"] if a["positive"] else None),
            "review_oof_specificity": 1.0 - a["review_fp"] / a["negative"] if a["negative"] else None,
            "review_oof_lr_plus": ((a["review_tp"] / a["positive"])
                                   / (a["review_fp"] / a["negative"]))
                                  if a["positive"] and a["negative"] and a["review_fp"] else None,
            "combined_oof_calls": a["confirmed_calls"] + a["review_calls"],
            "combined_oof_tp": a["combined_tp"], "combined_oof_fp": a["combined_fp"],
            "combined_oof_precision": combined["precision"],
            "combined_oof_sensitivity": combined["sensitivity"],
            "combined_oof_specificity": combined["specificity"],
            "combined_oof_lr_plus": combined["lr_plus"],
            "confirmed_lr5_cutoff_supported": False,
        }
        disease_rows.append(row)

    # Diagnostic rule alternative: keep the same PPV/specificity/support
    # conditions, and additionally require LR+ >= the predeclared CLI value.
    # This measures whether the current confirmed tier is being driven mainly
    # by the explicit-label prevalence; it does not replace the current policy.
    lr5_fold_rows = []
    for fold_id, held_patients in enumerate(folds, start=1):
        held = np.isin(patients, held_patients)
        train = ~held
        for j in pathology_indices:
            disease = names[j]
            p, y = data["prob"][:, j], data["target"][:, j]
            known_train = train & np.isin(y, [0, 1])
            threshold, _ = _fit_present(
                p[known_train], y[known_train], patients[known_train], 0.90, 0.90,
                args.min_support, args.min_calls, args.min_patients)
            # Find the lowest empirical cutoff meeting the current precision
            # and specificity floors plus the LR+ floor on this training fold.
            if threshold is not None:
                known = known_train
                order = np.argsort(p[known], kind="mergesort")
                pp, yy, ppl = p[known][order], y[known][order], patients[known][order]
                cuts, starts = np.unique(pp, return_index=True)
                gp = np.add.reduceat((yy == 1).astype(np.int64), starts)
                gn = np.add.reduceat((yy == 0).astype(np.int64), starts)
                tpv, fpv = np.cumsum(gp[::-1])[::-1], np.cumsum(gn[::-1])[::-1]
                positives, negatives = int((yy == 1).sum()), int((yy == 0).sum())
                calls = tpv + fpv
                prec = tpv / np.maximum(calls, 1)
                sens = tpv / max(positives, 1)
                spec = (negatives - fpv) / max(negatives, 1)
                lrp = sens / np.maximum(1.0 - spec, 1e-12)
                patient_max = np.asarray(list({person: float(pp[ppl == person].max())
                                               for person in np.unique(ppl)}.values()))
                enough_patients = (len(patient_max)
                                   - np.searchsorted(np.sort(patient_max), cuts, side="left")
                                   >= args.min_patients)
                ok = ((calls >= args.min_calls) & (prec >= 0.90) & (spec >= 0.90)
                      & (lrp >= args.confirmed_min_lr_plus) & enough_patients)
                valid = np.flatnonzero(ok)
                lr_threshold = float(cuts[valid[0]]) if len(valid) else None
            else:
                lr_threshold = None
            known_held = held & np.isin(y, [0, 1])
            yh = y[known_held]
            pred = p[known_held] >= lr_threshold if lr_threshold is not None else np.zeros(len(yh), dtype=bool)
            pos, neg = yh == 1, yh == 0
            tp, fp = int((pred & pos).sum()), int((pred & neg).sum())
            lr5_fold_rows.append({
                "disease": disease, "fold": fold_id,
                "lr5_cutoff_supported": lr_threshold is not None,
                "held_positive": int(pos.sum()), "held_negative": int(neg.sum()),
                "calls": int(pred.sum()), "tp": tp, "fp": fp,
            })
    for row in disease_rows:
        subset = [x for x in lr5_fold_rows if x["disease"] == row["disease"]]
        tp = sum(x["tp"] for x in subset)
        fp = sum(x["fp"] for x in subset)
        pos = sum(x["held_positive"] for x in subset)
        neg = sum(x["held_negative"] for x in subset)
        rr = _rates(tp, fp, pos, neg)
        row.update({
            "confirmed_lr5_cutoff_supported_folds": sum(x["lr5_cutoff_supported"] for x in subset),
            "confirmed_lr5_oof_calls": sum(x["calls"] for x in subset),
            "confirmed_lr5_oof_precision": rr["precision"],
            "confirmed_lr5_oof_sensitivity": rr["sensitivity"],
            "confirmed_lr5_oof_specificity": rr["specificity"],
            "confirmed_lr5_oof_lr_plus": rr["lr_plus"],
        })

    metric_keys = ("confirmed_oof_precision", "confirmed_oof_sensitivity",
                   "confirmed_oof_specificity", "confirmed_oof_lr_plus",
                   "review_oof_precision", "review_oof_sensitivity_added",
                   "review_oof_specificity", "review_oof_lr_plus",
                   "combined_oof_precision", "combined_oof_sensitivity",
                   "combined_oof_specificity", "combined_oof_lr_plus",
                   "confirmed_lr5_oof_precision", "confirmed_lr5_oof_sensitivity",
                   "confirmed_lr5_oof_specificity", "confirmed_lr5_oof_lr_plus")
    macro = _macro(disease_rows, metric_keys)
    tier_macros = {}
    for tier, keys, call_key in (
        ("confirmed", ("confirmed_oof_precision", "confirmed_oof_sensitivity",
                        "confirmed_oof_specificity", "confirmed_oof_lr_plus"),
         "confirmed_oof_calls"),
        ("review_incremental", ("review_oof_precision", "review_oof_sensitivity_added",
                                 "review_oof_specificity", "review_oof_lr_plus"),
         "review_oof_incremental_calls"),
        ("combined_alert", ("combined_oof_precision", "combined_oof_sensitivity",
                             "combined_oof_specificity", "combined_oof_lr_plus"),
         "combined_oof_calls"),
        ("confirmed_lr5", ("confirmed_lr5_oof_precision", "confirmed_lr5_oof_sensitivity",
                            "confirmed_lr5_oof_specificity", "confirmed_lr5_oof_lr_plus"),
         "confirmed_lr5_oof_calls"),
    ):
        eligible = [row for row in disease_rows if int(row.get(call_key) or 0) > 0]
        tier_macros[tier] = {
            "diseases_with_calls": len(eligible),
            "pathologies": len(disease_rows),
            "metrics": {key: float(np.mean([r[key] for r in eligible
                                             if r.get(key) is not None and np.isfinite(r[key])]))
                        if any(r.get(key) is not None and np.isfinite(r[key]) for r in eligible)
                        else None for key in keys},
        }
    pooled = {}
    for tier, tp_key, fp_key, call_key in (
        ("confirmed", "confirmed_oof_tp", "confirmed_oof_fp", "confirmed_oof_calls"),
        ("review_incremental", "review_oof_tp", "review_oof_fp", "review_oof_incremental_calls"),
        ("combined_alert", "combined_oof_tp", "combined_oof_fp", "combined_oof_calls"),
        ("confirmed_lr5", None, None, "confirmed_lr5_oof_calls"),
    ):
        if tier == "confirmed_lr5":
            # Counts are collected from the dedicated fold table below.
            continue
        tp = sum(int(row.get(tp_key) or 0) for row in disease_rows)
        fp = sum(int(row.get(fp_key) or 0) for row in disease_rows)
        positive_total = sum(int(row["validation_positive"]) for row in disease_rows)
        negative_total = sum(int(row["validation_negative"]) for row in disease_rows)
        pooled[tier] = {"calls": sum(int(row.get(call_key) or 0) for row in disease_rows),
                        **_rates(tp, fp, positive_total, negative_total)}
    lr5_tp = sum(int(x["tp"]) for x in lr5_fold_rows)
    lr5_fp = sum(int(x["fp"]) for x in lr5_fold_rows)
    lr5_pos = sum(int(x["held_positive"]) for x in lr5_fold_rows)
    lr5_neg = sum(int(x["held_negative"]) for x in lr5_fold_rows)
    pooled["confirmed_lr5"] = {"calls": sum(int(x["calls"]) for x in lr5_fold_rows),
                                **_rates(lr5_tp, lr5_fp, lr5_pos, lr5_neg)}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(args.out_dir / "stage4_policy_per_disease_oof.csv", disease_rows)
    _write_csv(args.out_dir / "stage4_policy_per_disease_oof_folds.csv", fold_rows)
    _write_csv(args.out_dir / "stage4_policy_confirmed_lr5_oof_folds.csv", lr5_fold_rows)
    result = {
        "status": "validation-only patient-grouped OOF audit; no test labels used for cutoff selection",
        "score_source": "unrounded float32 sigmoid probabilities from Stage 2 validation NPZ",
        "label_policy": "explicit 0/1 only; -100 excluded; 12 pathologies; Support Devices excluded",
        "folds": args.folds,
        "review_specificity_floor": args.review_specificity,
        "confirmed_policy": {"ppv_min": 0.90, "specificity_min": 0.90,
                             "min_lr_plus_diagnostic_alternative": args.confirmed_min_lr_plus,
                             "min_support_each_class": args.min_support,
                             "min_calls": args.min_calls, "min_patients": args.min_patients},
        "macro_validation_oof": macro,
        "macro_by_tier_validation_oof": tier_macros,
        "pooled_validation_oof": pooled,
        "per_disease_csv": "stage4_policy_per_disease_oof.csv",
        "fold_rows_csv": "stage4_policy_per_disease_oof_folds.csv",
        "lr5_fold_rows_csv": "stage4_policy_confirmed_lr5_oof_folds.csv",
    }
    (args.out_dir / "stage4_policy_per_disease_oof.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False,
                   default=lambda value: value.item() if isinstance(value, np.generic) else str(value)),
        encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False,
                     default=lambda value: value.item() if isinstance(value, np.generic) else str(value)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
