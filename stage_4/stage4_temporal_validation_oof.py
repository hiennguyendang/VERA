"""Patient-grouped OOF audit of Stage-4 temporal endpoint gates on validation.

Uses saved Stage 2/Stage 3 validation predictions and existing label arrays. For each
patient fold, temporal temperature/class gates and Stage-2 endpoint thresholds
are fitted on the other folds and applied to held-out patients. No model
training or inference is performed.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stage_3/src"))
import constants as STAGE3C  # noqa: E402

from stage4_policy_dedup_audit import (  # noqa: E402
    DEFAULT_LABEL_MAP,
    DEFAULT_VAL,
    NO_FINDING,
    SUPPORT_DEVICES,
    _fit_absent,
    _fit_present,
    _fit_review,
    _load_dump,
)

DEFAULT_STAGE3_PRED = ROOT / "data/m5_full_test_kl0025_dist0500/stage3_pred.val.full.jsonl"
DEFAULT_STAGE3_LABELS = ROOT / "data/stage3_labels"
DEFAULT_OUT = ROOT / "data/m5_stage4_policy_dedup_v2"
CLASSES = ("stable", "improved", "worsened")


def _fit_temperature(prob: np.ndarray, target: np.ndarray) -> float:
    if len(target) < 50 or len(np.unique(target)) < 2:
        return 1.0
    logits = np.log(np.clip(prob.astype(np.float64), 1e-8, 1.0))
    best_t, best_loss = 1.0, float("inf")
    for t in np.linspace(0.3, 6.0, 200):
        z = logits / t
        z -= z.max(axis=1, keepdims=True)
        loss = float((-z[np.arange(len(target)), target]
                      + np.log(np.exp(z).sum(axis=1))).mean())
        if loss < best_loss:
            best_t, best_loss = float(t), loss
    return best_t


def _calibrate(prob: np.ndarray, temperature: float) -> np.ndarray:
    z = np.log(np.clip(prob.astype(np.float64), 1e-8, 1.0)) / max(temperature, 1e-6)
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _fit_gates(prob: np.ndarray, target: np.ndarray, precision_floor: float,
               min_support: int) -> list[float | None]:
    pred = prob.argmax(axis=1)
    gates: list[float | None] = []
    for cls in range(len(CLASSES)):
        selected = pred == cls
        confidence = prob[selected, cls]
        correct = target[selected] == cls
        gate = None
        if len(confidence) >= min_support:
            for threshold in np.unique(confidence):
                keep = confidence >= threshold
                n = int(keep.sum())
                if n >= min_support and float(correct[keep].mean()) >= precision_floor:
                    gate = float(threshold)
                    break
        gates.append(gate)
    return gates


def _states_for_scores(prob: np.ndarray, thresholds: list[dict]) -> np.ndarray:
    states = np.full(prob.shape, "unknown", dtype=object)
    for j, item in enumerate(thresholds):
        present, absent, review = item.get("present"), item.get("absent"), item.get("review")
        if absent is not None:
            states[prob[:, j] <= float(absent), j] = "absent"
        if present is not None:
            states[prob[:, j] >= float(present), j] = "present"
        if review is not None:
            mask = prob[:, j] >= float(review)
            if present is not None:
                mask &= prob[:, j] < float(present)
            if absent is not None:
                mask &= prob[:, j] > float(absent)
            states[mask, j] = "review"
    return states


def _read_manifest(path: Path, split: str) -> tuple[dict[str, int], list[str]]:
    by_id, patients = {}, []
    with path.open(encoding="utf-8") as stream:
        for i, line in enumerate(stream):
            row = json.loads(line)
            if row.get("ok", True) and str(row.get("split", "")).lower() == split:
                by_id[str(row["image_id"])] = i
                patients.append(str(row["image_id"]).split("_", 2)[1])
    return by_id, patients


def _load_temporal_rows(pred_path: Path, stage3_labels_dir: Path,
                        stage2: dict, split: str) -> tuple[list[dict], dict]:
    manifest_index, _ = _read_manifest(stage3_labels_dir / "manifest.jsonl", split)
    progression = np.load(stage3_labels_dir / "progression.npy", mmap_mode="r")
    rows = []
    seen = set()
    counts = {"prediction_rows": 0, "matched_stage3_manifest": 0,
              "matched_current_and_previous_stage2_images": 0,
              "duplicate_current_ids": 0, "missing_pair_endpoint_stage2": 0}
    with pred_path.open(encoding="utf-8") as stream:
        for line in stream:
            rec = json.loads(line)
            counts["prediction_rows"] += 1
            image_id = str(rec.get("image_id"))
            if image_id not in manifest_index:
                continue
            counts["matched_stage3_manifest"] += 1
            if image_id in seen:
                counts["duplicate_current_ids"] += 1
                raise ValueError(f"Duplicate current image in Stage 3 validation dump: {image_id}")
            seen.add(image_id)
            prior_id = str(rec.get("prior_image_id") or "")
            if image_id not in stage2["id_index"] or prior_id not in stage2["id_index"]:
                counts["missing_pair_endpoint_stage2"] += 1
                continue
            counts["matched_current_and_previous_stage2_images"] += 1
            row_idx = manifest_index[image_id]
            target_matrix = np.asarray(progression[row_idx])
            targets = {}
            diseases = rec.get("diseases") or {}
            for disease in STAGE3C.CHEX_NAMES:
                if disease in {NO_FINDING, SUPPORT_DEVICES}:
                    continue
                item = diseases.get(disease) or {}
                probs = item.get("probs") or []
                if len(probs) != 3:
                    continue
                regional = target_matrix[:, STAGE3C.CHEX_INDEX[disease]]
                valid = regional != STAGE3C.UNKNOWN
                if not valid.any():
                    continue
                label = int(np.bincount(regional[valid].astype(np.int64), minlength=3).argmax())
                targets[disease] = label
                rows.append({
                    "image_id": image_id, "prior_image_id": prior_id,
                    "patient_id": stage2["patient_by_id"][image_id],
                    "disease": disease, "target": label,
                    "probs": np.asarray(probs, dtype=np.float64),
                })
    return rows, counts


def _counts(y: np.ndarray, pred: np.ndarray) -> dict:
    valid_pred = pred >= 0
    correct = valid_pred & (pred == y)
    precision = int(correct.sum()) / int(valid_pred.sum()) if valid_pred.any() else None
    recall = int(correct.sum()) / len(y) if len(y) else None
    class_metrics = {}
    for cls, name in enumerate(CLASSES):
        pc = pred == cls
        positives = y == cls
        class_metrics[name] = {
            "support": int(positives.sum()), "predicted": int(pc.sum()),
            "matched": int((pc & positives).sum()),
            "precision": float((pc & positives).sum() / pc.sum()) if pc.any() else None,
            "recall": float((pc & positives).sum() / positives.sum()) if positives.any() else 0.0,
        }
    f1s = []
    for cls, name in enumerate(CLASSES):
        m = class_metrics[name]
        p, r = m["precision"], m["recall"]
        f1s.append(2 * p * r / (p + r) if p is not None and p + r else 0.0)
    return {
        "annotated_disease_pairs": int(len(y)),
        "predicted_direct_states": int(valid_pred.sum()),
        "matched_states": int(correct.sum()),
        "precision": precision, "recall": recall,
        "coverage": float(valid_pred.mean()) if len(y) else None,
        "macro_f1_over_three_classes": float(np.mean(f1s)) if f1s else None,
        "per_class": class_metrics,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage2-val-dump", type=Path, default=DEFAULT_VAL)
    parser.add_argument("--stage3-val-pred", type=Path, default=DEFAULT_STAGE3_PRED)
    parser.add_argument("--stage3-labels-dir", type=Path, default=DEFAULT_STAGE3_LABELS)
    parser.add_argument("--label-map", type=Path, default=DEFAULT_LABEL_MAP)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--min-support", type=int, default=30)
    parser.add_argument("--min-calls", type=int, default=30)
    parser.add_argument("--min-patients", type=int, default=30)
    parser.add_argument("--min-temporal-gate-support", type=int, default=30)
    parser.add_argument("--temporal-precision", type=float, default=0.90)
    parser.add_argument("--temporal-review-precision", type=float, default=0.75)
    parser.add_argument("--review-specificity", type=float, default=0.75)
    args = parser.parse_args()

    stage2 = _load_dump(args.stage2_val_dump)
    id_index = {image_id: i for i, image_id in enumerate(stage2["image_id"])}
    stage2 = {**stage2, "id_index": id_index,
          "patient_by_id": {image_id: stage2["patient_id"][i]
                            for i, image_id in enumerate(stage2["image_id"])}}
    rows, input_counts = _load_temporal_rows(args.stage3_val_pred, args.stage3_labels_dir, stage2, "val")
    if not rows:
        raise RuntimeError("No usable Stage 3 validation disease-pair rows found")

    patient_names = np.unique(stage2["patient_id"])
    rng = np.random.default_rng(args.seed)
    rng.shuffle(patient_names)
    fold_patients = [set(x.tolist()) for x in np.array_split(patient_names, args.folds) if len(x)]
    row_patients = np.asarray([r["patient_id"] for r in rows])
    row_diseases = np.asarray([r["disease"] for r in rows], dtype=object)
    y = np.asarray([r["target"] for r in rows], dtype=np.int64)
    raw_prob = np.stack([r["probs"] for r in rows])
    ids = np.asarray([r["image_id"] for r in rows], dtype=object)
    priors = np.asarray([r["prior_image_id"] for r in rows], dtype=object)
    stage2_current_idx = np.asarray([id_index[x] for x in ids], dtype=np.int64)
    stage2_prior_idx = np.asarray([id_index[x] for x in priors], dtype=np.int64)
    names = [str(json.loads(args.label_map.read_text(encoding="utf-8"))[str(i)])
             for i in range(len(json.loads(args.label_map.read_text(encoding="utf-8"))))]
    disease_to_stage2_idx = {name: i for i, name in enumerate(names)}

    high_keys = ("stage3_gates_only", "current_stage4_endpoint_gate",
                 "block_both_confirmed_absent")
    review_keys = ("stage3_review_band_only", "current_stage4_review_band",
                   "block_both_absent_review_band")
    predictions = {key: np.full(len(rows), -1, dtype=np.int8)
                   for key in (*high_keys, *review_keys)}
    fold_details = []
    gate_support = {str(level): defaultdict(int)
                    for level in (args.temporal_precision, args.temporal_review_precision)}
    for fold_id, held_people in enumerate(fold_patients, start=1):
        held = np.isin(row_patients, list(held_people))
        train = ~held
        stage2_held = np.isin(stage2["patient_id"], list(held_people))
        stage2_train = ~stage2_held
        endpoint_thresholds = []
        for disease in names:
            if disease in {NO_FINDING}:
                endpoint_thresholds.append({"present": None, "absent": None, "review": None})
                continue
            j = disease_to_stage2_idx[disease]
            p, target, patient = stage2["prob"][:, j], stage2["target"][:, j], stage2["patient_id"]
            present_t, _ = _fit_present(
                p[stage2_train], target[stage2_train], patient[stage2_train], 0.90, 0.90,
                args.min_support, args.min_calls, args.min_patients)
            absent_t, _ = _fit_absent(
                p[stage2_train], target[stage2_train], patient[stage2_train], present_t, 0.95,
                args.min_support, args.min_calls, args.min_patients)
            review_t, _ = _fit_review(
                p[stage2_train], target[stage2_train], patient[stage2_train], present_t, absent_t,
                args.review_specificity, args.min_support, args.min_calls, args.min_patients)
            endpoint_thresholds.append({"present": present_t, "absent": absent_t,
                                        "review": review_t})

        temps, gates_by_level = {}, {str(level): {} for level in
                                     (args.temporal_precision, args.temporal_review_precision)}
        calibrated = np.zeros_like(raw_prob, dtype=np.float64)
        for disease in sorted(set(row_diseases)):
            dmask = row_diseases == disease
            tr = dmask & train
            if not tr.any():
                temps[disease] = 1.0
                for level in gates_by_level:
                    gates_by_level[level][disease] = [None] * len(CLASSES)
                calibrated[dmask] = raw_prob[dmask]
                continue
            t = _fit_temperature(raw_prob[tr], y[tr])
            temps[disease] = t
            calibrated[dmask] = _calibrate(raw_prob[dmask], t)
            for level in gates_by_level:
                gates_by_level[level][disease] = _fit_gates(
                    calibrated[tr], y[tr], float(level), args.min_temporal_gate_support)

        pred_class = calibrated.argmax(axis=1).astype(np.int8)
        conf = calibrated.max(axis=1)
        temporal_ok_by_level = {}
        for level, gates in gates_by_level.items():
            temporal_ok = np.zeros(len(rows), dtype=bool)
            for i, disease in enumerate(row_diseases):
                threshold = gates[disease][int(pred_class[i])]
                temporal_ok[i] = threshold is not None and conf[i] >= threshold
            temporal_ok_by_level[level] = temporal_ok
            for disease, class_gates in gates.items():
                for cls_idx, threshold in enumerate(class_gates):
                    if threshold is not None:
                        gate_support[level][f"{disease}|{CLASSES[cls_idx]}"] += 1

        current_states = np.full(len(rows), "unknown", dtype=object)
        previous_states = np.full(len(rows), "unknown", dtype=object)
        for i, disease in enumerate(row_diseases):
            j = disease_to_stage2_idx[disease]
            thresholds = endpoint_thresholds[j]
            for dest, image_row in ((current_states, stage2_current_idx[i]),
                                    (previous_states, stage2_prior_idx[i])):
                score = float(stage2["prob"][image_row, j])
                present_t, absent_t, review_t = (thresholds["present"], thresholds["absent"],
                                                  thresholds["review"])
                state = "unknown"
                if absent_t is not None and score <= absent_t:
                    state = "absent"
                if present_t is not None and score >= present_t:
                    state = "present"
                if review_t is not None and score >= review_t and \
                        (present_t is None or score < present_t) and \
                        (absent_t is None or score > absent_t):
                    state = "review"
                dest[i] = state

        has_present = (current_states == "present") | (previous_states == "present")
        both_absent = (current_states == "absent") & (previous_states == "absent")
        review_endpoint = (current_states == "review") | (previous_states == "review")
        crossing = (((current_states == "present") & (previous_states == "absent"))
                    | ((current_states == "absent") & (previous_states == "present")))
        current_allowed = has_present & ~review_endpoint & ~crossing
        relaxed_allowed = ~both_absent & ~crossing
        high_ok = temporal_ok_by_level[str(args.temporal_precision)]
        low_ok = temporal_ok_by_level[str(args.temporal_review_precision)]
        review_band = low_ok & ~high_ok
        predictions["stage3_gates_only"][held] = np.where(high_ok[held], pred_class[held], -1)
        predictions["current_stage4_endpoint_gate"][held] = np.where(
            high_ok[held] & current_allowed[held], pred_class[held], -1)
        predictions["block_both_confirmed_absent"][held] = np.where(
            high_ok[held] & relaxed_allowed[held], pred_class[held], -1)
        predictions["stage3_review_band_only"][held] = np.where(review_band[held], pred_class[held], -1)
        predictions["current_stage4_review_band"][held] = np.where(
            review_band[held] & current_allowed[held], pred_class[held], -1)
        predictions["block_both_absent_review_band"][held] = np.where(
            review_band[held] & relaxed_allowed[held], pred_class[held], -1)

        fold_details.append({
            "fold": fold_id, "held_patients": len(held_people),
            "held_temporal_disease_pairs": int(held.sum()),
            "current_policy_direct_eligible": int((held & current_allowed & high_ok).sum()),
            "relaxed_policy_direct_eligible": int((held & relaxed_allowed & high_ok).sum()),
            "held_both_confirmed_absent": int((held & both_absent).sum()),
            "held_review_endpoint": int((held & review_endpoint).sum()),
            "held_confirmed_crossing": int((held & crossing).sum()),
            "temporal_gates_supported_classes_high": sum(
                int(v is not None) for disease in gates_by_level[str(args.temporal_precision)]
                for v in gates_by_level[str(args.temporal_precision)][disease]),
            "temporal_gates_supported_classes_review": sum(
                int(v is not None) for disease in gates_by_level[str(args.temporal_review_precision)]
                for v in gates_by_level[str(args.temporal_review_precision)][disease]),
        })

    result_policies = {}
    per_class_rows = []
    for policy, pred in predictions.items():
        result_policies[policy] = _counts(y, pred)
        for cls, name in enumerate(CLASSES):
            y_cls = y == cls
            p_cls = pred == cls
            tp = int((y_cls & p_cls).sum())
            npos = int(y_cls.sum())
            ncall = int(p_cls.sum())
            per_class_rows.append({
                "policy": policy, "class": name, "support": npos,
                "predicted": ncall, "matched": tp,
                "precision": tp / ncall if ncall else None,
                "recall": tp / npos if npos else None,
            })

    opened = ((predictions["block_both_confirmed_absent"] >= 0)
              & (predictions["current_stage4_endpoint_gate"] < 0))
    opened_pred = predictions["block_both_confirmed_absent"][opened]
    opened_true = y[opened]
    opened_match = int((opened_pred == opened_true).sum())
    result = {
        "status": "patient-grouped validation OOF counterfactual; no Stage 3 inference or retraining",
        "score_source": "saved Stage 3 validation JSONL (class probabilities rounded in that artifact); each fold refits per-disease temperature and class confidence gates on other patients",
        "target_source": "majority vote over non-masked regional Stage 3 progression labels for the current image, matching calibrate_temporal.py",
        "endpoint_policy": "each fold fits Stage-2 present/absent/review cutoffs on other validation patients; explicit image labels only",
        "folds": args.folds,
        "temporal_gate": {"target_precision": args.temporal_precision,
                          "review_band_target_precision": args.temporal_review_precision,
                          "minimum_train_predictions_per_class": args.min_temporal_gate_support},
        "review_specificity_floor": args.review_specificity,
        "input_counts": input_counts,
        "evaluable_disease_pair_rows": len(rows),
        "unique_current_images": len(set(ids.tolist())),
        "policies": result_policies,
        "newly_opened_vs_current": {
            "predicted_direct_states": int(opened.sum()),
            "matched_states": opened_match,
            "marginal_precision": opened_match / int(opened.sum()) if opened.any() else None,
            "per_class_counts": {name: int((opened_pred == cls).sum())
                                 for cls, name in enumerate(CLASSES)},
            "per_class_matches": {name: int(((opened_pred == cls) & (opened_true == cls)).sum())
                                  for cls, name in enumerate(CLASSES)},
        },
        "fold_gate_support": {
            level: {key: count for key, count in sorted(values.items())}
            for level, values in gate_support.items()
        },
        "fold_diagnostics": fold_details,
        "per_class_csv": "stage4_temporal_validation_oof_per_class.csv",
        "limitations": [
            "The counterfactual uses saved validation probabilities rounded to four decimals.",
            "The validation target is the same weak regional progression supervision used to train Stage 3, not independent radiologist adjudication.",
            "No swapped-order or identical-input outputs are saved per pair, so consistency of newly opened cases cannot be measured without another model inference pass.",
        ],
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "stage4_temporal_validation_oof.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False,
                   default=lambda value: value.item() if isinstance(value, np.generic) else str(value)),
        encoding="utf-8")
    with (args.out_dir / "stage4_temporal_validation_oof_per_class.csv").open(
            "w", newline="", encoding="utf-8") as stream:
        import csv
        writer = csv.DictWriter(stream, fieldnames=list(per_class_rows[0]))
        writer.writeheader()
        writer.writerows(per_class_rows)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False,
                     default=lambda value: value.item() if isinstance(value, np.generic) else str(value)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
