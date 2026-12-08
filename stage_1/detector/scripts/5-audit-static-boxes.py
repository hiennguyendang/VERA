"""Compare train-only static region templates on YOLO validation labels.

Includes ordinary and robust location estimates plus a direct train-IoU
optimization using multi-start, bounded Powell search. No validation labels are
used to fit templates.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

NUM_CLASSES = 29


def parse_label_file(path: Path) -> tuple[str, np.ndarray, np.ndarray]:
    values = np.fromstring(path.read_text(encoding="utf-8").replace("\n", " "), sep=" ")
    if not values.size:
        return path.stem, np.empty(0, dtype=np.int64), np.empty((0, 4), dtype=np.float64)

    values = values.reshape(-1, 5)
    by_class: dict[int, np.ndarray] = {}
    for row in values:
        class_id = int(row[0])
        box = row[1:]
        if not 0 <= class_id < NUM_CLASSES or not np.isfinite(box).all():
            continue
        # Match the detector audit convention: retain the largest box if a class
        # appears more than once in an image.
        if class_id not in by_class or box[2] * box[3] > by_class[class_id][2] * by_class[class_id][3]:
            by_class[class_id] = box

    classes = np.fromiter(by_class.keys(), dtype=np.int64)
    boxes = np.stack(list(by_class.values())) if by_class else np.empty((0, 4), dtype=np.float64)
    return path.stem, classes, boxes


def read_split(labels_root: Path, split: str, workers: int) -> tuple[list[np.ndarray], int, int]:
    files = sorted((labels_root / split).glob("*.txt"))
    per_class: list[list[np.ndarray]] = [[] for _ in range(NUM_CLASSES)]
    total = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        # Bound the number of pending futures while handling many small files.
        for start in range(0, len(files), 10_000):
            for _, classes, boxes in pool.map(parse_label_file, files[start:start + 10_000]):
                for class_id, box in zip(classes, boxes):
                    per_class[int(class_id)].append(box)
                    total += 1
    arrays = [np.stack(boxes) if boxes else np.empty((0, 4), dtype=np.float64)
              for boxes in per_class]
    return arrays, len(files), total


def trimmed_mean(boxes: np.ndarray, trim: float = 0.05) -> np.ndarray:
    sorted_values = np.sort(boxes, axis=0)
    k = int(np.floor(trim * len(boxes)))
    return (sorted_values[k:len(boxes) - k] if k else sorted_values).mean(axis=0)


def mad_filtered_mean(boxes: np.ndarray, cutoff: float = 3.5) -> tuple[np.ndarray, int]:
    median = np.median(boxes, axis=0)
    mad = np.median(np.abs(boxes - median), axis=0)
    modified_z = np.zeros_like(boxes)
    nonzero = mad > 1e-12
    modified_z[:, nonzero] = 0.6745 * np.abs(boxes[:, nonzero] - median[nonzero]) / mad[nonzero]
    keep = (modified_z <= cutoff).all(axis=1)
    if not keep.any():
        return median, int(len(boxes))
    return boxes[keep].mean(axis=0), int((~keep).sum())


def corners(boxes: np.ndarray) -> np.ndarray:
    out = np.empty_like(boxes, dtype=np.float64)
    out[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
    out[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
    out[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
    out[:, 3] = boxes[:, 1] + boxes[:, 3] / 2
    return np.clip(out, 0.0, 1.0)


def mean_iou_to_template(template: np.ndarray, gt: np.ndarray) -> tuple[float, float, float, float]:
    pred = corners(template[None, :])[0]
    truth = corners(gt)
    ix1 = np.maximum(pred[0], truth[:, 0])
    iy1 = np.maximum(pred[1], truth[:, 1])
    ix2 = np.minimum(pred[2], truth[:, 2])
    iy2 = np.minimum(pred[3], truth[:, 3])
    intersection = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    pred_area = max(0.0, pred[2] - pred[0]) * max(0.0, pred[3] - pred[1])
    gt_area = np.maximum(0.0, truth[:, 2] - truth[:, 0]) * np.maximum(0.0, truth[:, 3] - truth[:, 1])
    union = pred_area + gt_area - intersection
    iou = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
    return float(iou.mean()), float(intersection.sum()), float(union.sum()), int(len(gt))


def optimize_iou(gt: np.ndarray, starts: list[np.ndarray], maxiter: int) -> tuple[np.ndarray, dict]:
    gt_xyxy = corners(gt)
    gt_area = np.maximum(0.0, gt_xyxy[:, 2] - gt_xyxy[:, 0]) * np.maximum(0.0, gt_xyxy[:, 3] - gt_xyxy[:, 1])

    def objective(theta: np.ndarray) -> float:
        pred = corners(theta[None, :])[0]
        ix1 = np.maximum(pred[0], gt_xyxy[:, 0])
        iy1 = np.maximum(pred[1], gt_xyxy[:, 1])
        ix2 = np.minimum(pred[2], gt_xyxy[:, 2])
        iy2 = np.minimum(pred[3], gt_xyxy[:, 3])
        intersection = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        pred_area = max(0.0, pred[2] - pred[0]) * max(0.0, pred[3] - pred[1])
        union = pred_area + gt_area - intersection
        return -float(np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0).mean())

    bounds = [(0.0, 1.0), (0.0, 1.0), (1e-5, 1.0), (1e-5, 1.0)]
    best_theta = starts[0].copy()
    best_score = -objective(best_theta)
    nfev = 0
    successes = 0
    for initial in starts:
        result = minimize(
            objective,
            np.clip(initial, [0.0, 0.0, 1e-5, 1e-5], 1.0),
            method="Powell",
            bounds=bounds,
            options={"maxiter": maxiter, "xtol": 1e-5, "ftol": 1e-8},
        )
        score = -float(result.fun)
        nfev += int(result.nfev)
        successes += int(result.success)
        if score > best_score:
            best_theta = np.asarray(result.x, dtype=np.float64)
            best_score = score
    return best_theta, {"train_mean_iou": best_score, "nfev": nfev, "successful_starts": successes,
                        "num_starts": len(starts)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    repo = Path(__file__).resolve().parents[3]
    parser.add_argument("--labels-root", type=Path, default=repo / "data" / "yolo_dataset" / "labels")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--maxiter", type=int, default=100)
    parser.add_argument("--output", type=Path, default=None, help="optional JSON output path")
    args = parser.parse_args()

    train, n_train_images, n_train_boxes = read_split(args.labels_root, "train", args.workers)
    val, n_val_images, n_val_boxes = read_split(args.labels_root, "val", args.workers)
    if any(len(x) == 0 for x in train) or any(len(x) == 0 for x in val):
        raise SystemExit("Every region must have at least one train and validation box.")

    names = ["plain_mean", "mad35_mean", "coordinate_median", "trim5_mean", "winsor1_99_mean", "iou_optimal"]
    templates = {name: np.zeros((NUM_CLASSES, 4), dtype=np.float64) for name in names}
    excluded = 0
    fit_records = []
    rng = np.random.default_rng(42)
    for class_id, boxes in enumerate(train):
        mean = boxes.mean(axis=0)
        median = np.median(boxes, axis=0)
        trim = trimmed_mean(boxes)
        mad_mean, n_excluded = mad_filtered_mean(boxes)
        lo, hi = np.quantile(boxes, [0.01, 0.99], axis=0)
        winsor = np.clip(boxes, lo, hi).mean(axis=0)
        templates["plain_mean"][class_id] = mean
        templates["mad35_mean"][class_id] = mad_mean
        templates["coordinate_median"][class_id] = median
        templates["trim5_mean"][class_id] = trim
        templates["winsor1_99_mean"][class_id] = winsor
        excluded += n_excluded

        sampled = boxes[rng.choice(len(boxes), size=min(3, len(boxes)), replace=False)]
        starts = [mean, median, trim, *sampled]
        optimized, record = optimize_iou(boxes, starts, args.maxiter)
        templates["iou_optimal"][class_id] = optimized
        fit_records.append({"class_id": class_id, **record})
        print(f"region {class_id + 1:02d}/{NUM_CLASSES}: train IoU={record['train_mean_iou']:.6f}; "
              f"Powell calls={record['nfev']}; starts={record['num_starts']}", flush=True)

    report = {
        "train_images": n_train_images,
        "train_box_instances": n_train_boxes,
        "validation_images": n_val_images,
        "validation_box_instances": n_val_boxes,
        "mad35_excluded_train_boxes": excluded,
        "mad35_excluded_fraction": excluded / n_train_boxes,
        "optimizer": {"method": "Powell", "starts": "mean, median, 5% trimmed mean, 3 seeded train boxes per region",
                      "objective": "maximize mean IoU over all boxes in each region's train labels",
                      "bounds": "normalized cx,cy,width,height in [0,1], boxes clipped to image frame",
                      "maxiter": args.maxiter, "seed": 42},
        "fit_records": fit_records,
        "validation": {},
    }
    for name, template in templates.items():
        sum_iou = sum_intersection = sum_union = count = 0
        for class_id, gt in enumerate(val):
            mean_iou, intersection, union, n = mean_iou_to_template(template[class_id], gt)
            sum_iou += mean_iou * n
            sum_intersection += intersection
            sum_union += union
            count += n
        report["validation"][name] = {
            "mean_iou": sum_iou / count,
            "micro_iou": sum_intersection / sum_union,
            "annotated_boxes": count,
        }
        print(f"{name}: meanIoU={sum_iou / count:.7f}; microIoU={sum_intersection / sum_union:.7f}; n={count}")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"wrote {args.output}")
    print(f"train={n_train_images} images/{n_train_boxes} boxes; validation={n_val_images} images/{n_val_boxes} boxes")
    print(f"MAD-3.5 removed {excluded}/{n_train_boxes} train boxes ({excluded/n_train_boxes:.3%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
