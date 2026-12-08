"""Step 2 — run the trained detector on images and dump 29-region boxes.

Produces one JSON per image (plus an optional combined .jsonl) holding, for each
detected region, its pixel + normalized box and confidence. Each of the 29
regions appears at most once (highest-confidence detection kept) — matching the
"one box per anatomical region" assumption used downstream by Stage-2 region pooling.

    python infer_yolo.py --weights <runs>/detect/det29/weights/best.pt \
        --source data/mimic/images --out data/detector_predictions --jsonl
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "src"))

import argparse
import json
from pathlib import Path

import config
from constants import ID_TO_CLASS
from mimic_paths import resolve_image

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Infer 29-region boxes with trained YOLO")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--source", type=Path, default=config.DEFAULT_IMAGES_ROOT, help="MIMIC image root")
    p.add_argument("--manifest", type=Path, default=config.DEFAULT_MANIFEST,
                   help="Stage 2 manifest; preserves complete image IDs in detector predictions")
    p.add_argument("--out", type=Path, default=config.DEFAULT_PREDICTIONS_DIR)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--imgsz", type=int, default=config.IMGSZ)
    p.add_argument("--device", default="0")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--jsonl", action="store_true", help="also write a combined predictions.jsonl")
    p.add_argument("--no-per-image", action="store_true",
                   help="write ONLY the combined predictions.jsonl, skip per-image .json "
                        "(use for the full ~220k MIMIC run to avoid a flood of tiny files; "
                        "implies --jsonl)")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--shard-index", type=int, default=0,
                   help="zero-based shard index for deterministic multi-GPU inference")
    p.add_argument("--num-shards", type=int, default=1,
                   help="number of deterministic shards; use 1 for the normal single-process run")
    return p.parse_args()


def list_images(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    return sorted(p for p in source.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)


def list_manifest_images(source: Path, manifest: Path, shard_index: int,
                         num_shards: int, limit: int | None) -> list[tuple[str, Path]]:
    """Resolve full MIMIC IDs through the patient/study/DICOM directory layout."""
    image_ids = set()
    with manifest.open(encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                image_ids.add(str(json.loads(line)["image_id"]))
    selected = sorted(image_ids)[shard_index::num_shards]
    if limit is not None:
        selected = selected[:limit]
    images: list[tuple[str, Path]] = []
    missing = []
    for image_id in selected:
        path = resolve_image(source, image_id)
        if path is None:
            missing.append(image_id)
        else:
            images.append((image_id, path))
    if missing:
        raise SystemExit(f"[ERROR] {len(missing):,} manifest images missing under {source}; first={missing[:5]}")
    return images


def main() -> int:
    args = parse_args()
    from ultralytics import YOLO

    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise SystemExit("[ERROR] require 0 <= shard-index < num-shards and num-shards >= 1")
    if not args.manifest.is_file():
        raise SystemExit(f"[ERROR] manifest not found: {args.manifest}")
    image_items = list_manifest_images(args.source, args.manifest, args.shard_index,
                                       args.num_shards, args.limit)
    if not image_items:
        raise SystemExit(f"[ERROR] no images under {args.source}")
    print(f"Running on {len(image_items):,} images (shard {args.shard_index + 1}/{args.num_shards})")

    args.out.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(args.weights))
    write_per_image = not args.no_per_image
    combined = None
    if args.jsonl or args.no_per_image:
        combined = open(args.out / "predictions.jsonl", "w", encoding="utf-8")

    n = 0
    last_report = 0
    for start in range(0, len(image_items), args.batch):
        batch_items = image_items[start: start + args.batch]
        batch = [path for _image_id, path in batch_items]
        results = model.predict(
            source=[str(p) for p in batch], conf=args.conf, iou=args.iou,
            imgsz=args.imgsz, device=args.device, verbose=False,
        )
        for (image_id, img_path), res in zip(batch_items, results):
            h, w = int(res.orig_shape[0]), int(res.orig_shape[1])
            best: dict[int, dict] = {}
            for box in res.boxes:
                cls = int(box.cls.item())
                conf = float(box.conf.item())
                if cls not in best or conf > best[cls]["conf"]:
                    x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
                    best[cls] = {
                        "bbox_name": ID_TO_CLASS[cls],
                        "class_id": cls,
                        "conf": round(conf, 4),
                        "x1": round(x1, 2), "y1": round(y1, 2),
                        "x2": round(x2, 2), "y2": round(y2, 2),
                        "x1n": round(x1 / w, 6), "y1n": round(y1 / h, 6),
                        "x2n": round(x2 / w, 6), "y2n": round(y2 / h, 6),
                    }
            record = {
                "image_id": image_id,
                "width": w, "height": h,
                "objects": [best[k] for k in sorted(best)],
            }
            if write_per_image:
                (args.out / f"{image_id}.json").write_text(
                    json.dumps(record), encoding="utf-8")
            if combined is not None:
                combined.write(json.dumps(record) + "\n")
            n += 1
        if n - last_report >= 500 or start + args.batch >= len(image_items):
            print(f"  ...{n:,}/{len(image_items):,}")
            last_report = n

    if combined is not None:
        combined.close()
    print(f"\nDONE. {n:,} predictions -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
