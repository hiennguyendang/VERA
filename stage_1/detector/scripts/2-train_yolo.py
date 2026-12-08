"""Train the paper YOLOv8m detector for 29 anatomical regions."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "src"))

import argparse
from pathlib import Path

import config


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train YOLOv8 detector for 29 regions")
    p.add_argument("--data", type=Path, default=config.DEFAULT_DATASET_DIR / "dataset.yaml")
    p.add_argument("--model", default=config.MODEL_WEIGHTS)
    p.add_argument("--runs", type=Path, default=config.DEFAULT_RUNS_DIR)
    p.add_argument("--name", default="det29")
    p.add_argument("--imgsz", type=int, default=config.IMGSZ)
    p.add_argument("--batch", type=int, default=config.BATCH)
    p.add_argument("--epochs", type=int, default=config.EPOCHS)
    p.add_argument("--fraction", type=float, default=1.0,
                   help="train on this fraction of the dataset (1.0 = all). 29 anatomical "
                        "regions are 'deceptively easy' (see docs/critical_yolo.md), so a "
                        "subset trains a solid box detector far faster. Eval/val unaffected.")
    p.add_argument("--patience", type=int, default=config.PATIENCE)
    p.add_argument("--save-period", type=int, default=config.SAVE_PERIOD)
    p.add_argument("--device", default="0")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--cache", default="False", help="False | ram | disk")
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    from ultralytics import YOLO

    cache = args.cache if args.cache in ("ram", "disk") else False

    if args.resume:
        # pull the latest run dir from the remote first so last.pt exists locally
        last = args.runs / args.name / "weights" / "last.pt"
        if not last.exists():
            raise SystemExit(f"[ERROR] --resume but no checkpoint at {last}")
        print(f"Resuming from {last}")
        model = YOLO(str(last))
        model.train(resume=True)
        return 0

    if not args.data.exists():
        raise SystemExit(f"[ERROR] dataset.yaml not found: {args.data}\n"
                         f"Run build_yolo_dataset.py first.")

    model = YOLO(args.model)
    model.train(
        data=str(args.data),
        project=str(args.runs),
        name=args.name,
        imgsz=args.imgsz,
        batch=args.batch,
        epochs=args.epochs,
        fraction=args.fraction,
        patience=args.patience,
        save_period=args.save_period,
        device=args.device,
        workers=args.workers,
        cache=cache,
        amp=True,
        cos_lr=True,
        # anatomy-safe augmentation
        mosaic=config.AUG["mosaic"],
        mixup=config.AUG["mixup"],
        degrees=config.AUG["degrees"],
        perspective=config.AUG["perspective"],
    )
    print(f"\nWeights: {args.runs / args.name / 'weights' / 'best.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
