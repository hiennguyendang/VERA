"""Step 0 — build a YOLO detection dataset from scene graphs + metadata.

Reads mimic_metadata_final.jsonl (for split + the set of images that have a
scene graph), matches each image to its *_SceneGraph.json by dicom_id, converts
the 29-region boxes to YOLO labels, and lays out a ready-to-train dataset:

    <out>/
      images/{train,val,test}/<image_id>.jpg   # symlink (or hardlink/copy)
      labels/{train,val,test}/<image_id>.txt
      dataset.yaml

Run from the repository root after placing the source data under data/:

    python stage_1/detector/scripts/1-build_yolo_dataset.py --link-mode hardlink
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "src"))
_sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))

import argparse
import os
from pathlib import Path

from PIL import Image

import config
from constants import CLASS_NAMES, NUM_CLASSES
from scene_to_yolo import (
    ConvertStats,
    dicom_id_from_image_id,
    index_scene_graphs,
    iter_jsonl,
    scene_to_yolo_lines,
)
from mimic_paths import resolve_image
from common.image_geometry import rescale_box_to_image


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build YOLO dataset from MIMIC scene graphs")
    p.add_argument("--metadata", type=Path, default=config.DEFAULT_METADATA)
    p.add_argument("--images-root", type=Path, default=config.DEFAULT_IMAGES_ROOT)
    p.add_argument("--scene-root", type=Path, default=config.DEFAULT_SCENE_ROOT)
    p.add_argument("--out", type=Path, default=config.DEFAULT_DATASET_DIR)
    p.add_argument("--link-mode", choices=["symlink", "hardlink", "copy"], default="symlink")
    p.add_argument("--limit", type=int, default=None,
                   help="debug limit on metadata rows; omit to process the full dataset")
    return p.parse_args()


def link_file(src: Path, dst: Path, mode: str) -> None:
    if dst.exists() or dst.is_symlink():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        if mode == "symlink":
            os.symlink(src, dst)
        elif mode == "hardlink":
            os.link(src, dst)
        else:
            import shutil

            shutil.copyfile(src, dst)
    except OSError:
        import shutil

        shutil.copyfile(src, dst)


def write_dataset_yaml(out: Path) -> None:
    lines = [
        f"path: {out.as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        f"nc: {NUM_CLASSES}",
        "names:",
    ]
    lines += [f"  {i}: {name}" for i, name in enumerate(CLASS_NAMES)]
    (out / "dataset.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    images_root = args.images_root
    scene_root = args.scene_root

    print(f"metadata    : {args.metadata}")
    print(f"images-root : {images_root}")
    print(f"scene-root  : {scene_root}")
    print(f"out         : {args.out}")
    checks = [("metadata", args.metadata), ("scene-root", scene_root), ("images-root", images_root)]
    for label, path in checks:
        if not path.exists():
            raise SystemExit(f"[ERROR] {label} not found: {path}")

    print("Indexing scene graphs (one-time walk)...")
    scene_index = index_scene_graphs(scene_root)
    print(f"  scene graphs indexed : {len(scene_index):,}")

    import json

    per_split: dict[str, int] = {"train": 0, "val": 0, "test": 0}
    total_stats = ConvertStats()
    seen = no_image = no_scene = no_box = unmapped_split = 0

    for n, row in enumerate(iter_jsonl(args.metadata)):
        if args.limit is not None and seen >= args.limit:
            break
        if str(row.get("dataset", "")).lower() not in ("mimic", ""):
            continue
        image_id = str(row.get("image_id", "")).strip()
        if not image_id:
            continue
        seen += 1

        split = config.SPLIT_MAP.get(str(row.get("split", "")).strip().lower())
        if split is None:
            unmapped_split += 1
            continue

        img_path = resolve_image(images_root, image_id)
        if img_path is None:
            no_image += 1
            continue

        dicom = dicom_id_from_image_id(image_id)
        scene_path = scene_index.get(dicom)
        if scene_path is None:
            # fall back to the (possibly stale) basename in the metadata row
            sp = str(row.get("scene_path", "")).strip()
            if sp:
                scene_path = scene_index.get(
                    Path(sp).name[: -len("_SceneGraph.json")]
                )
        if scene_path is None:
            no_scene += 1
            continue

        try:
            with Image.open(img_path) as im:
                img_w, img_h = im.size
        except Exception:
            no_image += 1
            continue

        try:
            scene = json.loads(scene_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            no_scene += 1
            continue

        annotation_w = int(scene.get("image_width", scene.get("width", row.get("Columns") or img_w)))
        annotation_h = int(scene.get("image_height", scene.get("height", row.get("Rows") or img_h)))
        if (annotation_w, annotation_h) != (img_w, img_h):
            for obj in scene.get("objects", []) or []:
                try:
                    box = tuple(float(obj[key]) for key in ("x1", "y1", "x2", "y2"))
                except (KeyError, TypeError, ValueError):
                    continue
                obj["x1"], obj["y1"], obj["x2"], obj["y2"] = rescale_box_to_image(
                    box, (annotation_w, annotation_h), (img_w, img_h)
                )
        lines, stats = scene_to_yolo_lines(scene, img_w, img_h)
        total_stats.add(stats)
        if not lines:
            no_box += 1
            continue

        label_path = args.out / "labels" / split / f"{image_id}.txt"
        label_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        link_file(img_path, args.out / "images" / split / f"{image_id}{img_path.suffix}",
                  args.link_mode)
        per_split[split] += 1

        if seen % 5000 == 0:
            print(f"  ...{seen:,} rows seen, written {sum(per_split.values()):,}")

    args.out.mkdir(parents=True, exist_ok=True)
    write_dataset_yaml(args.out)

    print("\n=== DONE ===")
    print(f"written per split   : {per_split}")
    print(f"rows seen (mimic)   : {seen:,}")
    print(f"skipped no image    : {no_image:,}")
    print(f"skipped no scene    : {no_scene:,}")
    print(f"skipped 0 boxes     : {no_box:,}")
    print(f"skipped bad split   : {unmapped_split:,}")
    print(f"boxes kept          : {total_stats.kept:,}")
    print(f"  not-canonical     : {total_stats.dropped_not_canonical:,}")
    print(f"  sentinel (0,0,0,0): {total_stats.dropped_sentinel:,}")
    print(f"  degenerate        : {total_stats.dropped_degenerate:,}")
    print(f"  out-of-bounds     : {total_stats.dropped_out_of_bounds:,}  (clipped {total_stats.clipped:,})")
    print(f"dataset.yaml        : {args.out / 'dataset.yaml'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
