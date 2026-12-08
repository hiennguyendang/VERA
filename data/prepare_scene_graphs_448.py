#!/usr/bin/env python3
"""Transform Chest ImaGenome boxes into the paper's 448-pixel crop frame."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from PIL import Image

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.image_geometry import transform_box_to_crop

DATA = Path(__file__).resolve().parent
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
SCENE_SUFFIX = "_SceneGraph.json"


def parse_image_id(image_id: str) -> tuple[str, str, str]:
    parts = image_id.split("_", 3)
    if len(parts) != 4:
        raise ValueError(f"Invalid MIMIC image_id: {image_id}")
    return parts[1], parts[2], parts[3]


def find_image(root: Path, image_id: str) -> Path | None:
    patient, study, dicom = parse_image_id(image_id)
    candidates = [
        root / patient[:3] / patient / study / f"{dicom}{suffix}"
        for suffix in IMAGE_SUFFIXES
    ]
    candidates += [root / patient[:3] / patient / f"{image_id}{suffix}" for suffix in IMAGE_SUFFIXES]
    return next((path for path in candidates if path.is_file()), None)


def scene_index(root: Path) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for directory, _subdirs, filenames in os.walk(root):
        for filename in filenames:
            if filename.endswith(SCENE_SUFFIX):
                dicom = filename[:-len(SCENE_SUFFIX)]
                result.setdefault(dicom, Path(directory) / filename)
    return result


def scene_frame(scene: dict, row: dict) -> tuple[int, int]:
    width = scene.get("image_width", scene.get("width"))
    height = scene.get("image_height", scene.get("height"))
    if width and height:
        return int(width), int(height)
    # The official ImaGenome scene graph coordinates use the corresponding MIMIC image frame.
    return int(row["Columns"]), int(row["Rows"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=DATA / "mimic_metadata_final.jsonl")
    parser.add_argument("--images-root", type=Path, default=DATA / "mimic" / "images")
    parser.add_argument("--scene-root", type=Path, default=DATA / "chest_imagenome" / "raw")
    parser.add_argument("--out", type=Path, default=DATA / "chest_imagenome" / "scene_graphs_448")
    parser.add_argument("--limit", type=int, default=0, help="debug limit; 0 processes every annotation")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    for name, path in (("metadata", args.metadata), ("images", args.images_root), ("scene graphs", args.scene_root)):
        if not path.exists():
            raise SystemExit(f"[ERROR] {name} path not found: {path}")
    rows: dict[str, dict] = {}
    with args.metadata.open("r", encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                rows.setdefault(row["dicom"], row)
    scenes = scene_index(args.scene_root)
    print(f"Metadata images: {len(rows):,}; scene graphs: {len(scenes):,}")

    written = missing_image = missing_scene = 0
    for dicom, row in rows.items():
        source = scenes.get(dicom)
        if source is None:
            missing_scene += 1
            continue
        image_path = find_image(args.images_root, row["image_id"])
        if image_path is None:
            raise SystemExit(f"[ERROR] image missing for annotated DICOM {dicom}: {row['image_id']}")
        try:
            scene = json.loads(source.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SystemExit(f"[ERROR] cannot read {source}: {exc}") from exc
        with Image.open(image_path) as image:
            image_size = image.size
        annotation_size = scene_frame(scene, row)

        for obj in scene.get("objects", []) or []:
            try:
                box = tuple(float(obj[key]) for key in ("x1", "y1", "x2", "y2"))
            except (KeyError, TypeError, ValueError):
                continue
            transformed = transform_box_to_crop(box, annotation_size, image_size)
            obj["x1"], obj["y1"], obj["x2"], obj["y2"] = [round(value, 3) for value in transformed]

        out_path = args.out / f"{dicom}{SCENE_SUFFIX}"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(scene, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        written += 1
        if args.limit and written >= args.limit:
            break
        if written % 10000 == 0:
            print(f"  transformed {written:,} scene graphs")

    print(f"Wrote {written:,} transformed scene graphs to {args.out}")
    print(f"Skipped without scene: {missing_scene:,}; missing images: {missing_image:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
