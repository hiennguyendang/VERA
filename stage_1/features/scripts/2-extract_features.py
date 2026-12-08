"""Extract or resume the paper's frozen BioViL-T feature cache."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import argparse
import json

import torch
from torch.utils.data import DataLoader, Dataset

import biovilt
import config
import io_features as feature_io


class WorklistDataset(Dataset):
    def __init__(self, rows: list[dict]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        return row["image_id"], biovilt.load_image(row["path"])


def _collate(rows):
    return rows


def _load_worklist(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worklist", type=Path, default=config.DEFAULT_WORKLIST)
    parser.add_argument("--out-dir", type=Path, default=config.DEFAULT_FEATURES_OUT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch", type=int, default=config.BATCH)
    parser.add_argument("--workers", type=int, default=config.NUM_WORKERS)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.worklist.is_file():
        raise SystemExit(f"[ERROR] worklist not found: {args.worklist}; run 1-build_worklist.py first")

    rows = _load_worklist(args.worklist)
    done = feature_io.local_done_ids(args.out_dir)
    todo = [row for row in rows if row["image_id"] not in done]
    print(f"worklist={len(rows):,} cached={len(done):,} remaining={len(todo):,}")
    if not todo:
        print("[DONE] feature cache already covers the worklist")
        return 0

    encoder = biovilt.load_encoder(args.device)
    feature_dim = biovilt.detect_feat_dim(encoder, args.device)
    if feature_dim != config.FEAT_DIM:
        raise SystemExit(f"[ERROR] expected BioViL-T dimension {config.FEAT_DIM}, got {feature_dim}")

    loader = DataLoader(WorklistDataset(todo), batch_size=args.batch, shuffle=False,
                        num_workers=args.workers, collate_fn=_collate)
    written = 0
    for batch_index, batch in enumerate(loader, start=1):
        image_ids = [image_id for image_id, _ in batch]
        images = torch.stack([image for _, image in batch])
        features = biovilt.encode_batch(encoder, images, args.device)
        for image_id, feature in zip(image_ids, features):
            feature_io.save_feature(args.out_dir, image_id, feature)
            written += 1
        if batch_index % 20 == 0 or written == len(todo):
            print(f"extracted={written:,}/{len(todo):,}", flush=True)

    print(f"[DONE] wrote {written:,} image features to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
