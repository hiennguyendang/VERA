"""Stage-3 paired-image dataset using frozen Stage-1 features and detector boxes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

import config
import constants as C


class PatchStore:
    """Index frozen BioViL-T features by image ID and return their 196 patch tokens."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self._index: dict[str, Path] | None = None
        self.feat_dim: int | None = None

    @property
    def index(self) -> dict[str, Path]:
        if self._index is None:
            result: dict[str, Path] = {}
            for suffix in (".npy", ".pt"):
                for path in self.root.rglob(f"*{suffix}"):
                    result.setdefault(path.stem, path)
            if not result:
                raise FileNotFoundError(f"no frozen feature files found under {self.root}")
            self._index = result
        return self._index

    def has(self, image_id: str) -> bool:
        return image_id in self.index

    def load(self, image_id: str) -> np.ndarray:
        path = self.index[image_id]
        if path.suffix == ".pt":
            value = torch.load(path, map_location="cpu", weights_only=False)
            if isinstance(value, dict):
                value = next((item for item in value.values() if torch.is_tensor(item)), None)
            if not torch.is_tensor(value):
                raise ValueError(f"{path}: expected a tensor feature")
            array = value.detach().to(torch.float32).cpu().numpy()
        else:
            array = np.asarray(np.load(path), dtype=np.float32)
        if array.ndim != 2:
            raise ValueError(f"{path}: expected [197,C] or [196,C], got {array.shape}")
        if array.shape[0] == config.GRID_TOKENS + 1:
            array = array[1:]
        elif array.shape[0] != config.GRID_TOKENS:
            raise ValueError(f"{path}: expected {config.GRID_TOKENS} patch rows, got {array.shape[0]}")
        if self.feat_dim is None:
            self.feat_dim = int(array.shape[1])
        return np.ascontiguousarray(array, dtype=np.float32)

    def detect_dim(self) -> int:
        image_id = next(iter(self.index))
        return int(self.load(image_id).shape[1])


def _indexed_array(labels_dir: Path, filename: str) -> tuple[np.ndarray, dict[str, int]]:
    values = np.load(labels_dir / filename, mmap_mode="r")
    row_by_id: dict[str, int] = {}
    with (labels_dir / "manifest.jsonl").open(encoding="utf-8") as stream:
        for i, line in enumerate(stream):
            row = json.loads(line)
            if row.get("ok", True):
                row_by_id[row["image_id"]] = i
    return values, row_by_id


def _prior_by_image(path: Path) -> dict[str, tuple[str, bool]]:
    result: dict[str, tuple[str, bool]] = {}
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                result[row["image_id"]] = (row["prior_image_id"], bool(row.get("same_view", True)))
    return result


class Stage3Dataset(Dataset):
    """Paired patch grids, current/prior detector boxes, and regional progression labels."""

    def __init__(self, features_root: Path, stage2_labels_dir: Path, stage3_labels_dir: Path,
                 pairs_path: Path, split: str, *, augment: bool = False):
        self.store = PatchStore(features_root)
        self.stage2_labels_dir = Path(stage2_labels_dir)
        self.stage3_labels_dir = Path(stage3_labels_dir)
        self.augment = bool(augment)
        self.flip_map = torch.tensor(C.FLIP_CLASS_MAP, dtype=torch.int64)
        self.flip_exclude_idx = [C.CHEX_INDEX[name] for name in config.FLIP_EXCLUDE_DISEASES
                                 if name in C.CHEX_INDEX]

        self.progression, _ = _indexed_array(self.stage3_labels_dir, "progression.npy")
        present, region_rows = _indexed_array(self.stage2_labels_dir, "present_mask_det.npy")
        boxes, box_row_by_id = _indexed_array(self.stage2_labels_dir, "boxes_det.npy")
        self.present = {image_id: np.asarray(present[i], dtype=np.float32)
                        for image_id, i in region_rows.items()}
        self.boxes = boxes
        self.box_row_by_id = box_row_by_id
        prior = _prior_by_image(pairs_path)
        self.rows: list[tuple[int, str, str, bool]] = []
        self.skipped = {key: 0 for key in
                        ("no_cue", "no_prior", "no_feat", "no_region_labels", "split")}

        with (self.stage3_labels_dir / "manifest.jsonl").open(encoding="utf-8") as stream:
            manifest = [json.loads(line) for line in stream if line.strip()]
        for i, row in enumerate(manifest):
            if not row.get("ok", True):
                continue
            if str(row.get("split", "")).lower() != split:
                self.skipped["split"] += 1
                continue
            if row.get("n_cued", 0) <= 0:
                self.skipped["no_cue"] += 1
                continue
            current_id = row["image_id"]
            prior_row = prior.get(current_id)
            if prior_row is None:
                self.skipped["no_prior"] += 1
                continue
            prior_id, same_view = prior_row
            if not (self.store.has(current_id) and self.store.has(prior_id)):
                self.skipped["no_feat"] += 1
                continue
            if (current_id not in self.present or prior_id not in self.present or
                    current_id not in self.box_row_by_id or prior_id not in self.box_row_by_id):
                self.skipped["no_region_labels"] += 1
                continue
            self.rows.append((i, current_id, prior_id, same_view))

        self.feat_dim = self.store.detect_dim()

    def __len__(self) -> int:
        return len(self.rows) * (2 if self.augment else 1)

    def class_counts(self) -> np.ndarray:
        if not self.rows:
            return np.zeros(C.NUM_PROG, dtype=np.int64)
        indices = [row[0] for row in self.rows]
        targets = np.asarray(self.progression[indices]).astype(np.int64)
        counts = np.array([(targets == cls).sum() for cls in range(C.NUM_PROG)], dtype=np.int64)
        if self.augment:
            flipped = targets.copy()
            valid = flipped != C.UNKNOWN
            flipped[valid] = np.asarray(C.FLIP_CLASS_MAP)[flipped[valid]]
            if self.flip_exclude_idx:
                flipped[:, :, self.flip_exclude_idx] = C.UNKNOWN
            counts += np.array([(flipped == cls).sum() for cls in range(C.NUM_PROG)], dtype=np.int64)
        return counts

    def _progression(self, index: int, flipped: bool) -> torch.Tensor:
        # Copy from the read-only mmap before exposing the target to PyTorch.
        target = torch.from_numpy(np.array(self.progression[index], dtype=np.int64, copy=True))
        if not flipped:
            return target
        valid = target != C.UNKNOWN
        target = torch.where(valid, self.flip_map[target.clamp_min(0)], target)
        if self.flip_exclude_idx:
            target[:, self.flip_exclude_idx] = C.UNKNOWN
        return target

    def _region_mask(self, current_id: str, prior_id: str) -> torch.Tensor:
        mask = self.present[current_id].copy()
        if config.REQUIRE_PRIOR_PRESENT:
            mask *= self.present[prior_id]
        return torch.from_numpy(mask)

    def __getitem__(self, item_index: int) -> dict:
        n = len(self.rows)
        flipped = self.augment and item_index >= n
        index, original_current, original_prior, same_view = (
            self.rows[item_index - n] if flipped else self.rows[item_index])
        current_id, prior_id = ((original_prior, original_current) if flipped
                                else (original_current, original_prior))
        current_box = np.array(self.boxes[self.box_row_by_id[current_id]], dtype=np.float32, copy=True)
        prior_box = np.array(self.boxes[self.box_row_by_id[prior_id]], dtype=np.float32, copy=True)
        return {
            "image_id": (original_current + "~flip") if flipped else current_id,
            "prior_image_id": prior_id,
            "same_view": torch.tensor(float(same_view), dtype=torch.float32),
            "region_mask": self._region_mask(current_id, prior_id),
            "region_mask_flip": self._region_mask(prior_id, current_id),
            "progression": self._progression(index, flipped),
            "patch_curr": torch.from_numpy(self.store.load(current_id)),
            "patch_prior": torch.from_numpy(self.store.load(prior_id)),
            "box_curr": torch.from_numpy(current_box),
            "box_prior": torch.from_numpy(prior_box),
        }


def collate(batch: list[dict]) -> dict:
    """Stack tensors while retaining image identifiers as lists."""
    return {key: (torch.stack([row[key] for row in batch]) if torch.is_tensor(batch[0][key])
                  else [row[key] for row in batch]) for key in batch[0]}


def move_batch(batch: dict, device) -> dict:
    return {key: (value.to(device) if torch.is_tensor(value) else value)
            for key, value in batch.items()}


def make_dataset(features_root, stage2_labels_dir, stage3_labels_dir, pairs, split, *, augment=False):
    """Use Stage-1 patch features, detector boxes/masks, and Stage 3 targets only.

    Stage-2 logits and concepts are not loaded. The Stage-2 label directory is
    read solely for the detector-box spatial interface and region-presence mask.
    """
    return Stage3Dataset(features_root, stage2_labels_dir, stage3_labels_dir, pairs, split,
                     augment=augment)
