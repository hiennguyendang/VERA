"""MS-CXR-T helpers for external temporal evaluation and small adapter experiments."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

import config
import constants as C
from dataset import PatchStore, _indexed_array


FINDINGS = ("consolidation", "edema", "pleural_effusion", "pneumonia", "pneumothorax")
FINDING_TO_CHEX = {
    "consolidation": "Consolidation",
    "edema": "Edema",
    "pleural_effusion": "Pleural Effusion",
    "pneumonia": "Pneumonia",
    "pneumothorax": "Pneumothorax",
}
FINDING_CHEX_INDICES = [C.CHEX_INDEX[FINDING_TO_CHEX[f]] for f in FINDINGS]
LABEL_TO_PROG = {
    "stable": 0,
    "improving": 1,
    "improved": 1,
    "worsening": 2,
    "worsened": 2,
}


def mimic_image_id(dicom_path: str, *, subject_id: str | int | None = None,
                   study_id: str | int | None = None) -> str:
    """Convert MS-CXR-T's pXX/pSUBJECT/sSTUDY/dicom path into this repo's image_id."""
    parts = [p.strip() for p in str(dicom_path).replace("\\", "/").split("/") if p.strip()]
    if not parts:
        raise ValueError("empty dicom path")
    dicom = parts[-1]
    subjects = [p for p in parts if p.startswith("p") and p[1:].isdigit()]
    studies = [p for p in parts if p.startswith("s") and p[1:].isdigit()]
    subject = max(subjects, key=len) if subjects else f"p{subject_id}"
    study = max(studies, key=len) if studies else f"s{study_id}"
    return f"MIMIC_{subject}_{study}_{dicom}"


def read_mscxrt_rows(csv_path: Path) -> list[dict]:
    rows: list[dict] = []
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        for raw in csv.DictReader(f):
            target = np.full(len(FINDINGS), C.UNKNOWN, dtype=np.int64)
            qualities: dict[str, str] = {}
            for j, finding in enumerate(FINDINGS):
                val = str(raw.get(f"{finding}_progression", "")).strip().lower()
                if val in LABEL_TO_PROG:
                    target[j] = LABEL_TO_PROG[val]
                qualities[finding] = str(raw.get(f"{finding}_label_quality", "")).strip()
            sid = raw.get("subject_id", "")
            row = {
                "image_id": mimic_image_id(raw.get("dicom_id", ""),
                                           subject_id=sid, study_id=raw.get("study_id")),
                "prior_image_id": mimic_image_id(raw.get("previous_dicom_id", ""),
                                                 subject_id=sid,
                                                 study_id=raw.get("previous_study_id")),
                "subject_id": str(sid),
                "study_id": str(raw.get("study_id", "")),
                "previous_study_id": str(raw.get("previous_study_id", "")),
                "target": target,
                "qualities": qualities,
            }
            rows.append(row)
    return rows


class MSCXRTDataset(Dataset):
    """MS-CXR-T transfer audit using paired frozen features and detector boxes."""

    def __init__(self, csv_path, *, stage2_labels_dir, features_root):
        labels_dir = Path(stage2_labels_dir)
        self.store = features_root if isinstance(features_root, PatchStore) else PatchStore(features_root)
        present, present_rows = _indexed_array(labels_dir, "present_mask_det.npy")
        self.present = {image_id: np.asarray(present[i], dtype=np.float32)
                        for image_id, i in present_rows.items()}
        self.boxes, self.box_row = _indexed_array(labels_dir, "boxes_det.npy")
        self.skipped = {
            "no_label": 0, "no_feat": 0, "no_region_labels": 0,
        }
        self.rows = []
        for row in read_mscxrt_rows(Path(csv_path)):
            if not (row["target"] != C.UNKNOWN).any():
                self.skipped["no_label"] += 1
                continue
            current_id, prior_id = row["image_id"], row["prior_image_id"]
            if not (self.store.has(current_id) and self.store.has(prior_id)):
                self.skipped["no_feat"] += 1
                continue
            if current_id not in self.present or prior_id not in self.present:
                self.skipped["no_region_labels"] += 1
                continue
            if current_id not in self.box_row:
                self.skipped["no_region_labels"] += 1
                continue
            self.rows.append(row)
        self.feat_dim = self.store.detect_dim()

    def __len__(self) -> int:
        return len(self.rows)

    def class_counts(self) -> np.ndarray:
        if not self.rows:
            return np.zeros(C.NUM_PROG, dtype=np.int64)
        targets = np.stack([row["target"] for row in self.rows])
        return np.array([(targets == cls).sum() for cls in range(C.NUM_PROG)], dtype=np.int64)

    def _region_mask(self, current_id: str, prior_id: str) -> torch.Tensor:
        mask = self.present[current_id].copy()
        if config.REQUIRE_PRIOR_PRESENT:
            mask *= self.present[prior_id]
        return torch.from_numpy(mask.astype(np.float32))

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        current_id, prior_id = row["image_id"], row["prior_image_id"]
        box = np.asarray(self.boxes[self.box_row[current_id]], dtype=np.float32)
        return {
            "image_id": current_id,
            "prior_image_id": prior_id,
            "subject_id": row["subject_id"],
            "target_mscxrt": torch.from_numpy(row["target"].copy()),
            "region_mask": self._region_mask(current_id, prior_id),
            "patch_curr": torch.from_numpy(self.store.load(current_id)),
            "patch_prior": torch.from_numpy(self.store.load(prior_id)),
            "box_curr": torch.from_numpy(box),
        }
def aggregate_mscxrt_probs(logits: torch.Tensor, region_mask: torch.Tensor,
                           agg: str = "mean") -> torch.Tensor:
    """Collapse [B,R,14,3] region logits to [B,5,3] image-level finding probabilities."""
    sub = logits[:, :, FINDING_CHEX_INDICES, :]             # [B,R,5,3]
    mask = region_mask.bool()
    valid = mask[:, :, None, None]
    denom = mask.sum(dim=1).clamp_min(1).to(sub.dtype).view(-1, 1, 1)
    if agg == "mean":
        probs = F.softmax(sub, dim=-1)
        return (probs * valid.to(probs.dtype)).sum(dim=1) / denom
    if agg == "lse":
        masked = sub.masked_fill(~valid, float("-inf"))
        pooled = torch.logsumexp(masked, dim=1) - denom.log()
        return F.softmax(pooled, dim=-1)
    raise ValueError(f"unknown agg: {agg} (choose mean or lse)")
