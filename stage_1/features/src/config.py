"""Portable paths and feature-cache settings for Stage 1."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

# Frozen BioViL-T features use one CLS vector and a 14x14 patch grid.
INPUT_RES = 448
GRID_H = 14
GRID_W = 14
GRID_TOKENS = GRID_H * GRID_W
FEAT_DIM = 512
BIOVILT_ENCODER = "biovil_t"

# Official MIMIC-CXR-JPG layout: images/pXX/patient/study/dicom.jpg
DEFAULT_IMAGES_ROOT = REPO_ROOT / "data" / "mimic" / "images"
DEFAULT_MANIFEST = REPO_ROOT / "data" / "stage2_labels" / "manifest.jsonl"
DEFAULT_PAIRS = REPO_ROOT / "data" / "temporal_pairs.jsonl"

WORK_ROOT = REPO_ROOT / "data" / "features"
DEFAULT_WORKLIST = WORK_ROOT / "feature_worklist.jsonl"
DEFAULT_FEATURES_OUT = WORK_ROOT / "frozen"

BATCH = 32
NUM_WORKERS = 2
