"""Repository-relative data paths and the Stage-3 protocol reported in the paper."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data"
WORK_ROOT = DATA_ROOT

DEFAULT_FEATURES_ROOT = DATA_ROOT / "features" / "frozen"
DEFAULT_STAGE2_LABELS_DIR = DATA_ROOT / "stage2_labels"
DEFAULT_STAGE3_LABELS_DIR = DATA_ROOT / "stage3_labels"
DEFAULT_PAIRS_PATH = DATA_ROOT / "temporal_pairs.jsonl"
DEFAULT_RUNS_DIR = DATA_ROOT / "runs" / "stage_3"

# Frozen BioViL-T feature geometry and detector-box coordinates.
GRID_H = 14
GRID_W = 14
GRID_TOKENS = GRID_H * GRID_W
INPUT_RES = 448
MASK_BBOX = True
POOL_HEADS = 4

# Stage 3 compares the same regional model without and with one temporal fusion block.
FUSE_BLOCKS = 1
FUSE_HEADS = 4

# Shared MLP progression head.
HEAD_HIDDEN = 512
HEAD_DROPOUT = 0.1

# Optimization and temporal objective.
LR = 3e-4
WEIGHT_DECAY = 1e-4
EPOCHS = 40
BATCH = 64
USE_CLASS_WEIGHT = True
REQUIRE_PRIOR_PRESENT = True
AUGMENT_TIME_FLIP = True
FLIP_EXCLUDE_DISEASES = ("Support Devices",)
FLIP_CONSISTENCY_WEIGHT = 0.025
DISTANCE_PENALTY_WEIGHT = 0.50
