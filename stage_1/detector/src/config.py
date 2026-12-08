"""Portable paths and the Stage-1 detector protocol reported in the paper."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = REPO_ROOT / "data"
DEFAULT_METADATA = DATA_ROOT / "mimic_metadata_final.jsonl"
DEFAULT_IMAGES_ROOT = DATA_ROOT / "mimic" / "images"
DEFAULT_SCENE_ROOT = DATA_ROOT / "chest_imagenome" / "raw"
DEFAULT_DATASET_DIR = DATA_ROOT / "yolo_dataset"
DEFAULT_RUNS_DIR = DATA_ROOT / "runs" / "stage_1_detector"
DEFAULT_PREDICTIONS_DIR = DATA_ROOT / "detector_predictions"
DEFAULT_MANIFEST = DATA_ROOT / "stage2_labels" / "manifest.jsonl"
MODEL_WEIGHTS = "yolov8m.pt"
IMGSZ = 1024
BATCH = 16
EPOCHS = 30
PATIENCE = 0
SAVE_PERIOD = 5
AUG = {"mosaic": 0.0, "mixup": 0.0, "degrees": 2.0, "perspective": 0.0005}
SPLIT_MAP = {
    "train": "train", "val": "val", "valid": "val", "validate": "val",
    "validation": "val", "test": "test",
}
