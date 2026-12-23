"""Thresholds + paths for stage_4 (M5 assembler). All overridable on the CLI.

M5 is mostly deterministic rules — these thresholds are the only "knobs", and tier-3 calibration
(temperature scaling) feeds them. Defaults are placeholders to be set from a calibration split.
"""

from __future__ import annotations

from pathlib import Path

ON_KAGGLE = Path("/kaggle/input").exists()
REPO_ROOT = Path(__file__).resolve().parents[1]

# ---- inputs (Stage 2 / Stage 3 prediction JSONL from their infer.py) -------------------
DEFAULT_STAGE2_PRED = REPO_ROOT / "data" / "stage2_predictions.jsonl"
DEFAULT_STAGE3_PRED = REPO_ROOT / "data" / "stage3_predictions.jsonl"      # optional; absent => no temporal language
DEFAULT_OUT = (Path("/kaggle/working") if ON_KAGGLE else REPO_ROOT / "data") / "m5_reports.jsonl"

# ---- tier 3: calibration + abstention thresholds (spec 5.3) ------------------
# Explicit fixed fallback values are used only for non-paper smoke demos.
TAU_ABSTAIN = 0.10
TAU_PROG = 0.60        # fallback min Stage 3 class probability for any temporal row
TEMPERATURE_PATH = REPO_ROOT / "data" / "m5_temperature.json"  # written by calibrate.py (optional)
TEMPORAL_TEMPERATURE_PATH = REPO_ROOT / "data" / "m5_temporal_temperature.json"
DISEASE_THRESHOLDS_PATH = REPO_ROOT / "data" / "m5_disease_thresholds.stage4_final.json"

# ---- tier 2: grounding -------------------------------------------------------
TAU_REGION = 0.50      # min per-region disease prob to name a location
GLOBAL_GROUNDING_DISEASES = {
    "Cardiomegaly",
    "Edema",
    "Enlarged Cardiomediastinum",
}

# ---- tier 5: realization -----------------------------------------------------
REALIZE = "template"   # "template" (faithful, default) | "paraphrase" (optional, pluggable)
