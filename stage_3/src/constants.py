"""Label spaces for Stage 3 temporal progression. Self-contained in this package.

Uses the bundled 29-region / 14-disease / 69-concept graph to turn a
scene graph's per-region `comparison_cues` into per-(region, disease) progression targets, plus the
3 progression classes themselves.
"""

from __future__ import annotations

import json
from pathlib import Path

_HERE = Path(__file__).resolve().parent
REPO_ROOT = _HERE.parents[1]
GRAPH_PATH = REPO_ROOT / "data" / "graph_constraint" / "graph_constraint.json"
if not GRAPH_PATH.is_file():
    raise FileNotFoundError(
        f"Graph constraint not found at {GRAPH_PATH}. "
        "Run data/graph_constraint/build_runtime_graph.py first."
    )
_graph = json.loads(GRAPH_PATH.read_text(encoding="utf-8"))

# ---- 29 regions (must match Stage 1 and Stage 2) ------------------------------
REGION_NAMES: list[str] = [
    "abdomen", "aortic arch", "cardiac silhouette", "carina", "cavoatrial junction",
    "left apical zone", "left clavicle", "left costophrenic angle", "left hemidiaphragm",
    "left hilar structures", "left lower lung zone", "left lung", "left mid lung zone",
    "left upper lung zone", "mediastinum", "right apical zone", "right atrium",
    "right clavicle", "right costophrenic angle", "right hemidiaphragm",
    "right hilar structures", "right lower lung zone", "right lung", "right mid lung zone",
    "right upper lung zone", "spine", "svc", "trachea", "upper mediastinum",
]
REGION_INDEX: dict[str, int] = {r: i for i, r in enumerate(REGION_NAMES)}
NUM_REGIONS = len(REGION_NAMES)  # 29

# ---- 14 CheXpert -------------------------------------------------------------
_diseases = sorted(_graph["disease_nodes"], key=lambda row: row["disease_index"])
CHEX_NAMES: list[str] = [row["disease_name"] for row in _diseases]
CHEX_INDEX: dict[str, int] = {c: i for i, c in enumerate(CHEX_NAMES)}
NUM_CHEX = len(CHEX_NAMES)  # 14

# ---- 69 concepts -> CheXpert map ---------------------------------------------
_concepts = sorted(_graph["concept_nodes"], key=lambda row: row["concept_index"])
NUM_CONCEPTS = len(_concepts)  # 69
CONCEPT_BY_CATLABEL: dict[tuple[str, str], int] = {
    (c["category"], c["concept_name"]): c["concept_index"] for c in _concepts
}
CONCEPT_TO_CHEX: list[int] = [-1] * NUM_CONCEPTS
_concept_index = {row["concept_id"]: row["concept_index"] for row in _concepts}
_disease_index = {row["disease_id"]: row["disease_index"] for row in _diseases}
for _edge in _graph["edges"]:
    CONCEPT_TO_CHEX[_concept_index[_edge["source_concept_id"]]] = _disease_index[_edge["target_disease_id"]]
CONCEPT_CATEGORIES = ("anatomicalfinding", "disease", "tubesandlines", "device")

# ---- 3 progression classes (spec 4.3) ----------------------------------------
# ImaGenome `comparison_cues` carry exactly these 3 values (verified on the corpus).
PROG_NAMES: list[str] = ["stable", "improved", "worsened"]
NUM_PROG = len(PROG_NAMES)  # 3
PROG_INDEX: dict[str, int] = {p: i for i, p in enumerate(PROG_NAMES)}
# scene-graph cue label -> progression class
CUE_TO_PROG: dict[str, int] = {"no change": 0, "improved": 1, "worsened": 2}
COMPARISON_CATEGORY = "comparison"
# conflict resolution when one (region,disease) gets several cues: the more salient change wins
PROG_PRIORITY = {0: 0, 1: 1, 2: 2}  # worsened(2) > improved(1) > stable(0)

# time-flip augmentation: swapping (prior,current) flips the progression label.
# stable stays stable; improved <-> worsened. Index by class -> flipped class.
FLIP_CLASS_MAP = [0, 2, 1]

UNKNOWN = -100  # masked cells (no comparison cue for that region/disease)


if __name__ == "__main__":
    print(f"regions {NUM_REGIONS} | chex {NUM_CHEX} | concepts {NUM_CONCEPTS} | prog {PROG_NAMES}")
