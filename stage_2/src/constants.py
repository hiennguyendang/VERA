"""Stage-2 label spaces and mappings loaded from the bundled graph constraint.

The package defines 29 anatomical regions, 69 Chest ImaGenome concepts, and 14
CheXpert disease slots. Scene-graph labels and graph edges share these indices.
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

# ---- 29 regions (must match Stage-1 detector class names) --------------------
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
NO_FINDING_IDX = CHEX_INDEX["No Finding"]  # 8


# ---- 69 concepts -------------------------------------------------------------
_concepts = sorted(_graph["concept_nodes"], key=lambda row: row["concept_index"])
CONCEPT_NAMES: list[str] = [c["concept_name"] for c in _concepts]
CONCEPT_CATEGORY: list[str] = [c["category"] for c in _concepts]
NUM_CONCEPTS = len(_concepts)  # 69

# match scene-graph "category|pol|label" -> concept idx  (key = (category, label))
CONCEPT_BY_CATLABEL: dict[tuple[str, str], int] = {
    (c["category"], c["concept_name"]): c["concept_index"] for c in _concepts
}

# concept idx -> CheXpert idx (or -1 if the concept has no CheXpert slot)
CONCEPT_TO_CHEX: list[int] = [-1] * NUM_CONCEPTS
_concept_index = {row["concept_id"]: row["concept_index"] for row in _concepts}
_disease_index = {row["disease_id"]: row["disease_index"] for row in _diseases}
for _edge in _graph["edges"]:
    CONCEPT_TO_CHEX[_concept_index[_edge["source_concept_id"]]] = _disease_index[_edge["target_disease_id"]]
# CheXpert idx -> list of concept idxs that feed it (for deriving per-region CheXpert)
CHEX_FROM_CONCEPTS: dict[int, list[int]] = {i: [] for i in range(NUM_CHEX)}
for ci, xi in enumerate(CONCEPT_TO_CHEX):
    if xi >= 0:
        CHEX_FROM_CONCEPTS[xi].append(ci)

# scene-graph attribute categories that ARE concepts (the rest are cues, ignored here)
CONCEPT_CATEGORIES = ("anatomicalfinding", "disease", "tubesandlines", "device")

UNKNOWN = -100  # masked-BCE sentinel (not-mentioned), matches the repo-wide convention


if __name__ == "__main__":  # quick sanity dump
    print(f"regions  : {NUM_REGIONS}")
    print(f"concepts : {NUM_CONCEPTS}  (mapped to CheXpert: {sum(x >= 0 for x in CONCEPT_TO_CHEX)})")
    print(f"chexpert : {NUM_CHEX}")
    for xi in range(NUM_CHEX):
        names = [CONCEPT_NAMES[ci] for ci in CHEX_FROM_CONCEPTS[xi]]
        print(f"  [{xi:2}] {CHEX_NAMES[xi]:<26} <- {len(names)} concepts")
