"""Label spaces and report vocabulary for Stage 4. Self-contained in this package.

M5 reads Stage 2/Stage 3 prediction JSON (string keys = CheXpert / region / progression names) and never
needs the numeric label vectors, so it only loads the CheXpert order + a small realization vocab.
"""

from __future__ import annotations

import json
from pathlib import Path

_HERE = Path(__file__).resolve().parent
REPO_ROOT = _HERE.parent
GRAPH_PATH = REPO_ROOT / "data" / "graph_constraint" / "graph_constraint.json"
if not GRAPH_PATH.is_file():
    raise FileNotFoundError(
        f"Graph constraint not found at {GRAPH_PATH}. "
        "Run data/graph_constraint/build_runtime_graph.py first."
    )
_graph = json.loads(GRAPH_PATH.read_text(encoding="utf-8"))
_diseases = sorted(_graph["disease_nodes"], key=lambda row: row["disease_index"])
CHEX_NAMES: list[str] = [row["disease_name"] for row in _diseases]
CHEX_INDEX: dict[str, int] = {c: i for i, c in enumerate(CHEX_NAMES)}
NO_FINDING = "No Finding"

_concepts = sorted(_graph["concept_nodes"], key=lambda row: row["concept_index"])
CONCEPT_NAMES: list[str] = [concept["concept_name"] for concept in _concepts]
CONCEPTS_BY_DISEASE: dict[str, set[str]] = {name: set() for name in CHEX_NAMES}
_concept_by_id = {row["concept_id"]: row for row in _concepts}
_disease_by_id = {row["disease_id"]: row for row in _diseases}
for edge in _graph["edges"]:
    CONCEPTS_BY_DISEASE[_disease_by_id[edge["target_disease_id"]]["disease_name"]].add(
        _concept_by_id[edge["source_concept_id"]]["concept_name"]
    )

# 29 anatomical regions (for the coverage map; same order as Stages 1–3)
REGION_NAMES: list[str] = [
    "abdomen", "aortic arch", "cardiac silhouette", "carina", "cavoatrial junction",
    "left apical zone", "left clavicle", "left costophrenic angle", "left hemidiaphragm",
    "left hilar structures", "left lower lung zone", "left lung", "left mid lung zone",
    "left upper lung zone", "mediastinum", "right apical zone", "right atrium",
    "right clavicle", "right costophrenic angle", "right hemidiaphragm",
    "right hilar structures", "right lower lung zone", "right lung", "right mid lung zone",
    "right upper lung zone", "spine", "svc", "trachea", "upper mediastinum",
]

PROG_NAMES = ["stable", "improved", "worsened"]
PROGRESSION_EXCLUDED = {"Support Devices", NO_FINDING}
# how a progression class is realized in prose (stable is normally NOT spoken unless asserted change)
PROG_PHRASE = {"improved": "improved", "worsened": "worsened", "stable": "unchanged"}

# disease -> a readable noun phrase for templates (fallback = the CheXpert name lowercased)
DISEASE_PHRASE = {
    "Enlarged Cardiomediastinum": "enlarged cardiomediastinum",
    "Cardiomegaly": "cardiomegaly",
    "Lung Opacity": "lung opacity",
    "Lung Lesion": "a lung lesion",
    "Edema": "pulmonary edema",
    "Consolidation": "consolidation",
    "Pneumonia": "pneumonia",
    "Atelectasis": "atelectasis",
    "Pneumothorax": "pneumothorax",
    "Pleural Effusion": "pleural effusion",
    "Pleural Other": "another pleural abnormality",
    "Fracture": "a fracture",
    "Support Devices": "support devices",
}
