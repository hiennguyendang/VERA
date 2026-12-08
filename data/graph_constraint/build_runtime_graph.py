#!/usr/bin/env python3
"""Compile the checked-in CSV crosswalk into the JSON graph used by all stages."""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read_csv(name: str) -> list[dict[str, str]]:
    with (ROOT / name).open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    concepts = read_csv("concept_nodes.csv")
    diseases = read_csv("disease_nodes.csv")
    edges = read_csv("edges.csv")
    concepts.sort(key=lambda row: int(row["concept_index"]))
    diseases.sort(key=lambda row: int(row["disease_index"]))

    if len(concepts) != 69 or len(diseases) != 14 or len(edges) != 47:
        raise SystemExit(
            f"Unexpected graph dimensions: {len(concepts)} concepts, "
            f"{len(diseases)} diseases, {len(edges)} edges; expected 69/14/47."
        )
    if [int(row["concept_index"]) for row in concepts] != list(range(69)):
        raise SystemExit("Concept indices must be contiguous from 0 through 68.")
    if [int(row["disease_index"]) for row in diseases] != list(range(14)):
        raise SystemExit("Disease indices must be contiguous from 0 through 13.")

    concept_ids = {row["concept_id"] for row in concepts}
    disease_ids = {row["disease_id"] for row in diseases}
    for edge in edges:
        if edge["source_concept_id"] not in concept_ids:
            raise SystemExit(f"Unknown concept in edge: {edge['source_concept_id']}")
        if edge["target_disease_id"] not in disease_ids:
            raise SystemExit(f"Unknown disease in edge: {edge['target_disease_id']}")
        if edge["weight_constraint"] != "nonnegative":
            raise SystemExit("Every graph edge must specify the nonnegative constraint.")

    graph = {
        "resource_name": "VERA concept-disease crosswalk",
        "schema_version": "1.0",
        "graph_type": "bipartite concept-to-disease prediction constraint",
        "edge_selection_split": "training only",
        "validation_or_test_labels_used_for_edge_selection": False,
        "edge_weight_constraint": "nonnegative",
        "no_finding_policy": "derived from joint absence; no graph edges",
        "concept_nodes": [
            {
                "concept_id": row["concept_id"],
                "concept_index": int(row["concept_index"]),
                "concept_name": row["concept_name"],
                "category": row["category"],
                "mapping_status": row["mapping_status"],
            }
            for row in concepts
        ],
        "disease_nodes": [
            {
                "disease_id": row["disease_id"],
                "disease_index": int(row["disease_index"]),
                "disease_name": row["disease_name"],
                "node_role": row["node_role"],
            }
            for row in diseases
        ],
        "edges": [
            {
                "source_concept_id": row["source_concept_id"],
                "target_disease_id": row["target_disease_id"],
                "edge_type": row["edge_type"],
                "weight_constraint": row["weight_constraint"],
            }
            for row in edges
        ],
    }
    out = ROOT / "graph_constraint.json"
    out.write_text(json.dumps(graph, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out.name}: 69 concepts, 14 disease slots, 47 nonnegative edges.")


if __name__ == "__main__":
    main()
