# VERA concept–disease constraint

This folder contains the fixed 69-concept / 14-disease crosswalk used by
Stages 2–4. The runtime file `graph_constraint.json` is included, so a normal
reproduction run does not need to regenerate it. The CSV files are its readable
source form; `build_runtime_graph.py` rebuilds the JSON from those CSVs.

The resource has 47 allowed, non-negative concept-to-disease edges. The edge
set is documented as training-split-only; validation and test labels were not
used to choose edges. `No Finding` is derived from joint absence and has no
incoming graph edges. The graph contains no images, reports, or patient-level
labels.

From the repository root, regenerate the runtime representation with:

```bash
python data/graph_constraint/build_runtime_graph.py
```

Do not edit node indices or edge membership without rebuilding and auditing all
dependent Stage-2 checkpoints and results. The source datasets retain their own
access and redistribution terms; this folder does not grant access to them.
