# Data files and placement

All paths are relative to the repository root. Processed metadata and Stage-2/3
clinical targets are included. Bounding boxes and detector outputs are
intentionally excluded so each reproduction run can train its own Stage-1
YOLO detector and generate its own boxes.

## Included files

- `mimic_metadata_final.jsonl`: merged image IDs, patient split, CheXpert labels,
  and scene-graph availability flags.
- `mimic-cxr-2.0.0-metadata.csv`: official study metadata used to form temporal
  pairs.
- `stage2_labels/`: region concepts `[N,29,69]`, regional disease labels
  `[N,29,14]`, image disease labels `[N,14]`, and the row-aligned manifest
  (`N=222,155`). It does not contain box arrays or box-presence masks.
- `stage3_labels/`: regional progression targets `[N,29,14]` and their manifest
  (`N=222,155`). This directory has no box arrays.
- `temporal_pairs.jsonl`: prior/current image pairs used by Stage 3.
- `external/ms-cxr-t/MS_CXR_T_temporal_image_classification_v1.0.0.csv`:
  annotations for the paper's external transfer audit.
- `graph_constraint/`: the fixed, patient-free 69-concept / 14-disease graph.

The MIMIC images, raw Chest ImaGenome scene graphs, YOLO weights, and frozen
BioViL-T features are not included. **MIMIC-CXR-JPG and Chest ImaGenome are
separately access-controlled datasets. Each reproducer must obtain the required
credentialing/approval and accept the applicable data-use terms, then download
the data through its official source.** This package does not grant access or
redistribute either dataset. The processed concept, disease, and progression
targets are provided, but you must supply the raw Chest ImaGenome scene graphs
to rebuild spatial labels and train the detector.

## Place the source images and Stage-1 box annotations

Put MIMIC-CXR-JPG images here, preserving the official folder names:

```text
data/mimic/images/p10/p10000032/s50414267/<dicom_id>.jpg
```

The Stage-1 detector needs the raw Chest ImaGenome scene-graph JSON files as its
box annotations. You do not need to prepare YOLO `.txt` labels yourself. Put the
scene graphs here:

```text
data/chest_imagenome/raw/<optional subfolders>/<dicom_id>_SceneGraph.json
```

Each scene graph must contain an `objects` list with each object's `bbox_name`
and `x1`, `y1`, `x2`, `y2` coordinates. The coordinates must correspond to the
associated MIMIC image frame; the preparation script handles the resize and
center-crop transform used by the pipeline. The detector keeps the 29 canonical
anatomical region classes defined in
`stage_1/detector/src/constants.py`; other object names are ignored. The
bundled split metadata supplies train/validation/test membership.

```text
data/yolo_dataset/
+-- images/{train,val,test}/<image_id>.jpg
+-- labels/{train,val,test}/<image_id>.txt
`-- dataset.yaml
```

Each generated YOLO `.txt` line is `class_id x_center y_center width height`,
with normalized coordinates in `[0,1]`. The label files are written by
`stage_1/detector/scripts/1-build_yolo_dataset.py` from the scene graphs and
bundled patient-split metadata. These generated files belong under
`data/yolo_dataset/labels/`; they are outputs, not inputs to copy manually.

## Generate boxes for Stages 2 and 3

After placing the images and scene graphs, run the preparation commands in the
root [README](../README.md). `stage_2/scripts/1-labels.py` regenerates the
reference boxes and masks alongside the Stage-2 labels:

```text
data/stage2_labels/boxes.npy
data/stage2_labels/present_mask.npy
```

Train the Stage-1 detector, infer on the MIMIC images, then run
`stage_2/scripts/3-boxes_from_pred.py`. It writes the detector boxes and masks
used by the main Stage-2 and Stage-3 protocols:

```text
data/stage2_labels/boxes_det.npy
data/stage2_labels/present_mask_det.npy
```

Stage 3 uses these Stage-1 detector boxes for regional pooling and the masks to
retain regions available in both visits. It does not consume Stage-2 logits or
concept predictions. No box labels are stored under `stage3_labels/`.

## Files needed only to rebuild metadata

The merged metadata JSONL and study-metadata CSV are included. If you want to
recreate the merged JSONL from the original MIMIC release, also place these
files in `data/`:

```text
data/mimic-cxr-2.0.0-split.csv
data/mimic-cxr-2.0.0-chexpert.csv
```

The raw scene graphs and these two CSV files were not present in the local
source workspace when the package was assembled. Obtain them through their
official access process and follow their terms.

## Other generated data

Feature extraction writes frozen BioViL-T tensors to
`data/features/frozen/<image_id>.pt` with shape `[197,512]` (CLS plus 196
patches). The cache can require substantial storage and is resumable. Model
checkpoints, calibration files, and reports are written under `data/runs/` and
other `data/` paths described in the root README.

The included processed labels are MIMIC-derived data. Keep them under the same
access controls as their source data and do not redistribute them unless the
source terms permit it.

## Graph constraint

`graph_constraint/graph_constraint.json` is the fixed 69-concept,
14-disease graph used by Stages 2-4. It contains 47 allowed non-negative edges
and no patient-level labels. The CSV files are its readable source form. Run
`python data/graph_constraint/build_runtime_graph.py` from the repository root
to regenerate the runtime JSON. The edge set is documented as training-split
only; changing graph edges or indices changes the model definition.

## MS-CXR-T audit

The annotation CSV is included at
`data/external/ms-cxr-t/MS_CXR_T_temporal_image_classification_v1.0.0.csv`.
The referenced MIMIC images, frozen features, and Stage-1 detector boxes must
also be available. The audit uses MS-CXR-T only for evaluation; it does not
train or tune on it. The benchmark and MIMIC-CXR each retain their own access
and licensing terms.
