# VERA reproduction package

This repository contains the minimal four-stage implementation used to
reproduce the experiments in the accompanying VERA paper. Run commands from
this directory; defaults resolve paths beneath this repository's `data/`
folder. Processed metadata and Stage-2/3 clinical targets, the MS-CXR-T
annotation CSV, and the graph are bundled. MIMIC images, raw Chest ImaGenome
scene graphs, all bounding-box arrays, frozen features, and checkpoints are not.

## What is required

Add MIMIC-CXR-JPG images under `data/mimic/images/` and raw Chest ImaGenome
scene graphs under `data/chest_imagenome/raw/`. The processed clinical targets
are included, but box arrays are deliberately omitted: each run must build its
own Stage-1 YOLO labels, train the detector, and infer boxes. The merged MIMIC
metadata JSONL is included; the original split/CheXpert CSVs are needed only if
you rebuild that metadata. See [data/README.md](data/README.md) for the exact
input and generated-label layouts.

The graph constraint is included at
`data/graph_constraint/graph_constraint.json`: 69 concepts, 14 disease slots,
and 47 allowed non-negative edges. Its edge set is fixed using training-split
information only. It contains no patient data.

## Environment

Use Python 3.10 or 3.11. On a GPU server, install a PyTorch and torchvision
pair compatible with its CUDA driver, then install this package's dependencies:

```bash
python -m venv .venv
# Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The first run downloads the pretrained YOLOv8m and BioViL-T weights. A CUDA GPU
is strongly recommended for detector and Stage-2/3 training. Pass `--device
cpu` where supported if no GPU is available.

## Reproduction order

### 1. Prepare the Stage-2/3 labels and temporal pairs

Add MIMIC images and raw Chest ImaGenome scene graphs as described in
`data/README.md`. The merged metadata and the Stage-2/3 clinical target arrays
are included; rerun label preparation to create the box arrays required by the
pipeline:

```bash
python data/prepare_scene_graphs_448.py
python stage_2/scripts/1-labels.py
python stage_2/scripts/2-pairing.py --out data/temporal_pairs.jsonl
python stage_3/scripts/1-labels.py
```

The Stage-2 label builder writes the reference boxes and masks. The Stage-3
label builder writes progression targets from Chest ImaGenome comparison cues.
The Stage-1 dataset builder in Step 2 separately converts raw scene-graph boxes
into YOLO-format training labels. Rebuild `mimic_metadata_final.jsonl` only if
you also provide the original split and CheXpert CSVs. The bundled graph JSON
can be verified or regenerated with `python data/graph_constraint/build_runtime_graph.py`.

### 2. Build labels and train the Stage-1 detector

The detector training labels are generated from the raw Chest ImaGenome scene
graphs; they are not included as precomputed YOLO text files.

```bash
python stage_1/detector/scripts/1-build_yolo_dataset.py --link-mode hardlink
python stage_1/detector/scripts/2-train_yolo.py --device 0
python stage_1/detector/scripts/3-eval_yolo.py \
  --weights data/runs/stage_1_detector/det29/weights/best.pt \
  --split val --device 0
python stage_1/detector/scripts/5-audit-static-boxes.py \
  --labels-root data/yolo_dataset/labels \
  --output data/stage1_static_box_audit.json
```

The detector uses YOLOv8m, 29 anatomical classes, 1024-pixel training input,
batch size 16, and 30 epochs. Dataset images are hard-linked where the
filesystem supports it. Detector outputs are converted from original-image
coordinates into the shared 448-pixel crop frame before regional pooling.

### 3. Infer detector boxes and extract frozen BioViL-T features

Run inference with the detector trained in Step 2, then convert its predictions
to the Stage-2 spatial arrays. Feature extraction uses the same image list and
also includes prior images required by Stage 3.

```bash
python stage_1/detector/scripts/4-infer_yolo.py \
  --weights data/runs/stage_1_detector/det29/weights/best.pt \
  --source data/mimic/images \
  --manifest data/stage2_labels/manifest.jsonl \
  --out data/detector_predictions --jsonl --no-per-image --device 0
python stage_2/scripts/3-boxes_from_pred.py \
  --pred data/detector_predictions/predictions.jsonl
python stage_1/features/scripts/1-build_worklist.py
python stage_1/features/scripts/2-extract_features.py --device cuda
```

Feature extraction applies the paper preprocessing (resize the short side to
512, then center-crop to 448) and caches a 512-dimensional CLS vector plus 196
patch vectors per image. The worklist includes labeled images and prior images
required by Stage 3. Keep the frozen feature cache for all Stage-2/3 runs.

### 4. Run the Stage-2 ablations

The trainer exposes only the five Stage-2 conditions reported in the paper:

```bash
python stage_2/scripts/4-train.py --variant cls_only --device cuda
python stage_2/scripts/4-train.py --variant without_concept_bottleneck --device cuda
python stage_2/scripts/4-train.py --variant without_region_pooling --device cuda
python stage_2/scripts/4-train.py --variant full_gt --device cuda
python stage_2/scripts/4-train.py --variant full_detector --device cuda
```

The variants are the CLS-only disease control, the regional disease model
without the concept bottleneck, the CLS-to-concept model without region
pooling, and full VERA trained with reference or detector boxes. The selected
operating model is `stage2_full_detector`; the other runs reproduce the reported
controls. Checkpoints and logs are written beneath `data/runs/stage_2/`.

For evaluation, use `stage_2/scripts/5-eval.py` with each `best.pt`. Select
`--box-source gt` for `full_gt` and `--box-source detector` for the other
regional variants. The Stage-2 evaluator can also write the validation dump
used to fit Stage-4 thresholds; its command is shown in Step 6. To reproduce
the paper's test-set ablation tables, evaluate all five checkpoints:

```bash
python stage_2/scripts/5-eval.py --ckpt data/runs/stage_2/stage2_cls_only/best.pt --split test --box-source detector
python stage_2/scripts/5-eval.py --ckpt data/runs/stage_2/stage2_without_concept_bottleneck/best.pt --split test --box-source detector
python stage_2/scripts/5-eval.py --ckpt data/runs/stage_2/stage2_without_region_pooling/best.pt --split test --box-source detector
python stage_2/scripts/5-eval.py --ckpt data/runs/stage_2/stage2_full_gt/best.pt --split test --box-source gt
python stage_2/scripts/5-eval.py --ckpt data/runs/stage_2/stage2_full_detector/best.pt --split test --box-source detector
```

### 5. Run the Stage-3 comparison

Stage 3 uses the paired frozen Stage-1 patch grids directly. The main model
does **not** consume Stage-2 disease logits or concept predictions. It applies
one temporal cross-attention block over current and prior patch grids, then
pools the fused current-image grid using current-image detector boxes. The
regional evaluation mask requires each region to be present in both images.
Progression is predicted with a shared MLP.

```bash
python stage_3/scripts/2-train.py --variant no_cross_attention --device cuda
python stage_3/scripts/2-train.py --variant full --device cuda
```

`no_cross_attention` removes the temporal fusion block; `full` includes it.
Both variants use the same data, detector-box protocol, MLP head, and training
objective. The main run is `stage3_full`; outputs are under `data/runs/stage_3/`.
The loss coefficients are fixed to the paper's selected values
(`lambda_flip=0.025`, `lambda_ord=0.50`) for both conditions. Stage 3 reads
detector boxes and region masks from `data/stage2_labels/`; it does not load
Stage-2 disease logits or concept predictions. Resume an interrupted run with
its same variant and `--resume`:

```bash
python stage_3/scripts/2-train.py --variant full --resume --device cuda
```

Evaluate the test comparison and the paper's temporal audits with:

```bash
python stage_3/scripts/3-eval.py \
  --ckpt data/runs/stage_3/stage3_no_cross_attention/best.pt --split test
python stage_3/scripts/3-eval.py \
  --ckpt data/runs/stage_3/stage3_full/best.pt --split test \
  --diagnostics-json data/stage3_test_diagnostics.json
python stage_3/scripts/6-temporal_consistency.py \
  --ckpt data/runs/stage_3/stage3_full/best.pt --split test \
  --out data/stage3_temporal_consistency.json
python stage_3/scripts/5-mscxrt_audit.py \
  --ckpt data/runs/stage_3/stage3_full/best.pt --agg both \
  --out-json data/ms_cxr_t_audit.json
```

### 6. Evaluate, calibrate, and generate reports

First evaluate the selected detector-box Stage-2 model on validation data and
save the calibration dump. Then fit the paper's report thresholds and evidence
gate:

```bash
python stage_2/scripts/5-eval.py \
  --ckpt data/runs/stage_2/stage2_full_detector/best.pt \
  --split val --box-source detector \
  --pred-dump data/stage2_val_dump.npz \
  --diagnostics-json data/stage2_val_diagnostics.json
python stage_2/scripts/8-calibrate_report.py \
  --pred-dump data/stage2_val_dump.npz \
  --thresholds-json data/m5_disease_thresholds.json \
  --concept-gate-json data/m5_concept_gate.json \
  --disease-audit-csv data/m5_disease_threshold_audit.csv \
  --concept-audit-csv data/m5_concept_gate_audit.csv \
  --bootstrap 0
python stage_2/scripts/6-infer.py \
  --ckpt data/runs/stage_2/stage2_full_detector/best.pt \
  --split val --box-source detector --out data/stage2_val_predictions.jsonl
python stage_4/calibrate.py \
  --stage2-pred data/stage2_val_predictions.jsonl --stage2-labels-dir data/stage2_labels \
  --split val --out data/m5_temperature.json
```

Generate validation Stage-3 predictions and fit its per-disease temperature
and confidence gates:

```bash
python stage_3/scripts/4-infer.py \
  --ckpt data/runs/stage_3/stage3_full/best.pt \
  --split val --out data/stage3_val_predictions.jsonl
python stage_3/scripts/7-calibrate_temporal.py \
  --stage3-pred data/stage3_val_predictions.jsonl --stage3-labels-dir data/stage3_labels \
  --stage2-labels-dir data/stage2_labels \
  --split val --out data/m5_temporal_temperature.json
```

Run test inference and assemble rule-based reports:

```bash
python stage_2/scripts/6-infer.py \
  --ckpt data/runs/stage_2/stage2_full_detector/best.pt \
  --split test --box-source detector \
  --concept-gate data/m5_concept_gate.json --all-region-diseases \
  --out data/stage2_test_predictions.jsonl
python stage_3/scripts/4-infer.py \
  --ckpt data/runs/stage_3/stage3_full/best.pt \
  --split test --out data/stage3_test_predictions.jsonl
python stage_4/run.py \
  --stage2-pred data/stage2_test_predictions.jsonl --stage3-pred data/stage3_test_predictions.jsonl \
  --temperature data/m5_temperature.json \
  --thresholds data/m5_disease_thresholds.json \
  --concept-gate data/m5_concept_gate.json \
  --temporal-temperature data/m5_temporal_temperature.json \
  --ground-truth-metadata data/mimic_metadata_final.jsonl \
  --out data/m5_test_reports.jsonl
```

Stage 4 compiles report text deterministically from accepted structured output;
it does not call an LLM. The optional ground-truth attachment adds reference
label tables. To render inspectable HTML examples, run:

```bash
python stage_4/render_report.py \
  --reports data/m5_test_reports.jsonl --out-dir data/report_previews
```

The renderer creates aligned 448-pixel preview crops under
`data/derived/mimic_448/` on demand. These are generated from the original
MIMIC images and can be deleted and recreated.

## Additional paper audits

- Stage-1 static-box comparison: `stage_1/detector/scripts/5-audit-static-boxes.py`.
- Stage-3 per-class and consistency metrics: `stage_3/scripts/3-eval.py` and
  `stage_3/scripts/6-temporal_consistency.py`.
- External MS-CXR-T transfer audit: `stage_3/scripts/5-mscxrt_audit.py` (use
  `--agg both` for the paper's LSE and mean-pooling checks); see `data/README.md`
  for its additional files and feature-cache requirement.

## Directory map

```text
stage_1/  frozen BioViL-T feature extraction and YOLOv8m localization
stage_2/  concept/disease labels, paper ablations, and evaluation
stage_3/  temporal labels, cross-attention ablation, and evaluation
stage_4/  calibration, deterministic report assembly, and HTML rendering
common/   shared uncertainty and image/box geometry helpers
data/     graph source/runtime files plus user-supplied and generated data
```
