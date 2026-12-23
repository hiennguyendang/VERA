# Stage 4: faithful report assembly

Stage 4 turns validated Stage 2 disease-region outputs and Stage 3 temporal
outputs into a structured, auditable report. It is a deterministic readout of
the tables produced by the earlier stages; it does not ask an LLM to invent a
diagnosis or generate unsupported findings.

```text
Stage 2 predictions ??
                    ?? regional gates ? assemble ? template text ? verify
Stage 3 predictions ??                                      ?? report JSONL
```

## Reporting contract

- A current finding is emitted only when its own disease-region cell passes the
  validation-fitted regional dual thresholds.
- The middle band between the absent and present cutoffs is kept as internal
  `unknown` and is omitted from the visible report.
- Image-level disease scores are not used as a fallback for missing regional
  evidence.
- Present rows may include the graph-linked Stage 2 concepts that support that
  disease-region cell. Concept evidence explains a reported cell; it is not a
  separate report gate.
- `new` and `resolved` require an explicit present/absent crossing for the same
  disease and region in the two visits. A missing or unsupported cell does not
  count as absence.
- Stable, improved, and worsened rows require a Stage 3 prediction that passes
  its validation-fitted temporal confidence gate.
- No prior image or Stage 3 row means no temporal sentence can be emitted.

The hard-match verifier checks that report text is supported by the structured
tables and catches out-of-table findings, coverage misses, and temporal
hallucinations. `paraphrase.py` is an optional interface; template realization
is the default and a failed paraphrase falls back to the template.

## Files

| File | Role |
| --- | --- |
| `constants.py` | Graph-derived disease/concept order and report vocabulary |
| `config.py` | Relative paths and reporting defaults |
| `assemble.py` | Regional thresholding, temporal guard, provenance, and report objects |
| `run.py` | CLI joining Stage 2/3 JSONL and writing report JSONL |
| `verify.py` | Deterministic round-trip and coverage checks |
| `render_report.py` | Self-contained HTML previews with image overlays and GT blocks |
| `calibrate.py` | Optional legacy image-level temperature utility; not required by the regional-only readout |
| `demo.py` | Synthetic smoke demo with no model or data files |
| `stage4_*audit.py` | Optional post-hoc policy and calibration audits; they require external diagnostics |

## Smoke test

Run from the repository root:

```bash
python stage_4/demo.py
python -m unittest discover -s stage_4/tests -v
```

## Assemble reports

First create the validation threshold artifact with the Stage 2 calibration
utility. The utility still asks for a concept-audit output for compatibility;
Stage 4 consumes the disease-region threshold table, specifically its
`region_by_name` field.

```bash
python stage_2/scripts/8-calibrate_report.py \
  --pred-dump data/stage2_val_dump.npz \
  --thresholds-json data/m5_disease_thresholds.stage4_final.json \
  --concept-gate-json data/stage2_concept_gate.audit.json \
  --disease-audit-csv data/stage2_report_threshold_audit.csv \
  --concept-audit-csv data/stage2_concept_gate_audit.csv
```

Then assemble the reports:

```bash
python stage_4/run.py \
  --stage2-pred data/stage2_test_predictions.jsonl \
  --stage3-pred data/stage3_test_predictions.jsonl \
  --thresholds data/m5_disease_thresholds.stage4_final.json \
  --temporal-temperature data/m5_temporal_temperature.json \
  --ground-truth-metadata data/mimic_metadata_final.jsonl \
  --out data/m5_test_reports.jsonl
```

Omit `--stage3-pred` for single-image reports. For a non-paper smoke run only,
the validation artifact check can be bypassed with
`--allow-fixed-threshold-fallback`.

## Render HTML previews

```bash
python stage_4/render_report.py \
  --reports data/m5_test_reports.jsonl \
  --out-dir data/report_previews
```

The renderer embeds available CXRs, overlays the boxes referenced by visible
rows, and keeps the full classification, progression, and reference tables in
the HTML output. Missing local images remain marked unavailable; rendering does
not alter predictions.

## Ground-truth attachment

Ground-truth blocks are optional qualitative audit material. They require the
metadata and regenerated arrays under `data/stage2_labels/` and
`data/stage3_labels/`, including reference boxes if overlays are desired. The
report assembler never uses those labels to change model predictions.

The optional audit scripts in this directory are for post-hoc analysis of
already generated validation/test diagnostics. Their large diagnostic inputs
are intentionally not bundled in the reproduction package; pass explicit paths
when using them on a local research workspace.
