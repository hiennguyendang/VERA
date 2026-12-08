#!/usr/bin/env python3
"""Merge the official MIMIC-CXR-JPG metadata, split, and CheXpert CSV files."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CHEXPERT_ORDER = [
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema",
    "Enlarged Cardiomediastinum", "Fracture", "Lung Lesion", "Lung Opacity",
    "No Finding", "Pleural Effusion", "Pleural Other", "Pneumonia",
    "Pneumothorax", "Support Devices",
]
SPLIT_MAP = {
    "train": "train", "val": "val", "valid": "val", "validate": "val",
    "validation": "val", "test": "test",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def clean_id(value: str | None) -> str:
    value = (value or "").strip()
    if value.endswith(".0"):
        value = value[:-2]
    return value


def label_value(value: str | None) -> int:
    if value is None or not value.strip():
        return -100
    try:
        numeric = float(value)
    except ValueError:
        return -100
    if numeric == 1.0:
        return 1
    if numeric == 0.0:
        return 0
    # CheXpert's uncertain label (-1) is masked, matching the training contract.
    return -100


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=ROOT / "mimic-cxr-2.0.0-metadata.csv")
    parser.add_argument("--split", type=Path, default=ROOT / "mimic-cxr-2.0.0-split.csv")
    parser.add_argument("--labels", type=Path, default=ROOT / "mimic-cxr-2.0.0-chexpert.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "mimic_metadata_final.jsonl")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    for label, path in (("metadata", args.metadata), ("split", args.split), ("labels", args.labels)):
        if not path.is_file():
            raise SystemExit(f"[ERROR] {label} CSV not found: {path}")

    split_by_dicom: dict[str, str] = {}
    patient_split: dict[str, str] = {}
    for row in read_csv(args.split):
        dicom = clean_id(row.get("dicom_id"))
        raw_split = (row.get("split") or "").strip().lower()
        split = SPLIT_MAP.get(raw_split)
        if not dicom or split is None:
            continue
        split_by_dicom[dicom] = split

    labels_by_study: dict[str, dict[str, str]] = {}
    label_columns: set[str] = set()
    for row in read_csv(args.labels):
        study = clean_id(row.get("study_id"))
        if not study:
            continue
        labels_by_study[study] = row
        label_columns.update(row)

    missing_columns = [
        name for name in CHEXPERT_ORDER
        if name not in label_columns and name != "No Finding"
    ]
    if missing_columns:
        print("[WARN] source label CSV has no columns for: " + ", ".join(missing_columns))
        print("       These targets will be masked; check the release before claiming exact reproduction.")

    records: list[dict] = []
    seen_dicom: set[str] = set()
    for row in read_csv(args.metadata):
        dicom = clean_id(row.get("dicom_id"))
        subject = clean_id(row.get("subject_id"))
        study = clean_id(row.get("study_id"))
        split = split_by_dicom.get(dicom)
        if not all((dicom, subject, study, split)):
            continue
        if dicom in seen_dicom:
            raise SystemExit(f"[ERROR] duplicate DICOM row in metadata: {dicom}")
        seen_dicom.add(dicom)
        prior_split = patient_split.setdefault(subject, split)
        if prior_split != split:
            raise SystemExit(f"[ERROR] patient {subject} crosses official splits: {prior_split}/{split}")

        label_row = labels_by_study.get(study, {})
        # No Finding is derived from the disease outputs by the paper's model.
        labels = [
            -100 if name == "No Finding" else label_value(label_row.get(name))
            for name in CHEXPERT_ORDER
        ]
        records.append({
            "image_id": f"MIMIC_p{subject}_s{study}_{dicom}",
            "dicom": dicom,
            "subject_id": subject,
            "study_id": study,
            "dataset": "mimic",
            "split": split,
            "labels": labels,
            "Rows": clean_id(row.get("Rows")),
            "Columns": clean_id(row.get("Columns")),
            "StudyDate": (row.get("StudyDate") or "").strip(),
            "StudyTime": (row.get("StudyTime") or "").strip(),
            "ViewPosition": (row.get("ViewPosition") or "").strip().upper(),
        })

    records.sort(key=lambda item: (item["subject_id"], item["study_id"], item["dicom"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, separators=(",", ":")) + "\n")

    by_split: dict[str, int] = defaultdict(int)
    for record in records:
        by_split[record["split"]] += 1
    print(f"Wrote {len(records):,} image rows to {args.out}")
    print("Split counts:", dict(sorted(by_split.items())))
    print(f"Patients: {len(patient_split):,}; 14-slot label order: {CHEXPERT_ORDER}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
