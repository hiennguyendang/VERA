"""M5 CLI: join Stage 2 + Stage 3 predictions -> faithful reports + verification report.

    python stage_4/run.py --stage2-pred data/stage2_test_predictions.jsonl --stage3-pred data/stage3_test_predictions.jsonl \
        --out data/m5_reports.jsonl

Each output line contains the three-part VERA report: classification,
progression (when a prior exists), and optional ground_truth reference blocks.
The constrained paraphraser is OFF by default (template only). If a finding's realized text fails
verify (out-of-table / coverage / temporal), it falls back to the template — by construction the
template cannot go out of table.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import config
from assemble import assemble_image, realize_interval_template, realize_template
from ground_truth import attach_ground_truth
from paraphrase import paraphrase
from verify import verify


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _load_jsonl(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not path or not Path(path).exists():
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if "image_id" in r:
                out[r["image_id"]] = r
    return out


def _load_temporal_calibration(path) -> tuple[dict | None, dict | None]:
    p = Path(path) if path else None
    if not p or not p.exists():
        return None, None
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return None, None
    return data.get("per_class"), data.get("confidence_gates")


def _load_thresholds(path) -> dict | None:
    p = Path(path) if path else None
    if not p or not p.exists():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    raw = data.get("thresholds", data) if isinstance(data, dict) else {}
    if not isinstance(raw, dict):
        return None
    raw["_artifact"] = {
        "sha256": _sha256(p), "path": str(p),
        "schema_version": data.get("schema_version") if isinstance(data, dict) else None,
        "provenance": data.get("provenance") if isinstance(data, dict) else None,
    }
    return raw


def _validate_stage2_provenance(stage2_map: dict[str, dict], artifact: dict | None,
                            artifact_name: str) -> None:
    provenance = ((artifact or {}).get("_artifact") or {}).get("provenance") or {}
    checks = (
        ("checkpoint_sha256", "stage2_checkpoint_sha256", "checkpoint"),
        ("manifest_sha256", "stage2_manifest_sha256", "label manifest"),
        ("box_source", "box_source", "box source"),
    )
    for expected_key, record_key, label in checks:
        expected = provenance.get(expected_key)
        if not expected:
            continue
        observed = {str(row.get(record_key)) for row in stage2_map.values() if row.get(record_key)}
        if observed != {str(expected)}:
            detail = "missing" if not observed else f"found {sorted(observed)}"
            raise SystemExit(
                f"[ERROR] {artifact_name} expects Stage 2 {label} {expected!r}, {detail}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="M5 assemble faithful reports")
    p.add_argument("--stage2-pred", type=Path, default=config.DEFAULT_STAGE2_PRED)
    p.add_argument("--stage3-pred", type=Path, default=config.DEFAULT_STAGE3_PRED, help="optional; omit => no temporal")
    p.add_argument("--out", type=Path, default=config.DEFAULT_OUT)
    p.add_argument("--temporal-temperature", type=Path, default=config.TEMPORAL_TEMPERATURE_PATH,
                   help="per-disease temporal temperature json (optional)")
    p.add_argument("--thresholds", type=Path, default=config.DISEASE_THRESHOLDS_PATH,
                   help="validation-selected disease--region absent/present thresholds (optional)")
    p.add_argument("--allow-fixed-threshold-fallback", action="store_true",
                   help="allow provisional 0.10/0.50 thresholds for smoke demos only")
    p.add_argument("--include-absent", action="store_true",
                   help="deprecated compatibility flag; present/absent is now the report default")
    p.add_argument("--realize", default=config.REALIZE, choices=["template", "paraphrase"])
    p.add_argument("--stats-json", type=Path, default=None, help="optional machine-readable verify stats")
    p.add_argument("--ground-truth-metadata", type=Path, default=None,
                   help="optional MIMIC metadata JSONL; appends GT tables and one metadata report text")
    p.add_argument("--ground-truth-stage2-labels-dir", type=Path,
                   default=config.REPO_ROOT / "data" / "stage2_labels")
    p.add_argument("--ground-truth-stage3-labels-dir", type=Path,
                   default=config.REPO_ROOT / "data" / "stage3_labels")
    return p.parse_args()


def run(stage2_map: dict, stage3_map: dict, realize: str = "template", backend=None,
        thresholds: dict | None = None,
        include_absent: bool = False, temporal_temps: dict | None = None,
        temporal_gates: dict | None = None) -> tuple[list[dict], dict]:
    reports, stats = [], {"n": 0, "regional_empty": 0, "with_prior": 0, "out_of_table": 0,
                          "coverage_miss": 0, "temporal_halluc": 0, "paraphrase_fallback": 0}
    for iid, stage2rec in stage2_map.items():
        stage3rec = stage3_map.get(iid)
        prior_stage2rec = stage2_map.get((stage3rec or {}).get("prior_image_id")) if stage3rec else None
        report = assemble_image(stage2rec, stage3rec, prior_stage2rec=prior_stage2rec,
                                thresholds=thresholds, temporal_temps=temporal_temps,
                                temporal_gates=temporal_gates,
                                include_absent=include_absent)
        text = realize_template(report)
        interval_text = realize_interval_template(report)
        if realize == "paraphrase":
            cand = paraphrase(report, text, backend)
            if verify(report, cand)["ok"]:
                text = cand
            else:
                stats["paraphrase_fallback"] += 1            # keep the faithful template
        v = verify(report, text)
        report["current_text"] = text
        report["interval_text"] = interval_text
        report["classification"]["text"] = text
        if report.get("progression") is not None:
            report["progression"]["text"] = interval_text
        report["text"], report["verify"] = text, v
        reports.append(report)
        stats["n"] += 1
        stats["regional_empty"] += int(report.get("regional_empty", False))
        stats["with_prior"] += int(report["has_prior"])
        stats["out_of_table"] += int(bool(v["out_of_table"]))
        stats["coverage_miss"] += int(bool(v["coverage_miss"]))
        stats["temporal_halluc"] += int(v["temporal_halluc"])
    return reports, stats


def main() -> int:
    args = parse_args()
    stage2_map = _load_jsonl(args.stage2_pred)
    stage3_map = _load_jsonl(args.stage3_pred)
    if not stage2_map:
        raise SystemExit(f"[ERROR] no Stage 2 predictions at {args.stage2_pred}")
    temporal_temps, temporal_gates = _load_temporal_calibration(args.temporal_temperature)
    thresholds = _load_thresholds(args.thresholds)
    print(f"Stage 2 rows: {len(stage2_map):,} | Stage 3 rows: {len(stage3_map):,} | "
          f"temporal temperature: {'per-disease' if temporal_temps else 'raw'} | "
          f"temporal gates: {'validation-fitted' if temporal_gates else 'fixed fallback'} | "
          f"thresholds: {'regional dual' if thresholds else 'none'} | "
          f"ground truth: {'metadata labels' if args.ground_truth_metadata else 'none'} | "
          "visible disease-region states: present/absent (unknown omitted)")
    if thresholds is None and not args.allow_fixed_threshold_fallback:
        raise SystemExit(
            "[ERROR] validation-fitted regional dual thresholds are required. Run Stage 2 validation "
            "diagnostics and export_thresholds.py, or pass "
            "--allow-fixed-threshold-fallback for a non-paper smoke demo.")
    if thresholds is None:
        print("[WARNING] no validation threshold artifact: using fixed 0.10/0.50 "
              "provisional fallback; do not use this report as paper evidence")
    elif not isinstance(thresholds.get("region_by_name"), dict):
        raise SystemExit(
            "[ERROR] threshold artifact has no pair-specific region_by_name table; "
            "rerun stage_2/scripts/11-calibrate_report.py")
    if thresholds is not None:
        _validate_stage2_provenance(stage2_map, thresholds, "disease threshold artifact")
    reports, stats = run(stage2_map, stage3_map, args.realize,
                         thresholds=thresholds, include_absent=args.include_absent,
                         temporal_temps=temporal_temps, temporal_gates=temporal_gates)
    if args.ground_truth_metadata:
        reports = [attach_ground_truth(
            report,
            metadata_path=args.ground_truth_metadata,
            stage2_labels_dir=args.ground_truth_stage2_labels_dir,
            stage3_labels_dir=args.ground_truth_stage3_labels_dir,
        ) for report in reports]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in reports:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n = max(stats["n"], 1)
    print(f"[DONE] {stats['n']:,} reports -> {args.out}")
    print(f"  empty regional readout {stats['regional_empty']:,} | with prior {stats['with_prior']:,}")
    print(f"  out-of-table {stats['out_of_table']}/{n}  coverage-miss {stats['coverage_miss']}/{n}  "
          f"temporal-halluc {stats['temporal_halluc']}/{n}  paraphrase-fallback {stats['paraphrase_fallback']}")
    if args.stats_json:
        args.stats_json.parent.mkdir(parents=True, exist_ok=True)
        args.stats_json.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  stats-json {args.stats_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
