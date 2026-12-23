"""M5 core: assemble a faithful report from Stage 2/Stage 3 prediction rows (spec 5, tiers 1-5).

NO diagnosis is generated here — every sentence is a readout of a Stage 2/Stage 3 table cell, and each
finding carries a provenance pointer back to that cell. The temporal guard (tier 4) is structural:
a progression clause can ONLY be emitted when an Stage 3 cell exists for this image; with no prior there
is no code path that produces temporal language.
"""

from __future__ import annotations

import math
from pathlib import Path

import config
import constants as C


def _local_image_path(image_id: str | None) -> str | None:
    """Resolve local MIMIC JPGs for reports built without GT metadata."""
    if not image_id:
        return None
    patient = image_id.split("_s", 1)[0].removeprefix("MIMIC_p")
    relative = Path(f"p{patient[:2]}") / f"p{patient}" / f"{image_id}.jpg"
    roots = (
        config.REPO_ROOT / "data" / "mimic-cxr-448",
        config.REPO_ROOT / "data" / "mimic-cxr-448" / "mimic-cxr-448",
    )
    for root in roots:
        path = root / relative
        if path.exists():
            return str(path)
    return None


def disease_thresholds(disease: str, thresholds: dict | None,
                       level: str = "region",
                       region: str | None = None) -> tuple[float | None, float | None]:
    """Return the validation-fitted (absent, present) regional cutoffs."""
    if thresholds is None:
        return None, None
    if level != "region" or region is None or "region_by_name" not in thresholds:
        return None, None
    scope = (thresholds.get("region_by_name") or {}).get(region, {})
    item = scope.get(disease) if isinstance(scope, dict) else None
    if item is None:
        return None, None
    if not isinstance(item, dict):
        return None, float(item)
    absent = item.get("absent_threshold")
    present = item.get("present_threshold", item.get("threshold", item.get("positive_threshold")))
    return (None if absent is None else float(absent),
            None if present is None else float(present))


def threshold_state(p: float, absent_threshold: float | None,
                    present_threshold: float | None) -> str | None:
    """Dual-threshold decision. The middle band is internal unknown/abstain."""
    if present_threshold is not None and p >= present_threshold:
        return "present"
    if absent_threshold is not None and p <= absent_threshold:
        return "absent"
    return "unknown" if absent_threshold is not None or present_threshold is not None else None


# ---- tier 2: region-disease cells -------------------------------------------
def disease_regions(stage2rec: dict | None, disease: str, state: str,
                    thresholds: dict | None) -> list[dict]:
    """Return every confident (region, disease) cell matching the requested state."""
    if stage2rec is None:
        return []
    rows = []
    for region, entry in (stage2rec.get("regions") or {}).items():
        absent_tau, present_tau = disease_thresholds(
            disease, thresholds, "region", region=region)
        if thresholds is None and absent_tau is None:
            absent_tau = config.TAU_ABSTAIN
        if thresholds is None and present_tau is None:
            present_tau = config.TAU_REGION
        prob = (entry.get("disease") or {}).get(disease)
        if prob is None:
            continue
        prob = float(prob)
        cell_state = threshold_state(prob, absent_tau, present_tau)
        if cell_state != state:
            continue
        rows.append({
            "region": region,
            "state": cell_state,
            "confidence": round(prob if cell_state == "present" else 1.0 - prob, 4),
            "concepts": concept_evidence(stage2rec, region, disease)
            if cell_state == "present" else [],
            "cells": region_cells(stage2rec, region),
            "bbox": entry.get("bbox"),
        })
    rows.sort(key=lambda x: x["confidence"], reverse=True)
    return rows


def grounding_type(disease: str) -> str:
    """GlobalHead-driven relational findings are whole-image grounded, not fake region-grounded."""
    return "global" if disease in config.GLOBAL_GROUNDING_DISEASES else "regional"


def region_cells(stage2rec: dict, region: str | None) -> list:
    """The attention-pool 'where' cells [[row,col,weight],...] for a region (Stage 2 infer --topk-cells).
    Faithful intra-region grounding (spec 5.2, 'tín hiệu lấy từ đâu'); [] if not dumped."""
    if region is None:
        return []
    return ((stage2rec.get("regions") or {}).get(region) or {}).get("cells", []) or []


def concept_evidence(stage2rec: dict, region: str | None, disease: str,
                     topk: int = 3) -> list[dict]:
    """Top graph-linked Stage-2 concept predictions for one disease-region row.

    New Stage 2 output contains disease-conditioned concept lists. Older JSONL remains readable by
    filtering its generic regional concepts through the same concept-disease crosswalk.
    """
    if region is None:
        return []
    entry = ((stage2rec.get("regions") or {}).get(region) or {})
    concepts = (entry.get("disease_concepts") or {}).get(disease)
    if concepts is None:
        allowed = C.CONCEPTS_BY_DISEASE.get(disease, set())
        concepts = {name: prob for name, prob in (entry.get("concepts") or {}).items()
                    if name in allowed}
    items = []
    graph_allowed = C.CONCEPTS_BY_DISEASE.get(disease, set())
    for name, value in concepts.items():
        if name not in graph_allowed:
            continue
        if isinstance(value, dict):
            probability = float(value.get("prob", value.get("probability", 0.0)))
            contribution = float(value.get("contribution", probability))
            edge_weight = value.get("edge_weight")
        else:
            probability = float(value)
            contribution = probability
            edge_weight = None
        item = {"concept": name, "prob": probability, "contribution": contribution}
        if edge_weight is not None:
            item["edge_weight"] = float(edge_weight)
        items.append(item)
    items.sort(key=lambda x: (-x["prob"], x["concept"]))
    return items[:topk]


# ---- coverage map: a status for every one of the 29 regions (spec 5.x) -------
def coverage_map(stage2rec: dict) -> dict:
    """region -> 'abnormal' | 'normal' | 'not_assessable'. Turns silence into a verifiable claim:
    a present region with no finding is asserted normal; an absent region is flagged not-assessable.
    (Stage 2 infer only dumps region diseases >0.5, so 'uncertain' is not separable here.)"""
    present = stage2rec.get("regions") or {}
    out = {}
    for region in C.REGION_NAMES:
        entry = present.get(region)
        if entry is None:
            out[region] = "not_assessable"
        elif any(float(p) >= config.TAU_REGION for p in (entry.get("disease") or {}).values()):
            out[region] = "abnormal"
        else:
            out[region] = "normal"
    return out


# ---- tier 4: temporal guard (structural) ------------------------------------
def _calibrate_temporal_probs(probs: list[float], disease: str,
                              temporal_temps: dict | None) -> list[float]:
    if not temporal_temps or disease not in temporal_temps:
        return [float(x) for x in probs]
    t = max(float(temporal_temps[disease]), 1e-6)
    logits = [math.log(max(float(x), 1e-8)) / t for x in probs]
    peak = max(logits)
    exps = [math.exp(x - peak) for x in logits]
    total = sum(exps) or 1.0
    return [x / total for x in exps]


def temporal_of(stage3rec: dict | None, disease: str,
                temporal_temps: dict | None = None,
                temporal_gates: dict | None = None) -> dict | None:
    """Return a confident three-class disease-level temporal decision."""
    if stage3rec is None:
        return None
    disease_readout = (stage3rec.get("diseases") or {}).get(disease)
    if disease_readout is not None:
        change = disease_readout.get("change", "stable")
        probs = _calibrate_temporal_probs(disease_readout.get("probs") or [], disease, temporal_temps)
        cls = int(max(range(len(probs)), key=lambda i: probs[i])) if probs else 0
        change = C.PROG_NAMES[cls]
        confidence = float(probs[cls]) if probs else 0.0
        gate = config.TAU_PROG
        if temporal_gates is not None and disease in temporal_gates:
            gate = (temporal_gates[disease].get(change) or {}).get("threshold")
            if gate is None:
                return None
        if confidence < float(gate):
            return None
        return {
            "prog": change,
            "prob": confidence,
            "probs": probs,
            "region": disease_readout.get("lead_region") if change != "stable" else None,
            "aggregation": stage3rec.get("aggregation", "logsumexp_region_logits"),
        }

    # Backward-compatible rollup for older inference JSONL. Summing regional
    # class probabilities preserves all three classes instead of treating an
    # omitted change cell as stable.
    regions = stage3rec.get("regions") or {}
    candidates: list[tuple[str, dict]] = []
    for region, cells in regions.items():
        cell = (cells or {}).get(disease)
        if cell:
            candidates.append((region, cell))
    if not candidates:
        return None
    scores = [0.0, 0.0, 0.0]
    for _, cell in candidates:
        probs = cell.get("probs")
        if probs is None:
            probs = [0.0, 0.0, 0.0]
            probs[C.PROG_NAMES.index(cell.get("prog", "stable"))] = float(cell.get("prob", 0.0))
        for k in range(3):
            scores[k] += float(probs[k])
    total = sum(scores) or 1.0
    cls = max(range(3), key=lambda k: scores[k])
    change = C.PROG_NAMES[cls]
    lead_region = None
    if change != "stable":
        lead_region = max(
            candidates,
            key=lambda rc: float((rc[1].get("probs") or [0.0, 0.0, 0.0])[cls]),
        )[0]
    probs = _calibrate_temporal_probs([score / total for score in scores], disease, temporal_temps)
    cls = int(max(range(3), key=lambda k: probs[k]))
    change = C.PROG_NAMES[cls]
    confidence = probs[cls]
    gate = config.TAU_PROG
    if temporal_gates is not None and disease in temporal_gates:
        gate = (temporal_gates[disease].get(change) or {}).get("threshold")
        if gate is None:
            return None
    if confidence < float(gate):
        return None
    return {
        "prog": change,
        "prob": confidence,
        "probs": probs,
        "region": lead_region,
        "aggregation": "mean_region_probabilities_legacy",
    }


# ---- tier 1: structured core -------------------------------------------------
_PLURAL = {"Support Devices"}


def _compact_names(names: list[str], limit: int = 3) -> str:
    if len(names) <= limit:
        return ", ".join(names)
    remainder = len(names) - limit
    noun = "region" if remainder == 1 else "regions"
    return f"{', '.join(names[:limit])}, and {remainder} other {noun}"


def _finding_text(disease: str, status: str, regions: list[dict] | None = None,
                  concepts: list[dict] | None = None) -> str:
    phrase = C.DISEASE_PHRASE.get(disease, disease.lower())
    region_names = []
    for row in regions or []:
        name = row.get("region")
        if name and name not in region_names:
            region_names.append(name)
    loc = f" in {_compact_names(region_names)}" if region_names else ""
    if status == "absent":
        negative_phrase = phrase
        for article in ("a ", "an ", "another "):
            if negative_phrase.startswith(article):
                negative_phrase = negative_phrase[len(article):]
                break
        return f"No {negative_phrase}{loc}."
    verb = "are" if disease in _PLURAL else "is"
    evidence_names = []
    for item in concepts or []:
        name = item.get("concept")
        if name and name not in evidence_names:
            evidence_names.append(name)
    evidence = f"; supported by {', '.join(evidence_names[:3])}" if evidence_names else ""
    if status == "assert":
        if not evidence_names:
            s = f"{phrase} {verb} present{loc}."
        else:
            evidence = f"; predicted concepts include {', '.join(evidence_names[:3])}"
            s = f"{phrase} {verb} present{loc}{evidence}."
    elif status == "hedge":
        s = f"there may be {phrase}{loc}{evidence}."
    else:  # abstain
        s = f"{phrase} cannot be excluded{loc}."
    return s[0].upper() + s[1:]


def _change_text(disease: str, change: str, lead_region: str | None) -> str:
    phrase = C.DISEASE_PHRASE.get(disease, disease.lower())
    loc = f", greatest in the {lead_region}" if lead_region else ""
    be = "are" if disease in _PLURAL else "is"
    have = "have" if disease in _PLURAL else "has"
    if change == "new":
        text = f"new {phrase} since the previous study{loc}."
    elif change == "resolved":
        text = f"{phrase} {have} resolved since the previous study{loc}."
    elif change == "stable":
        text = f"{phrase} {be} unchanged from the previous study."
    else:
        text = f"{phrase} {have} {change} compared to the previous study{loc}."
    return text[0].upper() + text[1:]


def assemble_image(stage2rec: dict, stage3rec: dict | None,
                   prior_stage2rec: dict | None = None,
                   thresholds: dict | None = None,
                   temporal_temps: dict | None = None,
                   temporal_gates: dict | None = None,
                   include_absent: bool = False) -> dict:
    del include_absent  # Stage 4 uses regional cutoffs only
    current_findings: list[dict] = []
    classification_rows: list[dict] = []
    interval_changes: list[dict] = []
    state_cache: dict[str, dict] = {}
    for disease in C.CHEX_NAMES:
        if disease == C.NO_FINDING:
            continue
        present_regions = disease_regions(stage2rec, disease, "present", thresholds)
        absent_regions = disease_regions(stage2rec, disease, "absent", thresholds)
        state_cache[disease] = {
            "present_regions": present_regions,
            "absent_regions": absent_regions,
        }

        # Stage 4 is regional-only. A disease is reportable only through a
        # validated (disease, region) cell; image-level probabilities are not
        # used as a gate, a fallback, or a temporal endpoint.
        for state, current_regions in (("present", present_regions),
                                       ("absent", absent_regions)):
            if not current_regions:
                continue
            confidence = max(row["confidence"] for row in current_regions)
            concepts = [{"region": row["region"], **concept}
                        for row in current_regions for concept in row["concepts"]]
            status = "assert" if state == "present" else "absent"
            finding = {
                "disease": disease,
                "status": status,
                "state": state,
                "confidence": round(confidence, 4),
                "regions": current_regions,
                "concepts": concepts,
                "decision_tier": state,
                "localization_status": "validated_region",
                "evidence_status": ("predicted_concepts_available" if concepts else None),
                "text": _finding_text(disease, status, current_regions, concepts),
                "provenance": {
                    "stage2_region_cells": current_regions,
                    "stage2_concepts": concepts,
                },
            }
            current_findings.append(finding)
            for region_row in current_regions:
                classification_rows.append({
                    "disease": disease,
                    "region": region_row["region"],
                    "state": state,
                    "evidence": region_row["concepts"] if state == "present" else [],
                    "evidence_status": None,
                    "evidence_source": ("predicted_graph_linked_concepts" if state == "present"
                                         else "no_concept_for_absent_state"),
                    "confidence": round(region_row["confidence"], 4),
                    "region_score": region_row["confidence"],
                    "bbox": region_row.get("bbox"),
                })

    if stage3rec is not None and prior_stage2rec is not None:
        for disease in C.CHEX_NAMES:
            if disease in C.PROGRESSION_EXCLUDED:
                continue
            cached = state_cache[disease]
            current_present = cached["present_regions"]
            current_absent = cached["absent_regions"]
            prior_present = disease_regions(prior_stage2rec, disease, "present", thresholds)
            prior_absent = disease_regions(prior_stage2rec, disease, "absent", thresholds)
            if not current_present and not prior_present:
                continue

            temporal = temporal_of(stage3rec, disease, temporal_temps, temporal_gates)
            current_present_by_name = {row["region"]: row for row in current_present}
            current_absent_by_name = {row["region"]: row for row in current_absent}
            prior_present_by_name = {row["region"]: row for row in prior_present}
            prior_absent_by_name = {row["region"]: row for row in prior_absent}

            # A missing present call is not evidence of absence: the cell may
            # be unknown or have no supported cutoff. Call new/resolved only
            # for matched regions with an explicit opposite regional state.
            new_regions = [row for name, row in current_present_by_name.items()
                           if name in prior_absent_by_name]
            resolved_regions = [row for name, row in prior_present_by_name.items()
                                if name in current_absent_by_name]
            transitions = []
            if new_regions:
                transitions.append(("new", new_regions, "current_present_previous_absent_region"))
            if resolved_regions:
                transitions.append(("resolved", resolved_regions, "previous_present_current_absent_region"))

            if not transitions and temporal is not None:
                change = temporal["prog"]
                lead_region = temporal.get("region") if change != "stable" else None
                transitions.append((change, current_present or prior_present,
                                    temporal.get("aggregation") if lead_region else None))
            if not transitions:
                continue

            current_image_regions = stage2rec.get("regions") or {}
            previous_image_regions = prior_stage2rec.get("regions") or {}
            for change, regions, lead_source in transitions:
                lead = (max(regions, key=lambda row: row["confidence"], default=None)
                        if change in {"new", "resolved"} else None)
                lead_region = (lead["region"] if lead else
                               (temporal.get("region") if temporal and change != "stable" else None))
                confidence = (max(row["confidence"] for row in regions)
                              if change in {"new", "resolved"} else float(temporal["prob"]))
                region_names = list(dict.fromkeys(row["region"] for row in regions))
                region_payload = [{
                    "region": name,
                    "current_bbox": (current_image_regions.get(name) or {}).get("bbox"),
                    "prior_bbox": (previous_image_regions.get(name) or {}).get("bbox"),
                } for name in region_names]
                lead_current_bbox = ((current_image_regions.get(lead_region) or {}).get("bbox")
                                     if lead_region else None)
                lead_prior_bbox = ((previous_image_regions.get(lead_region) or {}).get("bbox")
                                   if lead_region else None)
                interval_changes.append({
                    "disease": disease,
                    "change": change,
                    "regions": region_payload,
                    "lead_region": lead_region,
                    "lead_bbox": {
                        "current": lead_current_bbox,
                        "prior": lead_prior_bbox,
                    } if lead_region else None,
                    "confidence": round(float(confidence), 4),
                    "temporal": temporal if change not in {"new", "resolved"} else None,
                    "text": _change_text(disease, change, lead_region),
                    "provenance": {
                        "lead_source": lead_source,
                        "transition_basis": ("matched_region_present_absent_states"
                                             if change in {"new", "resolved"} else "stage3_temporal_gate"),
                        "current_regional_presence": bool(current_present),
                        "previous_regional_presence": bool(prior_present),
                        "current_regional_absence": bool(current_absent),
                        "previous_regional_absence": bool(prior_absent),
                        "stage3": temporal if change not in {"new", "resolved"} else None,
                    },
                })

    classification_box_map: dict[str, dict] = {}
    for row in classification_rows:
        if row["state"] != "present" or not row.get("bbox"):
            continue
        box = classification_box_map.setdefault(row["region"], {
            "region": row["region"], "bbox": row["bbox"], "diseases": [],
        })
        box["diseases"].append(row["disease"])
    classification_boxes = list(classification_box_map.values())
    progression_current_boxes = [{
        "disease": row["disease"], "change": row["change"],
        "region": row["lead_region"], "bbox": (row.get("lead_bbox") or {}).get("current"),
    } for row in interval_changes if row.get("lead_region") and (row.get("lead_bbox") or {}).get("current")]
    progression_prior_boxes = [{
        "disease": row["disease"], "change": row["change"],
        "region": row["lead_region"], "bbox": (row.get("lead_bbox") or {}).get("prior"),
    } for row in interval_changes if row.get("lead_region") and (row.get("lead_bbox") or {}).get("prior")]
    regional_states = [
        {"disease": disease, "state": "present", "confidence": round(
            max(row["confidence"] for row in cached["present_regions"]), 4),
            "scope": "region"}
        for disease, cached in state_cache.items() if cached["present_regions"]
    ]
    regional_states.extend(
        {"disease": disease, "state": "absent", "confidence": round(
            max(row["confidence"] for row in cached["absent_regions"]), 4),
            "scope": "region"}
        for disease, cached in state_cache.items()
        if not cached["present_regions"] and cached["absent_regions"]
    )
    regional_empty = not classification_rows
    report = {
        "schema_version": "vera_report_v2",
        "threshold_policy": ("validation_per_region_dual_threshold"
                             if thresholds is not None else "fixed_provisional_fallback"),
        "image_id": stage2rec.get("image_id"),
        "prior_image_id": (stage3rec or {}).get("prior_image_id"),
        "has_prior": stage3rec is not None,
        "regional_empty": regional_empty,
        "classification": {
            "image": {"image_id": stage2rec.get("image_id"),
                      "path": _local_image_path(stage2rec.get("image_id")),
                      "boxes": classification_boxes},
            "table": classification_rows,
            "text": "",
        },
        "progression": {
            "images": {
                "prior": {"image_id": (stage3rec or {}).get("prior_image_id"),
                          "path": _local_image_path((stage3rec or {}).get("prior_image_id")),
                          "boxes": progression_prior_boxes},
                "current": {"image_id": stage2rec.get("image_id"),
                            "path": _local_image_path(stage2rec.get("image_id")),
                            "boxes": progression_current_boxes},
            },
            "table": interval_changes,
            "text": "",
        } if stage3rec is not None else None,
        "current_findings": current_findings,
        "interval_changes": interval_changes,
        "regional_states": regional_states,
        "findings": current_findings,
        "tables": {"classification": classification_rows, "progression": interval_changes},
        "coverage_map": coverage_map(stage2rec),
        "box_source": stage2rec.get("box_source"),
        "calibration_provenance": {
            "disease_thresholds": (thresholds or {}).get("_artifact"),
            "stage2_checkpoint_sha256": stage2rec.get("stage2_checkpoint_sha256"),
        },
    }
    return report


# ---- tier 5: realize (template, faithful default) ---------------------------
def realize_template(report: dict) -> str:
    # asserts first, then hedges, then abstains; stable order within by disease index
    order = {"assert": 0, "hedge": 1, "abstain": 2, "absent": 3}
    findings = report.get("current_findings") or report.get("findings") or []
    if not findings:
        return "No validated regional disease cell passed the reporting cutoff."
    findings = sorted(findings, key=lambda f: (order[f["status"]], C.CHEX_NAMES.index(f["disease"])))
    return " ".join(f["text"] for f in findings)


def realize_interval_template(report: dict) -> str:
    """Render only the prior-current disease-change table."""
    changes = report.get("interval_changes") or []
    changes = sorted(changes, key=lambda f: C.CHEX_NAMES.index(f["disease"]))
    return " ".join(f["text"] for f in changes)
