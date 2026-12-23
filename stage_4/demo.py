"""Self-contained M5 demo — no model needed. Builds a few synthetic Stage 2/Stage 3 rows (same schema as
stage_2/infer.py and stage_3/infer.py) and runs the assembler, so the tier-1..6 logic can be
exercised before real predictions exist.

    python stage_4/demo.py
"""

from __future__ import annotations

import json

from assemble import assemble_image, realize_interval_template, realize_template
from run import run
from verify import verify

stage2_rows = {
    "demo_prior": {
        "image_id": "demo_prior",
        "regions": {"left lower lung zone": {"disease": {"Atelectasis": 0.70}}},
    },
    "demo_with_prior": {
        "image_id": "demo_with_prior",
        "regions": {"left lower lung zone": {"disease": {"Atelectasis": 0.80}},
                    "right costophrenic angle": {"disease": {"Pleural Effusion": 0.55}}},
    },
    "demo_no_prior": {
        "image_id": "demo_no_prior",
        "regions": {"cardiac silhouette": {"disease": {"Cardiomegaly": 0.85}}},
    },
    "demo_normal": {
        "image_id": "demo_normal",
        "regions": {"left lung": {"disease": {"Atelectasis": 0.03}}},
    },
}
stage3_rows = {
    "demo_with_prior": {
        "image_id": "demo_with_prior", "prior_image_id": "demo_prior",
        "regions": {"left lower lung zone": {"Atelectasis": {"prog": "worsened", "prob": 0.7,
                                                             "probs": [0.2, 0.1, 0.7]}}},
    },
}


def main() -> int:
    for iid, stage2rec in stage2_rows.items():
        stage3rec = stage3_rows.get(iid)
        rep = assemble_image(stage2rec, stage3rec, prior_stage2rec=stage2_rows.get((stage3rec or {}).get("prior_image_id")))
        rep["text"] = realize_template(rep)
        rep["interval_text"] = realize_interval_template(rep)
        rep["verify"] = verify(rep, rep["text"])
        print(f"\n=== {iid}  (has_prior={rep['has_prior']}, regional_empty={rep['regional_empty']}) ===")
        print("REPORT:", rep["text"])
        if rep["interval_text"]:
            print("INTERVAL:", rep["interval_text"])
        for f in rep["findings"]:
            regions = ", ".join(r["region"] for r in f.get("regions", [])) or "no confident region"
            print(f"  - {f['disease']} [{f['status']} {f['confidence']}] @ {regions} "
                  f"<- provenance {json.dumps(f['provenance'])}")
        for row in rep.get("interval_changes", []):
            print(f"  * {row['disease']} {row['change']} [{row['confidence']}] "
                  f"lead={row['lead_region']}")
        print("VERIFY:", rep["verify"])

    print("\n--- corpus stats (template realizer) ---")
    _, stats = run(stage2_rows, stage3_rows, realize="template")
    print(stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
