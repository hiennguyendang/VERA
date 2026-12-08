"""Run a trained Stage 3 model -> per-(image, prior) progression readout for M5 (the change-ledger).

One JSON line per current image that has a prior:
  image_id, prior_image_id,
  regions: { region: { disease: {prog: "worsened"|"improved"|"stable", prob: p, probs:[s,i,w]} } }
By default only CHANGE cells (argmax != stable) are emitted (the rest are "stable" by readout);
pass --include-stable to dump every present (region, disease) cell.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "src"))  # Stage-3 source

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import config
import constants as C
from dataset import collate, move_batch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 3 inference -> per-image progression JSON")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--features-root", type=Path, default=config.DEFAULT_FEATURES_ROOT)
    p.add_argument("--stage2-labels-dir", type=Path, default=config.DEFAULT_STAGE2_LABELS_DIR,
                   help="Stage-2 detector boxes/masks only; Stage-2 predictions are not inputs")
    p.add_argument("--stage3-labels-dir", type=Path, default=config.DEFAULT_STAGE3_LABELS_DIR)
    p.add_argument("--pairs", type=Path, default=config.DEFAULT_PAIRS_PATH)
    p.add_argument("--split", default="test")
    p.add_argument("--out", type=Path, default=config.WORK_ROOT / "stage3_predictions.jsonl")
    p.add_argument("--include-stable", action="store_true")
    p.add_argument("--image-id", action="append", default=None,
                   help="restrict inference to one or more current image IDs (repeatable; useful for a demo)")
    p.add_argument("--image-id-file", type=Path, default=None,
                   help="newline-delimited current image IDs; combines with repeated --image-id")
    p.add_argument("--batch", type=int, default=config.BATCH)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


@torch.no_grad()
def main() -> int:
    from eval import build_from_ckpt, dataset_from_ckpt
    args = parse_args()
    ck = torch.load(args.ckpt, map_location=args.device)
    m = build_from_ckpt(ck, args.device).eval()

    ds = dataset_from_ckpt(ck, args.stage2_labels_dir, args.stage3_labels_dir, args.pairs, args.split,
                           features_root=args.features_root)
    wanted = set(args.image_id or [])
    if args.image_id_file is not None:
        wanted.update(x.strip() for x in args.image_id_file.read_text(encoding="utf-8").splitlines()
                      if x.strip())
    if wanted:
        rows_by_id = {row[1]: row for row in ds.rows if row[1] in wanted}
        ds.rows = [rows_by_id[iid] for iid in wanted if iid in rows_by_id]
        if not ds.rows:
            raise SystemExit("[ERROR] no requested image IDs matched the requested split/cache")
    else:
        # The source manifest can repeat an image ID; the M5 JSON contract is
        # keyed by image_id, so emit one deterministic (last) row per image.
        rows_by_id = {row[1]: row for row in ds.rows}
        ds.rows = list(rows_by_id.values())
    loader_kwargs = {"batch_size": args.batch, "collate_fn": collate, "num_workers": args.workers}
    if args.workers > 0:
        loader_kwargs.update({"persistent_workers": True, "prefetch_factor": 2})
    loader = DataLoader(ds, **loader_kwargs)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for b in loader:
            logits = m(move_batch(b, args.device))                                    # [B,29,14,3]
            probs = F.softmax(logits, dim=-1).cpu()
            pred = probs.argmax(-1)
            mask = b["region_mask"]
            for j in range(len(b["image_id"])):
                rec = {
                    "image_id": b["image_id"][j],
                    "prior_image_id": b["prior_image_id"][j],
                    "regions": {},
                    "diseases": {},
                    "aggregation": "logsumexp_region_logits",
                }
                valid_regions = torch.nonzero(mask[j] >= 0.5, as_tuple=False).flatten()
                if valid_regions.numel() == 0:
                    continue
                for d in range(C.NUM_CHEX):
                    disease_logits = logits[j, valid_regions, d, :].detach().cpu()
                    pooled_logits = torch.logsumexp(disease_logits, dim=0)
                    pooled_probs = F.softmax(pooled_logits, dim=-1)
                    cls = int(pooled_probs.argmax())
                    lead_region = None
                    if cls != 0:
                        lead_local = int(disease_logits[:, cls].argmax())
                        lead_region = C.REGION_NAMES[int(valid_regions[lead_local])]
                    rec["diseases"][C.CHEX_NAMES[d]] = {
                        "change": C.PROG_NAMES[cls],
                        "confidence": round(float(pooled_probs[cls]), 4),
                        "probs": [round(float(x), 4) for x in pooled_probs],
                        "lead_region": lead_region,
                    }
                for r in range(C.NUM_REGIONS):
                    if mask[j, r] < 0.5:
                        continue
                    cells = {}
                    for d in range(C.NUM_CHEX):
                        cls = int(pred[j, r, d])
                        if cls == 0 and not args.include_stable:
                            continue
                        pv = probs[j, r, d]
                        cells[C.CHEX_NAMES[d]] = {"prog": C.PROG_NAMES[cls],
                                                  "prob": round(float(pv[cls]), 3),
                                                  "probs": [round(float(x), 3) for x in pv]}
                    if cells:
                        rec["regions"][C.REGION_NAMES[r]] = cells
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                written += 1
    print(f"[DONE] {written:,} progression readouts -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
