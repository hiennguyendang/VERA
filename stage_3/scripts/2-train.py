"""Train one of the two Stage-3 conditions reported in the paper."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import argparse
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

import config
import constants as C
from dataset import collate, make_dataset, move_batch
from eval import evaluate
from losses import class_weight_from_counts, flip_consistency_loss, progression_loss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("no_cross_attention", "full"), default="full",
                        help="paper comparison: zero or one temporal fusion block")
    parser.add_argument("--features-root", type=Path, default=config.DEFAULT_FEATURES_ROOT)
    parser.add_argument("--stage2-labels-dir", type=Path, default=config.DEFAULT_STAGE2_LABELS_DIR,
                        help="detector boxes/masks from Stage 2; no Stage-2 predictions are read")
    parser.add_argument("--stage3-labels-dir", type=Path, default=config.DEFAULT_STAGE3_LABELS_DIR)
    parser.add_argument("--pairs", type=Path, default=config.DEFAULT_PAIRS_PATH)
    parser.add_argument("--out", type=Path, default=config.DEFAULT_RUNS_DIR)
    parser.add_argument("--name", default=None, help="checkpoint directory name")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch", type=int, default=config.BATCH)
    parser.add_argument("--lr", type=float, default=config.LR)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--val-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true",
                        help="resume from this run directory's last.pt")
    return parser.parse_args()


def _make_flipped_batch(batch: dict) -> dict:
    """Reverse current/prior inputs and use the corresponding prior-region mask."""
    flipped = dict(batch)
    flipped["patch_curr"], flipped["patch_prior"] = batch["patch_prior"], batch["patch_curr"]
    flipped["box_curr"], flipped["box_prior"] = batch["box_prior"], batch["box_curr"]
    flipped["region_mask"] = batch["region_mask_flip"]
    return flipped


def _loader(dataset, batch_size: int, workers: int, *, shuffle: bool) -> DataLoader:
    options = {}
    if workers > 0:
        options = {"persistent_workers": True, "prefetch_factor": 2}
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=workers, collate_fn=collate,
                      drop_last=shuffle, **options)


def main() -> int:
    import model

    args = parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("[ERROR] CUDA was requested but PyTorch cannot access a CUDA device")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    fuse_blocks = 0 if args.variant == "no_cross_attention" else 1
    run_name = args.name or f"stage3_{args.variant}"
    run_dir = args.out / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    train_ds = make_dataset(
        args.features_root, args.stage2_labels_dir, args.stage3_labels_dir,
        args.pairs, "train", augment=config.AUGMENT_TIME_FLIP,
    )
    val_ds = make_dataset(
        args.features_root, args.stage2_labels_dir, args.stage3_labels_dir,
        args.pairs, "val",
    )
    if not len(train_ds):
        raise SystemExit(f"[ERROR] no training pairs; skipped={train_ds.skipped}")
    if not len(val_ds):
        raise SystemExit(f"[ERROR] no validation pairs; skipped={val_ds.skipped}")

    feat_dim = train_ds.feat_dim
    train_loader = _loader(train_ds, args.batch, args.workers, shuffle=True)
    val_loader = _loader(val_ds, args.batch, args.val_workers, shuffle=False)
    net = model.build_model(feat_dim, fuse_blocks).to(args.device)

    weights = None
    if config.USE_CLASS_WEIGHT:
        weights = class_weight_from_counts(train_ds.class_counts()).to(args.device)

    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr,
                                  weight_decay=config.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_score = -1.0
    start_epoch = 0
    if args.resume:
        checkpoint_path = run_dir / "last.pt"
        if checkpoint_path.is_file():
            checkpoint = torch.load(checkpoint_path, map_location=args.device)
            net.load_state_dict(checkpoint["model"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"])
            start_epoch = int(checkpoint["epoch"]) + 1
            best_score = float(checkpoint.get("best_val_change_f1", -1.0))
            print(f"[resume] next epoch {start_epoch + 1}; best val change-F1={best_score:.4f}")
        else:
            print("[resume] last.pt not found; starting from epoch 1")

    print(f"variant={args.variant} fusion_blocks={fuse_blocks} feat_dim={feat_dim} "
          f"train={len(train_ds):,} val={len(val_ds):,} "
          f"skipped_train={train_ds.skipped} skipped_val={val_ds.skipped}")
    print("inputs=frozen Stage-1 patches + current/prior detector boxes; "
          "Stage-2 logits/concepts are not used")
    print(f"objective=weighted CE + {config.DISTANCE_PENALTY_WEIGHT:g} ordinal + "
          f"{config.FLIP_CONSISTENCY_WEIGHT:g} temporal-swap KL; seed={args.seed}")

    for epoch in range(start_epoch, args.epochs):
        epoch_started = time.perf_counter()
        net.train()
        loss_total = 0.0
        valid_total = 0

        for batch in train_loader:
            batch = move_batch(batch, args.device)
            logits = net(batch)
            loss, n_valid = progression_loss(
                logits, batch["progression"], batch["region_mask"], weights,
                distance_penalty_weight=config.DISTANCE_PENALTY_WEIGHT,
            )
            if config.FLIP_CONSISTENCY_WEIGHT > 0:
                reversed_logits = net(_make_flipped_batch(batch))
                flip_loss, _ = flip_consistency_loss(
                    logits, reversed_logits, batch["region_mask"],
                    batch["region_mask_flip"],
                )
                loss = loss + config.FLIP_CONSISTENCY_WEIGHT * flip_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_total += float(loss.detach()) * max(n_valid, 1)
            valid_total += max(n_valid, 1)

        scheduler.step()
        metrics = evaluate(net, val_loader, args.device)
        score = float(metrics["change_f1_macro"])
        elapsed = (time.perf_counter() - epoch_started) / 60.0
        print(f"epoch {epoch + 1:02d}/{args.epochs} "
              f"loss={loss_total / max(valid_total, 1):.4f} "
              f"val_acc={metrics['acc']:.4f} "
              f"val_progression_F1={metrics['prog_f1_macro']:.4f} "
              f"val_change_F1={score:.4f} "
              f"time={elapsed:.2f} min", flush=True)

        improved = score > best_score
        if improved:
            best_score = score
        checkpoint = {
            "model": net.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "feat_dim": feat_dim,
            "fuse_blocks": fuse_blocks,
            "variant": args.variant,
            "seed": args.seed,
            "best_val_change_f1": best_score,
            "val_change_f1": score,
            "val_progression_f1": metrics["prog_f1_macro"],
            "val_accuracy": metrics["acc"],
        }
        torch.save(checkpoint, run_dir / "last.pt")
        if improved:
            torch.save(checkpoint, run_dir / "best.pt")

    print(f"[DONE] best val change-F1={best_score:.4f}; checkpoint={run_dir / 'best.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
