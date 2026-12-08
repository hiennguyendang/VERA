"""Atomic local writes for the resumable frozen-feature cache."""

from __future__ import annotations

from pathlib import Path

import torch


def local_done_ids(out_dir: Path) -> set[str]:
    out_dir = Path(out_dir)
    if not out_dir.exists():
        return set()
    return {path.stem for path in out_dir.glob("*.pt")}


def save_feature(out_dir: Path, image_id: str, feature: torch.Tensor) -> Path:
    """Save one [197,C] feature tensor atomically so an interrupted run can resume."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{image_id}.pt"
    temporary = out_dir / f"{image_id}.pt.tmp"
    tensor = feature.detach().to(torch.float16).clone().contiguous()
    torch.save(tensor, temporary)
    temporary.replace(target)
    return target
