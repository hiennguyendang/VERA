"""Frozen BioViL-T encoder and paper preprocessing for 197 x 512 image features."""

from __future__ import annotations

from pathlib import Path

import torch
import torchvision.transforms.functional as TF
from PIL import Image

import config


def load_encoder(device: str | torch.device = "cpu"):
    """Load the frozen BioViL-T image encoder."""
    try:
        from health_multimodal.image import get_biovil_t_image_encoder
    except ImportError:
        from health_multimodal.image.model.pretrained import get_biovil_t_image_encoder

    model = get_biovil_t_image_encoder().eval().to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def load_image(path: str | Path, res: int = config.INPUT_RES) -> torch.Tensor:
    """Resize the short side to 512, center-crop 448, and expand grayscale to RGB."""
    image = Image.open(path).convert("L")
    resized_short_side = round(res * 512 / 448)
    image = TF.resize(image, [resized_short_side], antialias=True)
    image = TF.center_crop(image, [res, res])
    tensor = TF.to_tensor(image)
    return tensor.expand(3, -1, -1).contiguous()


def _pick_features(output) -> tuple[torch.Tensor, torch.Tensor]:
    global_embedding = getattr(output, "img_embedding", None)
    patch_embeddings = getattr(output, "patch_embeddings", None)
    if global_embedding is None or patch_embeddings is None:
        raise RuntimeError(
            "BioViL-T output must contain img_embedding and patch_embeddings; "
            "check the installed health_multimodal version."
        )
    return global_embedding, patch_embeddings


@torch.no_grad()
def encode_batch(model, batch: torch.Tensor, device: str | torch.device) -> torch.Tensor:
    """Convert [B,3,448,448] images to [B,197,512] float16 CPU features."""
    output = model(batch.to(device, non_blocking=True))
    global_embedding, patch_embeddings = _pick_features(output)
    if patch_embeddings.ndim != 4:
        raise RuntimeError(
            f"expected patch embeddings [B,C,H,W], got {tuple(patch_embeddings.shape)}"
        )
    grid = patch_embeddings.flatten(2).transpose(1, 2)
    features = torch.cat((global_embedding.unsqueeze(1), grid), dim=1)
    if features.shape[1:] != (config.GRID_TOKENS + 1, config.FEAT_DIM):
        raise RuntimeError(f"expected [B,197,512] features, got {tuple(features.shape)}")
    return features.to(torch.float16).cpu()


def detect_feat_dim(model, device: str | torch.device) -> int:
    dummy = torch.zeros(1, 3, config.INPUT_RES, config.INPUT_RES)
    return int(encode_batch(model, dummy, device).shape[-1])
