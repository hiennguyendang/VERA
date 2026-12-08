"""Shared image/box geometry for the paper's short-side resize and center crop."""

from __future__ import annotations


def resized_shape(width: int, height: int, short_side: int = 512) -> tuple[int, int]:
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image size: {width}x{height}")
    if width <= height:
        return short_side, int(short_side * height / width)
    return int(short_side * width / height), short_side


def crop_offsets(width: int, height: int, crop_size: int = 448) -> tuple[int, int]:
    left = int(round((width - crop_size) / 2.0)) if width > crop_size else 0
    top = int(round((height - crop_size) / 2.0)) if height > crop_size else 0
    return left, top


def transform_box_to_crop(
    box: tuple[float, float, float, float],
    annotation_size: tuple[int, int],
    image_size: tuple[int, int],
    short_side: int = 512,
    crop_size: int = 448,
) -> tuple[float, float, float, float]:
    """Map an annotation-frame XYXY box to the resize-short-side/crop output frame."""
    ann_w, ann_h = annotation_size
    img_w, img_h = image_size
    resized_w, resized_h = resized_shape(img_w, img_h, short_side)
    left, top = crop_offsets(resized_w, resized_h, crop_size)
    sx = resized_w / ann_w
    sy = resized_h / ann_h
    x1, y1, x2, y2 = box
    return (
        max(0.0, min(float(crop_size), x1 * sx - left)),
        max(0.0, min(float(crop_size), y1 * sy - top)),
        max(0.0, min(float(crop_size), x2 * sx - left)),
        max(0.0, min(float(crop_size), y2 * sy - top)),
    )


def rescale_box_to_image(
    box: tuple[float, float, float, float],
    annotation_size: tuple[int, int],
    image_size: tuple[int, int],
) -> tuple[float, float, float, float]:
    """Map source annotation coordinates onto the corresponding decoded image."""
    ann_w, ann_h = annotation_size
    img_w, img_h = image_size
    sx, sy = img_w / ann_w, img_h / ann_h
    x1, y1, x2, y2 = box
    return x1 * sx, y1 * sy, x2 * sx, y2 * sy
