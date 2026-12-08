"""Resolve image IDs against the official MIMIC-CXR-JPG directory layout."""

from pathlib import Path

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


def parse_image_id(image_id: str) -> tuple[str, str, str]:
    parts = image_id.split("_", 3)
    if len(parts) != 4:
        raise ValueError(f"Invalid MIMIC image_id: {image_id}")
    return parts[1], parts[2], parts[3]


def resolve_image(root: Path, image_id: str) -> Path | None:
    patient, study, dicom = parse_image_id(image_id)
    candidates = [
        root / patient[:3] / patient / study / f"{dicom}{suffix}"
        for suffix in IMAGE_SUFFIXES
    ]
    candidates += [root / patient[:3] / patient / f"{image_id}{suffix}" for suffix in IMAGE_SUFFIXES]
    return next((path for path in candidates if path.is_file()), None)
