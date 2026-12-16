"""Reading datasets in the YOLO text format (e.g. COCO128, COCO val2017).

Layout: ``images/<split>/xxx.jpg`` with ``labels/<split>/xxx.txt``, one line
per object: ``class cx cy w h`` normalised to [0, 1].
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class Sample:
    image_path: Path
    boxes: np.ndarray  # (N, 4) xyxy pixels
    classes: np.ndarray  # (N,) int


def label_path_for(image_path: Path) -> Path:
    """``.../images/x/a.jpg`` -> ``.../labels/x/a.txt`` (YOLO convention)."""
    parts = list(image_path.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            break
    return Path(*parts).with_suffix(".txt")


def read_labels(path: Path, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    if not path.is_file():
        return np.zeros((0, 4), np.float32), np.zeros(0, np.int64)
    rows = [ln.split() for ln in path.read_text().splitlines() if ln.strip()]
    rows = [r for r in rows if len(r) == 5]  # skip segment-format lines
    if not rows:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.int64)
    arr = np.asarray(rows, dtype=np.float64)
    cls = arr[:, 0].astype(np.int64)
    cx, cy, w, h = arr[:, 1] * width, arr[:, 2] * height, arr[:, 3] * width, arr[:, 4] * height
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1).astype(np.float32)
    return boxes, cls


def iter_dataset(images_dir: str | Path, limit: int | None = None) -> Iterator[Sample]:
    from PIL import Image

    files = sorted(p for p in Path(images_dir).rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if limit:
        files = files[:limit]
    for f in files:
        with Image.open(f) as im:
            w, h = im.size
        boxes, cls = read_labels(label_path_for(f), w, h)
        yield Sample(f, boxes, cls)
