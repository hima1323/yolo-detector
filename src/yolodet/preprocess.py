"""Image preparation: letterbox resize and tensor conversion.

YOLO models are trained on square inputs. Rather than stretch the image, we
scale it so the longer side fits, then pad the rest with grey (114), exactly
as Ultralytics does. Keeping the scale and padding lets us map boxes back to
the original image afterwards.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class Letterbox:
    """How an image was resized and padded, so boxes can be mapped back."""

    ratio: float  # scale factor applied to the original image
    pad: tuple[float, float]  # (left, top) padding in pixels, possibly fractional
    original_shape: tuple[int, int]  # (height, width) of the original image
    new_shape: tuple[int, int]  # (height, width) of the network input


def to_rgb_array(image: Image.Image | np.ndarray) -> np.ndarray:
    """Return an ``H x W x 3`` uint8 RGB array from a PIL image or array."""
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"))
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError(f"expected an H x W x 3 image, got shape {arr.shape}")
    arr = arr[..., :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def _resize(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Bilinear resize to ``size`` = (width, height).

    Uses OpenCV when installed, because that is what Ultralytics uses and it
    gives identical inputs (and so identical boxes). Pillow is the fallback;
    its bilinear filter antialiases when shrinking, so scores can differ in
    the third decimal place.
    """
    try:
        import cv2
    except ImportError:  # pragma: no cover - exercised only without OpenCV
        return np.asarray(Image.fromarray(image).resize(size, Image.Resampling.BILINEAR))
    return cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)


def letterbox(
    image: np.ndarray,
    new_shape: int | tuple[int, int] = 640,
    color: int = 114,
) -> tuple[np.ndarray, Letterbox]:
    """Resize ``image`` to fit ``new_shape`` keeping aspect ratio, then pad.

    Matches Ultralytics' ``LetterBox(auto=False, center=True)``: the padding is
    split evenly between both sides, with the odd pixel going to the bottom or
    right.
    """
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)
    h, w = image.shape[:2]
    if h == 0 or w == 0:
        raise ValueError("image is empty")
    r = min(new_shape[0] / h, new_shape[1] / w)
    new_unpad = (round(w * r), round(h * r))  # (width, height)
    dw = (new_shape[1] - new_unpad[0]) / 2
    dh = (new_shape[0] - new_unpad[1]) / 2

    resized = _resize(image, new_unpad) if (w, h) != new_unpad else image

    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    out = np.full((new_shape[0], new_shape[1], 3), color, dtype=np.uint8)
    out[top : top + new_unpad[1], left : left + new_unpad[0]] = resized
    # Sanity: the paste must fill exactly the space left by the padding.
    assert top + new_unpad[1] + bottom == new_shape[0]
    assert left + new_unpad[0] + right == new_shape[1]
    return out, Letterbox(r, (left, top), (h, w), new_shape)


def to_tensor(image: np.ndarray) -> np.ndarray:
    """HWC uint8 RGB to NCHW float32 in [0, 1]."""
    x = image.astype(np.float32) / 255.0
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])
