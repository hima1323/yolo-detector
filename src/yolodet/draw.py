"""Drawing boxes and labels with Pillow."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from yolodet.detector import Detections
from yolodet.preprocess import to_rgb_array

# 20 distinct, saturated colours (a mix of Tableau 20 and Okabe-Ito hues),
# assigned by class id so a class keeps its colour across images.
PALETTE: tuple[str, ...] = (
    "#2563EB",
    "#E8590C",
    "#0CA678",
    "#D6336C",
    "#7048E8",
    "#F59F00",
    "#1098AD",
    "#C2255C",
    "#5C940D",
    "#AE3EC9",
    "#E03131",
    "#3B5BDB",
    "#099268",
    "#F76707",
    "#6741D9",
    "#0B7285",
    "#A61E4D",
    "#2B8A3E",
    "#862E9C",
    "#E67700",
)


def class_colour(class_id: int) -> str:
    return PALETTE[int(class_id) % len(PALETTE)]


def _hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def text_colour_for(bg_hex: str) -> tuple[int, int, int]:
    """Black or white, whichever has the higher WCAG contrast on ``bg_hex``."""

    def lin(c: float) -> float:
        c /= 255
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (lin(v) for v in _hex_to_rgb(bg_hex))
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    contrast_white = 1.05 / (lum + 0.05)
    contrast_black = (lum + 0.05) / 0.05
    return (255, 255, 255) if contrast_white >= contrast_black else (0, 0, 0)


@lru_cache(maxsize=16)
def _font(size: int) -> ImageFont.ImageFont:
    for name in ("DejaVuSans-Bold.ttf", "Arial Bold.ttf", "arialbd.ttf", "LiberationSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def draw_detections(
    image: Image.Image | np.ndarray,
    dets: Detections,
    show_labels: bool = True,
    show_conf: bool = True,
    line_width: int | None = None,
    highlight: set[int] | None = None,
) -> Image.Image:
    """Return a copy of ``image`` with boxes drawn.

    Line width and font size scale with the image so labels stay legible on
    both thumbnails and 4K photos. ``highlight`` dims every class not in it.
    """
    canvas = Image.fromarray(to_rgb_array(image)).copy()
    w, h = canvas.size
    lw = line_width or max(2, round((w + h) / 2 * 0.003))
    font = _font(max(11, round(lw * 5.5)))

    draw = ImageDraw.Draw(canvas)
    # Draw low-confidence boxes first so confident ones end up on top.
    order = np.argsort(dets.scores) if len(dets) else []
    labels: list[tuple[float, float, str, str]] = []
    for i in order:
        x1, y1, x2, y2 = (float(v) for v in dets.boxes[i])
        cid = int(dets.class_ids[i])
        colour = class_colour(cid)
        faded = highlight is not None and cid not in highlight
        outline = "#9AA5B1" if faded else colour
        draw.rectangle([x1, y1, x2, y2], outline=outline, width=lw)
        if show_labels and not faded:
            text = dets.names[cid]
            if show_conf:
                text += f" {float(dets.scores[i]):.2f}"
            labels.append((x1, y1, text, colour))
    # Labels go on after every box, so no outline is drawn across a label.
    for x1, y1, text, colour in labels:
        tb = draw.textbbox((0, 0), text, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        pad = max(2, lw)
        label_h = th + 2 * pad
        # Put the label above the box if there is room, otherwise inside it.
        ly = y1 - label_h if y1 - label_h >= 0 else y1
        lx = min(max(0.0, x1), max(0.0, w - tw - 2 * pad))
        draw.rectangle([lx, ly, lx + tw + 2 * pad, ly + label_h], fill=colour)
        draw.text((lx + pad, ly + pad - tb[1]), text, fill=text_colour_for(colour), font=font)
    return canvas
