"""Detect and track objects through a video file."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from yolodet.detector import OnnxDetector
from yolodet.draw import _font, class_colour, draw_detections, text_colour_for
from yolodet.tracking import IoUTracker, LineCounter, Track


@dataclass
class VideoSummary:
    frames: int
    fps: float
    width: int
    height: int
    unique_counts: dict[str, int]
    per_frame: list[dict[str, int]] = field(default_factory=list)
    line_forward: int | None = None
    line_backward: int | None = None
    line_directions: tuple[str, str] | None = None
    mean_ms: float = 0.0
    output: Path | None = None


def _draw_tracks(img: Image.Image, tracks: list[Track], names: tuple[str, ...]) -> Image.Image:
    draw = ImageDraw.Draw(img)
    w, h = img.size
    lw = max(2, round((w + h) / 2 * 0.003))
    font = _font(max(11, round(lw * 5.5)))
    for t in tracks:
        colour = class_colour(t.class_id)
        x1, y1, x2, y2 = (float(v) for v in t.box)
        draw.rectangle([x1, y1, x2, y2], outline=colour, width=lw)
        if len(t.history) > 1:
            draw.line(t.history, fill=colour, width=max(1, lw - 1))
        text = f"#{t.track_id} {names[t.class_id]}"
        tb = draw.textbbox((0, 0), text, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        pad = max(2, lw)
        ly = y1 - th - 2 * pad if y1 - th - 2 * pad >= 0 else y1
        draw.rectangle([x1, ly, x1 + tw + 2 * pad, ly + th + 2 * pad], fill=colour)
        draw.text((x1 + pad, ly + pad - tb[1]), text, fill=text_colour_for(colour), font=font)
    return img


def process_video(
    src: str | Path,
    dst: str | Path,
    detector: OnnxDetector,
    conf: float = 0.25,
    iou: float = 0.45,
    classes: list[int] | None = None,
    track: bool = True,
    line: LineCounter | tuple[tuple[float, float], tuple[float, float]] | None = None,
    max_frames: int | None = None,
    stride: int = 1,
    progress: Callable[[int, int], None] | None = None,
) -> VideoSummary:
    """Annotate ``src`` into ``dst`` (WebM/VP8, which browsers play natively).

    ``stride`` > 1 processes every n-th frame, which keeps long clips quick on
    a CPU; the output frame rate is reduced to match.
    """
    import cv2

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError(f"cannot open video: {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # Keep output frames reasonable for the browser.
    scale = min(1.0, 960 / max(width, height))
    out_w, out_h = int(width * scale) // 2 * 2, int(height * scale) // 2 * 2
    out_fps = max(1.0, fps / stride)
    writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"VP80"), out_fps, (out_w, out_h))

    tracker = IoUTracker(high_conf=max(conf, 0.35), low_conf=min(conf, 0.15)) if track else None
    counter = None
    if line is not None and track:
        # Always start from zero, even if a used counter is passed in.
        p1, p2 = (line.p1, line.p2) if isinstance(line, LineCounter) else line
        counter = LineCounter(p1, p2)
    per_frame: list[dict[str, int]] = []
    times: list[float] = []
    n_read = n_done = 0
    limit = max_frames or (total if total else None)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            n_read += 1
            if (n_read - 1) % stride:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if scale < 1.0:
                rgb = cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_AREA)
            low = min(conf, 0.15) if track else conf
            dets = detector.predict(rgb, conf=low, iou=iou, classes=classes)
            times.append(dets.timings_ms["total"])
            if tracker is not None:
                active = tracker.update(dets)
                img = _draw_tracks(Image.fromarray(rgb), active, detector.names)
                if counter is not None:
                    counter.update(active, out_w, out_h)
                    _draw_line(img, counter)
                frame_counts: dict[str, int] = {}
                for t in active:
                    n = detector.names[t.class_id]
                    frame_counts[n] = frame_counts.get(n, 0) + 1
            else:
                shown = dets.filter(dets.scores >= conf)
                img = draw_detections(rgb, shown)
                frame_counts = shown.counts()
            per_frame.append(frame_counts)
            writer.write(cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR))
            n_done += 1
            if progress:
                progress(n_read, total or n_read)
            if limit and n_read >= limit:
                break
    finally:
        cap.release()
        writer.release()

    if tracker is not None:
        unique = tracker.unique_counts(detector.names)
    else:
        unique = {}
        for fc in per_frame:
            for k, v in fc.items():
                unique[k] = max(unique.get(k, 0), v)
    return VideoSummary(
        frames=n_done,
        fps=out_fps,
        width=out_w,
        height=out_h,
        unique_counts=unique,
        per_frame=per_frame,
        line_forward=counter.forward if counter else None,
        line_backward=counter.backward if counter else None,
        line_directions=counter.direction_names if counter else None,
        mean_ms=float(np.mean(times)) if times else 0.0,
        output=Path(dst),
    )


_ARROW_DIRS = {"→": (1, 0), "←": (-1, 0), "↓": (0, 1), "↑": (0, -1)}


def _arrow(
    draw: ImageDraw.ImageDraw, x: float, y: float, size: float, glyph: str, fill: str
) -> None:
    """A filled triangle in the box (x, y, x + size, y + size), pointing like ``glyph``.

    Drawn as a shape so it does not depend on the font having arrow glyphs.
    """
    dx, dy = _ARROW_DIRS[glyph]
    cx, cy, r = x + size / 2, y + size / 2, size / 2
    if dx:
        pts = [(cx + dx * r, cy), (cx - dx * r, cy - r), (cx - dx * r, cy + r)]
    else:
        pts = [(cx, cy + dy * r), (cx - r, cy - dy * r), (cx + r, cy - dy * r)]
    draw.polygon(pts, fill=fill)


def _draw_line(img: Image.Image, counter: LineCounter) -> None:
    w, h = img.size
    draw = ImageDraw.Draw(img)
    a = (counter.p1[0] * w, counter.p1[1] * h)
    b = (counter.p2[0] * w, counter.p2[1] * h)
    lw = max(2, round((w + h) / 2 * 0.004))
    colour = "#FFD43B"
    draw.line([a, b], fill=colour, width=lw)
    font = _font(max(12, lw * 5))
    nums = [str(counter.forward), str(counter.backward)]
    boxes = [draw.textbbox((0, 0), n, font=font) for n in nums]
    th = max(bb[3] - bb[1] for bb in boxes)
    size, gap, pad = th, max(4, th // 3), 6
    widths = [size + gap + (bb[2] - bb[0]) for bb in boxes]
    total_w = sum(widths) + 2 * gap + 2 * pad
    total_h = th + 10
    x = min(max(0.0, a[0] - total_w / 2), w - total_w)
    y = max(0.0, min(a[1], b[1]) - total_h - 4)
    draw.rectangle([x, y, x + total_w, y + total_h], fill="#111827")
    cx = x + pad
    for glyph, num, bb, width in zip(counter.arrows, nums, boxes, widths, strict=True):
        _arrow(draw, cx, y + 5, size, glyph, colour)
        draw.text((cx + size + gap, y + 5 - bb[1]), num, fill=colour, font=font)
        cx += width + 2 * gap


def make_demo_clip(
    image_path: str | Path, dst: str | Path, frames: int = 48, fps: int = 12
) -> Path:
    """A synthetic clip that pans and zooms across a still photo.

    Used for the demo and tests, so the repository needs no third-party video.
    """
    import cv2

    img = np.asarray(Image.open(image_path).convert("RGB"))
    h, w = img.shape[:2]
    out_w, out_h = 640, 480
    writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"VP80"), fps, (out_w, out_h))
    for i in range(frames):
        t = i / max(1, frames - 1)
        zoom = 1.0 - 0.25 * t
        cw, ch = int(w * zoom), int(w * zoom * out_h / out_w)
        ch = min(ch, h)
        x0 = int((w - cw) * t)
        y0 = int((h - ch) * 0.5)
        crop = img[y0 : y0 + ch, x0 : x0 + cw]
        frame = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_AREA)
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()
    return Path(dst)
