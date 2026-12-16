"""A small multi-object tracker for video, in the spirit of SORT and ByteTrack.

Each track keeps its last box and a velocity estimate. On every frame:

1. Predict where each track should be (last box + velocity).
2. Match high-confidence detections to predicted boxes by IoU (greedy,
   highest IoU first, same class only).
3. Give unmatched tracks a second chance with the low-confidence detections
   (the ByteTrack idea: a partly hidden person often scores low).
4. Start new tracks from unmatched high-confidence detections; drop tracks
   that have been missing for more than ``max_age`` frames.

There is no Kalman filter or appearance model, so identities can swap when
objects of the same class cross. That trade-off keeps the code short and
fast enough for a CPU demo; see the README for when to use ByteTrack proper.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from yolodet.detector import Detections
from yolodet.postprocess import box_iou


@dataclass
class Track:
    track_id: int
    box: np.ndarray  # xyxy
    class_id: int
    score: float
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(4, np.float32))
    hits: int = 1
    age: int = 0  # frames since last matched
    history: list[tuple[float, float]] = field(default_factory=list)

    @property
    def centre(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return float((x1 + x2) / 2), float((y1 + y2) / 2)

    def predicted(self) -> np.ndarray:
        return self.box + self.velocity * (self.age + 1)


def _greedy_match(iou: np.ndarray, threshold: float) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    if iou.size == 0:
        return pairs
    iou = iou.copy()
    while True:
        i, j = np.unravel_index(int(iou.argmax()), iou.shape)
        if iou[i, j] < threshold:
            break
        pairs.append((int(i), int(j)))
        iou[i, :] = -1
        iou[:, j] = -1
    return pairs


class IoUTracker:
    def __init__(
        self,
        high_conf: float = 0.45,
        low_conf: float = 0.15,
        match_iou: float = 0.3,
        max_age: int = 15,
        min_hits: int = 2,
        smoothing: float = 0.6,
    ):
        self.high_conf = high_conf
        self.low_conf = low_conf
        self.match_iou = match_iou
        self.max_age = max_age
        self.min_hits = min_hits
        self.smoothing = smoothing
        self.tracks: list[Track] = []
        self._next_id = 1
        self.seen_ids: dict[int, int] = {}  # confirmed track id -> class id

    def _associate(self, tracks: list[Track], boxes, classes) -> list[tuple[int, int]]:  # noqa: ANN001
        if not tracks or len(boxes) == 0:
            return []
        pred = np.stack([t.predicted() for t in tracks])
        iou = box_iou(pred, boxes)
        same = np.asarray([t.class_id for t in tracks])[:, None] == classes[None, :]
        iou = np.where(same, iou, 0.0)
        return _greedy_match(iou, self.match_iou)

    def _update_track(self, t: Track, box: np.ndarray, score: float) -> None:
        steps = t.age + 1
        v = (box - t.box) / steps
        t.velocity = self.smoothing * t.velocity + (1 - self.smoothing) * v
        t.box = box.astype(np.float32)
        t.score = score
        t.hits += 1
        t.age = 0

    def update(self, dets: Detections) -> list[Track]:
        """Feed one frame's detections; returns the confirmed tracks seen this frame."""
        boxes, scores, classes = dets.boxes, dets.scores, dets.class_ids
        high = scores >= self.high_conf
        low = (scores >= self.low_conf) & ~high
        hi_idx, lo_idx = np.where(high)[0], np.where(low)[0]

        matched_tracks: set[int] = set()
        used_hi: set[int] = set()
        for ti, dj in self._associate(self.tracks, boxes[hi_idx], classes[hi_idx]):
            d = hi_idx[dj]
            self._update_track(self.tracks[ti], boxes[d], float(scores[d]))
            matched_tracks.add(ti)
            used_hi.add(int(d))

        rest = [i for i in range(len(self.tracks)) if i not in matched_tracks]
        rest_tracks = [self.tracks[i] for i in rest]
        for ti, dj in self._associate(rest_tracks, boxes[lo_idx], classes[lo_idx]):
            d = lo_idx[dj]
            self._update_track(rest_tracks[ti], boxes[d], float(scores[d]))
            matched_tracks.add(rest[ti])

        for i, t in enumerate(self.tracks):
            if i not in matched_tracks:
                t.age += 1
        for d in hi_idx:
            if int(d) not in used_hi:
                self.tracks.append(
                    Track(
                        self._next_id,
                        boxes[d].astype(np.float32),
                        int(classes[d]),
                        float(scores[d]),
                    )
                )
                self._next_id += 1
        self.tracks = [t for t in self.tracks if t.age <= self.max_age]

        active = []
        for t in self.tracks:
            if t.age == 0:
                t.history.append(t.centre)
                t.history[:] = t.history[-30:]
                if t.hits >= self.min_hits:
                    self.seen_ids.setdefault(t.track_id, t.class_id)
                    active.append(t)
        return active

    def unique_counts(self, names: tuple[str, ...]) -> dict[str, int]:
        """How many distinct confirmed objects of each class have been seen."""
        out: dict[str, int] = {}
        for cid in self.seen_ids.values():
            out[names[cid]] = out.get(names[cid], 0) + 1
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))


@dataclass
class LineCounter:
    """Counts tracks whose centre crosses a line, in each direction.

    The line runs from ``p1`` to ``p2`` in relative coordinates (0 to 1), so it
    survives resizing. A crossing counts as *forward* when the centre moves
    along the line's normal ``(dy, -dx)`` (in image coordinates, y pointing
    down). Use :meth:`vertical` or :meth:`horizontal` to get the obvious
    directions: left to right, and top to bottom.

    Each track is counted at most once, so jitter on the line cannot inflate
    the count. A centre that lands exactly on the line keeps the side it came
    from, so that frame does not hide the crossing.
    """

    p1: tuple[float, float]
    p2: tuple[float, float]
    forward: int = 0
    backward: int = 0
    _side: dict[int, float] = field(default_factory=dict)
    _counted: set[int] = field(default_factory=set)

    @classmethod
    def vertical(cls, x: float) -> LineCounter:
        """A vertical line at relative ``x``; forward is left to right."""
        return cls((x, 0.0), (x, 1.0))

    @classmethod
    def horizontal(cls, y: float) -> LineCounter:
        """A horizontal line at relative ``y``; forward is top to bottom."""
        return cls((1.0, y), (0.0, y))

    @property
    def is_vertical(self) -> bool:
        return abs(self.p1[0] - self.p2[0]) < abs(self.p1[1] - self.p2[1])

    @property
    def direction_names(self) -> tuple[str, str]:
        """Plain names for the forward and backward directions."""
        dx, dy = self.p2[0] - self.p1[0], self.p2[1] - self.p1[1]
        nx, ny = dy, -dx
        if abs(nx) >= abs(ny):
            return (
                ("Left to right", "Right to left") if nx > 0 else ("Right to left", "Left to right")
            )
        return ("Downwards", "Upwards") if ny > 0 else ("Upwards", "Downwards")

    @property
    def arrows(self) -> tuple[str, str]:
        """Arrow glyphs for the forward and backward directions."""
        table = {"Left to right": "→", "Right to left": "←", "Downwards": "↓", "Upwards": "↑"}
        fwd, back = self.direction_names
        return table[fwd], table[back]

    def _which_side(self, x: float, y: float, w: int, h: int) -> float:
        ax, ay = self.p1[0] * w, self.p1[1] * h
        bx, by = self.p2[0] * w, self.p2[1] * h
        return (by - ay) * (x - ax) - (bx - ax) * (y - ay)

    def update(self, tracks: list[Track], width: int, height: int) -> None:
        for t in tracks:
            s = self._which_side(*t.centre, width, height)
            if s == 0:  # on the line: keep the side it came from
                continue
            prev = self._side.get(t.track_id)
            self._side[t.track_id] = s
            if prev is None or t.track_id in self._counted:
                continue
            if (prev < 0) != (s < 0):
                self._counted.add(t.track_id)
                if s > 0:
                    self.forward += 1
                else:
                    self.backward += 1
