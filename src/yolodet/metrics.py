"""Detection metrics: COCO-style average precision, written from scratch.

The procedure follows the COCO evaluation:

1. For each class and each IoU threshold t in 0.50, 0.55, ..., 0.95, sort that
   class's predictions by score (across all images).
2. Within an image, a prediction is a true positive if it overlaps a not-yet-
   matched ground-truth box of the same class with IoU >= t (the best such
   box is taken); otherwise it is a false positive.
3. Accumulate precision and recall, make precision monotonically decreasing
   (the "envelope") and average it at 101 recall points 0, 0.01, ..., 1.

mAP@0.5 is the mean over classes at t = 0.5; mAP@0.5:0.95 also averages over
the ten thresholds. Classes with no ground truth are left out of the mean.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from yolodet.postprocess import box_iou

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)
RECALL_POINTS = np.linspace(0.0, 1.0, 101)


@dataclass
class ImageEval:
    """Predictions and ground truth for one image (pixel xyxy boxes)."""

    pred_boxes: np.ndarray
    pred_scores: np.ndarray
    pred_classes: np.ndarray
    gt_boxes: np.ndarray
    gt_classes: np.ndarray


@dataclass
class EvalResult:
    map50: float
    map50_95: float
    map75: float
    precision: float  # at the score threshold that maximises mean F1
    recall: float
    best_conf: float
    per_class_ap50: dict[int, float] = field(default_factory=dict)
    per_class_ap: dict[int, float] = field(default_factory=dict)
    gt_counts: dict[int, int] = field(default_factory=dict)
    n_images: int = 0


def average_precision(recall: np.ndarray, precision: np.ndarray) -> float:
    """101-point interpolated AP from a precision/recall curve (COCO)."""
    if recall.size == 0:
        return 0.0
    # Precision envelope: best precision achievable at recall >= r.
    env = np.maximum.accumulate(precision[::-1])[::-1]
    idx = np.searchsorted(recall, RECALL_POINTS, side="left")
    q = np.where(idx < env.size, env[np.minimum(idx, env.size - 1)], 0.0)
    return float(q.mean())


def _match_image(
    boxes: np.ndarray, scores: np.ndarray, gts: np.ndarray, thresholds: np.ndarray
) -> np.ndarray:
    """True-positive flags (P x T) for one image and one class."""
    tp = np.zeros((len(boxes), len(thresholds)), dtype=bool)
    if len(boxes) == 0 or len(gts) == 0:
        return tp
    order = np.argsort(-scores, kind="stable")
    ious = box_iou(boxes[order], gts)
    for ti, t in enumerate(thresholds):
        taken = np.zeros(len(gts), dtype=bool)
        for pi in range(len(order)):
            cand = np.where(~taken & (ious[pi] >= t - 1e-9), ious[pi], -1.0)
            j = int(cand.argmax())
            if cand[j] >= 0:
                taken[j] = True
                tp[order[pi], ti] = True
    return tp


def evaluate(images: list[ImageEval], num_classes: int | None = None) -> EvalResult:
    """COCO-style mAP over a list of images."""
    if num_classes is None:
        seen = [im.gt_classes for im in images] + [im.pred_classes for im in images]
        flat = (
            np.concatenate([s for s in seen if s.size])
            if any(s.size for s in seen)
            else np.zeros(0)
        )
        num_classes = int(flat.max()) + 1 if flat.size else 0

    gt_counts = np.zeros(num_classes, dtype=np.int64)
    all_scores: list[list[np.ndarray]] = [[] for _ in range(num_classes)]
    all_tp: list[list[np.ndarray]] = [[] for _ in range(num_classes)]
    for im in images:
        for c in range(num_classes):
            gm = im.gt_classes == c
            pm = im.pred_classes == c
            gt_counts[c] += int(gm.sum())
            if not pm.any():
                continue
            tp = _match_image(
                im.pred_boxes[pm], im.pred_scores[pm], im.gt_boxes[gm], IOU_THRESHOLDS
            )
            all_scores[c].append(im.pred_scores[pm])
            all_tp[c].append(tp)

    ap = np.zeros((num_classes, len(IOU_THRESHOLDS)))
    curves: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for c in range(num_classes):
        if gt_counts[c] == 0 or not all_scores[c]:
            continue
        scores = np.concatenate(all_scores[c])
        tp = np.concatenate(all_tp[c])
        order = np.argsort(-scores, kind="stable")
        scores, tp = scores[order], tp[order]
        ctp = np.cumsum(tp, axis=0)
        cfp = np.cumsum(~tp, axis=0)
        recall = ctp / gt_counts[c]
        precision = ctp / np.maximum(ctp + cfp, 1e-12)
        for ti in range(len(IOU_THRESHOLDS)):
            ap[c, ti] = average_precision(recall[:, ti], precision[:, ti])
        curves[c] = (scores, precision[:, 0], recall[:, 0])

    present = np.where(gt_counts > 0)[0]
    p, r, best_conf = _best_f1(curves, present)
    return EvalResult(
        map50=float(ap[present, 0].mean()) if present.size else 0.0,
        map50_95=float(ap[present].mean()) if present.size else 0.0,
        map75=float(ap[present, 5].mean()) if present.size else 0.0,
        precision=p,
        recall=r,
        best_conf=best_conf,
        per_class_ap50={int(c): float(ap[c, 0]) for c in present},
        per_class_ap={int(c): float(ap[c].mean()) for c in present},
        gt_counts={int(c): int(gt_counts[c]) for c in present},
        n_images=len(images),
    )


def _best_f1(curves, present) -> tuple[float, float, float]:  # noqa: ANN001
    """Mean precision and recall at IoU 0.5 at the score that maximises mean F1."""
    if not present.size:
        return 0.0, 0.0, 0.0
    grid = np.linspace(0, 1, 1000)
    pr = np.zeros((len(present), grid.size))
    rc = np.zeros((len(present), grid.size))
    for k, c in enumerate(present):
        if c not in curves:
            continue
        scores, prec, rec = curves[c]
        # Precision/recall as a function of the score threshold (scores descending).
        idx = np.searchsorted(-scores, -grid, side="right") - 1
        ok = idx >= 0
        pr[k, ok] = prec[idx[ok]]
        pr[k, ~ok] = 1.0
        rc[k, ok] = rec[idx[ok]]
    f1 = 2 * pr * rc / np.maximum(pr + rc, 1e-12)
    best = int(f1.mean(0).argmax())
    return float(pr[:, best].mean()), float(rc[:, best].mean()), float(grid[best])
