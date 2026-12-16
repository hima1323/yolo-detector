"""Turning raw network output into boxes.

Two output layouts are supported:

* **Raw** (YOLOv8, YOLO11): ``(1, 4 + C, N)``. Each of the N anchor points
  predicts a box centre, width and height plus one score per class. Many
  anchors fire on the same object, so non-maximum suppression (NMS) is needed.
* **End-to-end** (YOLO26, YOLOv10): ``(1, K, 6)`` rows of
  ``x1, y1, x2, y2, score, class``. The model was trained with one-to-one
  matching, so it already outputs one box per object and NMS is not needed.
"""

from __future__ import annotations

import numpy as np

from yolodet.preprocess import Letterbox


def xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    """Centre-format boxes to corner format."""
    out = np.empty_like(boxes)
    half_w = boxes[:, 2] / 2
    half_h = boxes[:, 3] / 2
    out[:, 0] = boxes[:, 0] - half_w
    out[:, 1] = boxes[:, 1] - half_h
    out[:, 2] = boxes[:, 0] + half_w
    out[:, 3] = boxes[:, 1] + half_h
    return out


def box_area(boxes: np.ndarray) -> np.ndarray:
    return np.clip(boxes[:, 2] - boxes[:, 0], 0, None) * np.clip(boxes[:, 3] - boxes[:, 1], 0, None)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between ``a`` (M x 4) and ``b`` (N x 4), both xyxy."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    union = box_area(a)[:, None] + box_area(b)[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Greedy NMS. Returns kept indices, highest score first."""
    order = np.argsort(-scores, kind="stable")
    keep: list[int] = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        ious = box_iou(boxes[i : i + 1], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_threshold]
    return np.asarray(keep, dtype=np.int64)


def batched_nms(
    boxes: np.ndarray, scores: np.ndarray, class_ids: np.ndarray, iou_threshold: float
) -> np.ndarray:
    """Class-aware NMS: boxes of different classes never suppress each other.

    Uses the usual offset trick (shift each class into its own region of the
    plane) so one NMS pass handles every class.
    """
    if boxes.size == 0:
        return np.zeros(0, dtype=np.int64)
    offset = class_ids.astype(np.float64)[:, None] * (float(boxes.max()) + 1.0)
    return nms(boxes + offset, scores, iou_threshold)


def decode_raw(
    output: np.ndarray,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    classes: list[int] | None = None,
    max_det: int = 300,
    agnostic: bool = False,
    max_nms: int = 30000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode a raw ``(4 + C, N)`` or ``(1, 4 + C, N)`` YOLO output.

    Returns ``(boxes_xyxy, scores, class_ids)`` in network-input pixels.
    """
    pred = output[0] if output.ndim == 3 else output
    pred = pred.T  # (N, 4 + C)
    cls_scores = pred[:, 4:]
    if classes is not None:
        mask = np.zeros(cls_scores.shape[1], dtype=bool)
        mask[[c for c in classes if 0 <= c < cls_scores.shape[1]]] = True
        cls_scores = np.where(mask[None, :], cls_scores, 0.0)
    class_ids = cls_scores.argmax(axis=1)
    scores = cls_scores[np.arange(len(cls_scores)), class_ids]
    keep = scores > conf_threshold
    boxes, scores, class_ids = pred[keep, :4], scores[keep], class_ids[keep]
    if scores.size > max_nms:
        top = np.argsort(-scores)[:max_nms]
        boxes, scores, class_ids = boxes[top], scores[top], class_ids[top]
    boxes = xywh_to_xyxy(boxes)
    if agnostic:
        idx = nms(boxes, scores, iou_threshold)
    else:
        idx = batched_nms(boxes, scores, class_ids, iou_threshold)
    idx = idx[:max_det]
    return boxes[idx].astype(np.float32), scores[idx].astype(np.float32), class_ids[idx]


def decode_end2end(
    output: np.ndarray,
    conf_threshold: float = 0.25,
    classes: list[int] | None = None,
    max_det: int = 300,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode an end-to-end ``(K, 6)`` or ``(1, K, 6)`` output. No NMS needed."""
    pred = output[0] if output.ndim == 3 else output
    scores = pred[:, 4]
    class_ids = pred[:, 5].round().astype(np.int64)
    keep = scores > conf_threshold
    if classes is not None:
        keep &= np.isin(class_ids, classes)
    pred, scores, class_ids = pred[keep], scores[keep], class_ids[keep]
    order = np.argsort(-scores, kind="stable")[:max_det]
    return pred[order, :4].astype(np.float32), scores[order].astype(np.float32), class_ids[order]


def scale_boxes(boxes: np.ndarray, lb: Letterbox) -> np.ndarray:
    """Map boxes from network-input pixels back to original-image pixels."""
    out = boxes.astype(np.float32).copy()
    out[:, [0, 2]] -= lb.pad[0]
    out[:, [1, 3]] -= lb.pad[1]
    out /= lb.ratio
    h, w = lb.original_shape
    out[:, [0, 2]] = out[:, [0, 2]].clip(0, w)
    out[:, [1, 3]] = out[:, [1, 3]].clip(0, h)
    return out
