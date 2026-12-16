import numpy as np

from yolodet.postprocess import (
    batched_nms,
    box_iou,
    decode_end2end,
    decode_raw,
    nms,
    xywh_to_xyxy,
)


def test_box_iou_known_values():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30], [0, 0, 0, 0]])
    np.testing.assert_allclose(box_iou(a, b)[0], [1.0, 50 / 150, 0.0, 0.0])


def test_nms_suppresses_overlaps_only():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], np.float32)
    scores = np.array([0.9, 0.8, 0.7])
    assert nms(boxes, scores, 0.5).tolist() == [0, 2]
    assert nms(boxes, scores, 0.9).tolist() == [0, 1, 2]


def test_batched_nms_keeps_other_classes():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11]], np.float32)
    scores = np.array([0.9, 0.8])
    assert batched_nms(boxes, scores, np.array([0, 1]), 0.5).tolist() == [0, 1]
    assert batched_nms(boxes, scores, np.array([2, 2]), 0.5).tolist() == [0]
    assert batched_nms(np.zeros((0, 4)), np.zeros(0), np.zeros(0), 0.5).size == 0


def _raw(boxes_xywh, class_scores):
    """Build a (1, 4 + C, N) tensor like YOLO11 outputs."""
    return np.concatenate([np.asarray(boxes_xywh).T, np.asarray(class_scores).T], 0)[None].astype(
        np.float32
    )


def test_decode_raw_threshold_nms_and_class_filter():
    out = _raw(
        [[50, 50, 20, 20], [51, 51, 20, 20], [200, 200, 30, 30], [300, 300, 10, 10]],
        [[0.9, 0.0], [0.8, 0.0], [0.0, 0.6], [0.1, 0.1]],
    )
    b, s, c = decode_raw(out, conf_threshold=0.25, iou_threshold=0.5)
    assert c.tolist() == [0, 1] and np.allclose(s, [0.9, 0.6])
    np.testing.assert_allclose(b[0], [40, 40, 60, 60])
    _, _, c = decode_raw(out, 0.25, 0.5, classes=[1])
    assert c.tolist() == [1]
    _, s, _ = decode_raw(out, 0.25, 0.5, max_det=1)
    assert s.tolist() == [np.float32(0.9)]


def test_decode_raw_agnostic_merges_classes():
    out = _raw([[50, 50, 20, 20], [50, 50, 20, 20]], [[0.9, 0.0], [0.0, 0.8]])
    assert len(decode_raw(out, 0.25, 0.5)[1]) == 2
    assert len(decode_raw(out, 0.25, 0.5, agnostic=True)[1]) == 1


def test_decode_end2end():
    out = np.array(
        [[[0, 0, 10, 10, 0.9, 3], [5, 5, 9, 9, 0.2, 1], [1, 1, 4, 4, 0.5, 1]]], np.float32
    )
    b, s, c = decode_end2end(out, 0.25)
    assert c.tolist() == [3, 1] and np.allclose(s, [0.9, 0.5])
    assert decode_end2end(out, 0.25, classes=[1])[2].tolist() == [1]


def test_xywh_to_xyxy():
    np.testing.assert_allclose(xywh_to_xyxy(np.array([[10.0, 20, 4, 6]])), [[8, 17, 12, 23]])
