import numpy as np
import pytest

from yolodet.metrics import ImageEval, average_precision, evaluate


def _im(pb, ps, pc, gb, gc):
    return ImageEval(
        np.asarray(pb, np.float32).reshape(-1, 4),
        np.asarray(ps, np.float32),
        np.asarray(pc, np.int64),
        np.asarray(gb, np.float32).reshape(-1, 4),
        np.asarray(gc, np.int64),
    )


def test_perfect_predictions_score_one():
    gt = [[0, 0, 10, 10], [20, 20, 40, 40]]
    r = evaluate([_im(gt, [0.9, 0.8], [0, 1], gt, [0, 1])], num_classes=2)
    assert r.map50 == pytest.approx(1.0) and r.map50_95 == pytest.approx(1.0)
    assert r.precision == pytest.approx(1.0) and r.recall == pytest.approx(1.0)


def test_no_predictions_score_zero():
    r = evaluate([_im([], [], [], [[0, 0, 10, 10]], [0])], num_classes=1)
    assert r.map50 == 0.0


def test_duplicate_is_false_positive():
    gt = [[0, 0, 10, 10]]
    r = evaluate(
        [_im([[0, 0, 10, 10], [0, 0, 10, 10]], [0.9, 0.8], [0, 0], gt, [0])], num_classes=1
    )
    # First prediction finds the object; AP is still 1 because recall hits 1 at precision 1.
    assert r.map50 == pytest.approx(1.0)
    # A higher-scored wrong box first halves precision at full recall.
    r = evaluate(
        [_im([[50, 50, 60, 60], [0, 0, 10, 10]], [0.9, 0.8], [0, 0], gt, [0])], num_classes=1
    )
    assert r.map50 == pytest.approx(0.5)


def test_iou_thresholds_drive_map50_95():
    gt = [[0, 0, 100, 100]]
    # IoU 0.81: counts for thresholds 0.50..0.80 (7 of 10).
    pred = [[0, 0, 90, 90]]
    r = evaluate([_im(pred, [0.9], [0], gt, [0])], num_classes=1)
    assert r.map50 == pytest.approx(1.0)
    assert r.map50_95 == pytest.approx(0.7)


def test_wrong_class_never_matches():
    gt = [[0, 0, 10, 10]]
    r = evaluate([_im(gt, [0.9], [1], gt, [0])], num_classes=2)
    assert r.map50 == 0.0 and list(r.per_class_ap50) == [0]


def test_average_precision_101_point():
    # Recall reaches 0.5 at precision 1 and stops: AP = 51/101 (points 0.00..0.50).
    ap = average_precision(np.array([0.5]), np.array([1.0]))
    assert ap == pytest.approx(51 / 101)
    assert average_precision(np.array([]), np.array([])) == 0.0


def test_matches_reference_on_random_scenes():
    """Cross-check against an independent brute-force implementation."""
    rng = np.random.default_rng(3)
    images = []
    for _ in range(12):
        n = rng.integers(1, 6)
        xy = rng.uniform(0, 200, (n, 2))
        gt = np.concatenate([xy, xy + rng.uniform(10, 60, (n, 2))], 1)
        gc = rng.integers(0, 2, n)
        noise = rng.normal(0, 6, gt.shape)
        pred = np.concatenate([gt + noise, rng.uniform(0, 250, (2, 4)).cumsum(1)[:, [0, 1, 2, 3]]])
        pc = np.concatenate([gc, rng.integers(0, 2, 2)])
        ps = rng.uniform(0.05, 1, len(pred))
        images.append(_im(pred, ps, pc, gt, gc))
    ours = evaluate(images, num_classes=2)
    assert ours.map50 == pytest.approx(_reference_map(images, 0.5), abs=1e-9)


def _reference_map(images, t):
    from yolodet.postprocess import box_iou

    aps = []
    for c in range(2):
        recs = []
        n_gt = 0
        for k, im in enumerate(images):
            g = im.gt_boxes[im.gt_classes == c]
            n_gt += len(g)
            for b, s in zip(
                im.pred_boxes[im.pred_classes == c],
                im.pred_scores[im.pred_classes == c],
                strict=True,
            ):
                recs.append((s, k, b))
        recs.sort(key=lambda r: -r[0])
        used = {k: np.zeros((images[k].gt_classes == c).sum(), bool) for k in range(len(images))}
        tps = []
        for _s, k, b in recs:
            g = images[k].gt_boxes[images[k].gt_classes == c]
            if len(g) == 0:
                tps.append(0)
                continue
            iou = box_iou(b[None], g)[0]
            iou[used[k]] = -1
            j = iou.argmax()
            if iou[j] >= t:
                used[k][j] = True
                tps.append(1)
            else:
                tps.append(0)
        tp = np.cumsum(tps)
        fp = np.cumsum(1 - np.asarray(tps))
        rec = tp / n_gt
        prec = tp / np.maximum(tp + fp, 1e-12)
        q = []
        for r in np.linspace(0, 1, 101):
            m = prec[rec >= r]
            q.append(m.max() if m.size else 0.0)
        aps.append(np.mean(q))
    return float(np.mean(aps))
