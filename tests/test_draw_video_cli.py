import numpy as np
import pytest

from yolodet.detector import Detections
from yolodet.draw import PALETTE, draw_detections, text_colour_for
from yolodet.labels import COCO_NAMES, parse_names
from yolodet.tracking import IoUTracker, LineCounter


def _dets(boxes, scores, classes, shape=(200, 300)):
    return Detections(
        np.asarray(boxes, np.float32).reshape(-1, 4),
        np.asarray(scores, np.float32),
        np.asarray(classes, np.int64),
        COCO_NAMES,
        shape,
    )


def test_draw_changes_pixels_and_keeps_size():
    img = np.full((200, 300, 3), 255, np.uint8)
    out = draw_detections(img, _dets([[10, 10, 100, 100], [0, 0, 5, 5]], [0.9, 0.3], [0, 5]))
    assert out.size == (300, 200)
    assert (np.asarray(out) != 255).any()
    out2 = draw_detections(img, _dets([], [], []))
    assert (np.asarray(out2) == 255).all()
    draw_detections(img, _dets([[10, 10, 100, 100]], [0.9], [0]), highlight={5})


def test_label_text_contrast():
    for c in PALETTE:
        assert text_colour_for(c) in {(0, 0, 0), (255, 255, 255)}
    assert text_colour_for("#FFFFFF") == (0, 0, 0) and text_colour_for("#000000") == (255, 255, 255)


def test_parse_names():
    assert parse_names("{0: 'cat', 1: 'dog'}") == ("cat", "dog")
    assert parse_names(None) == COCO_NAMES and parse_names("not a dict") == COCO_NAMES


def test_tracker_keeps_ids_on_moving_box():
    tr = IoUTracker(min_hits=1)
    ids = []
    for i in range(10):
        active = tr.update(_dets([[10 + 5 * i, 10, 60 + 5 * i, 60]], [0.9], [0]))
        ids.append(active[0].track_id)
    assert len(set(ids)) == 1
    assert tr.unique_counts(COCO_NAMES) == {"person": 1}


def test_tracker_low_conf_second_pass_and_expiry():
    tr = IoUTracker(min_hits=1, max_age=2)
    tr.update(_dets([[10, 10, 60, 60]], [0.9], [0]))
    # Occluded: score drops below high_conf, but the track continues.
    active = tr.update(_dets([[12, 10, 62, 60]], [0.2], [0]))
    assert [t.track_id for t in active] == [1]
    for _ in range(4):
        tr.update(_dets([], [], []))
    assert tr.tracks == []


def _walk(lc, boxes, shape=(200, 300)):
    tr = IoUTracker(min_hits=1)
    for box in boxes:
        lc.update(tr.update(_dets([box], [0.9], [0], shape)), shape[1], shape[0])
    return tr


def test_line_counter_counts_each_track_once():
    lc = LineCounter.vertical(0.5)  # x = 150 in a 300-wide frame
    # Centre moves 80 -> 160 and lands exactly on the line at x = 150.
    tr = _walk(lc, [[x, 50, x + 40, 90] for x in range(60, 145, 5)])
    assert (lc.forward, lc.backward) == (1, 0)
    # Jitter back and forth across the line must not count again.
    for x in (128, 132, 127, 133, 128):
        lc.update(tr.update(_dets([[x, 50, x + 40, 90]], [0.9], [0])), 300, 200)
    assert (lc.forward, lc.backward) == (1, 0)
    assert len(tr.seen_ids) == 1


@pytest.mark.parametrize(
    ("make", "boxes", "expected", "names"),
    [
        (
            LineCounter.vertical,
            [[x, 50, x + 40, 90] for x in range(200, 95, -5)],
            (0, 1),
            ("Left to right", "Right to left"),
        ),
        (
            LineCounter.horizontal,
            [[130, y, 170, y + 40] for y in range(10, 125, 5)],
            (1, 0),
            ("Downwards", "Upwards"),
        ),
        (
            LineCounter.horizontal,
            [[130, y, 170, y + 40] for y in range(150, 15, -5)],
            (0, 1),
            ("Downwards", "Upwards"),
        ),
    ],
)
def test_line_counter_directions(make, boxes, expected, names):
    lc = make(0.5)
    _walk(lc, boxes)
    assert (lc.forward, lc.backward) == expected
    assert lc.direction_names == names


def test_line_counter_arrows():
    assert LineCounter.vertical(0.3).arrows == ("→", "←")
    assert LineCounter.horizontal(0.3).arrows == ("↓", "↑")
    assert LineCounter((0.5, 1.0), (0.5, 0.0)).direction_names[0] == "Right to left"


def test_video_pipeline(tmp_path, detectors):
    pytest.importorskip("cv2")
    from tests.conftest import ROOT
    from yolodet.video import make_demo_clip, process_video

    src = make_demo_clip(ROOT / "app/assets/bus.jpg", tmp_path / "in.webm", frames=12)
    s = process_video(src, tmp_path / "out.webm", detectors["yolo26n"], line=((0.5, 0), (0.5, 1)))
    assert s.frames == 12 and (tmp_path / "out.webm").stat().st_size > 0
    assert s.unique_counts.get("person", 0) >= 3
    s2 = process_video(src, tmp_path / "out2.webm", detectors["yolo11n"], track=False, stride=3)
    assert s2.frames == 4 and s2.line_forward is None


def test_cli_detect_and_eval(tmp_path):
    from tests.conftest import ROOT
    from yolodet.cli import main

    assert (
        main(
            [
                "detect",
                str(ROOT / "app/assets/bus.jpg"),
                "--out",
                str(tmp_path),
                "--classes",
                "person",
            ]
        )
        == 0
    )
    assert (tmp_path / "bus_det.jpg").exists() and "person" in (
        tmp_path / "detections.csv"
    ).read_text()

    # Tiny YOLO-format dataset from the sample image and a hand-written label.
    img_dir = tmp_path / "ds/images/val"
    lbl_dir = tmp_path / "ds/labels/val"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)
    (img_dir / "bus.jpg").write_bytes((ROOT / "app/assets/bus.jpg").read_bytes())
    (lbl_dir / "bus.txt").write_text("5 0.5 0.47 0.98 0.47\n")
    out = tmp_path / "eval.json"
    assert main(["eval", "--data", str(img_dir), "--json", str(out)]) == 0
    import json

    assert json.loads(out.read_text())["mAP50"] == pytest.approx(1.0)
