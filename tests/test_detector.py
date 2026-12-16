import json

import numpy as np
import pytest
from PIL import Image

from tests.conftest import MODELS


@pytest.mark.parametrize("name", list(MODELS))
def test_bus_image(detectors, bus, name):
    det = detectors[name]
    r = det(bus, conf=0.25)
    assert r.counts().get("person", 0) == 4 and r.counts().get("bus") == 1
    assert r.image_shape == (bus.height, bus.width)
    assert (r.boxes[:, 2] <= bus.width).all() and (r.boxes[:, 3] <= bus.height).all()
    assert set(r.timings_ms) == {"preprocess", "inference", "postprocess", "total"}


def test_model_kinds(detectors):
    assert detectors["yolo26n"].end2end and not detectors["yolo11n"].end2end
    assert detectors["yolo26n"].names[0] == "person" and len(detectors["yolo11n"].names) == 80


def test_class_filter_and_conf(detectors, bus):
    det = detectors["yolo11n"]
    only_bus = det(bus, classes=[det.names.index("bus")])
    assert only_bus.labels == ["bus"]
    assert len(det(bus, conf=0.99)) == 0


def test_blank_image_finds_nothing(detectors):
    blank = Image.new("RGB", (320, 240), (127, 127, 127))
    for d in detectors.values():
        assert len(d(blank)) == 0


def test_records_and_coco_json(detectors, bus):
    r = detectors["yolo26n"](bus)
    rec = r.to_records()
    assert rec[0]["confidence"] >= rec[-1]["confidence"]
    coco = r.to_coco_json(image_id=7)
    json.dumps(coco)
    assert coco[0]["image_id"] == 7 and len(coco[0]["bbox"]) == 4


def test_grayscale_and_array_inputs(detectors, bus):
    d = detectors["yolo26n"]
    assert len(d(np.asarray(bus))) == len(d(bus))
    d(bus.convert("L"))  # must not raise


def test_missing_model_raises(tmp_path):
    from yolodet import OnnxDetector

    with pytest.raises(FileNotFoundError):
        OnnxDetector(tmp_path / "nope.onnx")


def test_parity_with_ultralytics(bus):
    """Our NumPy pipeline gives exactly Ultralytics' boxes for the same ONNX file."""
    ultralytics = pytest.importorskip("ultralytics")
    from yolodet import OnnxDetector
    from yolodet.postprocess import box_iou

    for path in MODELS.values():
        ours = OnnxDetector(path)(bus, conf=0.25, iou=0.7)
        ref = ultralytics.YOLO(str(path), task="detect").predict(
            np.asarray(bus)[..., ::-1], conf=0.25, iou=0.7, verbose=False
        )[0]
        assert len(ours) == len(ref.boxes)
        assert box_iou(ours.boxes, ref.boxes.xyxy.numpy()).max(1).min() > 0.999
        np.testing.assert_allclose(np.sort(ours.scores), np.sort(ref.boxes.conf.numpy()), atol=1e-4)
