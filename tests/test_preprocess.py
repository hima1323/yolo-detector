import numpy as np
import pytest

from yolodet.postprocess import scale_boxes
from yolodet.preprocess import letterbox, to_rgb_array, to_tensor


@pytest.mark.parametrize("h,w", [(1080, 810), (480, 640), (640, 640), (17, 1000), (999, 3)])
def test_letterbox_shape_and_padding(h, w):
    img = np.random.default_rng(0).integers(0, 255, (h, w, 3), dtype=np.uint8)
    out, lb = letterbox(img, 640)
    assert out.shape == (640, 640, 3)
    assert lb.ratio == pytest.approx(min(640 / h, 640 / w))
    # Padding is grey 114 on the short side.
    if w * lb.ratio < 639:
        assert (out[:, 0] == 114).all()
    if h * lb.ratio < 639:
        assert (out[0] == 114).all()


def test_scale_boxes_round_trip():
    img = np.zeros((480, 800, 3), np.uint8)
    _, lb = letterbox(img, 640)
    orig = np.array([[10, 20, 300, 400], [700, 100, 800, 480]], np.float32)
    net = orig * lb.ratio
    net[:, [0, 2]] += lb.pad[0]
    net[:, [1, 3]] += lb.pad[1]
    np.testing.assert_allclose(scale_boxes(net, lb), orig, atol=1e-3)


def test_scale_boxes_clips_to_image():
    _, lb = letterbox(np.zeros((100, 200, 3), np.uint8), 640)
    out = scale_boxes(np.array([[-50, -50, 2000, 2000]], np.float32), lb)
    assert out.min() >= 0 and out[0, 2] <= 200 and out[0, 3] <= 100


def test_to_tensor_and_rgb():
    x = to_tensor(np.full((4, 6, 3), 255, np.uint8))
    assert x.shape == (1, 3, 4, 6) and x.dtype == np.float32 and x.max() == 1.0
    assert to_rgb_array(np.zeros((5, 5), np.uint8)).shape == (5, 5, 3)
    assert to_rgb_array(np.zeros((5, 5, 4), np.uint8)).shape == (5, 5, 3)
    with pytest.raises(ValueError):
        to_rgb_array(np.zeros((5, 5, 2)))
