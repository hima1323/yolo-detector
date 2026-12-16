from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"yolo11n": ROOT / "models" / "yolo11n.onnx", "yolo26n": ROOT / "models" / "yolo26n.onnx"}


@pytest.fixture(scope="session")
def bus() -> Image.Image:
    return Image.open(ROOT / "app" / "assets" / "bus.jpg").convert("RGB")


@pytest.fixture(scope="session")
def detectors():
    from yolodet import OnnxDetector

    return {k: OnnxDetector(v) for k, v in MODELS.items()}
