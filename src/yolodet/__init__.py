"""yolodet: YOLO object detection with ONNX Runtime, written to be read.

The heavy lifting (letterboxing, decoding, non-maximum suppression, COCO-style
mAP) is implemented here in plain NumPy, so the demo runs on a CPU-only host
without PyTorch. Ultralytics is only needed to export or fine-tune models.
"""

from yolodet.detector import Detections, OnnxDetector
from yolodet.labels import COCO_NAMES

__all__ = ["COCO_NAMES", "Detections", "OnnxDetector"]
__version__ = "1.0.0"
