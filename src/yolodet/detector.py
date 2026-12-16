"""ONNX Runtime detector for Ultralytics-exported YOLO models."""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from yolodet.labels import COCO_NAMES, parse_names
from yolodet.postprocess import decode_end2end, decode_raw, scale_boxes
from yolodet.preprocess import letterbox, to_rgb_array, to_tensor


@dataclass
class Detections:
    """Detections for one image, in original-image pixel coordinates."""

    boxes: np.ndarray  # (N, 4) float32, x1 y1 x2 y2
    scores: np.ndarray  # (N,) float32
    class_ids: np.ndarray  # (N,) int64
    names: tuple[str, ...]
    image_shape: tuple[int, int]  # (height, width)
    timings_ms: dict[str, float] = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.scores.shape[0])

    @property
    def labels(self) -> list[str]:
        return [self.names[int(c)] for c in self.class_ids]

    def counts(self) -> dict[str, int]:
        """Number of detections per class name, most common first."""
        return dict(Counter(self.labels).most_common())

    def filter(self, keep: np.ndarray) -> Detections:
        return Detections(
            self.boxes[keep],
            self.scores[keep],
            self.class_ids[keep],
            self.names,
            self.image_shape,
            dict(self.timings_ms),
        )

    def to_records(self) -> list[dict]:
        """One dict per box, handy for tables, JSON and CSV."""
        rows = []
        for (x1, y1, x2, y2), s, c in zip(self.boxes, self.scores, self.class_ids, strict=True):
            rows.append(
                {
                    "label": self.names[int(c)],
                    "class_id": int(c),
                    "confidence": round(float(s), 4),
                    "x1": round(float(x1), 1),
                    "y1": round(float(y1), 1),
                    "x2": round(float(x2), 1),
                    "y2": round(float(y2), 1),
                    "width": round(float(x2 - x1), 1),
                    "height": round(float(y2 - y1), 1),
                }
            )
        return rows

    def to_coco_json(self, image_id: int | str = 0) -> list[dict]:
        """COCO results format (bbox as x, y, width, height)."""
        return [
            {
                "image_id": image_id,
                "category_id": r["class_id"],
                "bbox": [r["x1"], r["y1"], r["width"], r["height"]],
                "score": r["confidence"],
            }
            for r in self.to_records()
        ]


class OnnxDetector:
    """Run a YOLO ONNX model exported by Ultralytics.

    The output layout (raw or end-to-end), the input size and the class names
    are read from the model itself, so YOLOv8, YOLO11, YOLO26 and fine-tuned
    models with custom classes all work without configuration.
    """

    def __init__(self, path: str | Path, providers: list[str] | None = None, threads: int = 0):
        import onnxruntime as ort

        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"model not found: {self.path}")
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.path),
            sess_options=opts,
            providers=providers or ["CPUExecutionProvider"],
        )
        inp = self.session.get_inputs()[0]
        out = self.session.get_outputs()[0]
        self.input_name = inp.name
        h, w = inp.shape[2], inp.shape[3]
        self.input_shape = (
            int(h) if isinstance(h, int) else 640,
            int(w) if isinstance(w, int) else 640,
        )
        self.metadata = dict(self.session.get_modelmeta().custom_metadata_map)
        self.names = parse_names(self.metadata.get("names")) if self.metadata else COCO_NAMES
        shape = out.shape
        meta_e2e = self.metadata.get("end2end", "").lower() == "true"
        self.end2end = meta_e2e or (len(shape) == 3 and shape[-1] == 6)

    @property
    def name(self) -> str:
        return self.path.stem

    @property
    def kind(self) -> str:
        return "end-to-end (no NMS)" if self.end2end else "raw + NMS"

    def warmup(self, runs: int = 1) -> None:
        dummy = np.zeros((1, 3, *self.input_shape), dtype=np.float32)
        for _ in range(runs):
            self.session.run(None, {self.input_name: dummy})

    def __call__(self, image, **kwargs) -> Detections:  # noqa: ANN001
        return self.predict(image, **kwargs)

    def predict(
        self,
        image: Image.Image | np.ndarray,
        conf: float = 0.25,
        iou: float = 0.45,
        classes: list[int] | None = None,
        max_det: int = 300,
        agnostic: bool = False,
    ) -> Detections:
        """Detect objects in one RGB image.

        ``iou`` is the NMS threshold and only applies to raw models; end-to-end
        models ignore it because they never produce duplicate boxes.
        """
        t0 = time.perf_counter()
        rgb = to_rgb_array(image)
        padded, lb = letterbox(rgb, self.input_shape)
        tensor = to_tensor(padded)
        t1 = time.perf_counter()
        output = self.session.run(None, {self.input_name: tensor})[0]
        t2 = time.perf_counter()
        if self.end2end:
            boxes, scores, class_ids = decode_end2end(output, conf, classes, max_det)
        else:
            boxes, scores, class_ids = decode_raw(output, conf, iou, classes, max_det, agnostic)
        boxes = scale_boxes(boxes, lb)
        # Drop boxes squashed to nothing by clipping at the image edge.
        valid = (boxes[:, 2] - boxes[:, 0] > 0) & (boxes[:, 3] - boxes[:, 1] > 0)
        t3 = time.perf_counter()
        timings = {
            "preprocess": (t1 - t0) * 1e3,
            "inference": (t2 - t1) * 1e3,
            "postprocess": (t3 - t2) * 1e3,
        }
        timings["total"] = sum(timings.values())
        return Detections(
            boxes[valid], scores[valid], class_ids[valid], self.names, rgb.shape[:2], timings
        )
