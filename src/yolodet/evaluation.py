"""Run a detector over a YOLO-format dataset and score it."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from PIL import Image

from yolodet.data import iter_dataset
from yolodet.detector import OnnxDetector
from yolodet.metrics import EvalResult, ImageEval, evaluate


@dataclass
class RunReport:
    model: str
    result: EvalResult
    mean_latency_ms: dict[str, float]


def run_eval(
    detector: OnnxDetector,
    images_dir: str,
    conf: float = 0.001,
    iou: float = 0.7,
    limit: int | None = None,
    progress=None,  # noqa: ANN001 - optional callable(i, n)
) -> RunReport:
    """mAP of ``detector`` on a dataset. Defaults match ``yolo val``."""
    samples = list(iter_dataset(images_dir, limit))
    evals: list[ImageEval] = []
    times: dict[str, list[float]] = {}
    for i, s in enumerate(samples):
        with Image.open(s.image_path) as im:
            dets = detector.predict(im, conf=conf, iou=iou)
        for k, v in dets.timings_ms.items():
            times.setdefault(k, []).append(v)
        evals.append(ImageEval(dets.boxes, dets.scores, dets.class_ids, s.boxes, s.classes))
        if progress:
            progress(i + 1, len(samples))
    result = evaluate(evals, num_classes=len(detector.names))
    # Skip the first image's timings: ONNX Runtime does lazy work on the first run.
    lat = {k: float(np.mean(v[1:] if len(v) > 1 else v)) for k, v in times.items()}
    return RunReport(detector.name, result, lat)


def benchmark(detector: OnnxDetector, image: Image.Image, runs: int = 30, warmup: int = 3) -> dict:
    """Latency percentiles (ms) for one image, after warm-up."""
    for _ in range(warmup):
        detector.predict(image)
    totals, infer = [], []
    t0 = time.perf_counter()
    for _ in range(runs):
        d = detector.predict(image)
        totals.append(d.timings_ms["total"])
        infer.append(d.timings_ms["inference"])
    wall = time.perf_counter() - t0
    return {
        "model": detector.name,
        "runs": runs,
        "p50_total_ms": float(np.percentile(totals, 50)),
        "p90_total_ms": float(np.percentile(totals, 90)),
        "p50_inference_ms": float(np.percentile(infer, 50)),
        "fps": runs / wall,
    }
