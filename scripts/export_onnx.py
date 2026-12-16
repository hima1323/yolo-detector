"""Export Ultralytics YOLO weights to the ONNX files this project uses.

    pip install -e ".[export]"
    python scripts/export_onnx.py yolo26n.pt yolo11n.pt          # pretrained COCO models
    python scripts/export_onnx.py runs/detect/train/weights/best.pt --out models/my_model.onnx

YOLO26 (and YOLOv10) are exported end-to-end, so the ONNX file already holds
one box per object and the app skips NMS. Older models keep the raw head and
the app runs NMS in NumPy.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "weights", nargs="+", help=".pt files (downloaded automatically if a known name)"
    )
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--out", help="output path (only with a single weights file)")
    p.add_argument("--max-det", type=int, default=300)
    args = p.parse_args()

    from ultralytics import YOLO

    for w in args.weights:
        model = YOLO(w)
        end2end = bool(getattr(model.model.model[-1], "end2end", False))
        kwargs = {"end2end": True, "max_det": args.max_det} if end2end else {}
        path = Path(
            model.export(format="onnx", imgsz=args.imgsz, opset=args.opset, simplify=True, **kwargs)
        )
        dst = Path(args.out) if args.out else Path("models") / path.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(path, dst)
        digest = hashlib.sha256(dst.read_bytes()).hexdigest()
        print(f"{dst}  end2end={end2end}  sha256={digest}")


if __name__ == "__main__":
    main()
