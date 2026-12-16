"""Fine-tune YOLO on a dataset with Ultralytics (meant for a GPU), then export to ONNX.

Example, on the Ultralytics-hosted VOC dataset (20 classes, downloads itself):

    pip install -e ".[export]"
    python scripts/finetune.py --data VOC.yaml --model yolo26n.pt --epochs 50 --batch 32

Any dataset in YOLO format works: point --data at its YAML file. The best
weights are exported to models/<name>.onnx, and the demo picks up the class
names from the file. Then score it with:

    yolodet eval --model models/<name>.onnx --data <dataset>/images/val
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--model", default="yolo26n.pt")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="0", help="GPU index, or 'cpu'")
    p.add_argument("--name", default=None)
    args = p.parse_args()

    from ultralytics import YOLO

    name = args.name or f"{Path(args.model).stem}_{Path(args.data).stem.lower()}"
    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        name=name,
        amp=True,
        plots=True,
    )
    best = Path(model.trainer.best)
    metrics = YOLO(best).val(data=args.data, imgsz=args.imgsz, device=args.device)
    print(f"val mAP50={metrics.box.map50:.4f}  mAP50-95={metrics.box.map:.4f}")
    end2end = bool(getattr(YOLO(best).model.model[-1], "end2end", False))
    out = YOLO(best).export(
        format="onnx",
        imgsz=args.imgsz,
        opset=17,
        simplify=True,
        **({"end2end": True, "max_det": 300} if end2end else {}),
    )
    dst = Path("models") / f"{name}.onnx"
    Path(out).replace(dst)
    print(f"exported {dst}")


if __name__ == "__main__":
    main()
