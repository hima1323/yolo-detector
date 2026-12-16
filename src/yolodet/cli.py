"""Command line: ``yolodet detect | eval | bench``."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "models" / "yolo26n.onnx"


def _detector(path: str):  # noqa: ANN202
    from yolodet.detector import OnnxDetector

    return OnnxDetector(path)


def cmd_detect(args: argparse.Namespace) -> int:
    from PIL import Image

    from yolodet.draw import draw_detections

    det = _detector(args.model)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    classes = [det.names.index(c) for c in args.classes] if args.classes else None
    rows = []
    for src in args.images:
        with Image.open(src) as im:
            dets = det.predict(im, conf=args.conf, iou=args.iou, classes=classes)
            draw_detections(im, dets).save(out_dir / f"{Path(src).stem}_det.jpg", quality=92)
        for r in dets.to_records():
            rows.append({"image": str(src), **r})
        counts = ", ".join(f"{n} {k}" for k, n in dets.counts().items()) or "nothing"
        print(f"{src}: {counts} ({dets.timings_ms['total']:.0f} ms)")
    if rows:
        with open(out_dir / "detections.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from yolodet.evaluation import run_eval

    det = _detector(args.model)

    def progress(i: int, n: int) -> None:
        if i % 25 == 0 or i == n:
            print(f"  {i}/{n}", file=sys.stderr)

    rep = run_eval(
        det, args.data, conf=args.conf, iou=args.iou, limit=args.limit, progress=progress
    )
    r = rep.result
    summary = {
        "model": rep.model,
        "images": r.n_images,
        "mAP50": round(r.map50, 4),
        "mAP50-95": round(r.map50_95, 4),
        "mAP75": round(r.map75, 4),
        "precision": round(r.precision, 4),
        "recall": round(r.recall, 4),
        "latency_ms": {k: round(v, 1) for k, v in rep.mean_latency_ms.items()},
        "per_class_ap50_95": {det.names[c]: round(v, 4) for c, v in r.per_class_ap.items()},
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "per_class_ap50_95"}, indent=2))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(summary, indent=2))
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    from PIL import Image

    from yolodet.evaluation import benchmark

    with Image.open(args.image) as im:
        im = im.convert("RGB")
        for m in args.model:
            res = benchmark(_detector(m), im, runs=args.runs)
            print(
                json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in res.items()})
            )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="yolodet", description="YOLO object detection with ONNX Runtime"
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("detect", help="detect objects in images, save annotated copies and a CSV")
    d.add_argument("images", nargs="+")
    d.add_argument("--model", default=str(DEFAULT_MODEL))
    d.add_argument("--conf", type=float, default=0.25)
    d.add_argument("--iou", type=float, default=0.45)
    d.add_argument("--classes", nargs="*", help="class names to keep, e.g. person car")
    d.add_argument("--out", default="runs/detect")
    d.set_defaults(func=cmd_detect)

    e = sub.add_parser("eval", help="COCO-style mAP on a YOLO-format dataset")
    e.add_argument(
        "--data", required=True, help="images folder, e.g. datasets/coco128/images/train2017"
    )
    e.add_argument("--model", default=str(DEFAULT_MODEL))
    e.add_argument("--conf", type=float, default=0.001)
    e.add_argument("--iou", type=float, default=0.7)
    e.add_argument("--limit", type=int)
    e.add_argument("--json", help="write the summary here")
    e.set_defaults(func=cmd_eval)

    b = sub.add_parser("bench", help="CPU latency for one image")
    b.add_argument("image")
    b.add_argument("--model", nargs="+", default=[str(DEFAULT_MODEL)])
    b.add_argument("--runs", type=int, default=30)
    b.set_defaults(func=cmd_bench)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
