# Sightline: YOLO object detection

[![CI](https://github.com/hima1323/yolo-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/hima1323/yolo-detector/actions/workflows/ci.yml)
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://sightline-yolo.streamlit.app)

**Live demo:** [sightline-yolo.streamlit.app](https://sightline-yolo.streamlit.app)

Real-time object detection with **YOLO26** and **YOLO11**, running on a plain CPU through ONNX Runtime.
Everything around the network is written from scratch in NumPy and tested: letterbox resizing, box
decoding, class-aware non-maximum suppression, COCO-style mAP, and a small multi-object tracker for
video. The Streamlit demo detects, counts and tracks the 80 COCO classes in photos, webcam snapshots
and short videos, and compares the two model generations side by side.

![Detections from YOLO26n on the two sample photos](docs/img/examples.jpg)

## Highlights

- **Two model generations.** YOLO26n (2026, end-to-end: the network outputs one box per object, so
  there is no NMS step) and YOLO11n (2024, classic head plus NMS). The detector reads the output layout,
  input size and class names from the ONNX file, so YOLOv8, YOLOv10 and your own fine-tuned models work
  unchanged.
- **Exactly Ultralytics' answers, without PyTorch.** On the same ONNX files our boxes and scores match
  `ultralytics` to within 1e-4 (checked in CI). The deployed app installs only NumPy, Pillow, OpenCV
  and ONNX Runtime.
- **An evaluator written from scratch.** COCO-style mAP@0.5 and mAP@0.5:0.95 with 101-point
  interpolation, tested against a brute-force reference and cross-checked against `yolo val`.
- **Video tracking and line counting.** A SORT/ByteTrack-style IoU tracker gives each object an ID, so
  a clip reports how many *distinct* people or cars it saw and how many crossed a line, in each direction.
- **Demo features:** image upload, sample photos, webcam snapshot, video, confidence and IoU sliders,
  class and class-group filters, per-class counts, a timing breakdown, and downloads as PNG, CSV and
  COCO JSON.

## Results

### Published accuracy (Ultralytics, COCO val2017, 5,000 images, 640 px)

| Model | mAP50-95 | CPU ONNX (ms) | Params (M) | FLOPs (B) |
|---|---:|---:|---:|---:|
| YOLO26n | 40.9 | 38.9 | 2.4 | 5.5 |
| YOLO11n | 39.5 | 56.1 | 2.6 | 6.5 |

Source: [Ultralytics YOLO26 vs YOLO11](https://docs.ultralytics.com/compare/yolo26-vs-yolo11).

### This project's evaluator on COCO128 (128 images, 929 objects)

| Model | mAP50 | mAP50-95 | `yolo val` mAP50-95 on the same files | Mean time per image (ms) |
|---|---:|---:|---:|---:|
| YOLO11n | 0.672 | 0.504 | 0.508 | 45.5 |
| YOLO26n | 0.640 | 0.477 | 0.477 | 27.6 |

COCO128 is a slice of COCO's *training* set, so these models have seen the images; read the numbers as
proof that the evaluator agrees with Ultralytics (within 0.005), not as a benchmark. The small gap comes
from matching details (we follow pycocotools; Ultralytics matches by IoU first). To score on the real
validation set, download COCO val2017 in YOLO format and run `yolodet eval --data <coco>/images/val2017`.

### CPU latency (`yolodet bench`, 4-core Xeon 2.3 GHz, bus photo, 50 runs)

| Model | Median total (ms) | Median network only (ms) | Throughput (images/s) |
|---|---:|---:|---:|
| YOLO26n | 29.9 | 22.8 | 32.3 |
| YOLO11n | 48.3 | 38.9 | 20.1 |

YOLO26n is about 40% faster here and needs no NMS, which matters most when a scene has many objects.

### Fine-tuned model (run on your own GPU)

| Model | Dataset | Epochs | mAP50 | mAP50-95 | GPU |
|---|---|---:|---:|---:|---|
| YOLO26n fine-tuned | Pascal VOC | 50 | | | |

Fill in this row after running the command in [Fine-tune on your GPU](#fine-tune-on-your-gpu).

## Quick start

```bash
git clone https://github.com/hima1323/yolo-detector.git
cd yolo-detector
python -m venv .venv && source .venv/bin/activate
pip install -e ".[demo,dev]"

streamlit run app/streamlit_app.py           # the demo
yolodet detect app/assets/bus.jpg --classes person bus   # annotated image + CSV in runs/detect
yolodet bench app/assets/bus.jpg --model models/yolo26n.onnx models/yolo11n.onnx
bash scripts/get_coco128.sh && yolodet eval --data datasets/coco128/images/train2017
pytest tests app
```

From Python:

```python
from PIL import Image
from yolodet import OnnxDetector
from yolodet.draw import draw_detections

det = OnnxDetector("models/yolo26n.onnx")
result = det(Image.open("photo.jpg"), conf=0.3)
print(result.counts())            # {'person': 4, 'bus': 1}
draw_detections("photo.jpg", result).save("out.jpg")
```

## How it works

1. **Letterbox** (`preprocess.py`). Scale the image so its longer side is 640 px, pad the rest with grey
   (114) and remember the scale and padding.
2. **Network** (ONNX Runtime). YOLO11 returns 8,400 candidate boxes, each with 80 class scores. YOLO26
   returns at most 300 final boxes, because it was trained with one-to-one label assignment.
3. **Decode** (`postprocess.py`). For YOLO11: keep candidates above the confidence threshold, convert
   centre format to corners, then run class-aware greedy NMS (one pass, using the offset trick so boxes of
   different classes never suppress each other). For YOLO26: just threshold.
4. **Map back.** Undo the padding and scale, and clip to the image.
5. **Track** (`tracking.py`, video only). Predict each track's next box from its velocity, match
   confident detections by IoU, give unmatched tracks a second chance with low-confidence detections
   (the ByteTrack idea, which keeps people tracked while partly hidden), and start or retire tracks.
   A line counter watches which side of a line each track's centre is on.

Evaluation (`metrics.py`) follows COCO: per class and per IoU threshold (0.50 to 0.95 in steps of 0.05),
sort predictions by score, match each to the best unmatched ground-truth box, build the precision/recall
curve, take its upper envelope and average precision at 101 recall points.

## Fine-tune on your GPU

```bash
pip install -e ".[export]"        # Ultralytics + ONNX export tools
python scripts/finetune.py --data VOC.yaml --model yolo26n.pt --epochs 50 --batch 32 --device 0
# -> models/yolo26n_voc.onnx; the demo and CLI read its 20 class names from the file
yolodet eval --model models/yolo26n_voc.onnx --data datasets/VOC/images/test2007
```

`VOC.yaml` is built into Ultralytics and downloads Pascal VOC 2007 and 2012 (a few GB) the first time. Any dataset
in YOLO format works. To use the new model in the app, add it to `MODELS` in `app/streamlit_app.py`.
To re-export the stock models: `python scripts/export_onnx.py yolo26n.pt yolo11n.pt`.

## Project layout

```
src/yolodet/     detector, pre/post-processing, metrics, dataset reader, tracker, video, CLI
app/             Streamlit demo (streamlit_app.py, ui.py) and AppTest smoke tests
models/          yolo26n.onnx and yolo11n.onnx (see models/README.md for provenance)
scripts/         export_onnx.py, finetune.py, get_coco128.sh
results/         evaluation and benchmark outputs used in this README
tests/           unit tests, including parity with Ultralytics
```

## Limitations

- The 80 COCO classes only, unless you fine-tune. Small or unusual objects are often missed by nano models.
- The tracker has no appearance model or Kalman filter, so IDs can swap when two objects of the same class
  cross. For crowded scenes, use Ultralytics' built-in ByteTrack or BoT-SORT.
- Video in the demo is processed on a shared CPU; keep clips short. The output is WebM, which every
  current browser plays.

See [MODEL_CARD.md](MODEL_CARD.md) for intended use and known biases.

## Licence

**AGPL-3.0.** The model weights are Ultralytics YOLO26n and YOLO11n, released under the
[AGPL-3.0](https://ultralytics.com/license), so this repository uses the same licence. If you run a
modified version as a network service, you must offer its source to users. Ultralytics sells an
enterprise licence for closed-source use. The sample photos come from the Ultralytics repository.
