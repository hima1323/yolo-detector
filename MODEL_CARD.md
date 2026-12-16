# Model card: Sightline (YOLO26n / YOLO11n, ONNX)

## Model details
- **Models:** Ultralytics YOLO26n (2.4 M parameters) and YOLO11n (2.6 M), exported to ONNX at 640 px.
- **Developed by:** Ultralytics (weights). Inference, evaluation and tracking code in this repository by
  Himanshu Patel.
- **Task:** object detection, 80 COCO classes. YOLO26n outputs final boxes directly; YOLO11n needs NMS.
- **Licence:** AGPL-3.0.

## Intended use
- Learning and demonstrating how a modern detector's pipeline works end to end.
- Counting and locating everyday objects in photos and short clips, on a CPU.

## Not intended for
- Identifying people. The models detect "person" as a class and know nothing about identity.
- Safety-critical decisions (driving, medical, security) without task-specific training and testing.
- Surveillance of people without their knowledge or consent.

## Training data
COCO 2017 train (about 118k images), as trained by Ultralytics. This repository does not retrain them;
`scripts/finetune.py` shows how to fine-tune.

## Evaluation
- Published: mAP50-95 on COCO val2017 is 40.9 (YOLO26n) and 39.5 (YOLO11n).
- This project's evaluator on COCO128 (training images, so optimistic): mAP50-95 0.477 and 0.504,
  within 0.005 of Ultralytics' own `yolo val` on the same files.

## Known limitations and biases
- COCO's photos are mostly from Flickr, so the models do best on well-lit, everyday consumer scenes and
  worse on night, aerial, medical, industrial or non-Western contexts that COCO under-represents.
- Small, partly hidden and crowded objects are often missed by nano-size models; COCO's small-object AP
  is much lower than its overall AP.
- Confidence scores are not calibrated probabilities; a 0.6 box is not right 60% of the time.
- Class imbalance in COCO ("person" alone is about a quarter of all labels) means rare classes such as
  "hair drier" or "toaster" are less reliable.

## Privacy
The demo processes uploads in memory and does not store them. Webcam snapshots are taken only when the
user presses the button.
