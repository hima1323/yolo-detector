#!/usr/bin/env bash
# Download COCO128 (128 COCO images with YOLO labels, about 7 MB) for `yolodet eval`.
set -euo pipefail
mkdir -p datasets
curl -L --fail -o datasets/coco128.zip https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip
unzip -q -o datasets/coco128.zip -d datasets
rm datasets/coco128.zip
echo "Run: yolodet eval --data datasets/coco128/images/train2017"
