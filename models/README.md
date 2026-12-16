# Models

| File | Source weights | Output | Exported with | SHA-256 |
|---|---|---|---|---|
| `yolo26n.onnx` | Ultralytics `yolo26n.pt` (assets release v8.4.0) | `(1, 300, 6)` end-to-end | Ultralytics 8.4.240, opset 17, `end2end=True, max_det=300` | `982696df48886e5d71484d83c926a2ba96cee1502f2b627219451a2d7f8a37bd` |
| `yolo11n.onnx` | Ultralytics `yolo11n.pt` (assets release v8.3.0) | `(1, 84, 8400)` raw | Ultralytics 8.4.240, opset 17 | `8c212383ba4024ff8579e8314b1e3c9cd8b218179eb6d6580b565506d8f546c1` |

Both take a `(1, 3, 640, 640)` float RGB input in [0, 1], were trained on COCO 2017 by Ultralytics and
are released under AGPL-3.0. Rebuild them with `python scripts/export_onnx.py yolo26n.pt yolo11n.pt`
(the hashes can change between Ultralytics versions).
