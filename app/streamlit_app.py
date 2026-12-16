"""Sightline: a YOLO object detection demo (Streamlit + ONNX Runtime, CPU only)."""

from __future__ import annotations

import importlib
import io
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ui  # noqa: E402

importlib.reload(ui)  # Streamlit Cloud can keep a stale copy across redeploys.

from yolodet import OnnxDetector  # noqa: E402
from yolodet.draw import class_colour, draw_detections  # noqa: E402
from yolodet.labels import COCO_GROUPS  # noqa: E402
from yolodet.tracking import LineCounter  # noqa: E402

MODELS = {
    "YOLO26n": {
        "file": ROOT / "models" / "yolo26n.onnx",
        "blurb": "Newest Ultralytics model (2026). End-to-end: no NMS step. COCO mAP50-95 40.9.",
    },
    "YOLO11n": {
        "file": ROOT / "models" / "yolo11n.onnx",
        "blurb": "Previous generation (2024). Classic head plus NMS. COCO mAP50-95 39.5.",
    },
}
SAMPLES = {"Street with a bus": "bus.jpg", "Two people": "zidane.jpg"}
VIEWS = ["Image", "Webcam", "Video", "Compare models", "How well it works"]

st.set_page_config(page_title="Sightline · YOLO object detection", page_icon="◎", layout="wide")
ui.inject()


@st.cache_resource(show_spinner="Loading model…")
def load_detector(name: str) -> OnnxDetector:
    det = OnnxDetector(MODELS[name]["file"])
    det.warmup()
    return det


def read_upload(file) -> Image.Image:  # noqa: ANN001
    img = Image.open(file)
    return ImageOps.exif_transpose(img).convert("RGB")  # respect phone camera rotation


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### ◎ Sightline")
    st.caption("Real-time object detection with YOLO, running on this server's CPU.")
    ui.side_heading("Model")
    model_name = st.radio("Model", list(MODELS), label_visibility="collapsed", key="model")
    st.caption(MODELS[model_name]["blurb"])
    ui.side_heading("Thresholds")
    conf = st.slider(
        "Confidence",
        0.05,
        0.95,
        0.25,
        0.05,
        help="Hide boxes the model is less sure about than this. Lower finds more, with more mistakes.",
    )
    detector = load_detector(model_name)
    iou = st.slider(
        "Overlap (IoU) for NMS",
        0.1,
        0.9,
        0.45,
        0.05,
        disabled=detector.end2end,
        help="When two boxes of the same class overlap more than this, keep only the stronger one. "
        "YOLO26 never makes duplicate boxes, so it doesn't use this.",
    )
    ui.side_heading("Classes")
    groups = st.multiselect(
        "Groups",
        list(COCO_GROUPS),
        placeholder="All 80 COCO classes",
        help="Only show objects from these groups.",
    )
    picked = st.multiselect(
        "Or pick classes",
        sorted(detector.names),
        placeholder="Any class",
    )
    wanted = {n for g in groups for n in COCO_GROUPS[g]} | set(picked)
    classes = sorted(detector.names.index(n) for n in wanted) if wanted else None
    ui.side_heading("Display")
    show_labels = st.toggle("Labels", value=True)
    show_conf = st.toggle("Confidence on labels", value=True)

ui.hero(
    "Sightline",
    "Find and count everyday objects in photos, webcam snapshots and short videos. "
    "Pre- and post-processing are written in NumPy; the network runs in ONNX Runtime.",
    [model_name, f"{len(detector.names)} classes", "CPU", detector.kind],
)

view = st.segmented_control(
    "View", VIEWS, default="Image", label_visibility="collapsed", key="view"
)
view = view or "Image"


def colours_for(counts: dict[str, int]) -> dict[str, str]:
    return {k: class_colour(detector.names.index(k)) for k in counts}


def show_result(img: Image.Image, key: str) -> None:
    dets = detector.predict(img, conf=conf, iou=iou, classes=classes)
    annotated = draw_detections(img, dets, show_labels=show_labels, show_conf=show_conf)
    left, right = st.columns([1.65, 1], gap="large")
    with left:
        st.image(annotated, width="stretch")
        st.caption(
            f"{img.width} × {img.height} px · resized to {detector.input_shape[1]} px for the model"
        )
    with right:
        counts = dets.counts()
        ui.kpis(
            [
                ("Objects", str(len(dets))),
                ("Classes", str(len(counts))),
                ("Time", f"{dets.timings_ms['total']:.0f} ms"),
            ]
        )
        if counts:
            ui.chips(counts, colours_for(counts))
        else:
            ui.empty("Nothing found above this confidence. Try lowering it in the sidebar.")
        st.markdown("**Where the time went**")
        ui.timing_bar(dets.timings_ms)
        records = dets.to_records()
        if records:
            st.markdown("**Detections**")
            df = pd.DataFrame(records)[["label", "confidence", "x1", "y1", "width", "height"]]
            st.dataframe(
                df,
                hide_index=True,
                width="stretch",
                height=min(36 * (len(df) + 1) + 4, 300),
                column_config={
                    "label": "Object",
                    "confidence": st.column_config.ProgressColumn(
                        "Confidence", min_value=0.0, max_value=1.0, format="%.2f"
                    ),
                    "x1": st.column_config.NumberColumn("Left", format="%d"),
                    "y1": st.column_config.NumberColumn("Top", format="%d"),
                    "width": st.column_config.NumberColumn("Width", format="%d"),
                    "height": st.column_config.NumberColumn("Height", format="%d"),
                },
            )
        buf = io.BytesIO()
        annotated.save(buf, format="PNG")
        st.markdown("**Download**")
        c1, c2, c3 = st.columns(3, gap="small")
        c1.download_button(
            "PNG",
            buf.getvalue(),
            "detections.png",
            "image/png",
            key=f"png-{key}",
            width="stretch",
            icon=":material/download:",
        )
        c2.download_button(
            "CSV",
            pd.DataFrame(records).to_csv(index=False),
            "detections.csv",
            "text/csv",
            key=f"csv-{key}",
            width="stretch",
            disabled=not records,
            icon=":material/download:",
        )
        c3.download_button(
            "JSON",
            json.dumps(dets.to_coco_json(), indent=1),
            "detections.json",
            "application/json",
            key=f"json-{key}",
            help="Boxes in COCO results format, ready for pycocotools.",
            width="stretch",
            disabled=not records,
            icon=":material/download:",
        )


# ---------------------------------------------------------------- views
if view == "Image":
    src_col, up_col = st.columns([1, 2], gap="medium")
    with src_col:
        sample = st.selectbox(
            "Sample photo", list(SAMPLES), help="Or upload your own on the right."
        )
    with up_col:
        uploaded = st.file_uploader(
            "Upload a photo (JPG, PNG or WebP)",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
        )
    image = (
        read_upload(uploaded)
        if uploaded
        else Image.open(ROOT / "app/assets" / SAMPLES[sample]).convert("RGB")
    )
    show_result(image, "img")

elif view == "Webcam":
    st.markdown(
        "Take a snapshot with your camera. The picture is processed on the server and not stored."
    )
    shot = st.camera_input("Webcam snapshot", label_visibility="collapsed")
    if shot:
        show_result(read_upload(shot), "cam")
    else:
        ui.empty("Allow camera access in your browser, then press Take photo.")

elif view == "Video":
    from yolodet.video import make_demo_clip, process_video

    st.markdown(
        "Detect and **track** objects through a short clip. Each object keeps an ID from frame to frame, "
        "so it is counted once, and you can count how many cross a line."
    )
    a, b = st.columns([2, 1], gap="medium")
    with a:
        vid = st.file_uploader(
            "Upload a video (MP4, MOV, WebM, AVI)", type=["mp4", "mov", "webm", "avi", "mkv"]
        )
    with b:
        max_seconds = st.slider(
            "Seconds to process", 2, 20, 8, help="Longer clips take longer on a CPU."
        )
        stride = st.select_slider(
            "Process every",
            options=[1, 2, 3, 4],
            value=2,
            format_func=lambda n: "frame" if n == 1 else f"{n} frames",
        )
    c, d = st.columns([1, 1])
    with c:
        track = st.toggle("Track objects", value=True)
    with d:
        use_line = st.toggle("Count objects crossing a line", value=True, disabled=not track)
    line = None
    if use_line and track:
        orient = st.radio(
            "Line", ["Vertical (left ↔ right)", "Horizontal (up ↕ down)"], horizontal=True
        )
        pos = st.slider("Line position", 0.1, 0.9, 0.5, 0.05, format="%.2f")
        line = (
            LineCounter.vertical(pos)
            if orient.startswith("Vertical")
            else LineCounter.horizontal(pos)
        )
    run = st.button("Run on video" if vid else "Run on the demo clip", type="primary")
    if not vid:
        st.caption("No video uploaded: the demo clip pans across the bus photo.")
    if run:
        tmp = Path(tempfile.mkdtemp())
        if vid:
            src = tmp / f"in{Path(vid.name).suffix or '.mp4'}"
            src.write_bytes(vid.getbuffer())
        else:
            src = make_demo_clip(ROOT / "app/assets/bus.jpg", tmp / "demo.webm")
        import cv2

        cap = cv2.VideoCapture(str(src))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        cap.release()
        bar = st.progress(0.0, text="Processing…")
        limit = int(max_seconds * fps)

        def prog(i: int, n: int) -> None:
            bar.progress(min(1.0, i / max(1, min(n, limit))), text=f"Frame {i} of {min(n, limit)}")

        summary = process_video(
            src,
            tmp / "out.webm",
            detector,
            conf=conf,
            iou=iou,
            classes=classes,
            track=track,
            line=line,
            max_frames=limit,
            stride=stride,
            progress=prog,
        )
        bar.empty()
        st.session_state["video_result"] = (summary, (tmp / "out.webm").read_bytes())
    if "video_result" in st.session_state:
        summary, data = st.session_state["video_result"]
        left, right = st.columns([1.65, 1], gap="large")
        with left:
            st.video(data, format="video/webm")
        with right:
            items = [("Frames", str(summary.frames)), ("Per frame", f"{summary.mean_ms:.0f} ms")]
            if summary.line_forward is not None and summary.line_directions:
                fwd, back = summary.line_directions
                items += [(fwd, str(summary.line_forward)), (back, str(summary.line_backward))]
            ui.kpis(items)
            st.markdown("**Distinct objects seen**" if track else "**Most at once, per class**")
            if summary.unique_counts:
                ui.chips(summary.unique_counts, colours_for(summary.unique_counts))
            else:
                ui.empty("Nothing found. Try a lower confidence.")
            if summary.per_frame:
                frame_df = pd.DataFrame(summary.per_frame).fillna(0).astype(int)
                if not frame_df.empty:
                    st.markdown("**Objects on screen over time**")
                    st.line_chart(frame_df, height=180)
            st.download_button(
                "Annotated video (WebM)",
                data,
                "sightline.webm",
                "video/webm",
                icon=":material/download:",
                width="stretch",
            )

elif view == "Compare models":
    st.markdown("The same photo through both models, with the same thresholds.")
    sample = st.selectbox("Photo", list(SAMPLES), key="cmp_sample")
    up = st.file_uploader("Or upload one", type=["jpg", "jpeg", "png", "webp"], key="cmp_up")
    img = (
        read_upload(up) if up else Image.open(ROOT / "app/assets" / SAMPLES[sample]).convert("RGB")
    )
    cols = st.columns(2, gap="large")
    for col, name in zip(cols, MODELS, strict=True):
        det = load_detector(name)
        cls = sorted(det.names.index(n) for n in wanted) if wanted else None
        r = det.predict(img, conf=conf, iou=iou, classes=cls)
        with col:
            st.markdown(f"#### {name}")
            st.image(
                draw_detections(img, r, show_labels=show_labels, show_conf=show_conf),
                width="stretch",
            )
            ui.kpis(
                [
                    ("Objects", str(len(r))),
                    ("Time", f"{r.timings_ms['total']:.0f} ms"),
                    ("NMS", "no" if det.end2end else "yes"),
                ]
            )
            ui.chips(r.counts(), {k: class_colour(det.names.index(k)) for k in r.counts()})

else:  # How well it works
    st.markdown(
        "Accuracy is measured with **mAP** (mean average precision): for each class, how well the "
        "ranked boxes find every object, averaged over overlap thresholds from 0.50 to 0.95."
    )
    official = pd.DataFrame(
        [
            {
                "Model": "YOLO26n",
                "mAP50-95 (COCO val2017)": 40.9,
                "CPU ONNX ms": 38.9,
                "Params (M)": 2.4,
                "FLOPs (B)": 5.5,
            },
            {
                "Model": "YOLO11n",
                "mAP50-95 (COCO val2017)": 39.5,
                "CPU ONNX ms": 56.1,
                "Params (M)": 2.6,
                "FLOPs (B)": 6.5,
            },
        ]
    )
    st.markdown("**Published by Ultralytics** (COCO val2017, 5,000 images)")
    st.dataframe(official, hide_index=True, width="stretch")
    rows = []
    for name in MODELS:
        p = ROOT / "results" / f"coco128_{name.lower()}.json"
        if p.exists():
            r = json.loads(p.read_text())
            rows.append(
                {
                    "Model": name,
                    "mAP50": r["mAP50"],
                    "mAP50-95": r["mAP50-95"],
                    "Precision": r["precision"],
                    "Recall": r["recall"],
                    "ms per image": r["latency_ms"]["total"],
                }
            )
    if rows:
        st.markdown(
            "**Measured by this project's own evaluator** (COCO128, 128 images, 929 objects)"
        )
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(
            "COCO128 images come from COCO's training set, which these models were trained on, so treat "
            "these numbers as a check that the evaluator is right, not as a benchmark. Ultralytics' own "
            "`yolo val` on the same files gives mAP50-95 0.508 (YOLO11n) and 0.477 (YOLO26n)."
        )
        per = []
        for name in MODELS:
            p = ROOT / "results" / f"coco128_{name.lower()}.json"
            if p.exists():
                for k, v in json.loads(p.read_text())["per_class_ap50_95"].items():
                    per.append({"Class": k, "Model": name, "AP50-95": v})
        if per:
            pdf = pd.DataFrame(per).pivot(index="Class", columns="Model", values="AP50-95")
            pdf = pdf.sort_values(list(MODELS)[0], ascending=False)
            with st.expander("Average precision per class"):
                st.dataframe(
                    pdf.reset_index(),
                    hide_index=True,
                    width="stretch",
                    column_config={
                        m: st.column_config.ProgressColumn(
                            m, min_value=0.0, max_value=1.0, format="%.2f"
                        )
                        for m in MODELS
                    },
                )
    st.markdown(
        "Fine-tuning on your own classes is one command with Ultralytics (see the README); export the "
        "result to ONNX, drop it in `models/`, and this app reads its class names from the file."
    )

st.markdown(
    '<p class="sl-note" style="margin-top:2.2rem">Models: Ultralytics YOLO26n and YOLO11n (AGPL-3.0), '
    "exported to ONNX. Sample photos from the Ultralytics repository. Code and methods in the "
    '<a href="https://github.com/hima1323/yolo-detector">GitHub repository</a>.</p>',
    unsafe_allow_html=True,
)
