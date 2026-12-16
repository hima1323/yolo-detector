"""Streamlit AppTest smoke tests: every view renders without exceptions."""

from pathlib import Path

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")
APP = str(Path(__file__).resolve().parent / "streamlit_app.py")


def _run(view: str | None = None, model: str | None = None):
    at = st_testing.AppTest.from_file(APP, default_timeout=120)
    if view:
        at.session_state["view"] = view
    if model:
        at.session_state["model"] = model
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_image_view_finds_bus():
    at = _run()
    text = " ".join(m.value for m in at.markdown)
    assert "bus" in text and "person" in text


@pytest.mark.parametrize("view", ["Webcam", "Compare models", "How well it works", "Video"])
def test_other_views(view):
    _run(view)


def test_yolo11_model():
    _run(model="YOLO11n")


def test_video_demo_clip_runs():
    at = _run("Video")
    at.button[0].click().run()
    assert not at.exception
    assert any("Distinct objects" in m.value for m in at.markdown)
