"""COCO class names in the order used by the 80-class YOLO models."""

from __future__ import annotations

COCO_NAMES: tuple[str, ...] = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
)

# Broad groups used by the demo's class filter.
COCO_GROUPS: dict[str, tuple[str, ...]] = {
    "People": ("person",),
    "Vehicles": ("bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat"),
    "Street": ("traffic light", "fire hydrant", "stop sign", "parking meter", "bench"),
    "Animals": (
        "bird",
        "cat",
        "dog",
        "horse",
        "sheep",
        "cow",
        "elephant",
        "bear",
        "zebra",
        "giraffe",
    ),
    "Accessories": ("backpack", "umbrella", "handbag", "tie", "suitcase"),
    "Sports": (
        "frisbee",
        "skis",
        "snowboard",
        "sports ball",
        "kite",
        "baseball bat",
        "baseball glove",
        "skateboard",
        "surfboard",
        "tennis racket",
    ),
    "Kitchen": ("bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl"),
    "Food": (
        "banana",
        "apple",
        "sandwich",
        "orange",
        "broccoli",
        "carrot",
        "hot dog",
        "pizza",
        "donut",
        "cake",
    ),
    "Furniture": ("chair", "couch", "potted plant", "bed", "dining table", "toilet"),
    "Electronics": ("tv", "laptop", "mouse", "remote", "keyboard", "cell phone"),
    "Appliances": ("microwave", "oven", "toaster", "sink", "refrigerator"),
    "Indoor": ("book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"),
}


def parse_names(raw: str | None) -> tuple[str, ...]:
    """Parse the ``names`` entry Ultralytics writes into ONNX metadata.

    The value is a Python dict literal such as ``{0: 'person', 1: 'bicycle'}``.
    Falls back to the COCO names when the entry is missing or malformed.
    """
    if not raw:
        return COCO_NAMES
    import ast

    try:
        mapping = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return COCO_NAMES
    if not isinstance(mapping, dict) or not mapping:
        return COCO_NAMES
    return tuple(str(mapping[k]) for k in sorted(mapping))
