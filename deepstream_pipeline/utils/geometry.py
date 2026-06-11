# utils/geometry.py

from __future__ import annotations

import numpy as np


def letterbox_params(
    width: int,
    height: int,
    target_width: int,
    target_height: int,
) -> tuple[float, float, float, int, int]:
    """
    Compute letterbox resize parameters.

    Returns:
        scale
        pad_left
        pad_top
        resized_width
        resized_height
    """
    scale = min(
        target_width / width,
        target_height / height,
    )

    resized_width = int(round(width * scale))
    resized_height = int(round(height * scale))

    pad_left = (target_width - resized_width) / 2.0
    pad_top = (target_height - resized_height) / 2.0

    return (
        scale,
        pad_left,
        pad_top,
        resized_width,
        resized_height,
    )


def box_iou(
    box: np.ndarray,
    boxes: np.ndarray,
) -> np.ndarray:
    """
    Compute IoU between one box and many boxes.

    Args:
        box: shape (4,) -> [x1, y1, x2, y2]
        boxes: shape (N, 4)

    Returns:
        shape (N,)
    """

    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])

    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])

    inter_w = np.maximum(0.0, x2 - x1)
    inter_h = np.maximum(0.0, y2 - y1)

    intersection = inter_w * inter_h

    area_box = max(
        0.0,
        (box[2] - box[0]) * (box[3] - box[1]),
    )

    area_boxes = np.maximum(
        0.0,
        (boxes[:, 2] - boxes[:, 0])
        * (boxes[:, 3] - boxes[:, 1]),
    )

    union = area_box + area_boxes - intersection

    return np.where(
        union > 0.0,
        intersection / union,
        0.0,
    )


def nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.5,
    max_detections: int = 50,
) -> list[int]:
    """
    Non-Maximum Suppression.

    Args:
        boxes: shape (N, 4)
        scores: shape (N,)
        iou_threshold: IoU suppression threshold
        max_detections: maximum detections to keep

    Returns:
        List of kept indices.
    """

    if boxes.size == 0:
        return []

    order = scores.argsort()[::-1]

    keep: list[int] = []

    while (
        order.size > 0
        and len(keep) < max_detections
    ):
        current = int(order[0])
        keep.append(current)

        if order.size == 1:
            break

        remaining = order[1:]

        ious = box_iou(
            boxes[current],
            boxes[remaining],
        )

        order = remaining[
            ious <= iou_threshold
        ]

    return keep


def xywh_to_xyxy(
    cx: float,
    cy: float,
    width: float,
    height: float,
) -> tuple[float, float, float, float]:
    """
    Convert center-format box to corner-format.

    Input:
        cx, cy, w, h

    Output:
        x1, y1, x2, y2
    """

    x1 = cx - width / 2.0
    y1 = cy - height / 2.0

    x2 = cx + width / 2.0
    y2 = cy + height / 2.0

    return x1, y1, x2, y2


def clip_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    image_width: int,
    image_height: int,
) -> tuple[int, int, int, int]:
    """
    Clip a box to image boundaries.
    """

    x1 = max(0, min(image_width, int(round(x1))))
    y1 = max(0, min(image_height, int(round(y1))))

    x2 = max(0, min(image_width, int(round(x2))))
    y2 = max(0, min(image_height, int(round(y2))))

    return x1, y1, x2, y2


def scale_box_from_letterbox(
    x1_model: float,
    y1_model: float,
    x2_model: float,
    y2_model: float,
    scale: float,
    pad_left: float,
    pad_top: float,
    frame_width: int,
    frame_height: int,
) -> tuple[int, int, int, int]:
    """
    Convert a box from letterboxed network coordinates
    back to original image coordinates.
    """

    x1 = (x1_model - pad_left) / scale
    y1 = (y1_model - pad_top) / scale

    x2 = (x2_model - pad_left) / scale
    y2 = (y2_model - pad_top) / scale

    return clip_box(
        x1,
        y1,
        x2,
        y2,
        frame_width,
        frame_height,
    )