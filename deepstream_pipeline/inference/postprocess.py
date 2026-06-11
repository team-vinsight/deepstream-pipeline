# inference/postprocess.py

from __future__ import annotations

from typing import Iterable

import numpy as np

from config import (
    DYNAMIC_CLASS_IDS,
    NETWORK_HEIGHT,
    NETWORK_WIDTH,
)


class DetectionPostProcessor:
    """
    Post-process YOLO detections and return
    dynamic-object bounding boxes.

    Expected detection format:

        [cx, cy, w, h, conf, class_id, ...]

    or

        [cx, cy, w, h, conf, ...]

    depending on your model/export.

    If your YOLO export stores class scores instead of
    a direct class_id field, modify _get_class_id().
    """

    def __init__(
        self,
        conf_threshold: float = 0.25,
        dynamic_classes: Iterable[int] | None = None,
        dynamic_all: bool = False,
    ) -> None:
        self.conf_threshold = conf_threshold

        self.dynamic_classes = set(
            dynamic_classes or DYNAMIC_CLASS_IDS
        )

        self.dynamic_all = dynamic_all

    def get_dynamic_boxes(
        self,
        detections: np.ndarray,
        frame_width: int,
        frame_height: int,
    ) -> tuple[int, float, list[tuple[int, int, int, int]]]:
        """
        Returns:

            dynamic_count
            masked_ratio (always 0.0 currently)
            boxes

        boxes format:

            [(x1,y1,x2,y2), ...]
        """

        if detections.ndim != 2:
            return 0, 0.0, []

        dynamic_count = 0

        boxes: list[
            tuple[int, int, int, int]
        ] = []

        for det in detections:

            if det.size < 6:
                continue

            confidence = float(det[4])

            if confidence < self.conf_threshold:
                continue

            class_id = self._get_class_id(det)

            if not self.dynamic_all:
                if class_id not in self.dynamic_classes:
                    continue

            x1, y1, x2, y2 = self._det_to_box(
                det,
                frame_width,
                frame_height,
            )

            boxes.append(
                (
                    x1,
                    y1,
                    x2,
                    y2,
                )
            )

            dynamic_count += 1

        masked_ratio = 0.0

        return (
            dynamic_count,
            masked_ratio,
            boxes,
        )

    def _get_class_id(
        self,
        det: np.ndarray,
    ) -> int:
        """
        Extract class id from detection.

        Current assumption:

            [cx cy w h conf class_id ...]

        If your model outputs class scores
        instead of class_id, replace with:

            class_scores = det[5:85]
            return int(np.argmax(class_scores))
        """

        return int(det[5])

    def _det_to_box(
        self,
        det: np.ndarray,
        frame_width: int,
        frame_height: int,
    ) -> tuple[int, int, int, int]:
        """
        Convert YOLO detection to image-space box.
        """

        cx, cy, w, h = map(
            float,
            det[:4],
        )

        # normalized coordinates
        if max(cx, cy, w, h) <= 1.5:
            cx *= NETWORK_WIDTH
            cy *= NETWORK_HEIGHT
            w *= NETWORK_WIDTH
            h *= NETWORK_HEIGHT

        x1 = int(cx - (w / 2))
        y1 = int(cy - (h / 2))

        x2 = int(cx + (w / 2))
        y2 = int(cy + (h / 2))

        x1 = max(
            0,
            min(frame_width - 1, x1),
        )

        y1 = max(
            0,
            min(frame_height - 1, y1),
        )

        x2 = max(
            0,
            min(frame_width - 1, x2),
        )

        y2 = max(
            0,
            min(frame_height - 1, y2),
        )

        return (
            x1,
            y1,
            x2,
            y2,
        )