# visualization/osd.py

from __future__ import annotations

import pyds


def add_boxes(
    batch_meta: pyds.NvDsBatchMeta,
    frame_meta: pyds.NvDsFrameMeta,
    boxes: list[tuple[int, int, int, int]],
    class_id: int = 0,
) -> None:
    """
    Draw bounding boxes using DeepStream object metadata.

    Args:
        batch_meta:
            DeepStream batch metadata

        frame_meta:
            DeepStream frame metadata

        boxes:
            [(x1, y1, x2, y2), ...]

        class_id:
            Metadata class id
    """

    for x1, y1, x2, y2 in boxes:

        obj_meta = pyds.nvds_acquire_obj_meta_from_pool(
            batch_meta
        )

        obj_meta.class_id = class_id

        obj_meta.rect_params.left = float(x1)
        obj_meta.rect_params.top = float(y1)

        obj_meta.rect_params.width = float(
            max(1, x2 - x1)
        )

        obj_meta.rect_params.height = float(
            max(1, y2 - y1)
        )

        # border
        obj_meta.rect_params.border_width = 2

        obj_meta.rect_params.border_color.set(
            1.0,  # red
            0.0,
            0.0,
            1.0,
        )

        # transparent fill
        obj_meta.rect_params.has_bg_color = 0

        pyds.nvds_add_obj_meta_to_frame(
            frame_meta,
            obj_meta,
            None,
        )


def add_labeled_boxes(
    batch_meta: pyds.NvDsBatchMeta,
    frame_meta: pyds.NvDsFrameMeta,
    detections: list[
        tuple[int, int, int, int, str]
    ],
    class_id: int = 0,
) -> None:
    """
    Draw boxes with labels.

    detections:

        [
            (x1,y1,x2,y2,"person"),
            (x1,y1,x2,y2,"car"),
        ]
    """

    for x1, y1, x2, y2, label in detections:

        obj_meta = pyds.nvds_acquire_obj_meta_from_pool(
            batch_meta
        )

        obj_meta.class_id = class_id

        obj_meta.rect_params.left = float(x1)
        obj_meta.rect_params.top = float(y1)

        obj_meta.rect_params.width = float(
            max(1, x2 - x1)
        )

        obj_meta.rect_params.height = float(
            max(1, y2 - y1)
        )

        obj_meta.rect_params.border_width = 2

        obj_meta.rect_params.border_color.set(
            0.0,
            1.0,
            0.0,
            1.0,
        )

        obj_meta.text_params.display_text = label

        obj_meta.text_params.x_offset = x1
        obj_meta.text_params.y_offset = max(
            0,
            y1 - 10,
        )

        obj_meta.text_params.font_params.font_name = (
            "Serif"
        )

        obj_meta.text_params.font_params.font_size = 12

        obj_meta.text_params.font_params.font_color.set(
            1.0,
            1.0,
            1.0,
            1.0,
        )

        obj_meta.text_params.set_bg_clr = 1

        obj_meta.text_params.text_bg_clr.set(
            0.0,
            0.0,
            0.0,
            0.8,
        )

        pyds.nvds_add_obj_meta_to_frame(
            frame_meta,
            obj_meta,
            None,
        )


def add_text_meta(
    batch_meta: pyds.NvDsBatchMeta,
    frame_meta: pyds.NvDsFrameMeta,
    dynamic_count: int,
    masked_ratio: float,
    fps: float,
) -> None:
    """
    Draw top-left statistics overlay.
    """

    display_meta = (
        pyds.nvds_acquire_display_meta_from_pool(
            batch_meta
        )
    )

    display_meta.num_labels = 1

    text_params = display_meta.text_params[0]

    text_params.display_text = (
        f"Dynamic objects: {dynamic_count}  "
        f"Masked area: {masked_ratio:.2f}%  "
        f"FPS: {fps:.2f}"
    )

    text_params.x_offset = 20
    text_params.y_offset = 30

    text_params.font_params.font_name = "Serif"

    text_params.font_params.font_size = 14

    text_params.font_params.font_color.set(
        1.0,
        1.0,
        1.0,
        1.0,
    )

    text_params.set_bg_clr = 1

    text_params.text_bg_clr.set(
        0.0,
        0.0,
        0.0,
        0.6,
    )

    pyds.nvds_add_display_meta_to_frame(
        frame_meta,
        display_meta,
    )


def add_custom_text(
    batch_meta: pyds.NvDsBatchMeta,
    frame_meta: pyds.NvDsFrameMeta,
    text: str,
    x: int = 20,
    y: int = 30,
) -> None:
    """
    Generic text overlay helper.
    """

    display_meta = (
        pyds.nvds_acquire_display_meta_from_pool(
            batch_meta
        )
    )

    display_meta.num_labels = 1

    text_params = display_meta.text_params[0]

    text_params.display_text = text

    text_params.x_offset = x
    text_params.y_offset = y

    text_params.font_params.font_name = "Serif"

    text_params.font_params.font_size = 14

    text_params.font_params.font_color.set(
        1.0,
        1.0,
        1.0,
        1.0,
    )

    text_params.set_bg_clr = 1

    text_params.text_bg_clr.set(
        0.0,
        0.0,
        0.0,
        0.6,
    )

    pyds.nvds_add_display_meta_to_frame(
        frame_meta,
        display_meta,
    )