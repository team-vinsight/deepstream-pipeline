# pipeline/callbacks.py

from __future__ import annotations

import time

import gi  # pyright: ignore[reportMissingImports]
import pyds

gi.require_version("Gst", "1.0")
from gi.repository import GLib, Gst  # pyright: ignore[reportMissingImports]

from inference.deepstream_meta import extract_outputs
from inference.postprocess import DetectionPostProcessor
from visualization.osd import (
    add_boxes,
    add_text_meta,
)


class FrameProbe:
    """
    DeepStream pad probe callback handler.

    Responsibilities:
        - Extract inference outputs
        - Postprocess detections
        - Draw boxes
        - Draw FPS/stats overlay
    """

    def __init__(
        self,
        conf_threshold: float = 0.25,
        dynamic_classes: set[int] | None = None,
        dynamic_all: bool = False,
    ) -> None:

        self.frame_count = 0
        self.start_time = time.perf_counter()

        self.postprocessor = DetectionPostProcessor(
            conf_threshold=conf_threshold,
            dynamic_classes=dynamic_classes,
            dynamic_all=dynamic_all,
        )

    def get_fps(self) -> float:
        elapsed = max(
            1e-6,
            time.perf_counter() - self.start_time,
        )

        return self.frame_count / elapsed

    def on_frame_probe(
        self,
        pad: Gst.Pad,
        info: Gst.PadProbeInfo,
        user_data,
    ) -> Gst.PadProbeReturn:

        gst_buffer = info.get_buffer()

        if gst_buffer is None:
            return Gst.PadProbeReturn.OK

        batch_meta = pyds.gst_buffer_get_nvds_batch_meta(
            hash(gst_buffer)
        )

        if batch_meta is None:
            return Gst.PadProbeReturn.OK

        frame_list = batch_meta.frame_meta_list

        while frame_list is not None:

            try:
                frame_meta = pyds.NvDsFrameMeta.cast(
                    frame_list.data
                )
            except StopIteration:
                break

            #
            # Obtain frame dimensions
            #

            batch_id = int(frame_meta.batch_id)

            surface = pyds.get_nvds_buf_surface(
                hash(gst_buffer),
                batch_id,
            )

            frame_height = int(surface.shape[0])
            frame_width = int(surface.shape[1])

            dynamic_count = 0
            masked_ratio = 0.0
            boxes: list[
                tuple[int, int, int, int]
            ] = []

            #
            # Extract model outputs
            #

            outputs = extract_outputs(frame_meta)

            if outputs is not None:

                detections, _prototypes = outputs

                (
                    dynamic_count,
                    masked_ratio,
                    boxes,
                ) = (
                    self.postprocessor.get_dynamic_boxes(
                        detections,
                        frame_width,
                        frame_height,
                    )
                )

            #
            # Draw detection boxes
            #

            if boxes:
                add_boxes(
                    batch_meta=batch_meta,
                    frame_meta=frame_meta,
                    boxes=boxes,
                )

            #
            # Draw statistics overlay
            #

            add_text_meta(
                batch_meta=batch_meta,
                frame_meta=frame_meta,
                dynamic_count=dynamic_count,
                masked_ratio=masked_ratio,
                fps=self.get_fps(),
            )

            self.frame_count += 1

            try:
                frame_list = frame_list.next
            except StopIteration:
                break

        return Gst.PadProbeReturn.OK