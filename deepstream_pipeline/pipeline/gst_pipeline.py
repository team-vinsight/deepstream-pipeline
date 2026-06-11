# pipeline/gst_pipeline.py

from __future__ import annotations
from pathlib import Path
import gi  # pyright: ignore[reportMissingImports]
gi.require_version("Gst", "1.0")
from gi.repository import GLib, Gst  # pyright: ignore[reportMissingImports]

from config import (
    NETWORK_HEIGHT,
    NETWORK_WIDTH,
    SOURCE_FRAMERATE,
    SOURCE_HEIGHT,
    SOURCE_WIDTH,
)

class GstPipelineBuilder:
    """
    Builds the DeepStream pipeline.

    Pipeline:

        v4l2src
            ↓
        capsfilter
            ↓
        queue
            ↓
        videoconvert
            ↓
        capsfilter
            ↓
        nvvideoconvert
            ↓
        capsfilter
            ↓
        nvstreammux
            ↓
        nvinfer
            ↓
        nvvideoconvert
            ↓
        capsfilter
            ↓
        nvdsosd
            ↓
        sink
    """

    def __init__(self,device_path: str,config_path: Path,headless: bool,) -> None:
        self.device_path = device_path
        self.config_path = config_path
        self.headless = headless
        Gst.init(None)

    def build(self,) -> tuple[Gst.Pipeline, Gst.Element]:
        """
        Returns:

            pipeline
            probe_source_pad_element

        The returned element is the post_caps element,
        whose src pad can be used for attaching probes.
        """
        pipeline = Gst.Pipeline.new("deepstream-pipeline")
        if pipeline is None:
            raise RuntimeError("Could not create pipeline")

        source = Gst.ElementFactory.make(
            "v4l2src",
            "source",
        )

        source_caps = Gst.ElementFactory.make(
            "capsfilter",
            "source-caps",
        )

        queue = Gst.ElementFactory.make(
            "queue",
            "queue",
        )

        video_convert = Gst.ElementFactory.make(
            "videoconvert",
            "video-convert",
        )

        video_caps = Gst.ElementFactory.make(
            "capsfilter",
            "video-caps",
        )

        convert = Gst.ElementFactory.make(
            "nvvideoconvert",
            "convert",
        )

        capsfilter = Gst.ElementFactory.make(
            "capsfilter",
            "capsfilter",
        )

        streammux = Gst.ElementFactory.make(
            "nvstreammux",
            "streammux",
        )

        nvinfer = Gst.ElementFactory.make(
            "nvinfer",
            "nvinfer",
        )

        post_convert = Gst.ElementFactory.make(
            "nvvideoconvert",
            "post-convert",
        )

        post_caps = Gst.ElementFactory.make(
            "capsfilter",
            "post-caps",
        )

        nvdsosd = Gst.ElementFactory.make(
            "nvdsosd",
            "nvdsosd",
        )

        sink = (
            Gst.ElementFactory.make(
                "fakesink",
                "sink",
            )
            if self.headless
            else Gst.ElementFactory.make(
                "nveglglessink",
                "sink",
            )
        )

        elements = [
            source,
            source_caps,
            queue,
            video_convert,
            video_caps,
            convert,
            capsfilter,
            streammux,
            nvinfer,
            post_convert,
            post_caps,
            nvdsosd,
            sink,
        ]

        if any(e is None for e in elements):
            raise RuntimeError(
                "Failed to create one or more GStreamer elements"
            )

        # Configure elements
        source.set_property(
            "device",
            self.device_path,
        )

        nvinfer.set_property(
            "config-file-path",
            str(self.config_path),
        )

        source_caps.set_property(
            "caps",
            Gst.Caps.from_string(
                f"video/x-raw,"
                f"format=YUY2,"
                f"width={SOURCE_WIDTH},"
                f"height={SOURCE_HEIGHT},"
                f"framerate={SOURCE_FRAMERATE}/1"
            ),
        )

        video_caps.set_property(
            "caps",
            Gst.Caps.from_string(
                "video/x-raw, format=NV12"
            ),
        )

        capsfilter.set_property(
            "caps",
            Gst.Caps.from_string(
                "video/x-raw(memory:NVMM), format=NV12"
            ),
        )

        post_caps.set_property(
            "caps",
            Gst.Caps.from_string(
                "video/x-raw(memory:NVMM), format=RGBA"
            ),
        )

        streammux.set_property(
            "width",
            NETWORK_WIDTH,
        )

        streammux.set_property(
            "height",
            NETWORK_HEIGHT,
        )

        streammux.set_property(
            "batch-size",
            1,
        )

        streammux.set_property(
            "batched-push-timeout",
            40000,
        )

        streammux.set_property(
            "live-source",
            1,
        )

        sink.set_property(
            "sync",
            False,
        )

        sink.set_property(
            "qos",
            False,
        )

        #
        # Add elements
        #

        for element in elements:
            pipeline.add(element)

        #
        # Link normal elements
        #

        if not source.link(source_caps):
            raise RuntimeError(
                "Could not link source -> source_caps"
            )

        if not source_caps.link(queue):
            raise RuntimeError(
                "Could not link source_caps -> queue"
            )

        if not queue.link(video_convert):
            raise RuntimeError(
                "Could not link queue -> video_convert"
            )

        if not video_convert.link(video_caps):
            raise RuntimeError(
                "Could not link video_convert -> video_caps"
            )

        if not video_caps.link(convert):
            raise RuntimeError(
                "Could not link video_caps -> convert"
            )

        if not convert.link(capsfilter):
            raise RuntimeError(
                "Could not link convert -> capsfilter"
            )

        #
        # Link capsfilter -> nvstreammux
        #

        streammux_sink_pad = (
            streammux.request_pad_simple(
                "sink_0"
            )
        )

        if streammux_sink_pad is None:
            raise RuntimeError(
                "Could not get nvstreammux sink_0 pad"
            )

        caps_src_pad = (
            capsfilter.get_static_pad("src")
        )

        if caps_src_pad is None:
            raise RuntimeError(
                "Could not get capsfilter src pad"
            )

        if (
            caps_src_pad.link(
                streammux_sink_pad
            )
            != Gst.PadLinkReturn.OK
        ):
            raise RuntimeError(
                "Could not link capsfilter -> nvstreammux"
            )

        #
        # Remaining links
        #

        if not streammux.link(nvinfer):
            raise RuntimeError(
                "Could not link streammux -> nvinfer"
            )

        if not nvinfer.link(post_convert):
            raise RuntimeError(
                "Could not link nvinfer -> post-convert"
            )

        if not post_convert.link(post_caps):
            raise RuntimeError(
                "Could not link post-convert -> post-caps"
            )

        if not post_caps.link(nvdsosd):
            raise RuntimeError(
                "Could not link post-caps -> nvdsosd"
            )

        if not nvdsosd.link(sink):
            raise RuntimeError(
                "Could not link nvdsosd -> sink"
            )

        return pipeline, post_caps