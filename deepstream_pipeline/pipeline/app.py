# pipeline/app.py

from __future__ import annotations

import sys
from pathlib import Path

import gi  # pyright: ignore[reportMissingImports]

gi.require_version("Gst", "1.0")
from gi.repository import GLib, Gst  # pyright: ignore[reportMissingImports]

from pipeline.callback import FrameProbe
from pipeline.gst_pipeline import GstPipelineBuilder


class DeepStreamApp:
    """
    Main DeepStream application.

    Responsibilities:
        - Build pipeline
        - Attach callbacks
        - Handle bus messages
        - Run GLib main loop
    """

    def __init__(self,device_path: str,config_path: Path,headless: bool = False,) -> None:
        self.device_path = device_path
        self.config_path = config_path
        self.headless = headless
        self.loop: GLib.MainLoop | None = None

        # Build pipeline
        builder = GstPipelineBuilder(device_path=device_path,config_path=config_path,headless=headless,)
        self.pipeline, self.post_caps = (builder.build())

        # Frame processing callback
        self.frame_probe = FrameProbe()
        self._attach_probe()
        self._attach_bus()

    def _attach_probe(self) -> None:
        probe_pad = self.post_caps.get_static_pad("src")
        if probe_pad is None:
            raise RuntimeError("Could not get post_caps src pad")
        probe_pad.add_probe(Gst.PadProbeType.BUFFER,self.frame_probe.on_frame_probe,None,)

    def _attach_bus(self) -> None:
        bus = self.pipeline.get_bus()
        if bus is None:
            raise RuntimeError("Could not get pipeline bus")
        bus.add_signal_watch()
        bus.connect("message",self._on_bus_message,)

    def _on_bus_message(self,_bus: Gst.Bus,message: Gst.Message,) -> None:
        msg_type = message.type
        if msg_type == Gst.MessageType.EOS:
            print("End of stream")
            if self.loop is not None:
                self.loop.quit()
        elif msg_type == Gst.MessageType.ERROR:
            err, debug = ( message.parse_error())
            print(f"GStreamer Error: {err}",file=sys.stderr,)
            if debug:
                print(debug,file=sys.stderr,)
            if self.loop is not None:
                self.loop.quit()
        elif msg_type == Gst.MessageType.WARNING:
            warn, debug = (message.parse_warning())
            print(f"GStreamer Warning: {warn}",file=sys.stderr,)
            if debug:
                print(debug,file=sys.stderr,)

    def run(self) -> None:
        if not self.device_path:
            raise FileNotFoundError("Camera device path is empty")
        if not self.config_path.exists():
            raise FileNotFoundError(f"nvinfer config not found: "f"{self.config_path}")
        self.loop = GLib.MainLoop()
        print("Starting pipeline...")
        self.pipeline.set_state(Gst.State.PLAYING)
        try:
            self.loop.run()
        except KeyboardInterrupt:
            print("\nKeyboard interrupt received")
        finally:
            print("Stopping pipeline...")
            self.pipeline.set_state(Gst.State.NULL)