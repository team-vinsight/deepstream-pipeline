import argparse
import ctypes
import math
import platform
import sys
import time
from pathlib import Path

import cv2
import gi
import numpy as np


gi.require_version("Gst", "1.0")
from gi.repository import GLib, Gst

import pyds


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_VIDEO = REPO_ROOT / "media" / "car.mp4"
DEFAULT_CONFIG = REPO_ROOT / "configs" / "deepstream" / "config_infer_yolo26n_seg.txt"
DYNAMIC_CLASS_IDS = {0, 1, 2, 3, 5, 6, 7, 8}
NETWORK_WIDTH = 640
NETWORK_HEIGHT = 640


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DeepStream dynamic-object masking viewer")
    parser.add_argument("--video", default=str(DEFAULT_VIDEO), help="Path to input video")
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG),
        help="Path to nvinfer config file",
    )
    parser.add_argument(
        "--mode",
        choices=["viewer", "perf"],
        default="viewer",
        help="`viewer` shows output; `perf` runs headless with fakesink and prints throughput stats",
    )
    parser.add_argument("--mask-threshold", type=float, default=0.5, help="Mask threshold")
    parser.add_argument("--conf-threshold", type=float, default=0.25, help="Detection confidence threshold")
    parser.add_argument(
        "--nms-iou",
        type=float,
        default=0.5,
        help="IoU threshold for NMS (reduces flicker/duplicates)",
    )
    parser.add_argument(
        "--max-dets",
        type=int,
        default=50,
        help="Max detections kept per frame after NMS",
    )
    parser.add_argument(
        "--min-box-area",
        type=float,
        default=50.0,
        help="Minimum box area in model space to keep",
    )
    parser.add_argument(
        "--dynamic-classes",
        default=None,
        help="Comma-separated class ids to mask (overrides defaults)",
    )
    parser.add_argument(
        "--dynamic-all",
        action="store_true",
        help="Mask all classes (ignore class-id filter)",
    )
    parser.add_argument(
        "--disable-mask",
        action="store_true",
        help="Disable dynamic-object masking (useful for crash isolation)",
    )
    parser.add_argument(
        "--perf-interval",
        type=float,
        default=2.0,
        help="Seconds between performance logs in perf mode",
    )
    parser.add_argument(
        "--dump-tensors",
        action="store_true",
        help="Print tensor layer names and shapes for debugging",
    )
    parser.add_argument(
        "--dump-frames",
        type=int,
        default=1,
        help="How many frames to dump tensor info for",
    )
    parser.add_argument(
        "--dump-dets",
        action="store_true",
        help="Print detection stats for debugging",
    )
    parser.add_argument(
        "--dump-det-count",
        type=int,
        default=5,
        help="How many detections to print per frame when dumping",
    )
    return parser.parse_args()


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def _letterbox_params(
    width: int,
    height: int,
    target_width: int,
    target_height: int,
) -> tuple[float, float, float, int, int]:
    scale = min(target_width / width, target_height / height)
    resized_width = int(round(width * scale))
    resized_height = int(round(height * scale))
    pad_left = (target_width - resized_width) / 2.0
    pad_top = (target_height - resized_height) / 2.0
    return scale, pad_left, pad_top, resized_width, resized_height


def _layer_to_numpy(layer: pyds.NvDsInferLayerInfo) -> np.ndarray:
    dims = layer.inferDims if hasattr(layer, "inferDims") else layer.dims
    shape = [int(dims.d[i]) for i in range(int(dims.numDims))]
    if not shape:
        return np.empty((0,), dtype=np.float32)

    if any(dim <= 0 for dim in shape):
        return np.empty((0,), dtype=np.float32)

    num_elements = int(math.prod(shape))
    if num_elements <= 0 or num_elements > 50_000_000:
        return np.empty((0,), dtype=np.float32)

    data_type = int(layer.dataType)
    ptr = pyds.get_ptr(layer.buffer)
    if not ptr:
        return np.empty((0,), dtype=np.float32)

    if data_type == 0:
        raw_ptr = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_float))
        arr = np.ctypeslib.as_array(raw_ptr, shape=(num_elements,)).astype(np.float32, copy=False)
    elif data_type == 1:
        raw_ptr = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint16))
        arr_u16 = np.ctypeslib.as_array(raw_ptr, shape=(num_elements,))
        arr = arr_u16.view(np.float16).astype(np.float32)
    elif data_type == 2:
        raw_ptr = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_int8))
        arr = np.ctypeslib.as_array(raw_ptr, shape=(num_elements,)).astype(np.float32)
    elif data_type == 3:
        raw_ptr = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_int32))
        arr = np.ctypeslib.as_array(raw_ptr, shape=(num_elements,)).astype(np.float32)
    else:
        return np.empty((0,), dtype=np.float32)

    return arr.reshape(shape)


def _normalize_detection_tensor(values: np.ndarray) -> np.ndarray:
    if values.ndim == 3 and values.shape[0] == 1:
        values = values[0]
    if values.ndim == 3 and values.shape[0] < values.shape[2] and values.shape[0] < 200:
        values = values.reshape(values.shape[0], -1).T
    if values.ndim == 2 and values.shape[0] < values.shape[1] and values.shape[0] < 200:
        values = values.T
    return values


def _normalize_proto_tensor(values: np.ndarray) -> np.ndarray:
    if values.ndim == 4 and values.shape[0] == 1:
        values = values[0]
    return values


def _is_proto_tensor(values: np.ndarray) -> bool:
    if values.ndim == 4 and values.shape[0] == 1:
        values = values[0]
    return values.ndim == 3 and values.shape[0] <= 128 and values.shape[1] == values.shape[2]


def _is_det_tensor(values: np.ndarray) -> bool:
    if values.ndim == 3 and values.shape[0] == 1:
        values = values[0]
    if values.ndim != 2:
        return False
    return values.shape[1] >= 6


def _box_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter_w = np.maximum(0.0, x2 - x1)
    inter_h = np.maximum(0.0, y2 - y1)
    inter = inter_w * inter_h
    area_box = max(0.0, (box[2] - box[0]) * (box[3] - box[1]))
    area_boxes = np.maximum(0.0, (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
    union = area_box + area_boxes - inter
    return np.where(union > 0.0, inter / union, 0.0)


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float, max_dets: int) -> list[int]:
    if boxes.size == 0:
        return []
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0 and len(keep) < max_dets:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        ious = _box_iou(boxes[i], boxes[order[1:]])
        order = order[1:][ious <= iou_thresh]
    return keep


class DeepStreamDynamicMaskApp:
    def __init__(
        self,
        video_path: Path,
        config_path: Path,
        conf_threshold: float,
        mask_threshold: float,
        mode: str,
        perf_interval: float,
        disable_mask: bool,
        dump_tensors: bool,
        dump_frames: int,
        dump_dets: bool,
        dump_det_count: int,
        dynamic_classes: set[int] | None,
        dynamic_all: bool,
        nms_iou: float,
        max_dets: int,
        min_box_area: float,
    ) -> None:
        self.video_path = video_path
        self.config_path = config_path
        self.conf_threshold = conf_threshold
        self.mask_threshold = mask_threshold
        self.mode = mode
        self.perf_interval = max(0.25, perf_interval)
        self.is_perf_mode = self.mode == "perf"
        self.disable_mask = disable_mask
        self.dump_tensors = dump_tensors
        self.dump_frames = max(0, dump_frames)
        self.dumped_frames = 0
        self.dump_dets = dump_dets
        self.dump_det_count = max(0, dump_det_count)
        self.dynamic_classes = dynamic_classes
        self.dynamic_all = dynamic_all
        self.nms_iou = max(0.0, min(1.0, nms_iou))
        self.max_dets = max(1, max_dets)
        self.min_box_area = max(0.0, min_box_area)

        self.frame_count = 0
        self.start_time = time.perf_counter()
        self.last_perf_report_time = self.start_time
        self.source_linked = False

        Gst.init(None)
        self.loop: GLib.MainLoop | None = None

        self.pipeline = Gst.Pipeline.new("deepstream-mask-pipeline")
        if self.pipeline is None:
            raise RuntimeError("Could not create GStreamer pipeline")

        self.filesrc = Gst.ElementFactory.make("filesrc", "filesrc")
        self.decodebin = None
        self.qtdemux = None
        self.h264parse = None
        self.sw_decoder = None
        self.sw_decoder_name = None
        self.use_explicit_decoder = False

        # Prefer explicit software decode to avoid nvv4l2decoder crashes.
        for candidate in ("avdec_h264", "openh264dec"):
            if Gst.ElementFactory.find(candidate) is not None:
                self.sw_decoder_name = candidate
                self.use_explicit_decoder = True
                break

        if self.use_explicit_decoder:
            self.qtdemux = Gst.ElementFactory.make("qtdemux", "qtdemux")
            self.h264parse = Gst.ElementFactory.make("h264parse", "h264parse")
            self.sw_decoder = Gst.ElementFactory.make(self.sw_decoder_name, "sw-decoder")
        else:
            self.decodebin = Gst.ElementFactory.make("decodebin", "decodebin")
        self.streammux = Gst.ElementFactory.make("nvstreammux", "streammux")
        # queue + converter to ensure upstream buffers are converted to NVMM
        self.dec_queue = Gst.ElementFactory.make("queue", "dec-queue")
        self.dec_to_nv = Gst.ElementFactory.make("nvvideoconvert", "dec-to-nv")
        self.dec_capsfilter = Gst.ElementFactory.make("capsfilter", "dec-caps")
        self.pgie = Gst.ElementFactory.make("nvinfer", "primary-inference")
        self.pre_convert = Gst.ElementFactory.make("nvvideoconvert", "preconvert")
        self.convert = Gst.ElementFactory.make("nvvideoconvert", "convert")
        self.capsfilter = Gst.ElementFactory.make("capsfilter", "capsfilter")
        self.osd = None if self.is_perf_mode else Gst.ElementFactory.make("nvdsosd", "onscreendisplay")
        self.transform = None
        if (not self.is_perf_mode) and platform.machine() == "aarch64":
            self.transform = Gst.ElementFactory.make("nvegltransform", "nvegltransform")
        if self.is_perf_mode:
            self.sink = Gst.ElementFactory.make("fakesink", "perf-sink")
        else:
            self.sink = Gst.ElementFactory.make("nveglglessink", "videosink")

        required = [
            self.filesrc,
            self.streammux,
            self.dec_queue,
            self.dec_to_nv,
            self.dec_capsfilter,
            self.pgie,
            self.pre_convert,
            self.convert,
            self.capsfilter,
            self.sink,
        ]
        if self.use_explicit_decoder:
            required.extend([self.qtdemux, self.h264parse, self.sw_decoder])
        else:
            required.append(self.decodebin)
        if self.osd is not None:
            required.append(self.osd)
        if any(elem is None for elem in required):
            raise RuntimeError("Failed to create one or more required GStreamer elements")

        self._configure_elements()
        self._build_pipeline()
        self._attach_callbacks()

    def _configure_elements(self) -> None:
        # filesrc + demux config
        self.filesrc.set_property("location", str(self.video_path.resolve()))

        self.streammux.set_property("width", NETWORK_WIDTH)
        self.streammux.set_property("height", NETWORK_HEIGHT)
        self.streammux.set_property("batch-size", 1)
        self.streammux.set_property("batched-push-timeout", 40000)

        try:
            unified_mem = int(pyds.NVBUF_MEM_CUDA_UNIFIED)
            for elem in (self.streammux, self.dec_to_nv, self.pre_convert, self.convert):
                elem.set_property("nvbuf-memory-type", unified_mem)
        except Exception:
            pass

        self.pgie.set_property("config-file-path", str(self.config_path))

        caps = Gst.Caps.from_string("video/x-raw(memory:NVMM), format=RGBA")
        self.capsfilter.set_property("caps", caps)

        dec_caps = Gst.Caps.from_string("video/x-raw(memory:NVMM), format=NV12")
        self.dec_capsfilter.set_property("caps", dec_caps)

        self.sink.set_property("sync", False)
        self.sink.set_property("qos", False)

    def _build_pipeline(self) -> None:
        self.pipeline.add(self.filesrc)
        if self.use_explicit_decoder:
            self.pipeline.add(self.qtdemux)
            self.pipeline.add(self.h264parse)
            self.pipeline.add(self.sw_decoder)
        else:
            self.pipeline.add(self.decodebin)
        self.pipeline.add(self.dec_queue)
        self.pipeline.add(self.dec_to_nv)
        self.pipeline.add(self.dec_capsfilter)
        self.pipeline.add(self.streammux)
        self.pipeline.add(self.pre_convert)
        self.pipeline.add(self.pgie)
        self.pipeline.add(self.convert)
        self.pipeline.add(self.capsfilter)
        if self.osd is not None:
            self.pipeline.add(self.osd)
        if self.transform is not None:
            self.pipeline.add(self.transform)
        self.pipeline.add(self.sink)

        # Try to link the main processing chain. If linking fails, print pad diagnostics
        if self.use_explicit_decoder:
            if not Gst.Element.link(self.filesrc, self.qtdemux):
                raise RuntimeError("Could not link filesrc -> qtdemux")
            if not Gst.Element.link(self.h264parse, self.sw_decoder):
                raise RuntimeError("Could not link h264parse -> sw_decoder")
            if not Gst.Element.link(self.sw_decoder, self.dec_queue):
                raise RuntimeError("Could not link sw_decoder -> dec_queue")
        else:
            # Link filesrc -> decodebin (decodebin pads linked dynamically)
            if not Gst.Element.link(self.filesrc, self.decodebin):
                raise RuntimeError("Could not link filesrc -> decodebin")

        # Link decode output -> queue -> dec_to_nv -> dec_capsfilter
        if not Gst.Element.link(self.dec_queue, self.dec_to_nv):
            raise RuntimeError("Could not link queue->dec_to_nv")
        if not Gst.Element.link(self.dec_to_nv, self.dec_capsfilter):
            raise RuntimeError("Could not link dec_to_nv->dec_capsfilter")
        try:
            # Attempt pairwise linking to get precise failure info
            def _try_link_pair(a: Gst.Element, b: Gst.Element) -> bool:
                # Prefer static pad linking for elements with explicit pads
                try:
                    src = a.get_static_pad("src")
                    sink = b.get_static_pad("sink")
                    if src is not None and sink is not None:
                        if src.get_peer() is not None:
                            return True
                        res = src.link(sink)
                        return res == Gst.PadLinkReturn.OK
                except Exception:
                    pass
                # fallback to element-level link
                try:
                    return a.link(b)
                except Exception:
                    return False

            pairs = [
                (self.streammux, self.pre_convert),
                (self.pre_convert, self.pgie),
                (self.pgie, self.convert),
                (self.convert, self.capsfilter),
            ]
            if self.osd is not None:
                pairs.append((self.capsfilter, self.osd))

            all_linked = True
            failed_pair = None
            for a, b in pairs:
                ok = _try_link_pair(a, b)
                if not ok:
                    all_linked = False
                    failed_pair = (a, b)
                    break

            if not all_linked:
                raise Gst.LinkError()
        except Exception:
            # Diagnostic output to help debug pad/caps mismatches
            def _pad_info(elem: Gst.Element) -> str:
                out_lines = []
                try:
                    out_lines.append(f"element_name={elem.get_name()} factory={elem.get_factory().get_name() if elem.get_factory() else 'none'}")
                except Exception:
                    out_lines.append(f"element_name={elem}")
                try:
                    factory = elem.get_factory()
                    if factory is not None:
                        templates = factory.list_pad_templates()
                        for t in templates:
                            caps = t.get_caps()
                            caps_str = caps.to_string() if caps is not None else 'None'
                            out_lines.append(f"pad_template: name={t.get_name_template()} direction={t.get_direction().value_nick} presence={t.get_presence().value_nick} caps={caps_str}")
                    else:
                        out_lines.append("no factory/pad templates")
                except Exception as e:
                    out_lines.append(f"pad template inspect failed: {e}")
                return " | ".join(out_lines)

            print("Linking failed for main chain, printing element pad info:")
            for e in (self.streammux, self.pre_convert, self.pgie, self.convert, self.capsfilter, self.osd if self.osd is not None else self.sink):
                try:
                    print(_pad_info(e))
                except Exception:
                    print(f"Could not inspect pads for {e}")

            raise RuntimeError("Could not link processing chain (see diagnostics above)")

        if self.osd is not None and self.transform is not None:
            if not Gst.Element.link_many(self.osd, self.transform, self.sink):
                raise RuntimeError("Could not link osd -> transform -> sink")
        elif self.osd is not None:
            if not self.osd.link(self.sink):
                raise RuntimeError("Could not link osd -> sink")
        else:
            if not self.capsfilter.link(self.sink):
                raise RuntimeError("Could not link capsfilter -> sink")

    def _attach_callbacks(self) -> None:
        if self.use_explicit_decoder:
            self.qtdemux.connect("pad-added", self._on_qtdemux_pad_added)
        else:
            self.decodebin.connect("pad-added", self._on_decodebin_pad_added)

        probe_pad = self.capsfilter.get_static_pad("src")
        if probe_pad is None:
            raise RuntimeError("Could not get capsfilter src pad for probe")
        probe_pad.add_probe(Gst.PadProbeType.BUFFER, self._on_frame_probe, None)

        bus = self.pipeline.get_bus()
        if bus is None:
            raise RuntimeError("Could not get GStreamer bus")
        bus.add_signal_watch()
        bus.connect("message", self._on_bus_message)

    def _on_decodebin_pad_added(self, decodebin: Gst.Element, src_pad: Gst.Pad) -> None:
        if self.source_linked:
            return

        caps = src_pad.get_current_caps()
        if caps is None:
            return

        structure = caps.get_structure(0)
        if structure is None:
            return

        name = structure.get_name()
        if not name.startswith("video/"):
            return

        dec_queue_sink = self.dec_queue.get_static_pad("sink")
        if dec_queue_sink is None:
            raise RuntimeError("Could not get dec_queue sink pad")

        if src_pad.link(dec_queue_sink) != Gst.PadLinkReturn.OK:
            raise RuntimeError("Could not link decodebin pad to dec_queue sink")

        self._link_dec_to_streammux()

        self.source_linked = True

    def _on_qtdemux_pad_added(self, demux: Gst.Element, src_pad: Gst.Pad) -> None:
        if self.source_linked:
            return

        caps = src_pad.get_current_caps()
        if caps is None:
            return

        structure = caps.get_structure(0)
        if structure is None:
            return

        name = structure.get_name()
        if not name.startswith("video/"):
            return

        parse_sink = self.h264parse.get_static_pad("sink")
        if parse_sink is None:
            raise RuntimeError("Could not get h264parse sink pad")

        if src_pad.link(parse_sink) != Gst.PadLinkReturn.OK:
            raise RuntimeError("Could not link qtdemux pad to h264parse sink")

        self._link_dec_to_streammux()
        self.source_linked = True

    def _link_dec_to_streammux(self) -> None:
        if self.source_linked:
            return

        sink_pad = self.streammux.get_request_pad("sink_0")
        if sink_pad is None:
            raise RuntimeError("Could not get nvstreammux sink_0 pad")

        dec_caps_src = self.dec_capsfilter.get_static_pad("src")
        if dec_caps_src is None:
            raise RuntimeError("Could not get dec_capsfilter src pad")

        if dec_caps_src.link(sink_pad) != Gst.PadLinkReturn.OK:
            raise RuntimeError("Could not link dec_capsfilter src to nvstreammux sink_0")

    def _extract_outputs(self, frame_meta: pyds.NvDsFrameMeta) -> tuple[np.ndarray, np.ndarray] | None:
        user_meta_list = frame_meta.frame_user_meta_list
        found_tensor = False
        while user_meta_list is not None:
            user_meta = pyds.NvDsUserMeta.cast(user_meta_list.data)
            if user_meta.base_meta.meta_type == pyds.NvDsMetaType.NVDSINFER_TENSOR_OUTPUT_META:
                found_tensor = True
                tensor_meta = pyds.NvDsInferTensorMeta.cast(user_meta.user_meta_data)
                num_layers = int(tensor_meta.num_output_layers)
                if num_layers <= 0 or num_layers > 10:
                    return None
                layer_arrays: list[np.ndarray] = []
                layer_names: list[str] = []

                for idx in range(num_layers):
                    layer = pyds.get_nvds_LayerInfo(tensor_meta, idx)
                    layer_arrays.append(_layer_to_numpy(layer))
                    name = layer.layerName if hasattr(layer, "layerName") else f"layer_{idx}"
                    layer_names.append(str(name))

                if self.dump_tensors and self.dumped_frames < self.dump_frames:
                    for name, arr in zip(layer_names, layer_arrays):
                        print(f"[tensor] {name} shape={arr.shape} dtype={arr.dtype}")
                    self.dumped_frames += 1

                if len(layer_arrays) < 2:
                    return None

                first_output = layer_arrays[0]
                second_output = layer_arrays[1]
                first_name = layer_names[0] if layer_names else ""
                second_name = layer_names[1] if len(layer_names) > 1 else ""

                if "proto" in first_name.lower() or "mask" in first_name.lower():
                    return _normalize_detection_tensor(second_output), _normalize_proto_tensor(first_output)
                if "proto" in second_name.lower() or "mask" in second_name.lower():
                    return _normalize_detection_tensor(first_output), _normalize_proto_tensor(second_output)

                if _is_proto_tensor(first_output) and _is_det_tensor(_normalize_detection_tensor(second_output)):
                    return _normalize_detection_tensor(second_output), _normalize_proto_tensor(first_output)
                if _is_proto_tensor(second_output) and _is_det_tensor(_normalize_detection_tensor(first_output)):
                    return _normalize_detection_tensor(first_output), _normalize_proto_tensor(second_output)

                if _is_det_tensor(first_output) and _is_proto_tensor(second_output):
                    return _normalize_detection_tensor(first_output), _normalize_proto_tensor(second_output)
                if _is_det_tensor(second_output) and _is_proto_tensor(first_output):
                    return _normalize_detection_tensor(second_output), _normalize_proto_tensor(first_output)

                return None

            user_meta_list = user_meta_list.next
        if self.dump_dets and self.dumped_frames < self.dump_frames and not found_tensor:
            print("[dets] no tensor meta on frame")
            self.dumped_frames += 1
        return None

    def _apply_dynamic_mask(
        self,
        rgba_frame: np.ndarray,
        detections: np.ndarray,
        prototypes: np.ndarray,
        frame_width: int,
        frame_height: int,
    ) -> tuple[int, float]:
        if detections.ndim != 2 or prototypes.ndim != 3:
            return 0, 0.0
        if prototypes.shape[1] <= 0 or prototypes.shape[2] <= 0:
            return 0, 0.0

        scale, pad_left, pad_top, resized_width, resized_height = _letterbox_params(
            frame_width,
            frame_height,
            NETWORK_WIDTH,
            NETWORK_HEIGHT,
        )

        proto_channels = int(prototypes.shape[0])
        if proto_channels <= 0 or proto_channels > 1024:
            return 0, 0.0
        proto_height = int(prototypes.shape[1])
        proto_width = int(prototypes.shape[2])
        proto_flat = prototypes.reshape(proto_channels, -1)

        selected_mask = np.zeros((frame_height, frame_width), dtype=bool)
        dynamic_count = 0

        for detection in detections:
            if detection.size < (6 + proto_channels):
                continue

            confidence = float(detection[4])
            class_id = int(round(float(detection[5])))
            if confidence < self.conf_threshold:
                continue
            if not self.dynamic_all:
                class_set = self.dynamic_classes if self.dynamic_classes is not None else DYNAMIC_CLASS_IDS
                if class_id not in class_set:
                    continue

            cx_model, cy_model, w_model, h_model = map(float, detection[:4])
            coeffs = detection[6 : 6 + proto_channels]

            if max(cx_model, cy_model, w_model, h_model) <= 1.5:
                cx_model *= NETWORK_WIDTH
                cy_model *= NETWORK_HEIGHT
                w_model *= NETWORK_WIDTH
                h_model *= NETWORK_HEIGHT

            x1_model = cx_model - (w_model / 2.0)
            y1_model = cy_model - (h_model / 2.0)
            x2_model = cx_model + (w_model / 2.0)
            y2_model = cy_model + (h_model / 2.0)

            mask = _sigmoid(coeffs @ proto_flat).reshape(proto_height, proto_width)
            mask = np.clip(mask, 0.0, 1.0)
            mask = np.ascontiguousarray(mask)

            mask = cv2.resize(mask, (NETWORK_WIDTH, NETWORK_HEIGHT), interpolation=cv2.INTER_LINEAR)

            left = int(round(pad_left))
            top = int(round(pad_top))
            mask = mask[top : top + resized_height, left : left + resized_width]
            if mask.size == 0:
                continue

            mask = cv2.resize(mask, (frame_width, frame_height), interpolation=cv2.INTER_LINEAR)

            x1 = int(round((x1_model - pad_left) / scale))
            y1 = int(round((y1_model - pad_top) / scale))
            x2 = int(round((x2_model - pad_left) / scale))
            y2 = int(round((y2_model - pad_top) / scale))

            x1 = max(0, min(frame_width, x1))
            y1 = max(0, min(frame_height, y1))
            x2 = max(0, min(frame_width, x2))
            y2 = max(0, min(frame_height, y2))
            if x2 <= x1 or y2 <= y1:
                continue

            dynamic_count += 1
            box_mask = np.zeros((frame_height, frame_width), dtype=bool)
            box_mask[y1:y2, x1:x2] = True
            selected_mask |= (mask > self.mask_threshold) & box_mask

        rgba_frame[selected_mask, 0:3] = 0
        masked_ratio = float(selected_mask.mean() * 100.0)
        return dynamic_count, masked_ratio

    def _debug_detections(self, detections: np.ndarray) -> None:
        if not self.dump_dets or self.dumped_frames >= self.dump_frames:
            return
        if detections.size == 0 or detections.ndim != 2:
            print("[dets] empty or invalid detections")
            self.dumped_frames += 1
            return

        confs = detections[:, 4]
        max_conf = float(np.max(confs)) if confs.size else 0.0
        mean_conf = float(np.mean(confs)) if confs.size else 0.0
        print(f"[dets] count={detections.shape[0]} max_conf={max_conf:.4f} mean_conf={mean_conf:.4f}")

        count = min(self.dump_det_count, detections.shape[0])
        for idx in range(count):
            det = detections[idx]
            if det.size < 6:
                continue
            print(
                f"[dets] {idx}: box={det[:4]} conf={det[4]:.4f} class={det[5]:.1f}"
            )

        self.dumped_frames += 1

    def _add_text_meta(
        self,
        batch_meta: pyds.NvDsBatchMeta,
        frame_meta: pyds.NvDsFrameMeta,
        dynamic_count: int,
        masked_ratio: float,
    ) -> None:
        elapsed = max(1e-6, time.perf_counter() - self.start_time)
        fps = self.frame_count / elapsed

        display_meta = pyds.nvds_acquire_display_meta_from_pool(batch_meta)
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
        text_params.font_params.font_color.set(1.0, 1.0, 1.0, 1.0)
        text_params.set_bg_clr = 1
        text_params.text_bg_clr.set(0.0, 0.0, 0.0, 0.6)

        pyds.nvds_add_display_meta_to_frame(frame_meta, display_meta)

    def _report_perf(self, force: bool = False) -> None:
        if not self.is_perf_mode:
            return

        now = time.perf_counter()
        elapsed_since_last = now - self.last_perf_report_time
        if (not force) and elapsed_since_last < self.perf_interval:
            return

        total_elapsed = max(1e-6, now - self.start_time)
        total_fps = self.frame_count / total_elapsed
        print(
            f"[perf] frames={self.frame_count} elapsed={total_elapsed:.2f}s "
            f"fps={total_fps:.2f}",
            flush=True,
        )
        self.last_perf_report_time = now

    def _on_frame_probe(self, pad: Gst.Pad, info: Gst.PadProbeInfo, user_data) -> Gst.PadProbeReturn:
        gst_buffer = info.get_buffer()
        if gst_buffer is None:
            return Gst.PadProbeReturn.OK

        batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(gst_buffer))
        if batch_meta is None:
            return Gst.PadProbeReturn.OK

        frame_list = batch_meta.frame_meta_list
        while frame_list is not None:
            frame_meta = pyds.NvDsFrameMeta.cast(frame_list.data)

            if not self.disable_mask:
                batch_id = int(frame_meta.batch_id)
                rgba_frame = pyds.get_nvds_buf_surface(hash(gst_buffer), batch_id)
                frame_height = int(rgba_frame.shape[0])
                frame_width = int(rgba_frame.shape[1])
                frame_copy = np.array(rgba_frame, copy=True, order="C")

                outputs = self._extract_outputs(frame_meta)
                if outputs is not None:
                    detections, prototypes = outputs
                    self._debug_detections(detections)
                    dynamic_count, masked_ratio = self._apply_dynamic_mask(
                        frame_copy,
                        detections,
                        prototypes,
                        frame_width,
                        frame_height,
                    )
                    np.copyto(rgba_frame, frame_copy)
                    if not self.is_perf_mode:
                        self._add_text_meta(batch_meta, frame_meta, dynamic_count, masked_ratio)
                elif self.dump_dets and self.dumped_frames < self.dump_frames:
                    print("[dets] outputs None for frame")
                    self.dumped_frames += 1

            self.frame_count += 1
            self._report_perf(force=False)
            frame_list = frame_list.next

        return Gst.PadProbeReturn.OK

    def _on_bus_message(self, _bus: Gst.Bus, message: Gst.Message) -> None:
        msg_type = message.type
        if msg_type == Gst.MessageType.EOS:
            self._report_perf(force=True)
            if self.loop is not None:
                self.loop.quit()
        elif msg_type == Gst.MessageType.ERROR:
            err, debug = message.parse_error()
            print(f"GStreamer error: {err}", file=sys.stderr)
            if debug:
                print(debug, file=sys.stderr)
            if self.loop is not None:
                self.loop.quit()

    def run(self) -> None:
        if not self.video_path.exists():
            raise FileNotFoundError(f"Video file not found: {self.video_path}")
        if not self.config_path.exists():
            raise FileNotFoundError(f"nvinfer config not found: {self.config_path}")

        self.loop = GLib.MainLoop()
        self.pipeline.set_state(Gst.State.PLAYING)

        try:
            self.loop.run()
        except KeyboardInterrupt:
            pass
        finally:
            self.pipeline.set_state(Gst.State.NULL)


def main() -> None:
    args = parse_args()
    dynamic_classes = None
    if args.dynamic_classes:
        dynamic_classes = {int(part) for part in args.dynamic_classes.split(",") if part.strip()}
    app = DeepStreamDynamicMaskApp(
        video_path=Path(args.video).expanduser().resolve(),
        config_path=Path(args.config).expanduser().resolve(),
        conf_threshold=args.conf_threshold,
        mask_threshold=args.mask_threshold,
        mode=args.mode,
        perf_interval=args.perf_interval,
        disable_mask=args.disable_mask,
        dump_tensors=args.dump_tensors,
        dump_frames=args.dump_frames,
        dump_dets=args.dump_dets,
        dump_det_count=args.dump_det_count,
        dynamic_classes=dynamic_classes,
        dynamic_all=args.dynamic_all,
        nms_iou=args.nms_iou,
        max_dets=args.max_dets,
        min_box_area=args.min_box_area,
    )
    app.run()


if __name__ == "__main__":
    main()
