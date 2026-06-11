from __future__ import annotations

import argparse
import ctypes
import math
import sys
import time
from pathlib import Path

import gi  # pyright: ignore[reportMissingImports]
import cv2  # pyright: ignore[reportMissingImports]
import numpy as np  # pyright: ignore[reportMissingImports]
import pyds  # pyright: ignore[reportMissingImports]

gi.require_version("Gst", "1.0")
from gi.repository import GLib, Gst  # pyright: ignore[reportMissingImports]


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "configs" / "deepstream" / "config_infer_yolo26n_seg.txt"
DEFAULT_DEVICE = "/dev/video0"
SOURCE_WIDTH = 640
SOURCE_HEIGHT = 480
SOURCE_FRAMERATE = 30
NETWORK_WIDTH = 640
NETWORK_HEIGHT = 480
# DYNAMIC_CLASS_IDS = {0, 1, 2, 3, 5, 6, 7, 8}
DYNAMIC_CLASS_IDS = {63, 64, 65, 66, 67}


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Simple DeepStream Python pipeline")
	parser.add_argument("--device", default=DEFAULT_DEVICE, help="Camera device path")
	parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Path to nvinfer config")
	parser.add_argument("--headless", action="store_true", help="Use fakesink instead of display")
	return parser.parse_args()


def _sigmoid(values: np.ndarray) -> np.ndarray:
	return 1.0 / (1.0 + np.exp(-values))


def _letterbox_params(width: int, height: int, target_width: int, target_height: int) -> tuple[float, float, float, int, int]:
	scale = min(target_width / width, target_height / height)
	resized_width = int(round(width * scale))
	resized_height = int(round(height * scale))
	pad_left = (target_width - resized_width) / 2.0
	pad_top = (target_height - resized_height) / 2.0
	return scale, pad_left, pad_top, resized_width, resized_height


def _layer_to_numpy(layer: pyds.NvDsInferLayerInfo) -> np.ndarray:
	dims = layer.inferDims if hasattr(layer, "inferDims") else layer.dims
	shape = [int(dims.d[i]) for i in range(int(dims.numDims))]
	if not shape or any(dim <= 0 for dim in shape):
		return np.empty((0,), dtype=np.float32)
	ptr = pyds.get_ptr(layer.buffer)
	if not ptr:
		return np.empty((0,), dtype=np.float32)
	num_elements = int(math.prod(shape))
	data_type = int(layer.dataType)
	if data_type == 0:
		raw_ptr = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_float))
		arr = np.ctypeslib.as_array(raw_ptr, shape=(num_elements,)).astype(np.float32, copy=False)
	elif data_type == 1:
		raw_ptr = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint16))
		arr = np.ctypeslib.as_array(raw_ptr, shape=(num_elements,)).view(np.float16).astype(np.float32)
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
	return values.ndim == 2 and values.shape[1] >= 6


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


class SimpleDeepStreamApp:
	def __init__(self, device_path: str, config_path: Path, headless: bool) -> None:
		self.device_path = device_path
		self.config_path = config_path
		self.headless = headless
		self.frame_count = 0
		self.start_time = time.perf_counter()
		self.loop: GLib.MainLoop | None = None
		self.conf_threshold = 0.25
		self.mask_threshold = 0.5
		self.dynamic_classes: set[int] | None = None
		self.dynamic_all = False
		self.nms_iou = 0.5
		self.max_dets = 50
		self.disable_mask = False
		self.is_perf_mode = False

		Gst.init(None)
		self.pipeline = Gst.Pipeline.new("simple-deepstream-pipeline")
		if self.pipeline is None:
			raise RuntimeError("Could not create pipeline")

		self.source = Gst.ElementFactory.make("v4l2src", "source")
		self.source_caps = Gst.ElementFactory.make("capsfilter", "source-caps")
		self.queue = Gst.ElementFactory.make("queue", "queue")
		self.video_convert = Gst.ElementFactory.make("videoconvert", "video-convert")
		self.video_caps = Gst.ElementFactory.make("capsfilter", "video-caps")
		self.convert = Gst.ElementFactory.make("nvvideoconvert", "convert")
		self.capsfilter = Gst.ElementFactory.make("capsfilter", "capsfilter")
		self.streammux = Gst.ElementFactory.make("nvstreammux", "streammux")
		self.nvinfer = Gst.ElementFactory.make("nvinfer", "nvinfer")
		self.post_convert = Gst.ElementFactory.make("nvvideoconvert", "post-convert")
		self.post_caps = Gst.ElementFactory.make("capsfilter", "post-caps")
		self.nvdsosd = Gst.ElementFactory.make("nvdsosd", "nvdsosd")
		self.sink = Gst.ElementFactory.make("fakesink", "sink") if headless else Gst.ElementFactory.make("nveglglessink", "sink")

		elements = [
			self.source,
			self.source_caps,
			self.queue,
			self.video_convert,
			self.video_caps,
			self.convert,
			self.capsfilter,
			self.streammux,
			self.nvinfer,
			self.post_convert,
			self.post_caps,
			self.nvdsosd,
			self.sink,
		]
		if any(element is None for element in elements):
			raise RuntimeError("Failed to create one or more GStreamer elements")

		self._configure_elements()
		self._build_pipeline()
		self._attach_bus()
		self._attach_probe()

	def _configure_elements(self) -> None:
		self.source.set_property("device", self.device_path)
		self.nvinfer.set_property("config-file-path", str(self.config_path))
		self.source_caps.set_property(
			"caps",
			Gst.Caps.from_string(
				f"video/x-raw, format=YUY2, width={SOURCE_WIDTH}, height={SOURCE_HEIGHT}, framerate={SOURCE_FRAMERATE}/1"
			),
		)
		self.streammux.set_property("width", NETWORK_WIDTH)
		self.streammux.set_property("height", NETWORK_HEIGHT)
		self.streammux.set_property("batch-size", 1)
		self.streammux.set_property("batched-push-timeout", 40000)
		self.streammux.set_property("live-source", 1)
		self.video_caps.set_property("caps", Gst.Caps.from_string("video/x-raw, format=NV12"))
		self.capsfilter.set_property("caps", Gst.Caps.from_string("video/x-raw(memory:NVMM), format=NV12"))
		self.post_caps.set_property("caps", Gst.Caps.from_string("video/x-raw(memory:NVMM), format=RGBA"))
		self.sink.set_property("sync", False)
		self.sink.set_property("qos", False)

	def _build_pipeline(self) -> None:
		for element in (
			self.source,
			self.source_caps,
			self.queue,
			self.video_convert,
			self.video_caps,
			self.convert,
			self.capsfilter,
			self.streammux,
			self.nvinfer,
			self.post_convert,
			self.post_caps,
			self.nvdsosd,
			self.sink,
		):
			self.pipeline.add(element)

		if not self.source.link(self.source_caps):
			raise RuntimeError("Could not link source -> source_caps")
		if not self.source_caps.link(self.queue):
			raise RuntimeError("Could not link source_caps -> queue")
		if not self.queue.link(self.video_convert):
			raise RuntimeError("Could not link queue -> video_convert")
		if not self.video_convert.link(self.video_caps):
			raise RuntimeError("Could not link video_convert -> video_caps")
		if not self.video_caps.link(self.convert):
			raise RuntimeError("Could not link video_caps -> convert")
		if not self.convert.link(self.capsfilter):
			raise RuntimeError("Could not link convert -> capsfilter")

		streammux_sink_pad = self.streammux.request_pad_simple("sink_0")
		if streammux_sink_pad is None:
			raise RuntimeError("Could not get nvstreammux sink_0 pad")
		caps_src_pad = self.capsfilter.get_static_pad("src")
		if caps_src_pad is None:
			raise RuntimeError("Could not get capsfilter src pad")
		if caps_src_pad.link(streammux_sink_pad) != Gst.PadLinkReturn.OK:
			raise RuntimeError("Could not link capsfilter to nvstreammux")

		if not self.streammux.link(self.nvinfer):
			raise RuntimeError("Could not link streammux -> nvinfer")
		if not self.nvinfer.link(self.post_convert):
			raise RuntimeError("Could not link nvinfer -> post-convert")
		if not self.post_convert.link(self.post_caps):
			raise RuntimeError("Could not link post-convert -> post-caps")
		if not self.post_caps.link(self.nvdsosd):
			raise RuntimeError("Could not link post-caps -> nvdsosd")
		if not self.nvdsosd.link(self.sink):
			raise RuntimeError("Could not link nvdsosd -> sink")

	def _attach_bus(self) -> None:
		bus = self.pipeline.get_bus()
		if bus is None:
			raise RuntimeError("Could not get pipeline bus")
		bus.add_signal_watch()
		bus.connect("message", self._on_bus_message)

	def _attach_probe(self) -> None:
		probe_pad = self.post_caps.get_static_pad("src")
		if probe_pad is None:
			raise RuntimeError("Could not get post-caps src pad for probe")
		probe_pad.add_probe(Gst.PadProbeType.BUFFER, self._on_frame_probe, None)

	def _extract_outputs(self, frame_meta: pyds.NvDsFrameMeta) -> tuple[np.ndarray, np.ndarray] | None:
		user_meta_list = frame_meta.frame_user_meta_list
		while user_meta_list is not None:
			user_meta = pyds.NvDsUserMeta.cast(user_meta_list.data)
			if user_meta.base_meta.meta_type == pyds.NvDsMetaType.NVDSINFER_TENSOR_OUTPUT_META:
				tensor_meta = pyds.NvDsInferTensorMeta.cast(user_meta.user_meta_data)
				layer_arrays: list[np.ndarray] = []
				layer_names: list[str] = []
				for idx in range(int(tensor_meta.num_output_layers)):
					layer = pyds.get_nvds_LayerInfo(tensor_meta, idx)
					layer_arrays.append(_layer_to_numpy(layer))
					layer_names.append(str(layer.layerName if hasattr(layer, "layerName") else f"layer_{idx}"))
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
		return None

	# def _apply_dynamic_mask(
	# 	self,
	# 	rgba_frame: np.ndarray,
	# 	detections: np.ndarray,
	# 	prototypes: np.ndarray,
	# 	frame_width: int,
	# 	frame_height: int,
	# ) -> tuple[int, float]:
	# 	if detections.ndim != 2 or prototypes.ndim != 3:
	# 		return 0, 0.0
	# 	scale, pad_left, pad_top, resized_width, resized_height = _letterbox_params(frame_width, frame_height, NETWORK_WIDTH, NETWORK_HEIGHT)
	# 	proto_channels = int(prototypes.shape[0])
	# 	if proto_channels <= 0 or proto_channels > 1024:
	# 		return 0, 0.0
	# 	proto_height = int(prototypes.shape[1])
	# 	proto_width = int(prototypes.shape[2])
	# 	proto_flat = prototypes.reshape(proto_channels, -1)
	# 	selected_mask = np.zeros((frame_height, frame_width), dtype=bool)
	# 	dynamic_count = 0
	# 	boxes: list[list[float]] = []
	# 	scores: list[float] = []
	# 	kept_detections: list[np.ndarray] = []
	# 	for detection in detections:
	# 		if detection.size < (6 + proto_channels):
	# 			continue
	# 		confidence = float(detection[4])
	# 		# class_id = int(round(float(detection[5])))
	# 		class_scores = detection[5:5+80]  # COCO assumption
	# 		class_id = int(np.argmax(class_scores))
	# 		confidence = float(detection[4])  # objectness
	# 		if confidence < self.conf_threshold:
	# 			continue
	# 		if not self.dynamic_all:
	# 			class_set = self.dynamic_classes if self.dynamic_classes is not None else DYNAMIC_CLASS_IDS
	# 			if class_id not in class_set:
	# 				continue
	# 		cx_model, cy_model, w_model, h_model = map(float, detection[:4])
	# 		if max(cx_model, cy_model, w_model, h_model) <= 1.5:
	# 			cx_model *= NETWORK_WIDTH
	# 			cy_model *= NETWORK_HEIGHT
	# 			w_model *= NETWORK_WIDTH
	# 			h_model *= NETWORK_HEIGHT
	# 		x1_model = cx_model - (w_model / 2.0)
	# 		y1_model = cy_model - (h_model / 2.0)
	# 		x2_model = cx_model + (w_model / 2.0)
	# 		y2_model = cy_model + (h_model / 2.0)
	# 		boxes.append([x1_model, y1_model, x2_model, y2_model])
	# 		scores.append(confidence)
	# 		kept_detections.append(detection)
	# 	if not boxes:
	# 		return 0, 0.0
	# 	keep = _nms(np.asarray(boxes, dtype=np.float32), np.asarray(scores, dtype=np.float32), self.nms_iou, self.max_dets)
	# 	for idx in keep:
	# 		detection = kept_detections[idx]
	# 		coeffs = detection[6 : 6 + proto_channels]
	# 		cx_model, cy_model, w_model, h_model = map(float, detection[:4])
	# 		if max(cx_model, cy_model, w_model, h_model) <= 1.5:
	# 			cx_model *= NETWORK_WIDTH
	# 			cy_model *= NETWORK_HEIGHT
	# 			w_model *= NETWORK_WIDTH
	# 			h_model *= NETWORK_HEIGHT
	# 		x1_model = cx_model - (w_model / 2.0)
	# 		y1_model = cy_model - (h_model / 2.0)
	# 		x2_model = cx_model + (w_model / 2.0)
	# 		y2_model = cy_model + (h_model / 2.0)
	# 		mask = _sigmoid(coeffs @ proto_flat).reshape(proto_height, proto_width)
	# 		mask = np.clip(mask, 0.0, 1.0)
	# 		mask = np.ascontiguousarray(mask)
	# 		mask = cv2.resize(mask, (NETWORK_WIDTH, NETWORK_HEIGHT), interpolation=cv2.INTER_LINEAR)
	# 		left = int(round(pad_left))
	# 		top = int(round(pad_top))
	# 		mask = mask[top : top + resized_height, left : left + resized_width]
	# 		if mask.size == 0:
	# 			continue
	# 		mask = cv2.resize(mask, (frame_width, frame_height), interpolation=cv2.INTER_LINEAR)
	# 		x1 = int(round((x1_model - pad_left) / scale))
	# 		y1 = int(round((y1_model - pad_top) / scale))
	# 		x2 = int(round((x2_model - pad_left) / scale))
	# 		y2 = int(round((y2_model - pad_top) / scale))
	# 		x1 = max(0, min(frame_width, x1))
	# 		y1 = max(0, min(frame_height, y1))
	# 		x2 = max(0, min(frame_width, x2))
	# 		y2 = max(0, min(frame_height, y2))
	# 		if x2 <= x1 or y2 <= y1:
	# 			continue
	# 		dynamic_count += 1
	# 		box_mask = np.zeros((frame_height, frame_width), dtype=bool)
	# 		box_mask[y1:y2, x1:x2] = True
	# 		selected_mask |= (mask > self.mask_threshold) & box_mask
	# 	# rgba_frame[selected_mask, 0:3] = 0
	# 	masked_ratio = float(selected_mask.mean() * 100.0)
	# 	return dynamic_count, masked_ratio
	def _apply_dynamic_mask(self,detections: np.ndarray,frame_width: int,frame_height: int,):
		dynamic_count = 0
		boxes = []
		for det in detections:
			if det.size < 6:
				continue
			conf = float(det[4])
			if conf < self.conf_threshold:
				continue
			class_id = int(det[5])  # ⚠️ adjust later if needed
			if not self.dynamic_all:
				class_set = self.dynamic_classes or DYNAMIC_CLASS_IDS
				if class_id not in class_set:
					continue
			cx, cy, w, h = map(float, det[:4])
			if max(cx, cy, w, h) <= 1.5:
				cx *= NETWORK_WIDTH
				cy *= NETWORK_HEIGHT
				w *= NETWORK_WIDTH
				h *= NETWORK_HEIGHT
			x1 = int(cx - w / 2)
			y1 = int(cy - h / 2)
			x2 = int(cx + w / 2)
			y2 = int(cy + h / 2)
			boxes.append((x1, y1, x2, y2))
			dynamic_count += 1
		masked_ratio = 0.0  # no pixel ops anymore
		return dynamic_count, masked_ratio, boxes
	
	def _add_boxes(self, batch_meta, frame_meta, boxes):
		for x1, y1, x2, y2 in boxes:
			obj_meta = pyds.nvds_acquire_obj_meta_from_pool(batch_meta)
			obj_meta.rect_params.left = x1
			obj_meta.rect_params.top = y1
			obj_meta.rect_params.width = x2 - x1
			obj_meta.rect_params.height = y2 - y1
			obj_meta.rect_params.border_width = 2
			obj_meta.rect_params.border_color.set(1.0, 0.0, 0.0, 1.0)
			obj_meta.class_id = 0
			pyds.nvds_add_obj_meta_to_frame(frame_meta, obj_meta, None)

	def _add_text_meta(self, batch_meta: pyds.NvDsBatchMeta, frame_meta: pyds.NvDsFrameMeta, dynamic_count: int, masked_ratio: float) -> None:
		elapsed = max(1e-6, time.perf_counter() - self.start_time)
		fps = self.frame_count / elapsed
		display_meta = pyds.nvds_acquire_display_meta_from_pool(batch_meta)
		display_meta.num_labels = 1
		text_params = display_meta.text_params[0]
		text_params.display_text = f"Dynamic objects: {dynamic_count}  Masked area: {masked_ratio:.2f}%  FPS: {fps:.2f}"
		text_params.x_offset = 20
		text_params.y_offset = 30
		text_params.font_params.font_name = "Serif"
		text_params.font_params.font_size = 14
		text_params.font_params.font_color.set(1.0, 1.0, 1.0, 1.0)
		text_params.set_bg_clr = 1
		text_params.text_bg_clr.set(0.0, 0.0, 0.0, 0.6)
		pyds.nvds_add_display_meta_to_frame(frame_meta, display_meta)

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
			# self._add_text_meta(batch_meta, frame_meta, 123, 45.6)
			batch_id = int(frame_meta.batch_id)
			rgba_frame = pyds.get_nvds_buf_surface(hash(gst_buffer), batch_id)
			frame_height = int(rgba_frame.shape[0])
			frame_width = int(rgba_frame.shape[1])
			print(type(rgba_frame));print(rgba_frame.flags)
			print("surface shape:", rgba_frame.shape);print("surface dtype:", rgba_frame.dtype);print("surface strides:", rgba_frame.strides)
			# frame_copy = np.array(rgba_frame, copy=True, order="C")
			outputs = self._extract_outputs(frame_meta)
			dynamic_count = 0
			masked_ratio = 0.0
			boxes = []
			if outputs is not None:
				detections, prototypes = outputs
				dynamic_count, masked_ratio, boxes = self._apply_dynamic_mask(
                    detections,
                    frame_width,
                    frame_height,
                )
			self._add_boxes(batch_meta, frame_meta, boxes)
			self._add_text_meta(batch_meta,frame_meta,dynamic_count,masked_ratio,)
				# if outputs is not None:
			# 	detections, prototypes = outputs
			# 	dynamic_count, masked_ratio = self._apply_dynamic_mask(frame_copy, detections, prototypes, frame_width, frame_height)
			# 	np.copyto(rgba_frame, frame_copy)
			# 	if not self.is_perf_mode:
			# 		self._add_text_meta(batch_meta, frame_meta, dynamic_count, masked_ratio)
			self.frame_count += 1
			frame_list = frame_list.next
		return Gst.PadProbeReturn.OK

	def _on_bus_message(self, _bus: Gst.Bus, message: Gst.Message) -> None:
		msg_type = message.type
		if msg_type == Gst.MessageType.EOS:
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
		if not self.device_path:
			raise FileNotFoundError("Camera device path is empty")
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
	app = SimpleDeepStreamApp(args.device, Path(args.config), args.headless)
	app.run()


if __name__ == "__main__":
	main()
