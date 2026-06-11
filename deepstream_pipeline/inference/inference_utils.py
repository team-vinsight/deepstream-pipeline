# inference/tensor_utils.py

from __future__ import annotations

import ctypes
import math

import numpy as np
import pyds


def sigmoid(values: np.ndarray) -> np.ndarray:
    """
    Numerically stable sigmoid.
    """
    return 1.0 / (1.0 + np.exp(-values))


def layer_to_numpy(
    layer: pyds.NvDsInferLayerInfo,
) -> np.ndarray:
    """
    Convert a DeepStream output layer into a NumPy array.

    Supports:
        FP32
        FP16
        INT8
        INT32

    Returns:
        ndarray with the original tensor shape.
    """

    dims = (
        layer.inferDims
        if hasattr(layer, "inferDims")
        else layer.dims
    )

    shape = [
        int(dims.d[i])
        for i in range(int(dims.numDims))
    ]

    if not shape or any(dim <= 0 for dim in shape):
        return np.empty((0,), dtype=np.float32)

    ptr = pyds.get_ptr(layer.buffer)

    if not ptr:
        return np.empty((0,), dtype=np.float32)

    num_elements = int(math.prod(shape))
    data_type = int(layer.dataType)

    # FLOAT32
    if data_type == 0:
        raw_ptr = ctypes.cast(
            ptr,
            ctypes.POINTER(ctypes.c_float),
        )

        arr = np.ctypeslib.as_array(
            raw_ptr,
            shape=(num_elements,),
        ).astype(np.float32, copy=False)

    # FLOAT16
    elif data_type == 1:
        raw_ptr = ctypes.cast(
            ptr,
            ctypes.POINTER(ctypes.c_uint16),
        )

        arr = (
            np.ctypeslib.as_array(
                raw_ptr,
                shape=(num_elements,),
            )
            .view(np.float16)
            .astype(np.float32)
        )

    # INT8
    elif data_type == 2:
        raw_ptr = ctypes.cast(
            ptr,
            ctypes.POINTER(ctypes.c_int8),
        )

        arr = np.ctypeslib.as_array(
            raw_ptr,
            shape=(num_elements,),
        ).astype(np.float32)

    # INT32
    elif data_type == 3:
        raw_ptr = ctypes.cast(
            ptr,
            ctypes.POINTER(ctypes.c_int32),
        )

        arr = np.ctypeslib.as_array(
            raw_ptr,
            shape=(num_elements,),
        ).astype(np.float32)

    else:
        return np.empty((0,), dtype=np.float32)

    return arr.reshape(shape)


def normalize_detection_tensor(
    values: np.ndarray,
) -> np.ndarray:
    """
    Normalize YOLO detection outputs into shape:

        (num_detections, num_features)

    Handles common TensorRT / DeepStream layouts:

        (1, N, C)
        (C, N)
        (N, C)

    Returns:
        2D ndarray
    """

    if values.size == 0:
        return values

    # Remove batch dimension
    if values.ndim == 3 and values.shape[0] == 1:
        values = values[0]

    # Handle CHW-style outputs
    if (
        values.ndim == 2
        and values.shape[0] < values.shape[1]
        and values.shape[0] < 200
    ):
        values = values.T

    # Handle 3D layouts
    if (
        values.ndim == 3
        and values.shape[0] < values.shape[2]
        and values.shape[0] < 200
    ):
        values = values.reshape(
            values.shape[0],
            -1,
        ).T

    return values


def normalize_proto_tensor(
    values: np.ndarray,
) -> np.ndarray:
    """
    Normalize segmentation prototype tensor.

    Common layouts:

        (1, C, H, W)
        (C, H, W)

    Returns:
        (C, H, W)
    """

    if values.size == 0:
        return values

    if values.ndim == 4 and values.shape[0] == 1:
        values = values[0]

    return values


def is_proto_tensor(
    values: np.ndarray,
) -> bool:
    """
    Heuristic check for YOLO segmentation prototype tensor.

    Typical shape:

        (32, 160, 160)
        (32, 80, 80)
        (64, 160, 160)

    Returns:
        True if tensor looks like segmentation prototypes.
    """

    if values.size == 0:
        return False

    if values.ndim == 4 and values.shape[0] == 1:
        values = values[0]

    return (
        values.ndim == 3
        and values.shape[0] <= 128
        and values.shape[1] == values.shape[2]
    )


def is_det_tensor(
    values: np.ndarray,
) -> bool:
    """
    Heuristic check for YOLO detection tensor.

    Typical shape:

        (8400, 84)
        (300, 38)
        (100, 117)

    Returns:
        True if tensor looks like detections.
    """

    if values.size == 0:
        return False

    if values.ndim == 3 and values.shape[0] == 1:
        values = values[0]

    return (
        values.ndim == 2
        and values.shape[1] >= 6
    )


def find_detection_and_proto_tensors(
    layer_arrays: list[np.ndarray],
    layer_names: list[str],
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Given all output layers from TensorRT/DeepStream,
    locate:

        detections
        segmentation prototypes

    Returns:
        (detections, prototypes)

    or None if not found.
    """

    if len(layer_arrays) < 2:
        return None

    first_output = layer_arrays[0]
    second_output = layer_arrays[1]

    first_name = (
        layer_names[0]
        if layer_names
        else ""
    )

    second_name = (
        layer_names[1]
        if len(layer_names) > 1
        else ""
    )

    if (
        "proto" in first_name.lower()
        or "mask" in first_name.lower()
    ):
        return (
            normalize_detection_tensor(
                second_output
            ),
            normalize_proto_tensor(
                first_output
            ),
        )

    if (
        "proto" in second_name.lower()
        or "mask" in second_name.lower()
    ):
        return (
            normalize_detection_tensor(
                first_output
            ),
            normalize_proto_tensor(
                second_output
            ),
        )

    if (
        is_proto_tensor(first_output)
        and is_det_tensor(
            normalize_detection_tensor(
                second_output
            )
        )
    ):
        return (
            normalize_detection_tensor(
                second_output
            ),
            normalize_proto_tensor(
                first_output
            ),
        )

    if (
        is_proto_tensor(second_output)
        and is_det_tensor(
            normalize_detection_tensor(
                first_output
            )
        )
    ):
        return (
            normalize_detection_tensor(
                first_output
            ),
            normalize_proto_tensor(
                second_output
            ),
        )

    if (
        is_det_tensor(first_output)
        and is_proto_tensor(second_output)
    ):
        return (
            normalize_detection_tensor(
                first_output
            ),
            normalize_proto_tensor(
                second_output
            ),
        )

    if (
        is_det_tensor(second_output)
        and is_proto_tensor(first_output)
    ):
        return (
            normalize_detection_tensor(
                second_output
            ),
            normalize_proto_tensor(
                first_output
            ),
        )

    return None