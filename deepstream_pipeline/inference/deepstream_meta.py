# inference/deepstream_meta.py

from __future__ import annotations

import numpy as np
import pyds

from inference.inference_utils import (
    find_detection_and_proto_tensors,
    layer_to_numpy,
)


def extract_outputs(
    frame_meta: pyds.NvDsFrameMeta,
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Extract detection and prototype tensors from a DeepStream frame.

    Returns:
        (detections, prototypes)

    where

        detections:
            shape (N, D)

        prototypes:
            shape (C, H, W)

    or None if tensor outputs are not available.
    """

    user_meta_list = frame_meta.frame_user_meta_list

    while user_meta_list is not None:

        try:
            user_meta = pyds.NvDsUserMeta.cast(
                user_meta_list.data
            )
        except StopIteration:
            break

        if (
            user_meta.base_meta.meta_type
            == pyds.NvDsMetaType.NVDSINFER_TENSOR_OUTPUT_META
        ):
            tensor_meta = pyds.NvDsInferTensorMeta.cast(
                user_meta.user_meta_data
            )

            layer_arrays: list[np.ndarray] = []
            layer_names: list[str] = []

            num_layers = int(
                tensor_meta.num_output_layers
            )

            for idx in range(num_layers):

                layer = pyds.get_nvds_LayerInfo(
                    tensor_meta,
                    idx,
                )

                layer_arrays.append(
                    layer_to_numpy(layer)
                )

                if hasattr(layer, "layerName"):
                    layer_names.append(
                        str(layer.layerName)
                    )
                else:
                    layer_names.append(
                        f"layer_{idx}"
                    )

            return find_detection_and_proto_tensors(
                layer_arrays,
                layer_names,
            )

        try:
            user_meta_list = user_meta_list.next
        except StopIteration:
            break

    return None


def get_tensor_layers(
    frame_meta: pyds.NvDsFrameMeta,
) -> list[tuple[str, np.ndarray]]:
    """
    Debug helper.

    Returns all tensor output layers as:

        [
            ("output0", ndarray),
            ("output1", ndarray),
            ...
        ]

    Useful when inspecting a new TensorRT engine.
    """

    outputs: list[tuple[str, np.ndarray]] = []

    user_meta_list = frame_meta.frame_user_meta_list

    while user_meta_list is not None:

        try:
            user_meta = pyds.NvDsUserMeta.cast(
                user_meta_list.data
            )
        except StopIteration:
            break

        if (
            user_meta.base_meta.meta_type
            == pyds.NvDsMetaType.NVDSINFER_TENSOR_OUTPUT_META
        ):
            tensor_meta = pyds.NvDsInferTensorMeta.cast(
                user_meta.user_meta_data
            )

            for idx in range(
                int(tensor_meta.num_output_layers)
            ):

                layer = pyds.get_nvds_LayerInfo(
                    tensor_meta,
                    idx,
                )

                name = (
                    str(layer.layerName)
                    if hasattr(layer, "layerName")
                    else f"layer_{idx}"
                )

                outputs.append(
                    (
                        name,
                        layer_to_numpy(layer),
                    )
                )

            return outputs

        try:
            user_meta_list = user_meta_list.next
        except StopIteration:
            break

    return []


def print_tensor_info(
    frame_meta: pyds.NvDsFrameMeta,
) -> None:
    """
    Debug utility.

    Prints all output tensor names, shapes and dtypes.

    Example output:

        output0 shape=(8400,84) dtype=float32
        output1 shape=(32,160,160) dtype=float32
    """

    for name, arr in get_tensor_layers(frame_meta):
        print(
            f"{name:<20}"
            f" shape={arr.shape}"
            f" dtype={arr.dtype}"
        )