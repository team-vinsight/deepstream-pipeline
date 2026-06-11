# DeepStream Config Notes

This folder contains `nvinfer` configuration for running YOLO segmentation engine inference in DeepStream.

- `config_infer_yolo26n_seg.txt`: Primary GIE config used by `scripts/deepstream_car_segmentation_viewer.py`.

## Important

- `model-engine-file` is set relative to this config file location.
- If your TensorRT engine has different output tensor names, update `output-blob-names`.
- This app expects two output tensors:
  - detections shaped like `(N, 6 + num_mask_coeffs)`
  - prototypes shaped like `(num_mask_coeffs, H, W)`
