# Video Segmentation Workspace

This workspace contains a complete pipeline to:

1. Run YOLO segmentation on video.
2. Black out segmented dynamic objects (cars, people, buses, trucks, etc.).
3. Display processed output in a Tkinter window.
4. Convert models between PT, ONNX, and TensorRT engine formats.
5. Benchmark model formats.

## Workspace Contents

- `scripts/`: Python entry points for viewers and benchmarks.
- `models/`: PyTorch, ONNX, and TensorRT model files.
- `media/`: Sample video input.
- `reports/`: Generated benchmark outputs and plots.
- `datasets/`: Cityscapes-style image and label data.

## System Architecture

```mermaid
flowchart LR
    subgraph Inputs
        V[Video file<br/>media/car.mp4]
        C[Camera<br/>/dev/video0]
        EN[TensorRT engine<br/>*.engine]
    end

    subgraph TensorRTViewer["TensorRT Viewer"]
        TR1[OpenCV decode]
        TR2[Letterbox to 640x640]
        TR3[TensorRT engine inference]
        TR4[Mask projection and black fill]
        TR5[Tkinter display]
        TR1 --> TR2 --> TR3 --> TR4 --> TR5
    end

    subgraph DeepStreamViewer["DeepStream Viewer"]
        DS1[filesrc or v4l2src]
        DS2[GStreamer decode and color conversion]
        DS3[nvstreammux]
        DS4[nvinfer]
        DS5[Tensor output metadata]
        DS6[Pad probe post-processing]
        DS7[nvdsosd / sink]
        DS1 --> DS2 --> DS3 --> DS4 --> DS5 --> DS6 --> DS7
    end

    subgraph Outputs
        M[Masked frame]
        S[Dynamic object count and FPS]
    end

    V --> TR1
    EN --> TR3
    V --> DS1
    C --> DS1
    TR4 --> M
    DS6 --> M
    TR5 --> S
    DS7 --> S
```

## Data Flow

```mermaid
sequenceDiagram
    participant Source as Video or Camera
    participant Decode as GStreamer/OpenCV
    participant Engine as TensorRT/nvinfer
    participant Post as Post-processing
    participant OSD as OSD/Tkinter

    Source->>Decode: Raw frames
    Decode->>Engine: 640x640 RGB/NV12 frame
    Engine-->>Post: output0 detections + output1 prototypes
    loop For each detection
        Post->>Post: Filter confidence and dynamic class
        Post->>Post: Decode segmentation coefficients
        Post->>Post: Clip mask to bounding box
    end
    Post-->>OSD: Masked RGBA/BGR frame, count, and FPS
    OSD-->>Source: Display or performance output
```

```mermaid
flowchart TD
    A[Frame] --> B[Letterbox / NV12 conversion]
    B --> C[nvinfer / TensorRT]
    C --> D{Two output tensors?}
    D -->|output0| E[Detection tensor]
    D -->|output1| F[Prototype tensor]
    E --> G[Normalize layout]
    F --> G
    G --> H[Confidence and class filtering]
    H --> I[Mask coefficients x prototypes]
    I --> J[Resize prototype mask]
    J --> K[Convert network box to source pixels]
    K --> L[Intersect mask with box]
    L --> M[Set selected pixels to zero]
    M --> N[Update overlay: count, masked area, FPS]
```

## Environment Setup

Create or activate your virtual environment, then install required packages.

```bash
cd /home/intellisense05/akinduid/mi

# Example venv activation
source .venv/bin/activate

# Core dependencies
pip install opencv-python pillow ultralytics onnx onnxruntime

# TensorRT Python runtime (required for engine execution from Python)
pip install tensorrt cuda-python
```

## Run the Main Program (TensorRT Engine)

Default run:

```bash
/home/intellisense05/akinduid/mi/.venv/bin/python /home/intellisense05/akinduid/mi/scripts/car_segmentation_viewer.py
```

Custom run with explicit arguments:

```bash
/home/intellisense05/akinduid/mi/.venv/bin/python /home/intellisense05/akinduid/mi/scripts/car_segmentation_viewer.py \
	--model /home/intellisense05/akinduid/mi/models/yolo26n-seg.engine \
	--video /home/intellisense05/akinduid/mi/media/car.mp4 \
	--scale 0.5
```

Show CLI help:

```bash
/home/intellisense05/akinduid/mi/.venv/bin/python /home/intellisense05/akinduid/mi/scripts/car_segmentation_viewer.py --help
```

## Run the DeepStream Pipeline (DeepStream 7.1)

Use this when you want a native DeepStream/GStreamer pipeline with `nvinfer` and on-frame masking.

Default run:

```bash
cd /home/intellisense05/akinduid/mi
python scripts/deepstream_car_segmentation_viewer.py \
	--video media/car.mp4 \
	--config configs/deepstream/config_infer_yolo26n_seg.txt
```

CLI help:

```bash
cd /home/intellisense05/akinduid/mi
python scripts/deepstream_car_segmentation_viewer.py --help
```

Performance mode (headless, no display, prints FPS):

```bash
cd /home/intellisense05/akinduid/mi
python scripts/deepstream_car_segmentation_viewer.py \
	--video media/car.mp4 \
	--config configs/deepstream/config_infer_yolo26n_seg.txt \
	--mode perf \
	--perf-interval 2.0
```

Notes:

- The DeepStream app reads raw `nvinfer` tensor outputs and applies the same dynamic-class mask logic as the TensorRT viewer.
- Use `--mode perf` to disable rendering overhead (`fakesink`) and print throughput logs.
- If your engine output tensor names differ from `output0;output1`, update `configs/deepstream/config_infer_yolo26n_seg.txt`.
- Dynamic classes masked by default: person, bicycle, car, motorcycle, bus, train, truck, boat (COCO IDs `0,1,2,3,5,6,7,8`).

## Convert PT -> ONNX

```bash
cd /home/intellisense05/akinduid/mi
/home/intellisense05/akinduid/mi/.venv/bin/python - <<'PY'
from ultralytics import YOLO
model = YOLO('models/yolo26n-seg.pt')
out = model.export(format='onnx')
print(out)
PY
```

## Convert ONNX -> TensorRT Engine

```bash
cd /home/intellisense05/akinduid/mi
trtexec --onnx=models/yolo26n-seg.onnx --saveEngine=models/yolo26n-seg.engine --fp16
```

## Copy-and-Run Quick Start

Use this block exactly:

```bash
cd /home/intellisense05/akinduid/mi
source .venv/bin/activate

# Run viewer
python scripts/car_segmentation_viewer.py --model models/yolo26n-seg.engine --video media/car.mp4 --scale 0.5

# Optional benchmark
python scripts/benchmark_models.py --warmup 10 --runs 40 --imgsz 640

# Dataset mixed-format benchmark (PT/ONNX)
python scripts/benchmark_cityscapes.py --max-images 50 --output-dir reports/benchmark_report_cityscapes_50

# Dataset engine benchmark (native TensorRT decode)
python scripts/benchmark_engines.py --max-images 50 --output-dir reports/benchmark_report_engines_50
```

## Notes

- Press `q` in the viewer window (or close the window) to exit.
- If TensorRT Python binding is missing, install with `pip install tensorrt cuda-python`.
- If ONNX GPU provider is unstable on your machine, ONNX CPU benchmarking may still work reliably.
