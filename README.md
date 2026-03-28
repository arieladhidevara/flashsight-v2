# FlashSight v2

FlashSight v2 is a real-time projector-camera system for object tracking and dynamic projection mapping. It combines camera-side segmentation/tracking, projector mapping (3D calibration or homography fallback), and a browser-based control dashboard.

## Current Repository Layout

```text
FlashSight-v2/
  main.py
  flashsight/
    calibration/
    capture/
    detection/
    geometry/
    projection/
    texture/
    tracking/
    utils/
    web/
      dashboard.py
  frontend/
  scripts/
  models/
  calibration_data/
```

## What It Does

- Real-time object selection and tracking from camera input.
- Projection mapping to projector space using:
  - 3D projector calibration (preferred), or
  - Homography fallback.
- Multiple projection styles:
  - `red` (solid red mask),
  - `stream` (diffusion-based texture),
  - `krea` (Krea realtime video mode).
- Local web dashboard for controls, status, and frame streaming.
- Optional self-calibration flow from the web UI.

## Requirements

- Python 3.10
- NVIDIA GPU with CUDA-enabled PyTorch (main runtime is GPU-only)
- Intel RealSense SDK + `pyrealsense2` for depth mode
- Webcam mode is available for testing without RealSense depth

## Installation

```bash
pip install -r requirements-py310.txt
```

Notes:
- Install the CUDA build of PyTorch first (matching your CUDA version).
- Model checkpoints are not committed by default. See `models/README.md`.

## Run

Default runtime:

```bash
python main.py
```

Webcam mode (no RealSense depth):

```bash
python main.py --webcam
```

Common startup options:

```bash
python main.py --recalibrate-3d
python main.py --startup-calibrate-if-missing
python main.py --calibrate-only
python main.py --no-web-ui --main-window
python main.py --help
```

## Calibration Data

Default calibration outputs are stored in:

- `calibration_data/projector_3d_calibration.json`
- `calibration_data/projector_homography_calibration.json`

Debug snapshots are stored in:

- `calibration_data/debug/selfcalib_debug_camera.jpg`
- `calibration_data/debug/selfcalib_debug_projected.jpg`

These files are environment-specific and mostly git-ignored.

## Utility Scripts

RealSense preview:

```bash
python scripts/preview_realsense.py
```

SAM2 training helper:

```bash
python scripts/train_sam2.py
```
