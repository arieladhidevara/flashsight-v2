# FlashSight v2

FlashSight v2 adalah sistem real-time untuk:
- deteksi + tracking objek dari kamera,
- pemetaan mask ke proyektor (3D reprojection atau homography),
- overlay proyeksi dinamis (red/texture),
- dashboard web untuk kontrol runtime.

Repository ini sudah direstruktur jadi package modular di `flashsight/`.

## Struktur Utama

```text
flashsight/
  capture/
  calibration/
  tracking/
  detection/
  projection/
  geometry/
  texture/
  utils/
  runtime.py
main.py
frontend/
scripts/
models/
calibration_data/
```

## Requirements

- Python 3.10
- NVIDIA GPU + CUDA (runtime utama GPU-only)
- Intel RealSense SDK + `pyrealsense2` (kecuali mode webcam)

Install dependency:

```bash
pip install -r requirements-py310.txt
```

Catatan:
- Install PyTorch CUDA sesuai versi CUDA kamu sebelum install dependency lainnya.
- File model `.pt` tidak di-commit (ukurannya besar). Lihat `models/README.md`.

## Menjalankan App

Jalankan runtime utama:

```bash
python main.py
```

Mode webcam (tanpa RealSense depth):

```bash
python main.py --webcam
```

## Kalibrasi

Kalibrasi dari wrapper:

```bash
python calibration.py
```

Tool kalibrasi kamera/proyektor legacy:

```bash
python projector_camera_calibration.py
```

## Script Tambahan

Preview RealSense:

```bash
python realsense_preview.py
# atau
python scripts/preview_realsense.py
```

Train SAM2:

```bash
python train_sam2.py
# atau
python scripts/train_sam2.py
```

## Data Lokal

- `models/` untuk checkpoint model lokal.
- `calibration_data/` untuk file hasil kalibrasi per device/environment.

Kedua folder ini diset agar artifact besar/lokal tidak otomatis masuk Git.

