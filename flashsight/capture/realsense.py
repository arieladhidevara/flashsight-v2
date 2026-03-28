from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np

from flashsight.config import (
    CAMERA_ROTATE_180,
    FRAME_TIMEOUT_MS,
    MAIN_LOOP_POLL_IDLE_SLEEP_SEC,
    MAIN_LOOP_POLL_WINDOW_SEC,
    PIPELINE_RESTART_SLEEP_SEC,
    REALSENSE_QUEUE_CAPACITY,
    STARTUP_FRAME_WARMUP_COUNT,
    STARTUP_FRAME_WARMUP_MAX_ATTEMPTS,
    TIMEOUT_SLEEP_SEC,
    CameraIntrinsics,
)

try:
    import pyrealsense2 as rs
except Exception:
    rs = None


def get_camera_intrinsics(profile: rs.pipeline_profile) -> CameraIntrinsics:
    color_stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
    intr = color_stream.get_intrinsics()
    return CameraIntrinsics(
        fx=float(intr.fx),
        fy=float(intr.fy),
        ppx=float(intr.ppx),
        ppy=float(intr.ppy),
    )


def start_realsense_pipeline(
    pipeline: rs.pipeline,
    config: rs.config,
    *,
    frame_queue: Any | None = None,
) -> tuple[rs.pipeline_profile, float, rs.align, CameraIntrinsics]:
    if frame_queue is None:
        profile = pipeline.start(config)
    else:
        profile = pipeline.start(config, frame_queue)
    depth_sensor = profile.get_device().first_depth_sensor()
    depth_scale = float(depth_sensor.get_depth_scale())
    align = rs.align(rs.stream.color)
    camera_intr = get_camera_intrinsics(profile)
    return profile, depth_scale, align, camera_intr


def drain_realsense_frame_queue(frame_queue: Any | None) -> None:
    if frame_queue is None:
        return
    try:
        while True:
            frame = frame_queue.poll_for_frame()
            if not frame:
                break
    except Exception:
        pass


def restart_realsense_pipeline(
    pipeline: rs.pipeline,
    config: rs.config,
    *,
    reason: str,
    frame_queue: Any | None = None,
) -> tuple[rs.pipeline_profile | None, float | None, rs.align | None, CameraIntrinsics | None]:
    print(f"WARNING: Restarting RealSense pipeline ({reason})...")
    try:
        pipeline.stop()
    except Exception:
        pass

    time.sleep(PIPELINE_RESTART_SLEEP_SEC)
    drain_realsense_frame_queue(frame_queue)

    try:
        profile, depth_scale, align, camera_intr = start_realsense_pipeline(
            pipeline,
            config,
            frame_queue=frame_queue,
        )
    except Exception as e:
        print(f"ERROR: RealSense pipeline restart failed: {e}")
        return None, None, None, None

    print("INFO: RealSense pipeline restarted.")
    return profile, depth_scale, align, camera_intr


def warmup_realsense_frames(
    pipeline: rs.pipeline,
    align: rs.align,
    depth_scale: float,
    *,
    frames_needed: int = STARTUP_FRAME_WARMUP_COUNT,
    max_attempts: int = STARTUP_FRAME_WARMUP_MAX_ATTEMPTS,
) -> bool:
    ready = 0
    attempts = 0

    while attempts < int(max(1, max_attempts)) and ready < int(max(1, frames_needed)):
        # Keep startup snappy by polling latest frame with a short window.
        frame, depth_m = poll_latest_aligned_color_depth(
            pipeline,
            align,
            depth_scale,
            poll_window_sec=MAIN_LOOP_POLL_WINDOW_SEC,
            idle_sleep_sec=MAIN_LOOP_POLL_IDLE_SLEEP_SEC,
        )
        attempts += 1
        if frame is None or depth_m is None:
            time.sleep(TIMEOUT_SLEEP_SEC)
            continue
        ready += 1

    return ready >= int(max(1, frames_needed))


def make_realsense_frame_queue() -> Any:
    return rs.frame_queue(int(max(1, REALSENSE_QUEUE_CAPACITY)), True)


def grab_aligned_color_depth(
    pipeline: rs.pipeline,
    align: rs.align,
    depth_scale: float,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    try:
        frames = pipeline.wait_for_frames(timeout_ms=FRAME_TIMEOUT_MS)
    except RuntimeError as e:
        if "Frame didn't arrive within" in str(e):
            return None, None
        raise

    frames = align.process(frames)
    color_frame = frames.get_color_frame()
    depth_frame = frames.get_depth_frame()
    if not color_frame or not depth_frame:
        return None, None

    frame = np.asanyarray(color_frame.get_data())
    depth_raw = np.asanyarray(depth_frame.get_data()).astype(np.float32)
    depth_m = depth_raw * float(depth_scale)
    if CAMERA_ROTATE_180:
        frame = cv2.flip(frame, -1)
        depth_m = cv2.flip(depth_m, -1)
    return frame, depth_m


def poll_latest_aligned_color_depth(
    pipeline: rs.pipeline,
    align: rs.align,
    depth_scale: float,
    *,
    poll_window_sec: float = MAIN_LOOP_POLL_WINDOW_SEC,
    idle_sleep_sec: float = MAIN_LOOP_POLL_IDLE_SLEEP_SEC,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    latest_frames = None
    deadline = time.perf_counter() + max(0.0, float(poll_window_sec))

    while True:
        frames = pipeline.poll_for_frames()
        if frames:
            latest_frames = frames
            # Drain immediately available backlog so the runtime processes the freshest frame.
            continue
        if latest_frames is not None:
            break
        if time.perf_counter() >= deadline:
            return None, None
        time.sleep(max(0.0, float(idle_sleep_sec)))

    frames = align.process(latest_frames)
    color_frame = frames.get_color_frame()
    depth_frame = frames.get_depth_frame()
    if not color_frame or not depth_frame:
        return None, None

    frame = np.asanyarray(color_frame.get_data())
    depth_raw = np.asanyarray(depth_frame.get_data()).astype(np.float32)
    depth_m = depth_raw * float(depth_scale)
    if CAMERA_ROTATE_180:
        frame = cv2.flip(frame, -1)
        depth_m = cv2.flip(depth_m, -1)
    return frame, depth_m


def poll_latest_aligned_color_depth_from_queue(
    frame_queue: Any,
    align: rs.align,
    depth_scale: float,
    *,
    poll_window_sec: float = MAIN_LOOP_POLL_WINDOW_SEC,
    idle_sleep_sec: float = MAIN_LOOP_POLL_IDLE_SLEEP_SEC,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    latest_frame = None
    deadline = time.perf_counter() + max(0.0, float(poll_window_sec))

    while True:
        frame = frame_queue.poll_for_frame()
        if frame:
            latest_frame = frame
            continue
        if latest_frame is not None:
            break
        if time.perf_counter() >= deadline:
            return None, None
        time.sleep(max(0.0, float(idle_sleep_sec)))

    try:
        frameset = latest_frame.as_frameset()
    except Exception:
        return None, None
    if not frameset:
        return None, None

    frames = align.process(frameset)
    color_frame = frames.get_color_frame()
    depth_frame = frames.get_depth_frame()
    if not color_frame or not depth_frame:
        return None, None

    # Copy out of RealSense-owned buffers so the latest-frame queue can keep running safely.
    frame_bgr = np.asanyarray(color_frame.get_data()).copy()
    depth_raw = np.asanyarray(depth_frame.get_data()).astype(np.float32, copy=True)
    depth_m = depth_raw * float(depth_scale)
    if CAMERA_ROTATE_180:
        frame_bgr = cv2.flip(frame_bgr, -1)
        depth_m = cv2.flip(depth_m, -1)
    return frame_bgr, depth_m


def warmup_realsense_frame_queue(
    frame_queue: Any,
    align: rs.align,
    depth_scale: float,
    *,
    frames_needed: int = 1,
    max_attempts: int = 4,
) -> bool:
    ready = 0
    attempts = 0

    while attempts < int(max(1, max_attempts)) and ready < int(max(1, frames_needed)):
        frame, depth_m = poll_latest_aligned_color_depth_from_queue(
            frame_queue,
            align,
            depth_scale,
            poll_window_sec=MAIN_LOOP_POLL_WINDOW_SEC,
            idle_sleep_sec=MAIN_LOOP_POLL_IDLE_SLEEP_SEC,
        )
        attempts += 1
        if frame is None or depth_m is None:
            time.sleep(TIMEOUT_SLEEP_SEC)
            continue
        ready += 1

    return ready >= int(max(1, frames_needed))


def depth_to_colormap(depth_frame: rs.depth_frame) -> np.ndarray:
    depth_raw = np.asanyarray(depth_frame.get_data())
    depth_vis = cv2.convertScaleAbs(depth_raw, alpha=0.03)
    return cv2.applyColorMap(depth_vis, cv2.COLORMAP_TURBO)


def make_waiting_frame(width: int, height: int, text: str) -> np.ndarray:
    frame = np.zeros((max(120, int(height)), max(160, int(width)), 3), dtype=np.uint8)
    cv2.putText(
        frame,
        text,
        (12, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 220, 255),
        2,
        cv2.LINE_AA,
    )
    return frame


def resolve_gpu_backend(enable_gpu: bool, preferred_backend: str) -> tuple[str, Any, str]:
    backend = str(preferred_backend).strip().lower()
    if (not enable_gpu) or backend == "cpu":
        return "cpu", None, "disabled"

    if backend in ("auto", "opencv"):
        try:
            cuda_count = int(cv2.cuda.getCudaEnabledDeviceCount()) if hasattr(cv2, "cuda") else 0
        except Exception:
            cuda_count = 0
        if cuda_count > 0:
            try:
                cv2.cuda.setDevice(0)
            except Exception:
                pass
            return "opencv", {"gpu_mat": cv2.cuda_GpuMat()}, f"OpenCV CUDA devices={cuda_count}"
        if backend == "opencv":
            return "cpu", None, "OpenCV CUDA device tidak tersedia"

    if backend in ("auto", "torch"):
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                return "torch", {"torch": torch, "device": torch.device("cuda:0")}, "torch cuda:0"
            if backend == "torch":
                return "cpu", None, "torch CUDA tidak tersedia"
        except Exception as e:
            if backend == "torch":
                return "cpu", None, f"torch init gagal: {e}"

    return "cpu", None, "no compatible GPU backend"


def process_color_on_gpu(color_bgr: np.ndarray, backend: str, state: Any) -> np.ndarray:
    if backend == "opencv":
        gpu_mat = state["gpu_mat"]
        gpu_mat.upload(color_bgr)
        gpu_rgb = cv2.cuda.cvtColor(gpu_mat, cv2.COLOR_BGR2RGB)
        gpu_bgr = cv2.cuda.cvtColor(gpu_rgb, cv2.COLOR_RGB2BGR)
        return gpu_bgr.download()

    if backend == "torch":
        torch_mod = state["torch"]
        device = state["device"]
        t = torch_mod.from_numpy(color_bgr).to(device=device, dtype=torch_mod.float32, non_blocking=True)
        t = t[..., [2, 1, 0]]
        t = t[..., [2, 1, 0]]
        out = t.clamp(0.0, 255.0).to(dtype=torch_mod.uint8).cpu().numpy()
        return out

    return color_bgr
