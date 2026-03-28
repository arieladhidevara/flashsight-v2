import argparse
import time
from typing import Any

import cv2
import numpy as np

try:
    import pyrealsense2 as rs
except Exception as e:
    print("ERROR: pyrealsense2 belum terpasang / tidak kebaca.")
    raise e


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Minimal RealSense preview")
    parser.add_argument("--width", type=int, default=640, help="Stream width")
    parser.add_argument("--height", type=int, default=480, help="Stream height")
    parser.add_argument("--fps", type=int, default=30, help="Stream FPS")
    parser.add_argument(
        "--with-depth",
        action="store_true",
        help="Also show depth stream (butuh bandwidth USB lebih stabil).",
    )
    parser.add_argument(
        "--color-only",
        action="store_true",
        help="Force color-only mode (override --with-depth).",
    )
    parser.add_argument(
        "--timeout-ms",
        type=int,
        default=1200,
        help="Frame wait timeout (ms).",
    )
    parser.add_argument(
        "--gpu",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable GPU post-processing path when available.",
    )
    parser.add_argument(
        "--gpu-backend",
        type=str,
        default="auto",
        choices=("auto", "torch", "opencv", "cpu"),
        help="GPU backend selection.",
    )
    return parser.parse_args()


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


def main() -> None:
    args = parse_args()

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, int(args.width), int(args.height), rs.format.bgr8, int(args.fps))
    use_depth = bool(args.with_depth) and (not bool(args.color_only))
    if use_depth:
        config.enable_stream(rs.stream.depth, int(args.width), int(args.height), rs.format.z16, int(args.fps))

    mode_text = "COLOR+DEPTH" if use_depth else "COLOR-ONLY"
    print(f"Starting RealSense stream ({mode_text})...")
    pipeline.start(config)
    print("Stream started. Press Q / ESC to quit.")
    gpu_backend, gpu_state, gpu_info = resolve_gpu_backend(bool(args.gpu), str(args.gpu_backend))
    print(f"GPU mode: {gpu_backend.upper()} ({gpu_info})")
    if gpu_backend != "cpu":
        print("Note: display tetap lewat CPU karena OpenCV imshow.")

    cv2.namedWindow("RealSense Color", cv2.WINDOW_AUTOSIZE)
    waiting_color = make_waiting_frame(int(args.width), int(args.height), "Waiting for RealSense color frame...")
    cv2.imshow("RealSense Color", waiting_color)
    if use_depth:
        cv2.namedWindow("RealSense Depth", cv2.WINDOW_AUTOSIZE)
        waiting_depth = make_waiting_frame(int(args.width), int(args.height), "Waiting for RealSense depth frame...")
        cv2.imshow("RealSense Depth", waiting_depth)
    cv2.waitKey(1)

    fps_ema = 0.0
    last_t = time.perf_counter()
    timeout_streak = 0

    try:
        while True:
            try:
                frames = pipeline.wait_for_frames(timeout_ms=int(max(1, args.timeout_ms)))
            except RuntimeError as e:
                if "Frame didn't arrive within" in str(e):
                    timeout_streak += 1
                    if timeout_streak == 1 or timeout_streak % 30 == 0:
                        print(
                            "WARNING: Frame timeout dari camera. "
                            "Cek kabel/port USB 3.x, atau coba mode color-only."
                        )
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q")):
                        break
                    continue
                raise

            timeout_streak = 0
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue

            color_bgr = np.asanyarray(color_frame.get_data())
            if gpu_backend != "cpu":
                try:
                    color_bgr = process_color_on_gpu(color_bgr, gpu_backend, gpu_state)
                except Exception as e:
                    print(f"WARNING: GPU processing error ({e}); fallback ke CPU.")
                    gpu_backend, gpu_state = "cpu", None

            now_t = time.perf_counter()
            dt = max(1e-6, now_t - last_t)
            last_t = now_t
            fps_now = 1.0 / dt
            fps_ema = fps_now if fps_ema <= 0.0 else ((0.9 * fps_ema) + (0.1 * fps_now))

            cv2.putText(
                color_bgr,
                f"FPS: {fps_ema:.1f}",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (30, 255, 30),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("RealSense Color", color_bgr)

            if use_depth:
                depth_frame = frames.get_depth_frame()
                if depth_frame:
                    depth_colored = depth_to_colormap(depth_frame)
                    cv2.imshow("RealSense Depth", depth_colored)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
    finally:
        try:
            pipeline.stop()
        except Exception:
            pass
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
