from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

try:
    import pyrealsense2 as rs
except Exception:
    rs = None


MAIN_WIN = "Calibration - Main"
PROJ_WIN = "Calibration - Projector"
ASPECT_W = 16.0
ASPECT_H = 9.0
ASPECT = ASPECT_W / ASPECT_H
MIN_RECT_W = 120.0
MAX_RECT_W = 4000.0

CAMERA_ROTATE_180 = True


@dataclass
class Rect169:
    cx: float
    cy: float
    width: float

    @property
    def height(self) -> float:
        return self.width / ASPECT

    def bounds(self) -> tuple[int, int, int, int]:
        w = self.width
        h = self.height
        x1 = int(round(self.cx - 0.5 * w))
        y1 = int(round(self.cy - 0.5 * h))
        x2 = int(round(self.cx + 0.5 * w))
        y2 = int(round(self.cy + 0.5 * h))
        return x1, y1, x2, y2


@dataclass
class CalibSample:
    rect_width_px: float
    rect_height_px: float
    zoom: float
    center_x: float
    center_y: float
    rect_x1: int
    rect_y1: int
    rect_x2: int
    rect_y2: int
    frame_w: int
    frame_h: int


@dataclass
class UIState:
    frame_w: int = 1280
    frame_h: int = 720
    rect: Rect169 | None = None
    dragging_move: bool = False
    dragging_resize: bool = False
    drag_off_x: float = 0.0
    drag_off_y: float = 0.0
    resize_start_y: int = 0
    resize_start_w: float = 0.0

    sample: CalibSample | None = None

    def ensure_rect(self) -> None:
        if self.rect is None:
            self.rect = Rect169(
                cx=self.frame_w * 0.5,
                cy=self.frame_h * 0.5,
                width=self.frame_w * 0.55,
            )
            clamp_rect(self.rect, self.frame_w, self.frame_h)


ui = UIState()


def _require_rs() -> None:
    if rs is None:
        raise RuntimeError("pyrealsense2 not found. Install Intel RealSense SDK Python bindings.")


def clamp_rect(rect: Rect169, frame_w: int, frame_h: int) -> None:
    max_w_by_h = frame_h * ASPECT
    rect.width = float(np.clip(rect.width, MIN_RECT_W, min(MAX_RECT_W, frame_w, max_w_by_h)))
    half_w = 0.5 * rect.width
    half_h = 0.5 * rect.height
    rect.cx = float(np.clip(rect.cx, half_w, frame_w - half_w))
    rect.cy = float(np.clip(rect.cy, half_h, frame_h - half_h))


def inside_rect(x: int, y: int, rect: Rect169) -> bool:
    x1, y1, x2, y2 = rect.bounds()
    return (x1 <= x <= x2) and (y1 <= y <= y2)


def on_mouse(event: int, x: int, y: int, flags: int, _param) -> None:
    if ui.rect is None:
        return

    if event == cv2.EVENT_LBUTTONDOWN:
        if inside_rect(x, y, ui.rect):
            ui.dragging_move = True
            ui.drag_off_x = x - ui.rect.cx
            ui.drag_off_y = y - ui.rect.cy

    elif event == cv2.EVENT_LBUTTONUP:
        ui.dragging_move = False

    elif event == cv2.EVENT_RBUTTONDOWN:
        ui.dragging_resize = True
        ui.resize_start_y = y
        ui.resize_start_w = ui.rect.width

    elif event == cv2.EVENT_RBUTTONUP:
        ui.dragging_resize = False

    elif event == cv2.EVENT_MOUSEMOVE:
        if ui.dragging_move and (flags & cv2.EVENT_FLAG_LBUTTON):
            ui.rect.cx = float(x - ui.drag_off_x)
            ui.rect.cy = float(y - ui.drag_off_y)
            clamp_rect(ui.rect, ui.frame_w, ui.frame_h)

        if ui.dragging_resize and (flags & cv2.EVENT_FLAG_RBUTTON):
            dy = float(ui.resize_start_y - y)
            scale = 1.0 + (dy * 0.004)
            ui.rect.width = float(max(MIN_RECT_W, ui.resize_start_w * scale))
            clamp_rect(ui.rect, ui.frame_w, ui.frame_h)

    elif event == cv2.EVENT_MOUSEWHEEL:
        delta = 0
        if hasattr(cv2, "getMouseWheelDelta"):
            delta = int(cv2.getMouseWheelDelta(flags))
        else:
            delta = 120 if flags > 0 else -120

        if delta > 0:
            ui.rect.width *= 1.07
        elif delta < 0:
            ui.rect.width *= 0.93
        clamp_rect(ui.rect, ui.frame_w, ui.frame_h)


def draw_rect_overlay(img: np.ndarray, rect: Rect169) -> None:
    x1, y1, x2, y2 = rect.bounds()
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 255), 2)

    # corner markers
    for p in ((x1, y1), (x2, y1), (x2, y2), (x1, y2)):
        cv2.circle(img, p, 4, (0, 255, 255), -1)

    cv2.putText(
        img,
        f"Rect 16:9 | w={int(rect.width)} px h={int(rect.height)} px",
        (x1 + 8, max(24, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 255),
        2,
    )


def draw_projector_border(img: np.ndarray, thickness: int = 8) -> None:
    h, w = img.shape[:2]
    t = max(1, min(thickness, max(1, min(h, w) // 4)))
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), (0, 0, 255), t)


def compute_zoom_from_rect(rect: Rect169, frame_w: int) -> float:
    return float(frame_w / max(rect.width, 1.0))


def capture_sample(rect: Rect169, frame_w: int, frame_h: int) -> CalibSample:
    x1, y1, x2, y2 = rect.bounds()
    return CalibSample(
        rect_width_px=float(rect.width),
        rect_height_px=float(rect.height),
        zoom=float(compute_zoom_from_rect(rect, frame_w)),
        center_x=float(rect.cx),
        center_y=float(rect.cy),
        rect_x1=int(x1),
        rect_y1=int(y1),
        rect_x2=int(x2),
        rect_y2=int(y2),
        frame_w=int(frame_w),
        frame_h=int(frame_h),
    )


def sample_text(name: str, s: CalibSample | None) -> str:
    if s is None:
        return f"{name}: -"
    return (
        f"{name}: "
        f"rect=({s.rect_x1},{s.rect_y1})-({s.rect_x2},{s.rect_y2}) | "
        f"zoom={s.zoom:.3f}x"
    )

def save_calibration(path: Path, sample: CalibSample | None) -> None:
    payload = {"sample": asdict(sample) if sample else None}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def save_pixel_report_txt(path: Path, sample: CalibSample | None) -> None:
    lines: list[str] = []
    lines.append("# projector calibration pixel anchors")
    lines.append("# values are in camera pixel coordinates")

    if sample is None:
        lines.append("sample_available=false")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return

    lines.append("sample_available=true")
    lines.append(f"sample_frame_w={sample.frame_w}")
    lines.append(f"sample_frame_h={sample.frame_h}")
    lines.append(f"sample_rect_x1={sample.rect_x1}")
    lines.append(f"sample_rect_y1={sample.rect_y1}")
    lines.append(f"sample_rect_x2={sample.rect_x2}")
    lines.append(f"sample_rect_y2={sample.rect_y2}")
    lines.append(f"sample_center_x={sample.center_x:.3f}")
    lines.append(f"sample_center_y={sample.center_y:.3f}")
    lines.append(f"sample_rect_w={sample.rect_width_px:.3f}")
    lines.append(f"sample_rect_h={sample.rect_height_px:.3f}")
    lines.append(f"sample_zoom={sample.zoom:.6f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def list_realsense_devices() -> list[str]:
    _require_rs()
    ctx = rs.context()
    out: list[str] = []
    for d in ctx.query_devices():
        try:
            name = d.get_info(rs.camera_info.name)
        except Exception:  # noqa: BLE001
            name = "UnknownDevice"
        try:
            serial = d.get_info(rs.camera_info.serial_number)
        except Exception:  # noqa: BLE001
            serial = "unknown-serial"
        out.append(f"{name} [{serial}]")
    return out


def start_realsense_color(wait_for_device_sec: float = 8.0) -> tuple[rs.pipeline, tuple[int, int, int]]:
    _require_rs()
    pipeline = rs.pipeline()

    # Preferred, then fallback resolutions.
    candidates = [
        (1280, 720, 30),
        (960, 540, 30),
        (640, 480, 30),
    ]

    t0 = time.time()
    last_err = None
    while time.time() - t0 < wait_for_device_sec:
        devices = list_realsense_devices()
        if not devices:
            time.sleep(0.4)
            continue

        for w, h, fps in candidates:
            try:
                cfg = rs.config()
                cfg.enable_stream(rs.stream.color, w, h, rs.format.bgr8, fps)
                pipeline.start(cfg)
                return pipeline, (w, h, fps)
            except Exception as e:  # noqa: BLE001
                last_err = e
                time.sleep(0.05)

        # Device exists but stream couldn't start yet (often busy/reconnecting), retry.
        time.sleep(0.4)

    devices = list_realsense_devices()
    if not devices:
        raise RuntimeError(
            "No RealSense device connected. "
            "Plug camera into USB 3.0, wait 1-2 seconds, and close apps that may lock it."
        )
    raise RuntimeError(
        f"RealSense detected ({', '.join(devices)}) but failed to start color stream: {last_err}. "
        "Close other camera apps (realsense-viewer/Zoom/OBS), then retry."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RealSense <-> Projector calibration helper (16:9 rect)")
    parser.add_argument("--projector-x", type=int, default=1920, help="Projector window X position (secondary monitor)")
    parser.add_argument("--projector-y", type=int, default=0, help="Projector window Y position (secondary monitor)")
    parser.add_argument("--output-json", default="calibration_data/projector_calibration.json", help="Where to save calibration JSON")
    parser.add_argument("--output-txt", default="calibration_data/projector_calibration_pixels.txt", help="Where to save pixel anchor TXT")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_json = Path(args.output_json)
    out_txt = Path(args.output_txt)

    try:
        pipeline, started = start_realsense_color()
    except RuntimeError as e:
        print(f"ERROR: {e}")
        print("Quick checks:")
        print("  1) Replug RealSense to USB 3.0 port (avoid hubs).")
        print("  2) Close apps using camera (realsense-viewer, Zoom, Teams, OBS, etc).")
        print("  3) Re-run this command after 2-3 seconds.")
        return
    print(f"RealSense color stream: {started[0]}x{started[1]} @ {started[2]} FPS")

    cv2.namedWindow(MAIN_WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(MAIN_WIN, 1280, 720)
    cv2.setMouseCallback(MAIN_WIN, on_mouse)

    cv2.namedWindow(PROJ_WIN, cv2.WINDOW_NORMAL)
    cv2.moveWindow(PROJ_WIN, args.projector_x, args.projector_y)
    cv2.setWindowProperty(PROJ_WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    print("\nControls:")
    print("  Mouse left drag inside rect : move rect")
    print("  Mouse wheel / right drag    : resize rect (fixed 16:9)")
    print("  S                           : save current rectangle calibration")
    print("  C                           : clear saved calibration")
    print("  Q / ESC                     : quit\n")
    print(f"Projector window moved to x={args.projector_x}, y={args.projector_y}")

    try:
        timeout_streak = 0
        while True:
            try:
                frames = pipeline.wait_for_frames(timeout_ms=5000)
                timeout_streak = 0
            except RuntimeError as e:
                if "Frame didn't arrive within" in str(e):
                    timeout_streak += 1
                    if timeout_streak == 1:
                        print("WARNING: No RGB frame. Check USB 3.0 cable/port and app conflicts.")
                    elif timeout_streak % 5 == 0:
                        print(f"WARNING: Still waiting for RGB frames... ({timeout_streak} timeouts)")
                    continue
                raise

            color_frame = frames.get_color_frame()
            if not color_frame:
                continue

            frame = np.asanyarray(color_frame.get_data())
            if CAMERA_ROTATE_180:
                frame = cv2.flip(frame, -1)
            ui.frame_h, ui.frame_w = frame.shape[:2]
            ui.ensure_rect()
            clamp_rect(ui.rect, ui.frame_w, ui.frame_h)

            live_zoom = compute_zoom_from_rect(ui.rect, ui.frame_w)
            projector_frame = frame.copy()
            draw_projector_border(projector_frame)

            main = frame.copy()
            draw_rect_overlay(main, ui.rect)
            cv2.putText(
                main,
                "Single-shot calibration mode",
                (18, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                main,
                "Press S to save current rectangle | C to clear",
                (18, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                main,
                sample_text("Saved", ui.sample),
                (18, 82),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (180, 255, 220),
                2,
            )
            cv2.putText(
                main,
                f"Projector: LOCKED RAW RGB + red border | Live zoom from rect: {live_zoom:.3f}x",
                (18, 108),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
            )

            cv2.imshow(MAIN_WIN, main)
            cv2.imshow(PROJ_WIN, projector_frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            if key in (ord("c"), ord("C")):
                ui.sample = None
                print("Cleared saved sample.")
                save_pixel_report_txt(out_txt, ui.sample)
                print(f"Updated pixel anchors TXT -> {out_txt.resolve()}")
            if key in (ord("s"), ord("S")):
                ui.sample = capture_sample(ui.rect, ui.frame_w, ui.frame_h)
                save_calibration(out_json, ui.sample)
                save_pixel_report_txt(out_txt, ui.sample)
                print(f"Saved calibration JSON -> {out_json.resolve()}")
                print(f"Saved pixel anchors TXT -> {out_txt.resolve()}")

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


def solve_homography(*args, **kwargs):
    from flashsight.runtime import solve_homography as _impl

    return _impl(*args, **kwargs)


def run_checkerboard_homography_calibration(*args, **kwargs):
    from flashsight.runtime import run_checkerboard_homography_calibration as _impl

    return _impl(*args, **kwargs)


def run_manual_homography_calibration(*args, **kwargs):
    from flashsight.runtime import run_manual_homography_calibration as _impl

    return _impl(*args, **kwargs)


def run_startup_homography_calibration(*args, **kwargs):
    from flashsight.runtime import run_startup_homography_calibration as _impl

    return _impl(*args, **kwargs)


if __name__ == "__main__":
    main()
