from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from flashsight.config import (
    CAMERA_ROTATE_180 as FS_CAMERA_ROTATE_180,
    FRAME_TIMEOUT_MS,
    HOMOGRAPHY_CHECKER_DETECTIONS_NEEDED,
    HOMOGRAPHY_CHECKER_INNER_COLS,
    HOMOGRAPHY_CHECKER_INNER_ROWS,
    HOMOGRAPHY_CHECKER_MARGIN_RATIO,
    HOMOGRAPHY_CHECKER_MAX_DETECTION_FRAMES,
    HOMOGRAPHY_GRID_COLS,
    HOMOGRAPHY_GRID_ROWS,
    HOMOGRAPHY_MARGIN_RATIO,
    HOMOGRAPHY_POINT_RADIUS,
    HOMOGRAPHY_RANSAC_THRESH_PX,
    MAIN_WIN as FS_MAIN_WIN,
    MAX_TIMEOUT_STREAK,
    PROJ_WIN as FS_PROJ_WIN,
    TIMEOUT_SLEEP_SEC,
    HomographyCalibState,
)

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


def homography_mouse_cb(event, x, y, flags, param):
    del flags
    calib_state: HomographyCalibState | None = param
    if calib_state is None:
        return

    if event == cv2.EVENT_LBUTTONDOWN:
        if len(calib_state.camera_points) < calib_state.target_count:
            calib_state.camera_points.append((x, y))
    elif event == cv2.EVENT_RBUTTONDOWN:
        if calib_state.camera_points:
            calib_state.camera_points.pop()


def build_projector_calibration_points(projector_w: int, projector_h: int) -> np.ndarray:
    margin = max(16, int(round(min(projector_w, projector_h) * HOMOGRAPHY_MARGIN_RATIO)))
    xs = np.linspace(margin, projector_w - 1 - margin, HOMOGRAPHY_GRID_COLS, dtype=np.float32)
    ys = np.linspace(margin, projector_h - 1 - margin, HOMOGRAPHY_GRID_ROWS, dtype=np.float32)

    pts: list[list[float]] = []
    for y in ys:
        for x in xs:
            pts.append([float(x), float(y)])

    return np.array(pts, dtype=np.float32)


def draw_homography_target(img: np.ndarray, center: tuple[int, int], color: tuple[int, int, int], active: bool) -> None:
    thickness = -1 if active else 2
    cv2.circle(img, center, HOMOGRAPHY_POINT_RADIUS, color, thickness)
    cross = HOMOGRAPHY_POINT_RADIUS + 12
    cv2.line(img, (center[0] - cross, center[1]), (center[0] + cross, center[1]), color, 2)
    cv2.line(img, (center[0], center[1] - cross), (center[0], center[1] + cross), color, 2)


def solve_homography(
    cam_pts: np.ndarray,
    projector_pts: np.ndarray,
) -> tuple[np.ndarray | None, str]:
    if cam_pts.shape[0] < 4:
        return None, f"expected >=4 camera points, got {cam_pts.shape[0]}"

    h_cam_to_proj, inliers = cv2.findHomography(
        cam_pts,
        projector_pts,
        method=cv2.RANSAC,
        ransacReprojThreshold=HOMOGRAPHY_RANSAC_THRESH_PX,
    )
    if h_cam_to_proj is None:
        h_cam_to_proj, inliers = cv2.findHomography(cam_pts, projector_pts, method=0)
        if h_cam_to_proj is None:
            return None, "failed to compute homography matrix"

    inlier_text = ""
    if inliers is not None:
        inlier_count = int(np.sum(inliers))
        inlier_text = f"inliers={inlier_count}/{cam_pts.shape[0]}"
    return h_cam_to_proj, inlier_text


def build_checkerboard_projector_pattern(
    projector_w: int,
    projector_h: int,
) -> tuple[np.ndarray, np.ndarray]:
    inner_cols = HOMOGRAPHY_CHECKER_INNER_COLS
    inner_rows = HOMOGRAPHY_CHECKER_INNER_ROWS
    squares_x = inner_cols + 1
    squares_y = inner_rows + 1

    margin = max(12, int(round(min(projector_w, projector_h) * HOMOGRAPHY_CHECKER_MARGIN_RATIO)))
    square_size = int(
        min(
            (projector_w - 2 * margin) / max(1, squares_x),
            (projector_h - 2 * margin) / max(1, squares_y),
        )
    )
    square_size = max(12, square_size)
    board_w = squares_x * square_size
    board_h = squares_y * square_size

    x0 = int((projector_w - board_w) // 2)
    y0 = int((projector_h - board_h) // 2)

    pattern = np.zeros((projector_h, projector_w, 3), dtype=np.uint8)
    for r in range(squares_y):
        for c in range(squares_x):
            if ((r + c) % 2) == 0:
                x1 = x0 + c * square_size
                y1 = y0 + r * square_size
                cv2.rectangle(
                    pattern,
                    (x1, y1),
                    (x1 + square_size - 1, y1 + square_size - 1),
                    (255, 255, 255),
                    -1,
                )

    projector_points: list[tuple[float, float]] = []
    for r in range(inner_rows):
        for c in range(inner_cols):
            projector_points.append((float(x0 + (c + 1) * square_size), float(y0 + (r + 1) * square_size)))
    return pattern, np.array(projector_points, dtype=np.float32)


def detect_checkerboard_corners(frame_bgr: np.ndarray, pattern_size: tuple[int, int]) -> np.ndarray | None:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

    if hasattr(cv2, "findChessboardCornersSB"):
        sb_flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY | cv2.CALIB_CB_NORMALIZE_IMAGE
        found, corners = cv2.findChessboardCornersSB(gray, pattern_size, flags=sb_flags)
        if found and corners is not None:
            return corners.reshape(-1, 2).astype(np.float32)

    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    found, corners = cv2.findChessboardCorners(gray, pattern_size, flags=flags)
    if not found or corners is None:
        return None

    term = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)
    cv2.cornerSubPix(gray, corners, (7, 7), (-1, -1), term)
    return corners.reshape(-1, 2).astype(np.float32)


def run_checkerboard_homography_calibration(
    pipeline: object,
    align: object,
    projector_w: int,
    projector_h: int,
) -> tuple[np.ndarray | None, str]:
    pattern_size = (HOMOGRAPHY_CHECKER_INNER_COLS, HOMOGRAPHY_CHECKER_INNER_ROWS)
    checker_img, projector_points = build_checkerboard_projector_pattern(projector_w, projector_h)
    needed = max(1, HOMOGRAPHY_CHECKER_DETECTIONS_NEEDED)

    print("\nHomography auto-calibration: checkerboard detection")
    print(f"  Pattern: {pattern_size[0]}x{pattern_size[1]} inner corners")
    print("  Tahan kamera/proyektor/surface tetap diam sampai deteksi selesai.")

    detections: list[np.ndarray] = []
    timeout_streak = 0
    processed = 0
    while processed < HOMOGRAPHY_CHECKER_MAX_DETECTION_FRAMES:
        cv2.imshow(FS_PROJ_WIN, checker_img)

        try:
            frames = pipeline.wait_for_frames(timeout_ms=FRAME_TIMEOUT_MS)
            timeout_streak = 0
        except RuntimeError as e:
            if "Frame didn't arrive within" in str(e):
                timeout_streak += 1
                if timeout_streak == 1:
                    print("WARNING: No RGB frame arrived during checkerboard calibration.")
                elif timeout_streak % 5 == 0:
                    print(f"WARNING: Still waiting for RGB frames... ({timeout_streak} consecutive timeouts)")
                if timeout_streak >= MAX_TIMEOUT_STREAK:
                    print("ERROR: Repeated frame timeouts during checkerboard calibration.")
                    return None, "fallback"
                time.sleep(TIMEOUT_SLEEP_SEC)
                continue
            raise

        frames = align.process(frames)
        color_frame = frames.get_color_frame()
        if not color_frame:
            continue

        processed += 1
        frame = np.asanyarray(color_frame.get_data())
        if FS_CAMERA_ROTATE_180:
            frame = cv2.flip(frame, -1)

        corners = detect_checkerboard_corners(frame, pattern_size)
        preview = frame.copy()
        if corners is not None and corners.shape[0] == projector_points.shape[0]:
            detections.append(corners)
            cv2.drawChessboardCorners(preview, pattern_size, corners.reshape(-1, 1, 2), True)
            cv2.putText(
                preview,
                f"Checkerboard detected {min(len(detections), needed)}/{needed}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2,
            )
        else:
            cv2.putText(
                preview,
                "Searching checkerboard...",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2,
            )

        cv2.putText(
            preview,
            "Q/Esc=cancel  M=manual points",
            (15, max(30, preview.shape[0] - 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2,
        )
        cv2.imshow(FS_MAIN_WIN, preview)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q"), ord("Q")):
            print("Checkerboard calibration cancelled.")
            return None, "cancel"
        if key in (ord("m"), ord("M")):
            print("Switching to manual point calibration.")
            return None, "fallback"

        if len(detections) >= needed:
            cam_pts = np.mean(np.stack(detections[-needed:], axis=0), axis=0).astype(np.float32)
            h_cam_to_proj, info = solve_homography(cam_pts, projector_points)
            if h_cam_to_proj is None:
                print(f"WARNING: checkerboard homography solve failed: {info}")
                detections.clear()
                continue
            info_suffix = f" | {info}" if info else ""
            print(f"Checkerboard homography done.{info_suffix}")
            return h_cam_to_proj, "ok"

    print("WARNING: checkerboard not detected reliably. Falling back to manual point calibration.")
    return None, "fallback"


def run_manual_homography_calibration(
    pipeline: object,
    align: object,
    projector_w: int,
    projector_h: int,
) -> np.ndarray | None:
    projector_points = build_projector_calibration_points(projector_w, projector_h)
    calib_state = HomographyCalibState(camera_points=[], target_count=len(projector_points))
    cv2.setMouseCallback(FS_MAIN_WIN, homography_mouse_cb, calib_state)
    total_points = calib_state.target_count

    print("\nHomography manual calibration (fallback):")
    print(f"  Klik titik merah di window kamera, urut dari 1 sampai {total_points}.")
    print("  Titik merahnya tampil di window projector.")
    print("  Right click: undo titik terakhir | R: reset | Q/Esc: batal")

    timeout_streak = 0
    while True:
        try:
            frames = pipeline.wait_for_frames(timeout_ms=FRAME_TIMEOUT_MS)
            timeout_streak = 0
        except RuntimeError as e:
            if "Frame didn't arrive within" in str(e):
                timeout_streak += 1
                if timeout_streak == 1:
                    print("WARNING: No RGB/depth frame arrived during homography calibration.")
                elif timeout_streak % 5 == 0:
                    print(f"WARNING: Still waiting for RGB frames... ({timeout_streak} consecutive timeouts)")

                if timeout_streak >= MAX_TIMEOUT_STREAK:
                    print("ERROR: Repeated frame timeouts during homography calibration.")
                    return None

                time.sleep(TIMEOUT_SLEEP_SEC)
                continue
            raise

        frames = align.process(frames)
        color_frame = frames.get_color_frame()
        if not color_frame:
            continue

        frame = np.asanyarray(color_frame.get_data())
        if FS_CAMERA_ROTATE_180:
            frame = cv2.flip(frame, -1)

        main_view = frame.copy()
        clicked = len(calib_state.camera_points)
        total = calib_state.target_count

        for idx, pt in enumerate(calib_state.camera_points):
            cv2.circle(main_view, pt, 6, (0, 255, 0), -1)
            cv2.putText(
                main_view,
                str(idx + 1),
                (pt[0] + 8, pt[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

        if clicked < total:
            cv2.putText(
                main_view,
                f"Homography: click point {clicked + 1}/{total} (lihat titik merah di projector)",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (255, 255, 255),
                2,
            )
        else:
            cv2.putText(
                main_view,
                "Homography: semua titik sudah diambil, menghitung transform...",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (255, 255, 255),
                2,
            )

        cv2.putText(
            main_view,
            "Right click=undo  R=reset  Q/Esc=cancel",
            (15, max(30, frame.shape[0] - 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
        )

        projector_view = np.zeros((projector_h, projector_w, 3), dtype=np.uint8)
        for idx, p in enumerate(projector_points.astype(np.int32)):
            p_xy = (int(p[0]), int(p[1]))
            if idx < clicked:
                draw_homography_target(projector_view, p_xy, (0, 180, 0), active=False)
            elif idx == clicked:
                draw_homography_target(projector_view, p_xy, (0, 0, 255), active=True)
            else:
                draw_homography_target(projector_view, p_xy, (80, 80, 80), active=False)

            cv2.putText(
                projector_view,
                str(idx + 1),
                (p_xy[0] + HOMOGRAPHY_POINT_RADIUS + 8, p_xy[1] - HOMOGRAPHY_POINT_RADIUS - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
            )

        cv2.putText(
            projector_view,
            f"Calibrating {min(clicked + 1, total)}/{total}",
            (40, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2,
        )

        cv2.imshow(FS_MAIN_WIN, main_view)
        cv2.imshow(FS_PROJ_WIN, projector_view)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q"), ord("Q")):
            print("Homography calibration cancelled.")
            return None
        if key in (ord("r"), ord("R")):
            calib_state.camera_points.clear()
            continue

        if len(calib_state.camera_points) >= calib_state.target_count:
            break

    cam_pts = np.array(calib_state.camera_points, dtype=np.float32)
    h_cam_to_proj, info = solve_homography(cam_pts, projector_points)
    if h_cam_to_proj is None:
        print(f"ERROR: manual homography solve failed: {info}")
        return None

    info_suffix = f" | {info}" if info else ""
    print(f"Manual homography calibration done. Program masuk mode lasso.{info_suffix}")
    return h_cam_to_proj


def run_startup_homography_calibration(
    pipeline: object,
    align: object,
    projector_w: int,
    projector_h: int,
) -> np.ndarray | None:
    h_auto, auto_status = run_checkerboard_homography_calibration(
        pipeline=pipeline,
        align=align,
        projector_w=projector_w,
        projector_h=projector_h,
    )
    if h_auto is not None:
        return h_auto
    if auto_status == "cancel":
        return None
    return run_manual_homography_calibration(
        pipeline=pipeline,
        align=align,
        projector_w=projector_w,
        projector_h=projector_h,
    )


if __name__ == "__main__":
    main()
