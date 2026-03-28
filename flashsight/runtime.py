import argparse
import base64
import inspect
import json
import queue
import threading
import time
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from web_dashboard import DashboardServer
from flashsight.calibration.self_calib import run_self_calibration
from flashsight.calibration.io import (
    load_homography_calibration,
    load_projector_3d_calibration,
    save_homography_calibration,
    save_projector_3d_calibration,
    solve_projection_matrix_cam3d_to_proj,
)
from flashsight.capture.realsense import (
    drain_realsense_frame_queue,
    get_camera_intrinsics,
    grab_aligned_color_depth,
    make_realsense_frame_queue,
    poll_latest_aligned_color_depth,
    poll_latest_aligned_color_depth_from_queue,
    restart_realsense_pipeline,
    start_realsense_pipeline,
    warmup_realsense_frame_queue,
    warmup_realsense_frames,
)

mp: Any | None = None
_mediapipe_import_attempted = False
_mediapipe_import_error: BaseException | None = None


def load_mediapipe(verbose: bool = False) -> Any | None:
    global mp, _mediapipe_import_attempted, _mediapipe_import_error

    if _mediapipe_import_attempted:
        return mp

    _mediapipe_import_attempted = True
    if verbose:
        print("Pointer mode: loading MediaPipe Hands...")

    t0 = time.perf_counter()
    try:
        import mediapipe as mediapipe_module

        mp = mediapipe_module
        if verbose:
            print(f"Pointer mode: MediaPipe import ready in {time.perf_counter() - t0:.1f}s.")
    except KeyboardInterrupt as e:
        _mediapipe_import_error = e
        mp = None
        if verbose:
            print("WARNING: MediaPipe import interrupted, fallback pointer detector aktif.")
    except Exception as e:
        _mediapipe_import_error = e
        mp = None
        if verbose:
            print(f"WARNING: mediapipe import failed, fallback pointer detector aktif: {e}")

    return mp

try:
    import pyrealsense2 as rs
except Exception as e:
    print("ERROR: pyrealsense2 not found. Install Intel RealSense SDK Python bindings.")
    raise e


# -----------------------------
# Config
# -----------------------------
COLOR_W, COLOR_H, FPS = 640, 480, 30
CAMERA_ROTATE_180 = True
MAIN_WIN = "RGB (lasso here)"
PROJ_WIN = "Projector (fullscreen)"
PROJECTOR_X = 1920
PROJECTOR_Y = 0
CALIB3D_JSON_PATH = "calibration_data/projector_3d_calibration.json"
HOMOGRAPHY_JSON_PATH = "calibration_data/projector_homography_calibration.json"
HOMOGRAPHY_MARGIN_RATIO = 0.08
HOMOGRAPHY_POINT_RADIUS = 16
HOMOGRAPHY_GRID_COLS = 4
HOMOGRAPHY_GRID_ROWS = 3
HOMOGRAPHY_RANSAC_THRESH_PX = 5.0
HOMOGRAPHY_CHECKER_INNER_COLS = 9
HOMOGRAPHY_CHECKER_INNER_ROWS = 6
HOMOGRAPHY_CHECKER_MARGIN_RATIO = 0.06
HOMOGRAPHY_CHECKER_DETECTIONS_NEEDED = 4
HOMOGRAPHY_CHECKER_MAX_DETECTION_FRAMES = 220
PROJ3D_GRID_COLS = 8
PROJ3D_GRID_ROWS = 6
PROJ3D_MARGIN_RATIO = 0.08
PROJ3D_DOT_RADIUS = 14
PROJ3D_SETTLE_FRAMES = 2
PROJ3D_BASELINE_FRAMES = 2
PROJ3D_CAPTURE_FRAMES = 2
PROJ3D_MAX_RETRY_PER_POINT = 2
PROJ3D_MIN_POINTS = 18
PROJ3D_DIFF_ABS_THRESH = 28.0
PROJ3D_DIFF_REL_THRESH = 0.42
PROJ3D_MIN_BLOB_AREA = 16.0

# Model (legacy constants kept for any remaining helper references)
MODEL_IMG_SIZE = 640
MODEL_CONF = 0.25
MODEL_IOU = 0.45
MODEL_MAX_DET = 100
TRACKER_CFG = "botsort.yaml"

# SAM2 — used for click-to-segment and per-frame tracking when available
SAM2_MODEL_CFG = "configs/sam2/sam2_hiera_t.yaml"
SAM2_CHECKPOINT = "models/sam2_hiera_tiny.pt"
SAM2_TRACK_N_POINTS = 8  # how many points to sample from prev mask for tracking


# Frame acquisition
FRAME_TIMEOUT_MS = 5000
MAX_TIMEOUT_STREAK = 12
TIMEOUT_SLEEP_SEC = 0.05
PIPELINE_RESTART_TIMEOUT_STREAK = 3
PIPELINE_MAX_RESTARTS = 2
PIPELINE_RESTART_SLEEP_SEC = 0.35
STARTUP_FRAME_WARMUP_COUNT = 1
STARTUP_FRAME_WARMUP_MAX_ATTEMPTS = 4
REALSENSE_QUEUE_CAPACITY = 2
MAIN_LOOP_POLL_WINDOW_SEC = 0.12
MAIN_LOOP_POLL_IDLE_SLEEP_SEC = 0.003
MAIN_LOOP_NO_FRAME_WARN_SEC = 0.75
MAIN_LOOP_NO_FRAME_LOG_INTERVAL_SEC = 1.0
MAIN_LOOP_RESTART_GAP_SEC = 2.5
MAIN_LOOP_ABORT_GAP_SEC = 8.0

# Depth
DEPTH_MIN_M = 0.15
DEPTH_MAX_M = 6.0
DEPTH_MIN_VALID_PIXELS = 120
DEPTH_CUE_SIGMA_M = 0.35
DEPTH_EMA_ALPHA = 0.25
DEPTH_VIEW_NEAR_M = 0.20
DEPTH_VIEW_FAR_M = 4.50
DEPTH_VIEW_FOCUS_BELOW_M = 1.20
DEPTH_VIEW_FOCUS_ABOVE_M = 1.80
DEPTH_SHADE_GRAD_SCALE = 9.0
DEPTH_SHADE_AMBIENT = 0.44
DEPTH_SHADE_DIFFUSE = 0.56
DEPTH_SHADE_GAMMA = 0.92
DEPTH_INIT_GATE_M = 0.55
DEPTH_TRACK_GATE_M = 0.45
DEPTH_RENDER_BAND_M = 0.30
DEPTH_RED_ALPHA = 0.86
DEPTH_CONF_MIN_VALID_RATIO = 0.20
DEPTH_CONF_GOOD_PIXELS = 500
DEPTH_CONF_IQR_SCALE_M = 0.18
DEPTH_CONF_LOW = 0.30
DEPTH_CONF_STRICT = 0.70

# Tracking behavior
MIN_INIT_IOU = 0.20
MIN_MASK_AREA_PX = 180
MAX_LOST_FRAMES = 36
INFER_EVERY_N_FRAMES = 1
RELAXED_RECOVERY_MIN_IOU = 0.03
TRACK_PROB_HIT_ALPHA = 0.82
TRACK_PROB_DECAY = 0.90
TRACK_PROB_RENDER_THRESH = 0.34
TRACK_PROB_KEEP_MIN = 0.07
TRACK_PROB_BLUR_SIGMA = 1.6
TRACK_VEL_EMA = 0.40
TRACK_MAX_SHIFT_PX = 36.0
TRACK_AREA_EMA_ALPHA = 0.22
INIT_CENTER_SIGMA_FRAC = 0.14
INIT_AREA_RATIO_MIN = 0.22
INIT_AREA_RATIO_MAX = 3.2
TRACK_AREA_RATIO_HARD_MIN = 0.28
TRACK_AREA_RATIO_HARD_MAX = 3.8
TRACK_AREA_SIM_SIGMA_LOG = 0.42
TRACK_CENTER_SIM_SIGMA_BASE = 55.0
TRACK_CENTER_SIM_SIGMA_GAIN = 0.38
TRACK_CENTER_HARD_MULT = 3.4
TRACK_REF_AREA_HARD_MIN = 0.45
TRACK_REF_AREA_HARD_MAX = 2.40
TRACK_REF_CENTER_HARD_PX = 185.0
COMBINED_ID_MATCH_BONUS = 0.22
COMBINED_ID_MISMATCH_PENALTY = 0.12
COMBINED_ID_ASSIGN_MIN_IOU = 0.08
TRACK_NEVER_DROP_ON_LOST = True
HUMAN_EXCLUDE_ENABLED = True
HUMAN_CLASS_ID = 0  # kept for legacy helper compatibility
HUMAN_EXCLUDE_DILATE_PX = 9
TRACK_EMPTY_FALLBACK_PREDICT_EVERY = 4

# Appearance gallery
GALLERY_UPDATE_EVERY_N = 20   # add entry every N confident frames
GALLERY_MAX_ENTRIES    = 60   # cap on in-memory entries
GALLERY_MIN_MASK_PX    = 400  # ignore tiny masks
GALLERY_HIST_WEIGHT    = 0.8  # score contribution in candidate selection

# Online projection feedback (camera observes projected red and applies offset correction)
PROJ_FB_ENABLED = True
PROJ_FB_UPDATE_EVERY = 3
PROJ_FB_GAIN = 0.28
PROJ_FB_MAX_STEP_PX = 2.5
PROJ_FB_MAX_OFFSET_X = 140.0
PROJ_FB_MAX_OFFSET_Y = 110.0
PROJ_FB_DEADZONE_CAM_PX = 2.0
PROJ_FB_RED_MIN_PIXELS = 80
PROJ_FB_SEARCH_DILATE = 27

# StreamDiffusion texture projection
TEXTURE_MODE_DEFAULT = "stream"
TEXTURE_MODEL_ID = "runwayml/stable-diffusion-v1-5"
TEXTURE_NEG_PROMPT = "blurry, low quality, text, watermark, logo, bad anatomy, cartoon, anime, painting, cgi, stylized render, over-saturated, over-processed, unrealistic lighting"
TEXTURE_NUM_STEPS = 24
TEXTURE_GUIDANCE_SCALE = 7.0
TEXTURE_SEED = -1
TEXTURE_WARMUP_STEPS = 0
TEXTURE_STATUS_FRAMES = 50
TEXTURE_STYLE_SUFFIX = ""
TEXTURE_CLAHE_CLIP_LIMIT = 2.4
TEXTURE_CHROMA_GAIN = 1.10
TEXTURE_SATURATION_GAIN = 1.24
TEXTURE_VALUE_CONTRAST_GAIN = 1.28
TEXTURE_S_CURVE_STEEPNESS = 3.2
TEXTURE_UNSHARP_SIGMA = 0.95
TEXTURE_UNSHARP_AMOUNT = 0.62

# White cue (supporting signal; not hard-only filter)
WHITE_HSV_S_MAX = 70
WHITE_HSV_V_MIN = 75
WHITE_LAB_L_MIN = 90
WHITE_LAB_AB_DEV_MAX = 36
WHITE_RATIO_FLOOR = 0.05
WHITE_RATIO_EMA_ALPHA = 0.10
AUTO_SELECT_SEARCH_RADIUS_PX = 34
AUTO_SELECT_PATCH_RADIUS_PX = 14
AUTO_SELECT_DEPTH_GATE_M = 0.42
AUTO_SELECT_COLOR_LAB_THRESH = 42.0
AUTO_SELECT_COLOR_SAMPLE_RADIUS = 4
AUTO_SELECT_STATUS_FRAMES = 36
RECAL_MOVE_STEP_PX = 1.0
RECAL_MOVE_FAST_PX = 5.0
RECAL_SCALE_STEP = 0.01
RECAL_ROT_STEP_DEG = 0.6
GEOM_UPDATE_EVERY = 4
GEOM_MAX_PLANES = 3
GEOM_MAX_POINTS = 3500
GEOM_MIN_PLANE_POINTS = 140
GEOM_RANSAC_ITERS = 70
GEOM_RANSAC_DIST_M = 0.015

# Web dashboard (modern control UI)
WEB_UI_HOST = "127.0.0.1"
WEB_UI_PORT = 8765
WEB_UI_STREAM_EVERY = 2
CAMERA_COVERAGE_MASK_ENABLED = True
CAMERA_COVERAGE_3D_STRIDE = 2
CAMERA_COVERAGE_3D_DEPTH_SAMPLES_M = (0.28, 0.42, 0.62, 0.92, 1.30, 1.85, 2.55, 3.35, 4.35)
CAMERA_COVERAGE_MASK_ERODE_PX = 2
CAMERA_VIEW_RECT_PAD_RATIO = 0.06
CAMERA_VIEW_RECT_PAD_MIN_PX = 10
PROJECTOR_HOVER_ALPHA = 0.62
PROJECTOR_POINTER_ALPHA = 0.48
PROJECTOR_HOVER_DASH_LEN = 18
PROJECTOR_HOVER_GAP_LEN = 10
PROJECTOR_HOLD_BLINK_HZ = 2.1
PROJECTOR_HOLD_RED_ALPHA_MIN = 0.18
PROJECTOR_HOLD_RED_ALPHA_MAX = 0.84
PROJECTOR_GENERATING_GRADIENT_ALPHA = 0.92
POINTER_GESTURE_ENABLED = True
POINTER_MAX_DEPTH_M = 1.35
POINTER_MIN_CONTOUR_AREA = 320
POINTER_MAX_CONTOUR_AREA = 90000
POINTER_SMOOTH_ALPHA = 0.36
POINTER_MISS_MAX = 10
POINTER_MEDIAPIPE_MAX_HANDS = 1
POINTER_MEDIAPIPE_DET_CONF = 0.50
POINTER_MEDIAPIPE_TRACK_CONF = 0.50
POINTER_AUTO_SELECT_HOLD_FRAMES = 5
POINTER_AUTO_SELECT_COOLDOWN_SEC = 0.9
POINTER_INDEX_ONLY_HOLD_FRAMES = 2
POINTER_LAYER_NEAR_RADIUS_PX = 18


@dataclass
class WhiteModel:
    s_max: float
    v_min: float
    l_min: float
    ab_dev_max: float


@dataclass
class State:
    lasso_points: list[tuple[int, int]]
    lasso_done: bool
    target_locked: bool
    prev_mask: np.ndarray | None
    track_prob: np.ndarray | None
    prev_centroid_xy: tuple[float, float] | None
    velocity_xy: tuple[float, float] | None
    ref_center_xy: tuple[float, float] | None
    ref_area_px: float | None
    area_ema_px: float | None
    proj_offset_xy: tuple[float, float]
    ref_white_ratio: float | None
    white_model: WhiteModel | None
    ref_depth_m: float | None
    curr_depth_m: float | None
    lost_frames: int
    frame_idx: int
    shape_template: np.ndarray | None
    ref_mask: np.ndarray | None
    appearance_gallery: list  # list of np.ndarray HSV histograms, built during session
    yolo_track_id: int | None  # YOLO persistent track ID for this layer's object


@dataclass
class ProjectionLayer:
    layer_id: int
    prompt: str
    texture_bgr: np.ndarray | None
    mask: np.ndarray | None
    track_id: int | None
    lost_frames: int = 0


@dataclass
class HomographyCalibState:
    camera_points: list[tuple[int, int]]
    target_count: int


@dataclass
class CameraIntrinsics:
    fx: float
    fy: float
    ppx: float
    ppy: float


def make_new_state() -> State:
    return State(
        lasso_points=[],
        lasso_done=False,
        target_locked=False,
        prev_mask=None,
        track_prob=None,
        prev_centroid_xy=None,
        velocity_xy=None,
        ref_center_xy=None,
        ref_area_px=None,
        area_ema_px=None,
        proj_offset_xy=(0.0, 0.0),
        ref_white_ratio=None,
        white_model=None,
        ref_depth_m=None,
        curr_depth_m=None,
        lost_frames=0,
        frame_idx=0,
        shape_template=None,
        ref_mask=None,
        appearance_gallery=[],
        yolo_track_id=None,
    )


state = make_new_state()
pending_auto_select_xy: tuple[int, int] | None = None
last_mouse_main_xy: tuple[int, int] | None = None
recal_mode_active = False
_lasso_source: str = "auto"  # "auto" or "manual" — set before target locks
camera_view_crop_for_input_xywh: tuple[int, int, int, int] | None = None
camera_view_frame_for_input_wh: tuple[int, int] | None = None
WEB_UI_KEY_ACTIONS: dict[str, int] = {
    "toggle_depth": ord("d"),
    "toggle_geometry": ord("k"),
    "toggle_feedback": ord("f"),
    "zero_offset": ord("x"),
    "reset_tracking": ord("g"),
    "reset_lasso": ord("r"),
    "quit": ord("q"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FlashSight runtime")
    parser.add_argument("--projector-x", type=int, default=PROJECTOR_X, help="Projector window X position")
    parser.add_argument("--projector-y", type=int, default=PROJECTOR_Y, help="Projector window Y position")
    parser.add_argument("--calib3d-json", type=str, default=CALIB3D_JSON_PATH, help="Path for saved 3D projector calibration JSON")
    parser.add_argument("--homography-json", type=str, default=HOMOGRAPHY_JSON_PATH, help="Path for saved homography calibration JSON")
    parser.add_argument("--recalibrate-3d", action="store_true", help="Force recalibration mode (3D first, then homography fallback)")
    parser.add_argument(
        "--startup-calibrate-if-missing",
        action="store_true",
        help="If calibration files are missing, run interactive calibration during startup",
    )
    parser.add_argument(
        "--calibrate-only",
        action="store_true",
        help="Run calibration flow only (save files, then exit without tracking)",
    )
    parser.add_argument(
        "--texture-mode",
        type=str,
        default=TEXTURE_MODE_DEFAULT,
        choices=("red", "stream", "krea"),
        help="Projection style: legacy red mask, StreamDiffusion texture, or Krea AI realtime.",
    )
    parser.add_argument(
        "--texture-prompt",
        type=str,
        default="",
        help="Initial texture prompt. If empty, prompt is asked after first lock.",
    )
    parser.add_argument(
        "--texture-model-id",
        type=str,
        default=TEXTURE_MODEL_ID,
        help="Diffusion model id/path used by StreamDiffusion.",
    )
    parser.add_argument(
        "--texture-negative-prompt",
        type=str,
        default=TEXTURE_NEG_PROMPT,
        help="Negative prompt for texture generation.",
    )
    parser.add_argument(
        "--texture-steps",
        type=int,
        default=TEXTURE_NUM_STEPS,
        help="Inference steps used when generating texture.",
    )
    parser.add_argument(
        "--texture-guidance",
        type=float,
        default=TEXTURE_GUIDANCE_SCALE,
        help="CFG guidance scale for texture generation.",
    )
    parser.add_argument(
        "--texture-seed",
        type=int,
        default=TEXTURE_SEED,
        help="Random seed for texture generation (-1 keeps random).",
    )
    parser.add_argument(
        "--texture-warmup",
        type=int,
        default=TEXTURE_WARMUP_STEPS,
        help="Warmup iterations after preparing a prompt.",
    )
    parser.add_argument(
        "--krea-url",
        type=str,
        default="",
        help="Krea AI realtime-video server URL (e.g. https://xxx-8000.proxy.runpod.net). Required for --texture-mode krea.",
    )
    parser.add_argument(
        "--krea-strength",
        type=float,
        default=0.70,
        help="Video-to-video denoising strength for Krea AI (0.0–1.0, default 0.70).",
    )
    parser.add_argument(
        "--krea-steps",
        type=int,
        default=4,
        help="Denoising steps for Krea AI generation (default 4).",
    )
    parser.add_argument(
        "--web-ui",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable modern web dashboard UI.",
    )
    parser.add_argument(
        "--web-host",
        type=str,
        default=WEB_UI_HOST,
        help="Web dashboard host (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--web-port",
        type=int,
        default=WEB_UI_PORT,
        help="Web dashboard port.",
    )
    parser.add_argument(
        "--web-open-browser",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Auto-open browser tab for web dashboard.",
    )
    parser.add_argument(
        "--main-window",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Show OpenCV main camera window (default off when web UI is enabled).",
    )
    parser.add_argument(
        "--pointer-gesture",
        action=argparse.BooleanOptionalAction,
        default=POINTER_GESTURE_ENABLED,
        help="Enable optional MediaPipe-assisted hand pointer control.",
    )
    parser.add_argument(
        "--webcam",
        action="store_true",
        help="Use webcam instead of Intel RealSense (no depth data; for testing without hardware).",
    )
    parser.add_argument(
        "--webcam-index",
        type=int,
        default=0,
        help="Webcam device index (default: 0).",
    )
    return parser.parse_args()


def make_polygon_mask(h: int, w: int, pts: list[tuple[int, int]]) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    if len(pts) >= 3:
        poly = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(mask, [poly], 255)
    return mask.astype(bool)


def draw_lasso_preview(img_bgr: np.ndarray, pts: list[tuple[int, int]]) -> np.ndarray:
    out = img_bgr.copy()
    if len(pts) >= 1:
        for p in pts:
            cv2.circle(out, p, 3, (0, 255, 255), -1)
    if len(pts) >= 2:
        cv2.polylines(out, [np.array(pts, dtype=np.int32)], isClosed=False, color=(0, 255, 255), thickness=2)
    return out


def find_nearest_true_pixel(mask_bool: np.ndarray, x: int, y: int, max_radius: int) -> tuple[int, int] | None:
    h, w = mask_bool.shape[:2]
    x = int(np.clip(x, 0, max(0, w - 1)))
    y = int(np.clip(y, 0, max(0, h - 1)))
    if mask_bool[y, x]:
        return x, y

    r = int(max(1, max_radius))
    x1, x2 = max(0, x - r), min(w, x + r + 1)
    y1, y2 = max(0, y - r), min(h, y + r + 1)
    patch = mask_bool[y1:y2, x1:x2]
    ys, xs = np.where(patch)
    if xs.size <= 0:
        return None
    xs = xs + x1
    ys = ys + y1
    d2 = (xs.astype(np.float32) - float(x)) ** 2 + (ys.astype(np.float32) - float(y)) ** 2
    idx = int(np.argmin(d2))
    return int(xs[idx]), int(ys[idx])


def mask_to_lasso_points(mask_bool: np.ndarray, max_points: int = 64) -> list[tuple[int, int]]:
    m_u8 = (mask_bool.astype(np.uint8) * 255)
    contours, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    cnt = max(contours, key=cv2.contourArea)
    peri = float(cv2.arcLength(cnt, True))
    eps = max(2.0, 0.012 * peri)
    poly = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2)
    if poly.shape[0] < 3:
        poly = cv2.convexHull(cnt).reshape(-1, 2)
    if poly.shape[0] < 3:
        return []
    if poly.shape[0] > max_points:
        idx = np.linspace(0, poly.shape[0] - 1, max_points, dtype=np.int32)
        poly = poly[idx]
    return [(int(p[0]), int(p[1])) for p in poly]


def build_color_similarity_mask_from_click(
    frame_bgr: np.ndarray,
    depth_m: np.ndarray | None,
    click_xy: tuple[int, int],
    lab_thresh: float = AUTO_SELECT_COLOR_LAB_THRESH,
) -> np.ndarray | None:
    """Segment object at click using LAB color similarity — works for any color."""
    h, w = frame_bgr.shape[:2]
    cx = int(np.clip(click_xy[0], 0, max(0, w - 1)))
    cy = int(np.clip(click_xy[1], 0, max(0, h - 1)))

    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2Lab).astype(np.float32)

    r = int(AUTO_SELECT_COLOR_SAMPLE_RADIUS)
    x1, x2 = max(0, cx - r), min(w, cx + r + 1)
    y1, y2 = max(0, cy - r), min(h, cy + r + 1)
    seed_lab = lab[y1:y2, x1:x2].reshape(-1, 3).mean(axis=0)

    diff = lab - seed_lab[np.newaxis, np.newaxis, :]
    dist = np.sqrt((diff ** 2).sum(axis=2))
    color_mask = dist <= lab_thresh

    color_u8 = color_mask.astype(np.uint8) * 255
    n_labels, labels, _, _ = cv2.connectedComponentsWithStats(color_u8, connectivity=8)
    if n_labels <= 1:
        return None
    lbl = int(labels[cy, cx])
    if lbl <= 0:
        return None
    m = labels == lbl

    if depth_m is not None:
        seed_depth = sample_depth_near_pixel(depth_m, cx, cy, radius=3)
        if seed_depth is not None:
            valid_d = np.isfinite(depth_m) & (depth_m > DEPTH_MIN_M) & (depth_m < DEPTH_MAX_M)
            gate = valid_d & (np.abs(depth_m - float(seed_depth)) <= AUTO_SELECT_DEPTH_GATE_M)
            m_gate = m & gate
            if int(np.count_nonzero(m_gate)) >= max(60, MIN_MASK_AREA_PX // 2):
                m = m_gate

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m_u8 = cv2.morphologyEx(m.astype(np.uint8) * 255, cv2.MORPH_CLOSE, k, iterations=1)
    m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_OPEN, k, iterations=1)
    m = keep_largest_component(m_u8 > 0)

    if int(np.count_nonzero(m)) < MIN_MASK_AREA_PX:
        return None
    return m


def build_auto_lasso_mask_from_click(
    frame_bgr: np.ndarray,
    depth_m: np.ndarray | None,
    click_xy: tuple[int, int],
) -> np.ndarray | None:
    h, w = frame_bgr.shape[:2]
    cx = int(np.clip(click_xy[0], 0, max(0, w - 1)))
    cy = int(np.clip(click_xy[1], 0, max(0, h - 1)))

    # Adapt white model from local patch around click so threshold follows current lighting.
    patch_mask = np.zeros((h, w), dtype=bool)
    r = int(max(2, AUTO_SELECT_PATCH_RADIUS_PX))
    x1, x2 = max(0, cx - r), min(w, cx + r + 1)
    y1, y2 = max(0, cy - r), min(h, cy + r + 1)
    patch_mask[y1:y2, x1:x2] = True
    model_local = estimate_white_model(frame_bgr, patch_mask)
    white = white_mask_hsv_lab(frame_bgr, model_local)

    seed = find_nearest_true_pixel(white, cx, cy, AUTO_SELECT_SEARCH_RADIUS_PX)
    if seed is None:
        # Fallback to default white thresholds if local patch estimate misses.
        white_default = white_mask_hsv_lab(
            frame_bgr,
            WhiteModel(
                s_max=float(WHITE_HSV_S_MAX),
                v_min=float(WHITE_HSV_V_MIN),
                l_min=float(WHITE_LAB_L_MIN),
                ab_dev_max=float(WHITE_LAB_AB_DEV_MAX),
            ),
        )
        white = white_default
        seed = find_nearest_true_pixel(white, cx, cy, AUTO_SELECT_SEARCH_RADIUS_PX)
        if seed is None:
            return None

    sx, sy = seed
    white_u8 = (white.astype(np.uint8) * 255)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(white_u8, connectivity=8)
    if num_labels <= 1:
        return None
    lbl = int(labels[sy, sx])
    if lbl <= 0:
        return None
    m = labels == lbl

    # Keep only depth-near pixels around the clicked seed when depth is valid.
    if depth_m is not None:
        seed_depth = sample_depth_near_pixel(depth_m, sx, sy, radius=3)
        if seed_depth is not None:
            valid_d = np.isfinite(depth_m) & (depth_m > DEPTH_MIN_M) & (depth_m < DEPTH_MAX_M)
            gate = valid_d & (np.abs(depth_m - float(seed_depth)) <= AUTO_SELECT_DEPTH_GATE_M)
            m_gate = m & gate
            if int(np.count_nonzero(m_gate)) >= max(60, MIN_MASK_AREA_PX // 2):
                m = m_gate

    m_u8 = (m.astype(np.uint8) * 255)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_CLOSE, k, iterations=1)
    m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_OPEN, k, iterations=1)
    m = keep_largest_component(m_u8 > 0)
    if int(np.count_nonzero(m)) < MIN_MASK_AREA_PX:
        return None
    return m



def make_depth_arctic_view(depth_m: np.ndarray, focus_depth_m: float | None = None) -> np.ndarray:
    """
    Render a smooth depth color gradient:
    near = brighter, far = darker.
    """
    if focus_depth_m is not None and np.isfinite(focus_depth_m):
        lo = max(DEPTH_MIN_M, focus_depth_m - DEPTH_VIEW_FOCUS_BELOW_M)
        hi = min(DEPTH_MAX_M, focus_depth_m + DEPTH_VIEW_FOCUS_ABOVE_M)
    else:
        lo = max(DEPTH_MIN_M, DEPTH_VIEW_NEAR_M)
        hi = min(DEPTH_MAX_M, DEPTH_VIEW_FAR_M)

    if hi - lo < 1e-4:
        hi = lo + 1e-4

    valid = np.isfinite(depth_m) & (depth_m > DEPTH_MIN_M) & (depth_m < DEPTH_MAX_M)
    if not np.any(valid):
        blank = np.zeros((*depth_m.shape, 3), dtype=np.uint8)
        blank[:, :] = (20, 20, 20)
        return blank

    clipped = np.clip(depth_m, lo, hi)
    z = (clipped - lo) / (hi - lo)
    z = z.astype(np.float32)

    # Fill invalid depth with median to avoid artifacts before smoothing.
    fill = float(np.median(z[valid]))
    z[~valid] = fill

    # Smooth depth while preserving boundaries.
    z = cv2.bilateralFilter(z, d=7, sigmaColor=0.08, sigmaSpace=7)
    z = cv2.GaussianBlur(z, (0, 0), 0.95)
    z = np.clip(z, 0.0, 1.0)

    # Build HSV ramp: near -> bright warm/cyan, far -> dark blue.
    hue = np.clip(24.0 + (92.0 * z), 0.0, 179.0).astype(np.uint8)
    sat = np.clip(220.0 - (50.0 * z), 0.0, 255.0).astype(np.uint8)
    val = np.clip(245.0 - (190.0 * np.power(z, 0.92)), 20.0, 255.0).astype(np.uint8)
    hsv = np.dstack((hue, sat, val))
    out = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    # Invalid regions become dark slate so depth holes remain visible.
    out[~valid] = (22, 22, 22)
    return out


def paint_depth_target_red(
    base_bgr: np.ndarray,
    depth_m: np.ndarray,
    target_mask: np.ndarray | None,
    focus_depth_m: float | None,
) -> np.ndarray:
    """Highlight tracked object in red over depth render, while keeping the rest white-shaded."""
    if target_mask is None or not np.any(target_mask):
        return base_bgr

    valid = np.isfinite(depth_m) & (depth_m > DEPTH_MIN_M) & (depth_m < DEPTH_MAX_M)
    if focus_depth_m is not None and np.isfinite(focus_depth_m):
        near = max(DEPTH_MIN_M, focus_depth_m - DEPTH_RENDER_BAND_M)
        far = min(DEPTH_MAX_M, focus_depth_m + DEPTH_RENDER_BAND_M)
        depth_band = valid & (depth_m >= near) & (depth_m <= far)
    else:
        depth_band = valid

    m = target_mask & depth_band
    if not np.any(m):
        m = target_mask & valid
        if not np.any(m):
            return base_bgr

    m_u8 = (m.astype(np.uint8) * 255)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_CLOSE, k, iterations=1)
    m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_OPEN, k, iterations=1)
    m = m_u8 > 0

    out = base_bgr.copy()
    red = np.zeros_like(out)
    red[:, :] = (28, 32, 235)
    alpha = DEPTH_RED_ALPHA
    out[m] = (out[m].astype(np.float32) * (1.0 - alpha) + red[m].astype(np.float32) * alpha).astype(np.uint8)
    return out


def draw_mask_outline(
    img_bgr: np.ndarray,
    mask_bool: np.ndarray,
    color: tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
    draw_center: bool = True,
) -> np.ndarray:
    out = img_bgr.copy()
    m = (mask_bool.astype(np.uint8) * 255)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(out, contours, -1, color, thickness)
        if draw_center:
            best = max(contours, key=cv2.contourArea)
            mmt = cv2.moments(best)
            if mmt["m00"] > 1:
                cx = int(mmt["m10"] / mmt["m00"])
                cy = int(mmt["m01"] / mmt["m00"])
                cv2.drawMarker(out, (cx, cy), color, markerType=cv2.MARKER_CROSS, markerSize=12, thickness=2)
    return out


def mask_to_outline_points(mask_bool: np.ndarray | None, max_points: int = 180) -> list[list[int]]:
    if mask_bool is None or not np.any(mask_bool):
        return []
    m = (mask_bool.astype(np.uint8) * 255)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    cnt = max(contours, key=cv2.contourArea)
    if float(cv2.contourArea(cnt)) < 20.0:
        return []

    peri = max(1.0, float(cv2.arcLength(cnt, True)))
    eps = max(1.0, 0.004 * peri)
    pts = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2)
    if pts.shape[0] > int(max_points):
        idx = np.linspace(0, pts.shape[0] - 1, int(max_points), dtype=np.int32)
        pts = pts[idx]
    return [[int(p[0]), int(p[1])] for p in pts]


class StreamDiffusionTextureGenerator:
    """Lazy text-to-texture generator (Diffusers-first, StreamDiffusion fallback)."""

    def __init__(
        self,
        model_id: str,
        negative_prompt: str,
        num_steps: int,
        guidance_scale: float,
        seed: int,
        warmup_steps: int,
        style_suffix: str = TEXTURE_STYLE_SUFFIX,
        device: str = "cuda:0",
        base_width: int = 512,
        base_height: int = 512,
    ) -> None:
        self.model_id = model_id
        self.negative_prompt = negative_prompt
        self.num_steps = max(1, int(num_steps))
        self.guidance_scale = float(guidance_scale)
        self.seed = int(seed)
        self.warmup_steps = max(0, int(warmup_steps))
        self.style_suffix = (style_suffix or "").strip()
        self.device = device
        self.base_width = max(64, int(base_width))
        self.base_height = max(64, int(base_height))
        self._init_attempted = False
        self._init_error: str | None = None
        self._pipe: Any = None
        self._stream: Any = None
        self._postprocess_image: Any = None
        self._torch: Any = None

    def _compose_prompt(self, prompt: str) -> str:
        p = (prompt or "").strip()
        if p == "":
            return p
        if self.style_suffix == "":
            return p
        return f"{p}, {self.style_suffix}"

    def _stylize_texture_rgb(self, rgb_u8: np.ndarray) -> np.ndarray:
        """Keep texture photorealistic while improving local detail readability."""
        rgb = np.asarray(rgb_u8)
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb.astype(np.float32), 0.0, 255.0).astype(np.uint8)

        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        # Gentle local contrast boost on luminance.
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=float(TEXTURE_CLAHE_CLIP_LIMIT), tileGridSize=(8, 8))
        l_chan = clahe.apply(l_chan)
        # Mild chroma expansion so material variation is visible but still realistic.
        a_f = (a_chan.astype(np.float32) - 128.0) * float(TEXTURE_CHROMA_GAIN) + 128.0
        b_f = (b_chan.astype(np.float32) - 128.0) * float(TEXTURE_CHROMA_GAIN) + 128.0
        a_chan = np.clip(a_f, 0.0, 255.0).astype(np.uint8)
        b_chan = np.clip(b_f, 0.0, 255.0).astype(np.uint8)
        bgr = cv2.cvtColor(cv2.merge((l_chan, a_chan, b_chan)), cv2.COLOR_LAB2BGR)

        # Controlled global saturation + contrast boost.
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * float(TEXTURE_SATURATION_GAIN), 0.0, 255.0)
        v = hsv[:, :, 2]
        v = ((v - 127.5) * float(TEXTURE_VALUE_CONTRAST_GAIN)) + 127.5
        # Soft S-curve for realistic shadow/highlight separation.
        v_norm = np.clip(v / 255.0, 0.0, 1.0)
        steep = float(TEXTURE_S_CURVE_STEEPNESS)
        v_norm = 1.0 / (1.0 + np.exp(-steep * (v_norm - 0.5)))
        v = v_norm * 255.0
        hsv[:, :, 2] = np.clip(v, 0.0, 255.0)
        bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        # Mild unsharp mask to reveal micro-detail without harsh halos.
        blur = cv2.GaussianBlur(bgr, (0, 0), sigmaX=float(TEXTURE_UNSHARP_SIGMA), sigmaY=float(TEXTURE_UNSHARP_SIGMA))
        bgr = cv2.addWeighted(
            bgr,
            1.0 + float(TEXTURE_UNSHARP_AMOUNT),
            blur,
            -float(TEXTURE_UNSHARP_AMOUNT),
            0.0,
        )
        bgr = np.clip(bgr, 0, 255).astype(np.uint8)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def _build_stream_kwargs(self, stream_ctor: Any, pipe: Any, torch_dtype: Any) -> dict[str, Any]:
        params = inspect.signature(stream_ctor).parameters
        kwargs: dict[str, Any] = {}
        if "pipe" in params:
            kwargs["pipe"] = pipe
        if "t_index_list" in params:
            # Keep timestep indexes inside [0, num_steps-1] to avoid OOB on low-step configs.
            n = max(1, int(self.num_steps))
            if n <= 4:
                t_list = list(range(n))
            else:
                t_arr = np.linspace(0, n - 1, num=4, dtype=np.int32)
                t_list = [int(v) for v in np.unique(t_arr)]
                if t_list[-1] != (n - 1):
                    t_list.append(n - 1)
            kwargs["t_index_list"] = t_list
        if "torch_dtype" in params:
            kwargs["torch_dtype"] = torch_dtype
        if "width" in params:
            kwargs["width"] = self.base_width
        if "height" in params:
            kwargs["height"] = self.base_height
        if "frame_buffer_size" in params:
            kwargs["frame_buffer_size"] = 1
        if "use_denoising_batch" in params:
            kwargs["use_denoising_batch"] = True
        if "cfg_type" in params:
            kwargs["cfg_type"] = "none" if self.guidance_scale <= 0.0 else "self"
        return kwargs

    def _lazy_init(self) -> None:
        if self._init_attempted:
            return
        self._init_attempted = True
        try:
            import torch
            from diffusers import StableDiffusionPipeline
        except Exception as e:
            self._init_error = (
                "Diffusers dependencies belum siap. "
                "Install `diffusers` dulu. "
                f"Detail: {e}"
            )
            return

        try:
            torch_dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
            pipe = StableDiffusionPipeline.from_pretrained(
                self.model_id,
                torch_dtype=torch_dtype,
                safety_checker=None,
            )
            pipe = pipe.to(self.device)
            if hasattr(pipe, "enable_xformers_memory_efficient_attention"):
                try:
                    pipe.enable_xformers_memory_efficient_attention()
                except Exception:
                    pass
            if hasattr(pipe, "enable_attention_slicing"):
                try:
                    pipe.enable_attention_slicing()
                except Exception:
                    pass

            self._pipe = pipe
            self._torch = torch
            self._init_error = None
        except Exception as e:
            self._pipe = None
            self._stream = None
            self._init_error = f"Gagal init Diffusers pipeline: {e}"
            return

        # Optional StreamDiffusion setup (kept as fallback path).
        try:
            from streamdiffusion import StreamDiffusion
            from streamdiffusion.image_utils import postprocess_image

            kwargs = self._build_stream_kwargs(StreamDiffusion.__init__, self._pipe, torch_dtype)
            self._stream = StreamDiffusion(**kwargs)
            if hasattr(self._stream, "load_lcm_lora"):
                try:
                    self._stream.load_lcm_lora()
                except Exception:
                    pass
            if hasattr(self._stream, "fuse_lora"):
                try:
                    self._stream.fuse_lora()
                except Exception:
                    pass
            self._postprocess_image = postprocess_image
        except Exception:
            self._stream = None

    def _prepare_prompt(self, prompt: str) -> None:
        if self._stream is None or not hasattr(self._stream, "prepare"):
            raise RuntimeError("StreamDiffusion object belum siap (prepare missing).")

        prepare_fn = self._stream.prepare
        neg = self.negative_prompt
        attempts = [
            lambda: prepare_fn(
                prompt=prompt,
                negative_prompt=neg,
                num_inference_steps=self.num_steps,
                guidance_scale=self.guidance_scale,
            ),
            lambda: prepare_fn(prompt, neg, self.num_steps, self.guidance_scale),
            lambda: prepare_fn(prompt),
        ]
        last_type_error: Exception | None = None
        for fn in attempts:
            try:
                fn()
                return
            except TypeError as e:
                last_type_error = e
                continue
        if last_type_error is not None:
            raise RuntimeError(f"Gagal prepare prompt: {last_type_error}") from last_type_error
        raise RuntimeError("Gagal prepare prompt.")

    def _invoke_stream(self) -> Any:
        if self._stream is None:
            raise RuntimeError("StreamDiffusion object belum siap.")

        run_errors: list[str] = []
        txt2img_fn = getattr(self._stream, "txt2img", None)
        if callable(txt2img_fn):
            for args in ((), (1,)):
                try:
                    return txt2img_fn(*args)
                except TypeError as e:
                    run_errors.append(f"txt2img{args} type-error: {e}")
                except Exception as e:
                    run_errors.append(f"txt2img{args} runtime-error: {e}")
                    break

        if callable(self._stream):
            try:
                return self._stream()
            except Exception as e:
                run_errors.append(f"stream() runtime-error: {e}")

        msg = "; ".join(run_errors[-3:]) if run_errors else "no callable inference method"
        raise RuntimeError(f"Gagal run StreamDiffusion: {msg}")

    def _to_rgb_uint8(self, output: Any) -> np.ndarray:
        arr_any: Any = output
        if self._postprocess_image is not None:
            try:
                arr_any = self._postprocess_image(output, output_type="np")
            except TypeError:
                arr_any = self._postprocess_image(output)

        if isinstance(arr_any, (list, tuple)):
            if len(arr_any) <= 0:
                raise RuntimeError("Output StreamDiffusion kosong.")
            arr_any = arr_any[0]

        arr = np.asarray(arr_any)
        if arr.ndim == 4:
            arr = arr[0]
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=2)
        if arr.ndim != 3:
            raise RuntimeError(f"Bentuk output texture tidak valid: {arr.shape}")
        if arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=2)
        elif arr.shape[2] > 3:
            arr = arr[:, :, :3]

        if arr.dtype != np.uint8:
            arr = arr.astype(np.float32)
            arr = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
            vmax = float(np.max(arr)) if arr.size > 0 else 255.0
            if vmax <= 1.1:
                arr *= 255.0
            arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)
        return arr

    def generate_texture(self, prompt: str, out_w: int, out_h: int) -> tuple[np.ndarray | None, str | None]:
        prompt = (prompt or "").strip()
        if prompt == "":
            return None, "Prompt kosong, texture dimatikan."
        prompt_effective = self._compose_prompt(prompt)

        self._lazy_init()
        if self._pipe is None and self._stream is None:
            return None, self._init_error or "Texture pipeline tidak tersedia."

        try:
            if self._pipe is not None:
                pipe = self._pipe
                gen = None
                if self.seed >= 0 and self._torch is not None:
                    try:
                        gen = self._torch.Generator(device=self.device).manual_seed(int(self.seed))
                    except Exception:
                        gen = self._torch.Generator().manual_seed(int(self.seed))
                call_params = {
                    "prompt": prompt_effective,
                    "negative_prompt": self.negative_prompt,
                    "num_inference_steps": int(self.num_steps),
                    "guidance_scale": float(self.guidance_scale),
                    "width": int(self.base_width),
                    "height": int(self.base_height),
                }
                if gen is not None and "generator" in inspect.signature(pipe.__call__).parameters:
                    call_params["generator"] = gen
                if self._torch is not None:
                    with self._torch.inference_mode():
                        out = pipe(**call_params)
                else:
                    out = pipe(**call_params)
                image = None
                if hasattr(out, "images") and isinstance(out.images, list) and len(out.images) > 0:
                    image = out.images[0]
                elif isinstance(out, list) and len(out) > 0:
                    image = out[0]
                if image is None:
                    raise RuntimeError("Diffusers output kosong.")
                if hasattr(image, "convert"):
                    rgb = np.asarray(image.convert("RGB"))
                else:
                    rgb = np.asarray(image)
                    if rgb.ndim == 2:
                        rgb = np.repeat(rgb[:, :, None], 3, axis=2)
                    if rgb.shape[-1] > 3:
                        rgb = rgb[:, :, :3]
                    if rgb.dtype != np.uint8:
                        rgb = np.clip(rgb.astype(np.float32), 0.0, 255.0).astype(np.uint8)
                if rgb.shape[:2] != (out_h, out_w):
                    rgb = cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                return bgr, None

            if self._stream is None:
                return None, self._init_error or "StreamDiffusion tidak tersedia."

            if self.seed >= 0 and self._torch is not None:
                self._torch.manual_seed(self.seed)
            self._prepare_prompt(prompt_effective)
            for _ in range(self.warmup_steps):
                _ = self._invoke_stream()
            out = self._invoke_stream()
            rgb = self._to_rgb_uint8(out)
            if rgb.shape[:2] != (out_h, out_w):
                rgb = cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            return bgr, None
        except Exception as e:
            return None, str(e)


def regenerate_texture_from_prompt(
    generator: StreamDiffusionTextureGenerator | None,
    prompt: str,
    projector_w: int,
    projector_h: int,
    args: argparse.Namespace,
) -> tuple[StreamDiffusionTextureGenerator | None, np.ndarray | None, str]:
    prompt = (prompt or "").strip()
    if prompt == "":
        return generator, None, "Texture OFF: projector pakai merah."
    prompt_short = prompt[:120] + ("..." if len(prompt) > 120 else "")
    print(f"[TEXTURE] generate start prompt=\"{prompt_short}\"")

    if generator is None:
        max_side = 768.0
        scale = max_side / float(max(projector_w, projector_h, 1))
        base_w = int(max(256, round((float(projector_w) * scale) / 8.0) * 8))
        base_h = int(max(256, round((float(projector_h) * scale) / 8.0) * 8))
        generator = StreamDiffusionTextureGenerator(
            model_id=str(args.texture_model_id),
            negative_prompt=str(args.texture_negative_prompt or ""),
            num_steps=int(args.texture_steps),
            guidance_scale=float(args.texture_guidance),
            seed=int(args.texture_seed),
            warmup_steps=int(args.texture_warmup),
            device="cuda:0",
            base_width=base_w,
            base_height=base_h,
        )

    tex, err = generator.generate_texture(prompt=prompt, out_w=projector_w, out_h=projector_h)
    if tex is None:
        print(f"[TEXTURE] generate failed prompt=\"{prompt_short}\" err={err}")
        return generator, None, f"Texture gen gagal: {err}"
    print(f"[TEXTURE] generate ok prompt=\"{prompt_short}\"")
    return generator, tex, f"Texture applied: \"{prompt}\""


def run_texture_generation_job(
    result_queue: "queue.Queue[dict[str, Any]]",
    generator: StreamDiffusionTextureGenerator | None,
    prompt: str,
    projector_w: int,
    projector_h: int,
    args: argparse.Namespace,
) -> None:
    try:
        out_generator, out_texture, out_status = regenerate_texture_from_prompt(
            generator,
            prompt,
            projector_w,
            projector_h,
            args,
        )
        result_queue.put(
            {
                "generator": out_generator,
                "texture": out_texture,
                "status": str(out_status),
            }
        )
    except Exception as e:
        result_queue.put(
            {
                "generator": generator,
                "texture": None,
                "status": f"Texture gen gagal: {e}",
            }
        )


def apply_projector_fill(
    out_bgr: np.ndarray,
    proj_mask_u8: np.ndarray,
    texture_bgr: np.ndarray | None,
) -> np.ndarray:
    out = out_bgr
    if texture_bgr is None:
        out[proj_mask_u8 > 0] = (0, 0, 255)
        return out

    tex = texture_bgr
    if tex.ndim == 2:
        tex = cv2.cvtColor(tex, cv2.COLOR_GRAY2BGR)
    elif tex.ndim == 3 and tex.shape[2] > 3:
        tex = tex[:, :, :3]
    if tex.dtype != np.uint8:
        tex = tex.astype(np.float32)
        tex = np.nan_to_num(tex, nan=0.0, posinf=255.0, neginf=0.0)
        vmax = float(np.max(tex)) if tex.size > 0 else 255.0
        if vmax <= 1.1:
            tex *= 255.0
        tex = np.clip(tex, 0.0, 255.0).astype(np.uint8)
    if tex.shape[:2] != out.shape[:2]:
        tex = cv2.resize(tex, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_CUBIC)

    out[proj_mask_u8 > 0] = tex[proj_mask_u8 > 0]
    return out


def blend_projector_overlay(
    out_bgr: np.ndarray,
    proj_mask_u8: np.ndarray,
    color_bgr: tuple[int, int, int] = (0, 0, 255),
    alpha: float = 0.5,
) -> np.ndarray:
    if out_bgr.size <= 0 or proj_mask_u8.size <= 0:
        return out_bgr
    m = proj_mask_u8 > 0
    if not np.any(m):
        return out_bgr
    a = float(np.clip(alpha, 0.0, 1.0))
    if a <= 1e-6:
        return out_bgr
    c = np.array(color_bgr, dtype=np.float32).reshape(1, 1, 3)
    out = out_bgr
    out[m] = (
        out[m].astype(np.float32) * (1.0 - a)
        + c.reshape(3).astype(np.float32) * a
    ).astype(np.uint8)
    return out


def blend_projector_gradient_overlay(
    out_bgr: np.ndarray,
    proj_mask_u8: np.ndarray,
    phase_sec: float,
    alpha: float = 0.92,
) -> np.ndarray:
    if out_bgr.size <= 0 or proj_mask_u8.size <= 0:
        return out_bgr
    m = proj_mask_u8 > 0
    if not np.any(m):
        return out_bgr

    h, w = out_bgr.shape[:2]
    if h <= 0 or w <= 0:
        return out_bgr

    phase = float(phase_sec)
    x = np.linspace(0.0, 1.0, w, dtype=np.float32).reshape(1, w)
    y = np.linspace(0.0, 1.0, h, dtype=np.float32).reshape(h, 1)
    hue = np.mod((x * 0.82) + (y * 0.33) + (phase * 0.22), 1.0) * 179.0
    shimmer = 0.5 + (0.5 * np.sin((x * 10.0) + (y * 7.2) + (phase * 3.6)))
    val = 110.0 + (130.0 * shimmer)
    sat = np.full((h, w), 228.0, dtype=np.float32)
    hsv = np.dstack((hue, sat, val)).astype(np.uint8)
    rainbow = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    a = float(np.clip(alpha, 0.0, 1.0))
    if a <= 1e-6:
        return out_bgr
    out = out_bgr
    out[m] = (
        out[m].astype(np.float32) * (1.0 - a)
        + rainbow[m].astype(np.float32) * a
    ).astype(np.uint8)
    return out


def draw_dashed_contour_from_mask(
    out_bgr: np.ndarray,
    proj_mask_u8: np.ndarray,
    color_bgr: tuple[int, int, int] = (0, 0, 255),
    thickness: int = 2,
    dash_len_px: int = 14,
    gap_len_px: int = 9,
) -> np.ndarray:
    if out_bgr.size <= 0 or proj_mask_u8.size <= 0:
        return out_bgr
    contours, _ = cv2.findContours((proj_mask_u8 > 0).astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return out_bgr
    out = out_bgr
    dash = float(max(2, int(dash_len_px)))
    gap = float(max(1, int(gap_len_px)))
    for cnt in contours:
        if cnt.shape[0] < 6:
            continue
        pts = cnt.reshape(-1, 2).astype(np.float32)
        n = int(pts.shape[0])
        for i in range(n):
            p0 = pts[i]
            p1 = pts[(i + 1) % n]
            seg = p1 - p0
            seg_len = float(np.hypot(seg[0], seg[1]))
            if seg_len < 1.0:
                continue
            direction = seg / seg_len
            pos = 0.0
            while pos < seg_len:
                draw_end = min(seg_len, pos + dash)
                q0 = p0 + (direction * pos)
                q1 = p0 + (direction * draw_end)
                cv2.line(
                    out,
                    (int(round(q0[0])), int(round(q0[1]))),
                    (int(round(q1[0])), int(round(q1[1]))),
                    color_bgr,
                    int(max(1, thickness)),
                    cv2.LINE_AA,
                )
                pos = draw_end + gap
    return out


def _estimate_index_only_from_landmarks(hand_lm: Any, mp_hands_module: Any) -> bool:
    try:
        lm = hand_lm.landmark
        hl = mp_hands_module.HandLandmark
        wrist = lm[hl.WRIST]
    except Exception:
        return False

    def _is_extended(tip_idx: Any, pip_idx: Any, margin_ratio: float = 1.12) -> bool:
        tip = lm[tip_idx]
        pip = lm[pip_idx]
        d_tip = float(np.hypot(float(tip.x) - float(wrist.x), float(tip.y) - float(wrist.y)))
        d_pip = float(np.hypot(float(pip.x) - float(wrist.x), float(pip.y) - float(wrist.y)))
        if d_pip <= 1e-6:
            return False
        return d_tip > (d_pip * margin_ratio)

    index_ext = _is_extended(hl.INDEX_FINGER_TIP, hl.INDEX_FINGER_PIP)
    middle_ext = _is_extended(hl.MIDDLE_FINGER_TIP, hl.MIDDLE_FINGER_PIP)
    ring_ext = _is_extended(hl.RING_FINGER_TIP, hl.RING_FINGER_PIP)
    pinky_ext = _is_extended(hl.PINKY_TIP, hl.PINKY_PIP)
    thumb_ext = _is_extended(hl.THUMB_TIP, hl.THUMB_IP, margin_ratio=1.08)
    return bool(index_ext and (not middle_ext) and (not ring_ext) and (not pinky_ext) and (not thumb_ext))


def _detect_hand_pointer_xy_heuristic(
    frame_bgr: np.ndarray,
    depth_m: np.ndarray | None,
) -> tuple[tuple[int, int] | None, bool]:
    if frame_bgr.size <= 0:
        return None, False
    h, w = frame_bgr.shape[:2]
    if h <= 0 or w <= 0:
        return None, False

    # Fast skin-like segmentation fallback when MediaPipe is unavailable.
    ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
    lower = np.array([0, 128, 72], dtype=np.uint8)
    upper = np.array([255, 182, 142], dtype=np.uint8)
    skin = cv2.inRange(ycrcb, lower, upper)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, k, iterations=1)
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, k, iterations=2)

    if depth_m is not None:
        valid_depth = np.isfinite(depth_m) & (depth_m > DEPTH_MIN_M) & (depth_m < float(POINTER_MAX_DEPTH_M))
        skin = np.where(valid_depth, skin, 0).astype(np.uint8)

    contours, _ = cv2.findContours(skin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, False

    best_cnt = None
    best_score = -1e9
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < float(POINTER_MIN_CONTOUR_AREA) or area > float(POINTER_MAX_CONTOUR_AREA):
            continue
        score = area
        if depth_m is not None:
            m = np.zeros(depth_m.shape[:2], dtype=np.uint8)
            cv2.drawContours(m, [cnt], -1, 255, thickness=-1)
            inside = m > 0
            dvals = depth_m[inside]
            dvals = dvals[np.isfinite(dvals)]
            if dvals.size > 0:
                score += float(1.0 / max(0.05, float(np.median(dvals))))
        if score > best_score:
            best_score = score
            best_cnt = cnt
    if best_cnt is None:
        return None, False

    pts = best_cnt.reshape(-1, 2).astype(np.float32)
    if pts.shape[0] < 6:
        return None, False
    mmt = cv2.moments(best_cnt)
    if abs(float(mmt["m00"])) < 1e-6:
        return None, False
    cx = float(mmt["m10"] / mmt["m00"])
    cy = float(mmt["m01"] / mmt["m00"])
    center = np.array([cx, cy], dtype=np.float32)

    finger_count_est = 0
    fingertip_candidates: list[np.ndarray] = []
    hull_idx = cv2.convexHull(best_cnt, returnPoints=False)
    if hull_idx is not None:
        hull_idx = np.asarray(hull_idx, dtype=np.int32).reshape(-1, 1)
    if hull_idx is not None and len(hull_idx) >= 4:
        try:
            defects = cv2.convexityDefects(best_cnt, hull_idx)
        except cv2.error:
            defects = None
        if defects is not None:
            for d in defects[:, 0]:
                s, e, f, depth = int(d[0]), int(d[1]), int(d[2]), int(d[3])
                if depth < 2200:
                    continue
                p_start = pts[s]
                p_end = pts[e]
                p_far = pts[f]
                a = float(np.linalg.norm(p_start - p_far))
                b = float(np.linalg.norm(p_end - p_far))
                c = float(np.linalg.norm(p_start - p_end))
                if min(a, b, c) <= 1e-6:
                    continue
                cosang = float(np.clip((a * a + b * b - c * c) / max(1e-6, 2.0 * a * b), -1.0, 1.0))
                ang = float(np.degrees(np.arccos(cosang)))
                if ang > 95.0:
                    continue
                fingertip_candidates.append(p_start)
                fingertip_candidates.append(p_end)

    if fingertip_candidates:
        uniq: list[np.ndarray] = []
        for p in fingertip_candidates:
            keep = True
            for q in uniq:
                if float(np.linalg.norm(p - q)) <= 24.0:
                    keep = False
                    break
            if keep:
                uniq.append(p)
        fingertip_candidates = uniq
        finger_count_est = len(fingertip_candidates)

    if not fingertip_candidates:
        rel = pts - center.reshape(1, 2)
        dist = np.sqrt((rel[:, 0] ** 2) + (rel[:, 1] ** 2))
        y_bias = np.clip((center[1] - pts[:, 1]) * 0.55, -30.0, 60.0)
        score = dist + y_bias
        idx = int(np.argmax(score))
        fingertip_candidates = [pts[idx]]

    best_tip = None
    best_tip_score = -1e9
    for p in fingertip_candidates:
        rel = p - center
        dist = float(np.linalg.norm(rel))
        y_bias = float(np.clip((center[1] - p[1]) * 0.55, -30.0, 60.0))
        score = dist + y_bias
        if score > best_tip_score:
            best_tip_score = score
            best_tip = p
    if best_tip is None:
        return None, False

    tx = int(np.clip(int(round(float(best_tip[0]))), 0, max(0, w - 1)))
    ty = int(np.clip(int(round(float(best_tip[1]))), 0, max(0, h - 1)))
    index_only = bool((finger_count_est == 1 and ty < int(round(cy + 18.0))) or (finger_count_est == 0 and ty < int(round(cy - 8.0))))
    return (tx, ty), index_only


def detect_hand_pointer(
    frame_bgr: np.ndarray,
    depth_m: np.ndarray | None,
    mp_hands_detector: Any | None,
    mp_hands_module: Any | None,
) -> tuple[tuple[int, int] | None, bool, str]:
    if frame_bgr.size <= 0:
        return None, False, "none"
    h, w = frame_bgr.shape[:2]
    if h <= 0 or w <= 0:
        return None, False, "none"

    if mp_hands_detector is None or mp_hands_module is None:
        p, idx = _detect_hand_pointer_xy_heuristic(frame_bgr, depth_m)
        return p, idx, ("fallback" if p is not None else "none")

    try:
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = mp_hands_detector.process(frame_rgb)
    except Exception:
        p, idx = _detect_hand_pointer_xy_heuristic(frame_bgr, depth_m)
        return p, idx, ("fallback" if p is not None else "none")
    if result is None or not getattr(result, "multi_hand_landmarks", None):
        # MediaPipe is available: do not fallback to heuristic on empty detection,
        # otherwise non-hand blobs can become false-positive pointers.
        return None, False, "none"

    best_xy: tuple[int, int] | None = None
    best_depth = float("inf")
    best_index_only = False
    fallback_xy: tuple[int, int] | None = None
    fallback_index_only = False
    for hand_lm in result.multi_hand_landmarks:
        try:
            tip_lm = hand_lm.landmark[mp_hands_module.HandLandmark.INDEX_FINGER_TIP]
        except Exception:
            continue
        tx = int(round(float(tip_lm.x) * float(max(1, w - 1))))
        ty = int(round(float(tip_lm.y) * float(max(1, h - 1))))
        tx = int(np.clip(tx, 0, max(0, w - 1)))
        ty = int(np.clip(ty, 0, max(0, h - 1)))
        hand_index_only = _estimate_index_only_from_landmarks(hand_lm, mp_hands_module)
        if fallback_xy is None:
            fallback_xy = (tx, ty)
            fallback_index_only = hand_index_only

        if depth_m is None:
            return (tx, ty), hand_index_only

        tip_depth = sample_depth_near_pixel(depth_m, tx, ty, radius=3)
        if tip_depth is None or tip_depth > float(POINTER_MAX_DEPTH_M):
            continue
        if float(tip_depth) < best_depth:
            best_depth = float(tip_depth)
            best_xy = (tx, ty)
            best_index_only = hand_index_only

    if best_xy is not None:
        return best_xy, best_index_only, "mediapipe"
    if fallback_xy is not None:
        return fallback_xy, fallback_index_only, "mediapipe_no_depth"
    return None, False, "none"


def pick_layer_id_from_point(
    layers: list[ProjectionLayer],
    point_xy: tuple[int, int] | None,
) -> int | None:
    if point_xy is None:
        return None
    px, py = int(point_xy[0]), int(point_xy[1])
    near_radius = int(max(0, POINTER_LAYER_NEAR_RADIUS_PX))
    for layer in reversed(layers):
        if layer.mask is None:
            continue
        m = layer.mask
        h, w = m.shape[:2]
        if px < 0 or py < 0 or px >= w or py >= h:
            continue
        if bool(m[py, px]):
            return int(layer.layer_id)
        if near_radius > 0:
            x1 = max(0, px - near_radius)
            x2 = min(w, px + near_radius + 1)
            y1 = max(0, py - near_radius)
            y2 = min(h, py + near_radius + 1)
            patch = m[y1:y2, x1:x2]
            if patch.size > 0 and np.any(patch):
                return int(layer.layer_id)
    return None


def build_camera_coverage_mask_from_homography(
    frame_w: int,
    frame_h: int,
    projector_w: int,
    projector_h: int,
    homography_cam_to_proj: np.ndarray | None,
) -> np.ndarray | None:
    if homography_cam_to_proj is None:
        return None
    if frame_w <= 0 or frame_h <= 0 or projector_w <= 0 or projector_h <= 0:
        return None
    try:
        h_inv = np.linalg.inv(homography_cam_to_proj.astype(np.float64))
    except Exception:
        return None

    proj_corners = np.array(
        [
            [0.0, 0.0],
            [float(projector_w - 1), 0.0],
            [float(projector_w - 1), float(projector_h - 1)],
            [0.0, float(projector_h - 1)],
        ],
        dtype=np.float32,
    ).reshape(1, 4, 2)

    try:
        cam_poly = cv2.perspectiveTransform(proj_corners, h_inv.astype(np.float32))[0]
    except Exception:
        return None
    if not np.all(np.isfinite(cam_poly)):
        return None

    poly_i = np.round(cam_poly).astype(np.int32)
    mask = np.zeros((frame_h, frame_w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, poly_i, 255)
    if int(np.count_nonzero(mask)) < 200:
        return None

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    if CAMERA_COVERAGE_MASK_ERODE_PX > 0:
        r = int(max(1, CAMERA_COVERAGE_MASK_ERODE_PX))
        krn = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        mask = cv2.erode(mask, krn, iterations=1)
    if int(np.count_nonzero(mask)) < 200:
        return None
    return mask > 0


def build_camera_coverage_mask_from_projection3d(
    frame_w: int,
    frame_h: int,
    projector_w: int,
    projector_h: int,
    camera_intr: CameraIntrinsics,
    projection_cam3d_to_proj: np.ndarray | None,
) -> np.ndarray | None:
    if projection_cam3d_to_proj is None:
        return None
    if frame_w <= 0 or frame_h <= 0 or projector_w <= 0 or projector_h <= 0:
        return None

    stride = int(max(1, CAMERA_COVERAGE_3D_STRIDE))
    xs = np.arange(0, frame_w, stride, dtype=np.float32)
    ys = np.arange(0, frame_h, stride, dtype=np.float32)
    if xs.size <= 0 or ys.size <= 0:
        return None

    grid_x, grid_y = np.meshgrid(xs, ys)
    x_norm = (grid_x - float(camera_intr.ppx)) / float(camera_intr.fx)
    y_norm = (grid_y - float(camera_intr.ppy)) / float(camera_intr.fy)
    small_h, small_w = grid_x.shape[:2]
    inside_any = np.zeros((small_h, small_w), dtype=bool)

    for z in CAMERA_COVERAGE_3D_DEPTH_SAMPLES_M:
        zz = np.full_like(grid_x, float(z), dtype=np.float32)
        xx = x_norm * zz
        yy = y_norm * zz
        ones = np.ones_like(zz, dtype=np.float32)
        pts4 = np.stack((xx, yy, zz, ones), axis=0).reshape(4, -1)
        uvw = projection_cam3d_to_proj @ pts4
        w = uvw[2, :]
        valid = np.isfinite(w) & (np.abs(w) > 1e-6)
        if not np.any(valid):
            continue
        u = np.zeros_like(w, dtype=np.float32)
        v = np.zeros_like(w, dtype=np.float32)
        u[valid] = uvw[0, valid] / w[valid]
        v[valid] = uvw[1, valid] / w[valid]
        inside = valid & (u >= 0.0) & (u < float(projector_w)) & (v >= 0.0) & (v < float(projector_h))
        if np.any(inside):
            inside_any |= inside.reshape(small_h, small_w)

    if not np.any(inside_any):
        return None

    mask_small = (inside_any.astype(np.uint8) * 255)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_small = cv2.morphologyEx(mask_small, cv2.MORPH_CLOSE, k, iterations=2)
    mask_small = cv2.morphologyEx(mask_small, cv2.MORPH_OPEN, k, iterations=1)

    mask_u8 = cv2.resize(mask_small, (frame_w, frame_h), interpolation=cv2.INTER_NEAREST)
    mask_bool = keep_largest_component(mask_u8 > 0)
    if not np.any(mask_bool):
        return None

    contour_u8 = (mask_bool.astype(np.uint8) * 255)
    contours, _ = cv2.findContours(contour_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        hull = cv2.convexHull(max(contours, key=cv2.contourArea))
        filled = np.zeros_like(contour_u8)
        cv2.fillPoly(filled, [hull], 255)
        mask_bool = filled > 0

    if CAMERA_COVERAGE_MASK_ERODE_PX > 0:
        r = int(max(1, CAMERA_COVERAGE_MASK_ERODE_PX))
        krn = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        eroded = cv2.erode(mask_bool.astype(np.uint8) * 255, krn, iterations=1)
        mask_bool = eroded > 0
    if int(np.count_nonzero(mask_bool)) < 200:
        return None
    return mask_bool


def build_camera_projector_coverage_mask(
    frame_w: int,
    frame_h: int,
    projector_w: int,
    projector_h: int,
    camera_intr: CameraIntrinsics,
    projection_cam3d_to_proj: np.ndarray | None,
    homography_cam_to_proj: np.ndarray | None,
) -> tuple[np.ndarray | None, str]:
    m_h = build_camera_coverage_mask_from_homography(
        frame_w=frame_w,
        frame_h=frame_h,
        projector_w=projector_w,
        projector_h=projector_h,
        homography_cam_to_proj=homography_cam_to_proj,
    )
    if m_h is not None and np.any(m_h):
        return m_h, "homography"

    m_3d = build_camera_coverage_mask_from_projection3d(
        frame_w=frame_w,
        frame_h=frame_h,
        projector_w=projector_w,
        projector_h=projector_h,
        camera_intr=camera_intr,
        projection_cam3d_to_proj=projection_cam3d_to_proj,
    )
    if m_3d is not None and np.any(m_3d):
        return m_3d, "3d-estimate"
    return None, "none"


def apply_camera_coverage_mask(img_bgr: np.ndarray, coverage_mask_bool: np.ndarray | None) -> np.ndarray:
    if coverage_mask_bool is None:
        return img_bgr
    if img_bgr.ndim != 3 or img_bgr.shape[2] < 3:
        return img_bgr
    if coverage_mask_bool.shape[:2] != img_bgr.shape[:2]:
        return img_bgr
    out = np.zeros_like(img_bgr)
    out[coverage_mask_bool] = img_bgr[coverage_mask_bool]
    return out


def compute_camera_view_crop_rect(
    coverage_mask_bool: np.ndarray | None,
    frame_w: int,
    frame_h: int,
    target_aspect: float,
) -> tuple[int, int, int, int] | None:
    if coverage_mask_bool is None or not np.any(coverage_mask_bool):
        return None
    if frame_w <= 1 or frame_h <= 1:
        return None

    ys, xs = np.where(coverage_mask_bool)
    if xs.size <= 0:
        return None

    x0 = int(np.min(xs))
    x1 = int(np.max(xs))
    y0 = int(np.min(ys))
    y1 = int(np.max(ys))
    bw = max(1, x1 - x0 + 1)
    bh = max(1, y1 - y0 + 1)

    pad = int(max(CAMERA_VIEW_RECT_PAD_MIN_PX, round(max(bw, bh) * CAMERA_VIEW_RECT_PAD_RATIO)))
    x0 = max(0, x0 - pad)
    y0 = max(0, y0 - pad)
    x1 = min(frame_w - 1, x1 + pad)
    y1 = min(frame_h - 1, y1 + pad)

    bw = max(1, x1 - x0 + 1)
    bh = max(1, y1 - y0 + 1)
    cx = 0.5 * (float(x0) + float(x1))
    cy = 0.5 * (float(y0) + float(y1))

    aspect = float(target_aspect) if target_aspect > 1e-6 else (float(frame_w) / float(frame_h))
    rw = float(bw)
    rh = float(bh)
    cur_aspect = rw / max(1.0, rh)
    if cur_aspect < aspect:
        rw = rh * aspect
    else:
        rh = rw / aspect

    if rw > float(frame_w):
        scale = float(frame_w) / max(1e-6, rw)
        rw = float(frame_w)
        rh *= scale
    if rh > float(frame_h):
        scale = float(frame_h) / max(1e-6, rh)
        rh = float(frame_h)
        rw *= scale

    rw_i = int(max(2, min(frame_w, round(rw))))
    rh_i = int(max(2, min(frame_h, round(rh))))
    # Keep final rectangle aspect close to target while staying in-bounds.
    rh_i = int(max(2, min(frame_h, round(rw_i / max(1e-6, aspect)))))
    if rh_i > frame_h:
        rh_i = frame_h
        rw_i = int(max(2, min(frame_w, round(rh_i * aspect))))

    rx = int(round(cx - 0.5 * float(rw_i)))
    ry = int(round(cy - 0.5 * float(rh_i)))
    rx = int(np.clip(rx, 0, max(0, frame_w - rw_i)))
    ry = int(np.clip(ry, 0, max(0, frame_h - rh_i)))

    if rw_i <= 1 or rh_i <= 1:
        return None
    return rx, ry, rw_i, rh_i


def apply_camera_view_crop(
    img_bgr: np.ndarray,
    crop_xywh: tuple[int, int, int, int] | None,
    out_w: int,
    out_h: int,
) -> np.ndarray:
    if crop_xywh is None:
        return img_bgr
    if out_w <= 0 or out_h <= 0:
        return img_bgr
    x, y, w, h = crop_xywh
    if w <= 1 or h <= 1:
        return img_bgr
    ih, iw = img_bgr.shape[:2]
    x = int(np.clip(x, 0, max(0, iw - 1)))
    y = int(np.clip(y, 0, max(0, ih - 1)))
    w = int(np.clip(w, 1, max(1, iw - x)))
    h = int(np.clip(h, 1, max(1, ih - y)))
    roi = img_bgr[y : y + h, x : x + w]
    if roi.size <= 0:
        return img_bgr
    if w == out_w and h == out_h and x == 0 and y == 0:
        return img_bgr
    return cv2.resize(roi, (int(out_w), int(out_h)), interpolation=cv2.INTER_LINEAR)


def map_view_xy_to_source_xy(view_x: int, view_y: int) -> tuple[int, int]:
    vx = int(view_x)
    vy = int(view_y)
    if camera_view_crop_for_input_xywh is None or camera_view_frame_for_input_wh is None:
        fw, fh = COLOR_W, COLOR_H
        return int(np.clip(vx, 0, max(0, fw - 1))), int(np.clip(vy, 0, max(0, fh - 1)))

    crop_x, crop_y, crop_w, crop_h = camera_view_crop_for_input_xywh
    view_w, view_h = camera_view_frame_for_input_wh
    view_w = int(max(1, view_w))
    view_h = int(max(1, view_h))
    crop_w = int(max(1, crop_w))
    crop_h = int(max(1, crop_h))

    vx = int(np.clip(vx, 0, max(0, view_w - 1)))
    vy = int(np.clip(vy, 0, max(0, view_h - 1)))
    sx = float(crop_x) + (float(vx) / float(max(1, view_w - 1))) * float(max(1, crop_w - 1))
    sy = float(crop_y) + (float(vy) / float(max(1, view_h - 1))) * float(max(1, crop_h - 1))
    return int(round(sx)), int(round(sy))


def project_mask_to_projector_u8(
    projector_shape: tuple[int, int, int],
    mask_bool: np.ndarray | None,
    depth_m: np.ndarray | None,
    camera_intr: CameraIntrinsics,
    projection_cam3d_to_proj: np.ndarray | None,
    homography_cam_to_proj: np.ndarray | None,
    projector_offset_xy: tuple[float, float],
) -> np.ndarray:
    proj_h, proj_w = projector_shape[:2]
    proj_mask = np.zeros((proj_h, proj_w), dtype=np.uint8)
    if mask_bool is None or not np.any(mask_bool):
        return proj_mask

    off_x, off_y = float(projector_offset_xy[0]), float(projector_offset_xy[1])
    if projection_cam3d_to_proj is not None and depth_m is not None:
        valid = mask_bool & np.isfinite(depth_m) & (depth_m > DEPTH_MIN_M) & (depth_m < DEPTH_MAX_M)
        ys, xs = np.where(valid)
        if ys.size > 0:
            z = depth_m[ys, xs].astype(np.float32)
            x3 = ((xs.astype(np.float32) - float(camera_intr.ppx)) / float(camera_intr.fx)) * z
            y3 = ((ys.astype(np.float32) - float(camera_intr.ppy)) / float(camera_intr.fy)) * z
            ones = np.ones_like(z, dtype=np.float32)

            pts4 = np.stack((x3, y3, z, ones), axis=0)
            uvw = projection_cam3d_to_proj @ pts4
            w = uvw[2, :]
            good = np.isfinite(w) & (np.abs(w) > 1e-6)
            if np.any(good):
                u = np.round((uvw[0, good] / w[good]) + off_x).astype(np.int32)
                v = np.round((uvw[1, good] / w[good]) + off_y).astype(np.int32)
                inside = (u >= 0) & (u < proj_w) & (v >= 0) & (v < proj_h)
                if np.any(inside):
                    proj_mask[v[inside], u[inside]] = 255
                    proj_mask = cv2.dilate(
                        proj_mask,
                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
                        iterations=1,
                    )
                    return proj_mask

    if homography_cam_to_proj is None:
        return proj_mask  # already zeros in projector space — better than returning wrong-sized camera mask

    mask_u8 = (mask_bool.astype(np.uint8) * 255)
    warped = cv2.warpPerspective(mask_u8, homography_cam_to_proj, (proj_w, proj_h), flags=cv2.INTER_NEAREST)
    if abs(off_x) > 0.01 or abs(off_y) > 0.01:
        affine = np.array([[1.0, 0.0, off_x], [0.0, 1.0, off_y]], dtype=np.float32)
        warped = cv2.warpAffine(
            warped,
            affine,
            (proj_w, proj_h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    return warped


def build_projector_red_mask(
    projector_shape: tuple[int, int, int],
    mask_bool: np.ndarray | None,
    depth_m: np.ndarray | None,
    camera_intr: CameraIntrinsics,
    projection_cam3d_to_proj: np.ndarray | None,
    homography_cam_to_proj: np.ndarray | None,
    projector_offset_xy: tuple[float, float],
    texture_bgr: np.ndarray | None = None,
) -> np.ndarray:
    out = np.zeros(projector_shape, dtype=np.uint8)
    proj_mask = project_mask_to_projector_u8(
        projector_shape,
        mask_bool,
        depth_m,
        camera_intr,
        projection_cam3d_to_proj,
        homography_cam_to_proj,
        projector_offset_xy,
    )
    if not np.any(proj_mask):
        return out
    return apply_projector_fill(out, proj_mask, texture_bgr)


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    if union <= 0:
        return 0.0
    return float(inter / union)


def keep_largest_component(mask_bool: np.ndarray) -> np.ndarray:
    m_u8 = (mask_bool.astype(np.uint8) * 255)
    if int(m_u8.sum()) <= 0:
        return mask_bool
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(m_u8, connectivity=8)
    if num_labels <= 1:
        return mask_bool
    largest_idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == largest_idx


def compute_mask_centroid(mask_bool: np.ndarray | None) -> tuple[float, float] | None:
    if mask_bool is None or not np.any(mask_bool):
        return None
    ys, xs = np.where(mask_bool)
    if xs.size <= 0:
        return None
    return float(np.mean(xs)), float(np.mean(ys))


def compute_mask_area_px(mask_bool: np.ndarray | None) -> float:
    if mask_bool is None:
        return 0.0
    return float(np.count_nonzero(mask_bool))


def sort_points_clockwise(pts_xy: np.ndarray) -> np.ndarray:
    if pts_xy.shape[0] <= 1:
        return pts_xy
    center = np.mean(pts_xy, axis=0)
    ang = np.arctan2(pts_xy[:, 1] - center[1], pts_xy[:, 0] - center[0])
    order = np.argsort(ang)
    return pts_xy[order]


def detect_mask_corners(mask_bool: np.ndarray, max_corners: int = 8) -> list[tuple[int, int]]:
    m_u8 = (mask_bool.astype(np.uint8) * 255)
    contours, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    cnt = max(contours, key=cv2.contourArea)
    if float(cv2.contourArea(cnt)) < max(20.0, MIN_MASK_AREA_PX * 0.2):
        return []

    peri = float(cv2.arcLength(cnt, True))
    eps = max(2.0, 0.012 * peri)
    approx = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2)
    if approx.shape[0] < 4:
        approx = np.round(cv2.boxPoints(cv2.minAreaRect(cnt))).astype(np.int32)
    if approx.shape[0] < 3:
        return []

    if approx.shape[0] > max_corners:
        idx = np.linspace(0, approx.shape[0] - 1, max_corners, dtype=np.int32)
        approx = approx[idx]

    pts = sort_points_clockwise(approx.astype(np.float32))
    return [(int(round(p[0])), int(round(p[1]))) for p in pts]


def fit_plane_svd(points_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    if points_xyz.shape[0] < 3:
        return None
    centroid = np.mean(points_xyz, axis=0)
    centered = points_xyz - centroid
    try:
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    normal = vt[-1, :]
    nrm = float(np.linalg.norm(normal))
    if nrm < 1e-7:
        return None
    normal = (normal / nrm).astype(np.float32)
    # Keep normal pointing roughly toward camera (negative z in camera frame).
    if normal[2] > 0:
        normal = -normal
    return normal, centroid.astype(np.float32)


def ransac_plane(
    points_xyz: np.ndarray,
    iterations: int,
    dist_thresh_m: float,
    min_inliers: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    n = int(points_xyz.shape[0])
    if n < max(3, min_inliers):
        return None

    rng = np.random.default_rng()
    best_inliers: np.ndarray | None = None
    for _ in range(max(8, int(iterations))):
        pick = rng.choice(n, size=3, replace=False)
        p0, p1, p2 = points_xyz[pick]
        normal = np.cross(p1 - p0, p2 - p0)
        nrm = float(np.linalg.norm(normal))
        if nrm < 1e-7:
            continue
        normal = normal / nrm
        d = np.abs((points_xyz - p0) @ normal)
        inliers = np.where(d <= float(dist_thresh_m))[0]
        if best_inliers is None or inliers.size > best_inliers.size:
            best_inliers = inliers

    if best_inliers is None or best_inliers.size < min_inliers:
        return None

    fit = fit_plane_svd(points_xyz[best_inliers])
    if fit is None:
        return None
    normal, centroid = fit
    d_ref = np.abs((points_xyz - centroid) @ normal)
    refined = np.where(d_ref <= float(dist_thresh_m))[0]
    if refined.size < min_inliers:
        refined = best_inliers
    fit2 = fit_plane_svd(points_xyz[refined])
    if fit2 is None:
        return None
    normal2, centroid2 = fit2
    return normal2, centroid2, refined


def estimate_visible_surfaces_from_depth(
    mask_bool: np.ndarray,
    depth_m: np.ndarray,
    camera_intr: CameraIntrinsics,
    max_planes: int = GEOM_MAX_PLANES,
) -> list[tuple[tuple[int, int], tuple[float, float, float], int]]:
    valid = mask_bool & np.isfinite(depth_m) & (depth_m > DEPTH_MIN_M) & (depth_m < DEPTH_MAX_M)
    ys, xs = np.where(valid)
    if xs.size < GEOM_MIN_PLANE_POINTS:
        return []

    if xs.size > GEOM_MAX_POINTS:
        step = int(np.ceil(xs.size / float(GEOM_MAX_POINTS)))
        xs = xs[::step]
        ys = ys[::step]

    z = depth_m[ys, xs].astype(np.float32)
    x3 = ((xs.astype(np.float32) - float(camera_intr.ppx)) / float(camera_intr.fx)) * z
    y3 = ((ys.astype(np.float32) - float(camera_intr.ppy)) / float(camera_intr.fy)) * z
    pts = np.stack((x3, y3, z), axis=1).astype(np.float32)

    surfaces: list[tuple[tuple[int, int], tuple[float, float, float], int]] = []
    remaining = np.arange(pts.shape[0], dtype=np.int32)

    for _ in range(max(1, int(max_planes))):
        if remaining.size < GEOM_MIN_PLANE_POINTS:
            break
        res = ransac_plane(
            pts[remaining],
            iterations=GEOM_RANSAC_ITERS,
            dist_thresh_m=GEOM_RANSAC_DIST_M,
            min_inliers=GEOM_MIN_PLANE_POINTS,
        )
        if res is None:
            break
        normal, _centroid3d, in_local = res
        if in_local.size < GEOM_MIN_PLANE_POINTS:
            break
        in_global = remaining[in_local]
        cx = int(round(float(np.mean(xs[in_global]))))
        cy = int(round(float(np.mean(ys[in_global]))))
        surfaces.append(((cx, cy), (float(normal[0]), float(normal[1]), float(normal[2])), int(in_global.size)))

        keep = np.ones(remaining.shape[0], dtype=bool)
        keep[in_local] = False
        remaining = remaining[keep]

    return surfaces


def draw_corner_surface_overlay(
    img_bgr: np.ndarray,
    corners_xy: list[tuple[int, int]],
    surfaces: list[tuple[tuple[int, int], tuple[float, float, float], int]],
) -> np.ndarray:
    out = img_bgr
    for i, p in enumerate(corners_xy):
        cv2.circle(out, p, 5, (255, 240, 0), -1)
        cv2.putText(
            out,
            f"C{i + 1}",
            (p[0] + 7, p[1] - 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 240, 0),
            2,
        )

    for i, surf in enumerate(surfaces):
        cxy, normal, in_count = surf
        color = (90, 255, 90) if i == 0 else ((80 + 50 * (i % 3)), 230, 130)
        cv2.circle(out, cxy, 5, color, -1)
        arrow_dx = int(round(42.0 * normal[0]))
        arrow_dy = int(round(-42.0 * normal[1]))
        tip = (cxy[0] + arrow_dx, cxy[1] + arrow_dy)
        cv2.arrowedLine(out, cxy, tip, color, 2, tipLength=0.22)
        cv2.putText(
            out,
            f"S{i + 1} n=({normal[0]:+.2f},{normal[1]:+.2f},{normal[2]:+.2f}) p={in_count}",
            (cxy[0] + 8, cxy[1] + 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            2,
        )
    return out


def compute_center_similarity(
    cand_center_xy: tuple[float, float] | None,
    expected_center_xy: tuple[float, float] | None,
    expected_area_px: float | None,
) -> tuple[float, float]:
    if cand_center_xy is None or expected_center_xy is None:
        return 0.5, 0.0
    dx = float(cand_center_xy[0] - expected_center_xy[0])
    dy = float(cand_center_xy[1] - expected_center_xy[1])
    dist = float(np.hypot(dx, dy))
    sigma = TRACK_CENTER_SIM_SIGMA_BASE
    if expected_area_px is not None and expected_area_px > 1.0:
        sigma += TRACK_CENTER_SIM_SIGMA_GAIN * float(np.sqrt(expected_area_px))
    center_sim = float(np.exp(-dist / max(1.0, sigma)))
    return center_sim, dist


def compute_area_similarity(area_px: float, expected_area_px: float | None) -> tuple[float, float]:
    if expected_area_px is None or expected_area_px <= 1.0 or area_px <= 1.0:
        return 0.5, 1.0
    ratio = float(area_px / expected_area_px)
    ratio = max(1e-6, ratio)
    sim = float(np.exp(-abs(np.log(ratio)) / TRACK_AREA_SIM_SIGMA_LOG))
    return sim, ratio


def predict_expected_center_xy(curr_state: State) -> tuple[float, float] | None:
    if curr_state.prev_centroid_xy is None:
        return curr_state.ref_center_xy
    if curr_state.velocity_xy is None:
        return curr_state.prev_centroid_xy
    cx, cy = curr_state.prev_centroid_xy
    vx, vy = curr_state.velocity_xy
    return (
        float(cx + np.clip(vx, -TRACK_MAX_SHIFT_PX, TRACK_MAX_SHIFT_PX)),
        float(cy + np.clip(vy, -TRACK_MAX_SHIFT_PX, TRACK_MAX_SHIFT_PX)),
    )


def get_static_expected_center_xy(curr_state: State) -> tuple[float, float] | None:
    if curr_state.prev_centroid_xy is not None:
        return curr_state.prev_centroid_xy
    return curr_state.ref_center_xy


def update_motion_from_mask(curr_state: State, mask_bool: np.ndarray) -> None:
    cxy = compute_mask_centroid(mask_bool)
    if cxy is None:
        return
    if curr_state.prev_centroid_xy is not None:
        dx = float(np.clip(cxy[0] - curr_state.prev_centroid_xy[0], -TRACK_MAX_SHIFT_PX, TRACK_MAX_SHIFT_PX))
        dy = float(np.clip(cxy[1] - curr_state.prev_centroid_xy[1], -TRACK_MAX_SHIFT_PX, TRACK_MAX_SHIFT_PX))
        if curr_state.velocity_xy is None:
            curr_state.velocity_xy = (dx, dy)
        else:
            vx_prev, vy_prev = curr_state.velocity_xy
            a = TRACK_VEL_EMA
            curr_state.velocity_xy = (
                float((1.0 - a) * vx_prev + a * dx),
                float((1.0 - a) * vy_prev + a * dy),
            )
    curr_state.prev_centroid_xy = cxy


def build_track_prob_from_mask(mask_bool: np.ndarray) -> np.ndarray:
    prob = np.zeros(mask_bool.shape, dtype=np.float32)
    prob[mask_bool] = 1.0
    prob = cv2.GaussianBlur(prob, (0, 0), TRACK_PROB_BLUR_SIGMA)
    return np.clip(prob, 0.0, 1.0)


def update_track_prob_on_hit(track_prob: np.ndarray | None, mask_bool: np.ndarray) -> np.ndarray:
    hit = build_track_prob_from_mask(mask_bool)
    if track_prob is None or track_prob.shape != hit.shape:
        return hit
    out = np.clip(track_prob * TRACK_PROB_DECAY, 0.0, 1.0)
    out = np.maximum(out, TRACK_PROB_HIT_ALPHA * hit)
    out = cv2.GaussianBlur(out, (0, 0), TRACK_PROB_BLUR_SIGMA * 0.8)
    return np.clip(out, 0.0, 1.0)


def predict_track_prob(track_prob: np.ndarray | None, velocity_xy: tuple[float, float] | None) -> np.ndarray | None:
    if track_prob is None:
        return None
    h, w = track_prob.shape[:2]
    if velocity_xy is None:
        shifted = track_prob.copy()
    else:
        dx, dy = velocity_xy
        affine = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
        shifted = cv2.warpAffine(
            track_prob,
            affine,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
    shifted = cv2.GaussianBlur(shifted, (0, 0), TRACK_PROB_BLUR_SIGMA * 0.6)
    shifted = np.clip(shifted * TRACK_PROB_DECAY, 0.0, 1.0)
    if float(np.max(shifted)) < TRACK_PROB_KEEP_MIN:
        return None
    return shifted


def prob_map_to_mask(track_prob: np.ndarray | None) -> np.ndarray | None:
    if track_prob is None:
        return None
    m = track_prob >= TRACK_PROB_RENDER_THRESH
    if int(np.count_nonzero(m)) < max(40, MIN_MASK_AREA_PX // 3):
        return None
    m = keep_largest_component(m)
    if int(np.count_nonzero(m)) < max(40, MIN_MASK_AREA_PX // 3):
        return None
    return m


def detect_projected_red_center(frame_bgr: np.ndarray, expected_mask: np.ndarray) -> tuple[tuple[float, float] | None, int]:
    if expected_mask is None or not np.any(expected_mask):
        return None, 0

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    red1 = cv2.inRange(hsv, (0, 70, 60), (15, 255, 255))
    red2 = cv2.inRange(hsv, (160, 70, 60), (179, 255, 255))
    red = cv2.bitwise_or(red1, red2)

    search_u8 = (expected_mask.astype(np.uint8) * 255)
    ksz = int(max(3, PROJ_FB_SEARCH_DILATE | 1))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))
    search_u8 = cv2.dilate(search_u8, k, iterations=1)
    red = cv2.bitwise_and(red, search_u8)
    red = cv2.morphologyEx(
        red,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        iterations=1,
    )

    n = int(np.count_nonzero(red))
    if n < PROJ_FB_RED_MIN_PIXELS:
        return None, n

    ys, xs = np.where(red > 0)
    if xs.size <= 0:
        return None, n
    return (float(np.mean(xs)), float(np.mean(ys))), n


def compute_projection_feedback_delta(
    frame_bgr: np.ndarray,
    expected_mask: np.ndarray | None,
    projector_w: int,
    projector_h: int,
) -> tuple[float, float] | None:
    if expected_mask is None or not np.any(expected_mask):
        return None

    exp_center = compute_mask_centroid(expected_mask)
    if exp_center is None:
        return None

    obs_center, obs_pixels = detect_projected_red_center(frame_bgr, expected_mask)
    if obs_center is None:
        return None

    del obs_pixels
    err_cam_x = float(obs_center[0] - exp_center[0])
    err_cam_y = float(obs_center[1] - exp_center[1])
    if abs(err_cam_x) < PROJ_FB_DEADZONE_CAM_PX and abs(err_cam_y) < PROJ_FB_DEADZONE_CAM_PX:
        return 0.0, 0.0

    h, w = expected_mask.shape[:2]
    sx = float(projector_w / max(1, w))
    sy = float(projector_h / max(1, h))
    step_x = float(np.clip((-err_cam_x * sx) * PROJ_FB_GAIN, -PROJ_FB_MAX_STEP_PX, PROJ_FB_MAX_STEP_PX))
    step_y = float(np.clip((-err_cam_y * sy) * PROJ_FB_GAIN, -PROJ_FB_MAX_STEP_PX, PROJ_FB_MAX_STEP_PX))
    return step_x, step_y


def build_fallback_init_mask(
    lasso_mask: np.ndarray,
    white_mask: np.ndarray,
    depth_m: np.ndarray | None,
    lasso_depth_m: float | None,
) -> np.ndarray | None:
    # Start from lasso and tighten using white cue when enough pixels exist.
    m = lasso_mask.copy()
    white_in_lasso = lasso_mask & white_mask
    if int(white_in_lasso.sum()) >= max(MIN_MASK_AREA_PX, int(0.15 * lasso_mask.sum())):
        m = white_in_lasso

    # If depth is available, keep pixels near lasso depth.
    if depth_m is not None and lasso_depth_m is not None and np.isfinite(lasso_depth_m):
        gate = np.isfinite(depth_m) & (np.abs(depth_m - float(lasso_depth_m)) <= DEPTH_INIT_GATE_M)
        m_depth = m & gate
        if int(m_depth.sum()) >= MIN_MASK_AREA_PX:
            m = m_depth

    m_u8 = (m.astype(np.uint8) * 255)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_CLOSE, k, iterations=1)
    m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_OPEN, k, iterations=1)
    m = m_u8 > 0
    m = keep_largest_component(m)
    if int(m.sum()) < MIN_MASK_AREA_PX:
        return None
    return m


def compute_mask_median_depth(depth_m: np.ndarray | None, mask_bool: np.ndarray) -> float | None:
    if depth_m is None or mask_bool is None or not np.any(mask_bool):
        return None
    d = depth_m[mask_bool]
    d = d[np.isfinite(d)]
    d = d[(d > DEPTH_MIN_M) & (d < DEPTH_MAX_M)]
    if d.size < DEPTH_MIN_VALID_PIXELS:
        return None
    return float(np.median(d))


def compute_mask_depth_stats(depth_m: np.ndarray | None, mask_bool: np.ndarray) -> tuple[float | None, float]:
    """
    Returns (median_depth_m, confidence_0_to_1).
    Confidence gets higher with better valid-depth coverage and tighter depth spread.
    """
    if depth_m is None or mask_bool is None or not np.any(mask_bool):
        return None, 0.0

    total = int(np.count_nonzero(mask_bool))
    if total <= 0:
        return None, 0.0

    d = depth_m[mask_bool]
    valid = np.isfinite(d) & (d > DEPTH_MIN_M) & (d < DEPTH_MAX_M)
    valid_count = int(np.count_nonzero(valid))
    if valid_count <= 0:
        return None, 0.0

    d_valid = d[valid]
    median_depth = float(np.median(d_valid))

    valid_ratio = float(valid_count / max(1, total))
    ratio_score = float(np.clip((valid_ratio - DEPTH_CONF_MIN_VALID_RATIO) / (1.0 - DEPTH_CONF_MIN_VALID_RATIO), 0.0, 1.0))
    count_score = float(np.clip(valid_count / float(max(1, DEPTH_CONF_GOOD_PIXELS)), 0.0, 1.0))
    iqr_m = float(np.percentile(d_valid, 75) - np.percentile(d_valid, 25))
    spread_score = float(np.exp(-max(0.0, iqr_m) / max(1e-6, DEPTH_CONF_IQR_SCALE_M)))

    conf = (0.50 * ratio_score) + (0.30 * spread_score) + (0.20 * count_score)
    conf = float(np.clip(conf, 0.0, 1.0))

    if valid_count < DEPTH_MIN_VALID_PIXELS:
        conf *= 0.70

    return median_depth, conf


def estimate_white_model(img_bgr: np.ndarray, mask_bool: np.ndarray) -> WhiteModel:
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)

    s = hsv[:, :, 1][mask_bool].astype(np.float32)
    v = hsv[:, :, 2][mask_bool].astype(np.float32)
    l = lab[:, :, 0][mask_bool].astype(np.float32)
    a_dev = np.abs(lab[:, :, 1][mask_bool].astype(np.int16) - 128).astype(np.float32)
    b_dev = np.abs(lab[:, :, 2][mask_bool].astype(np.int16) - 128).astype(np.float32)
    ab = np.maximum(a_dev, b_dev)

    if s.size < 25:
        return WhiteModel(
            s_max=float(WHITE_HSV_S_MAX),
            v_min=float(WHITE_HSV_V_MIN),
            l_min=float(WHITE_LAB_L_MIN),
            ab_dev_max=float(WHITE_LAB_AB_DEV_MAX),
        )

    s_max = float(np.clip(np.percentile(s, 96) + 16.0, WHITE_HSV_S_MAX, 130.0))
    v_min = float(np.clip(np.percentile(v, 6) - 28.0, 35.0, WHITE_HSV_V_MIN))
    l_min = float(np.clip(np.percentile(l, 6) - 24.0, 45.0, WHITE_LAB_L_MIN))
    ab_max = float(np.clip(np.percentile(ab, 92) + 12.0, WHITE_LAB_AB_DEV_MAX, 56.0))

    return WhiteModel(s_max=s_max, v_min=v_min, l_min=l_min, ab_dev_max=ab_max)


def white_mask_hsv_lab(img_bgr: np.ndarray, model: WhiteModel) -> np.ndarray:
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)

    sat_low = hsv[:, :, 1] <= model.s_max
    val_high = hsv[:, :, 2] >= model.v_min
    lig_high = lab[:, :, 0] >= model.l_min
    a_neutral = np.abs(lab[:, :, 1].astype(np.int16) - 128) <= model.ab_dev_max
    b_neutral = np.abs(lab[:, :, 2].astype(np.int16) - 128) <= model.ab_dev_max
    return sat_low & val_high & lig_high & a_neutral & b_neutral


def _build_human_exclusion_mask(
    masks_xy: list[np.ndarray],
    classes: np.ndarray | None,
    h: int,
    w: int,
) -> np.ndarray | None:
    if (not HUMAN_EXCLUDE_ENABLED) or classes is None or len(masks_xy) <= 0:
        return None

    n = min(len(masks_xy), int(classes.shape[0]))
    if n <= 0:
        return None

    human_mask = np.zeros((h, w), dtype=bool)
    for i in range(n):
        try:
            cls_val = float(np.asarray(classes[i]).reshape(-1)[0])
        except Exception:
            cls_val = float("nan")
        if (not np.isfinite(cls_val)) or int(cls_val) != int(HUMAN_CLASS_ID):
            continue
        poly = masks_xy[i]
        if poly is None or poly.shape[0] < 3:
            continue
        poly_i = np.round(poly).astype(np.int32).reshape((-1, 1, 2))
        tmp_u8 = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(tmp_u8, [poly_i], 255)
        human_mask |= (tmp_u8 > 0)

    if not np.any(human_mask):
        return None

    ksz = int(max(1, HUMAN_EXCLUDE_DILATE_PX))
    if (ksz % 2) == 0:
        ksz += 1
    if ksz > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))
        human_u8 = cv2.dilate((human_mask.astype(np.uint8) * 255), k, iterations=1)
        human_mask = human_u8 > 0
    return human_mask


def _exclude_human_from_mask(mask_bool: np.ndarray, human_mask: np.ndarray | None) -> np.ndarray | None:
    if human_mask is None or (not np.any(human_mask)):
        return mask_bool
    out = mask_bool & (~human_mask)
    if int(np.count_nonzero(out)) < MIN_MASK_AREA_PX:
        return None
    out = keep_largest_component(out)
    if int(np.count_nonzero(out)) < MIN_MASK_AREA_PX:
        return None
    return out


def infer_instance_masks(
    model: Any,
    frame_bgr: np.ndarray,
    device: str,
    use_half: bool,
) -> tuple[list[tuple[np.ndarray, float]], np.ndarray | None]:
    result = model.predict(
        source=frame_bgr,
        device=device,
        imgsz=MODEL_IMG_SIZE,
        conf=MODEL_CONF,
        iou=MODEL_IOU,
        max_det=MODEL_MAX_DET,
        half=use_half,
        verbose=False,
        retina_masks=True,
    )[0]

    if result.masks is None or result.boxes is None:
        return [], None

    confs = result.boxes.conf.detach().cpu().numpy()
    classes = result.boxes.cls.detach().cpu().numpy() if getattr(result.boxes, "cls", None) is not None else None
    masks_xy = result.masks.xy
    h, w = frame_bgr.shape[:2]
    out: list[tuple[np.ndarray, float]] = []
    human_mask = _build_human_exclusion_mask(masks_xy, classes, h, w)
    n = min(len(masks_xy), len(confs), len(classes) if classes is not None else len(masks_xy))

    for i in range(n):
        if classes is not None:
            try:
                cls_val = float(np.asarray(classes[i]).reshape(-1)[0])
            except Exception:
                cls_val = float("nan")
        else:
            cls_val = -1.0
        if np.isfinite(cls_val) and int(cls_val) == int(HUMAN_CLASS_ID):
            continue
        poly = masks_xy[i]
        if poly.shape[0] < 3:
            continue
        poly_i = np.round(poly).astype(np.int32).reshape((-1, 1, 2))
        mask_u8 = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask_u8, [poly_i], 255)
        mask_bool = mask_u8 > 0
        mask_bool = _exclude_human_from_mask(mask_bool, human_mask)
        if mask_bool is None:
            continue
        if int(mask_bool.sum()) < MIN_MASK_AREA_PX:
            continue
        out.append((mask_bool, float(confs[i])))
    return out, human_mask


def infer_tracked_instance_masks(
    model: Any,
    frame_bgr: np.ndarray,
    device: str,
    use_half: bool,
) -> tuple[list[tuple[np.ndarray, float, int]], np.ndarray | None]:
    result = model.track(
        source=frame_bgr,
        device=device,
        imgsz=MODEL_IMG_SIZE,
        conf=MODEL_CONF,
        iou=MODEL_IOU,
        max_det=MODEL_MAX_DET,
        half=use_half,
        verbose=False,
        retina_masks=True,
        persist=True,
        tracker=TRACKER_CFG,
    )[0]

    if result.masks is None or result.boxes is None or result.boxes.id is None:
        return [], None

    confs = result.boxes.conf.detach().cpu().numpy()
    track_ids = result.boxes.id.detach().cpu().numpy()
    classes = result.boxes.cls.detach().cpu().numpy() if getattr(result.boxes, "cls", None) is not None else None
    masks_xy = result.masks.xy
    h, w = frame_bgr.shape[:2]
    n = min(len(masks_xy), len(confs), len(track_ids), len(classes) if classes is not None else len(masks_xy))
    out: list[tuple[np.ndarray, float, int]] = []
    human_mask = _build_human_exclusion_mask(masks_xy, classes, h, w)

    for i in range(n):
        if classes is not None:
            try:
                cls_val = float(np.asarray(classes[i]).reshape(-1)[0])
            except Exception:
                cls_val = float("nan")
        else:
            cls_val = -1.0
        if np.isfinite(cls_val) and int(cls_val) == int(HUMAN_CLASS_ID):
            continue
        poly = masks_xy[i]
        if poly.shape[0] < 3:
            continue
        tid_raw = track_ids[i]
        if not np.isfinite(tid_raw):
            continue
        track_id = int(tid_raw)
        poly_i = np.round(poly).astype(np.int32).reshape((-1, 1, 2))
        mask_u8 = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask_u8, [poly_i], 255)
        mask_bool = mask_u8 > 0
        mask_bool = _exclude_human_from_mask(mask_bool, human_mask)
        if mask_bool is None:
            continue
        if int(mask_bool.sum()) < MIN_MASK_AREA_PX:
            continue
        out.append((mask_bool, float(confs[i]), track_id))
    return out, human_mask


def assign_track_id_from_mask(
    mask_bool: np.ndarray,
    tracked_candidates: list[tuple[np.ndarray, float, int]],
    min_iou: float = COMBINED_ID_ASSIGN_MIN_IOU,
) -> int | None:
    best_tid = None
    best_iou = 0.0
    for m, _c, tid in tracked_candidates:
        iou = mask_iou(mask_bool, m)
        if iou > best_iou:
            best_iou = iou
            best_tid = int(tid)
    if best_tid is None or best_iou < float(min_iou):
        return None
    return best_tid


def get_projection_layer_by_id(layers: list[ProjectionLayer], layer_id: int) -> ProjectionLayer | None:
    for layer in layers:
        if int(layer.layer_id) == int(layer_id):
            return layer
    return None


def update_projection_layers_from_tracked_candidates(
    layers: list[ProjectionLayer],
    tracked_candidates: list[tuple[np.ndarray, float, int]],
) -> None:
    if not layers:
        return
    used_indices: set[int] = set()
    for layer in layers:
        chosen_idx: int | None = None
        chosen_iou = -1.0

        if layer.track_id is not None:
            for idx, (cand_mask, _cand_conf, cand_tid) in enumerate(tracked_candidates):
                if idx in used_indices:
                    continue
                if int(cand_tid) != int(layer.track_id):
                    continue
                iou = mask_iou(layer.mask, cand_mask) if layer.mask is not None else 0.0
                if iou > chosen_iou:
                    chosen_iou = iou
                    chosen_idx = idx

        if chosen_idx is None and layer.mask is not None:
            best_iou = 0.0
            best_idx: int | None = None
            for idx, (cand_mask, _cand_conf, _cand_tid) in enumerate(tracked_candidates):
                if idx in used_indices:
                    continue
                iou = mask_iou(layer.mask, cand_mask)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = idx
            if best_idx is not None and best_iou >= 0.08:
                chosen_idx = best_idx

        if chosen_idx is None:
            layer.lost_frames += 1
            continue

        cand_mask, _cand_conf, cand_tid = tracked_candidates[chosen_idx]
        layer.mask = cand_mask.copy()
        layer.track_id = int(cand_tid)
        layer.lost_frames = 0
        used_indices.add(chosen_idx)


def compose_projector_layers(
    projector_shape: tuple[int, int, int],
    layers: list[ProjectionLayer],
    depth_m: np.ndarray | None,
    camera_intr: CameraIntrinsics,
    projection_cam3d_to_proj: np.ndarray | None,
    homography_cam_to_proj: np.ndarray | None,
    projector_offset_xy: tuple[float, float],
    use_texture: bool,
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    out = np.zeros(projector_shape, dtype=np.uint8)
    layer_proj_masks: dict[int, np.ndarray] = {}
    for layer in layers:
        if layer.mask is None or not np.any(layer.mask):
            continue
        proj_mask = project_mask_to_projector_u8(
            projector_shape,
            layer.mask,
            depth_m,
            camera_intr,
            projection_cam3d_to_proj,
            homography_cam_to_proj,
            projector_offset_xy,
        )
        if not np.any(proj_mask):
            continue
        layer_proj_masks[int(layer.layer_id)] = proj_mask
        tex = layer.texture_bgr if use_texture else None
        out = apply_projector_fill(out, proj_mask, tex)
    return out, layer_proj_masks


def build_combined_candidates_with_id_bias(
    tracked_candidates: list[tuple[np.ndarray, float, int]],
    target_track_id: int | None,
) -> list[tuple[np.ndarray, float]]:
    out: list[tuple[np.ndarray, float]] = []
    for m, conf, tid in tracked_candidates:
        score_conf = float(conf)
        if target_track_id is not None:
            if int(tid) == int(target_track_id):
                score_conf = min(1.0, score_conf + COMBINED_ID_MATCH_BONUS)
            else:
                score_conf = max(0.0, score_conf - COMBINED_ID_MISMATCH_PENALTY)
        out.append((m, score_conf))
    return out


def select_init_candidate(
    candidates: list[tuple[np.ndarray, float]],
    lasso_mask: np.ndarray,
    white_mask: np.ndarray,
    depth_m: np.ndarray | None,
    lasso_depth_m: float | None,
) -> tuple[np.ndarray, float, float, float | None] | None:
    best_mask = None
    best_conf = 0.0
    best_depth = None
    best_score = -1e9
    lasso_area = compute_mask_area_px(lasso_mask)
    if lasso_area <= 1.0:
        return None
    lasso_center = compute_mask_centroid(lasso_mask)
    h, w = lasso_mask.shape[:2]
    init_center_sigma = max(24.0, INIT_CENTER_SIGMA_FRAC * float(np.hypot(w, h)))

    for m, conf in candidates:
        iou = mask_iou(m, lasso_mask)
        if iou < (MIN_INIT_IOU * 0.55):
            continue

        white_ratio = float(np.mean(white_mask[m])) if np.any(m) else 0.0
        inter = float(np.logical_and(m, lasso_mask).sum())
        lasso_coverage = inter / max(1.0, lasso_area)

        cand_area = compute_mask_area_px(m)
        area_ratio = float(cand_area / max(1.0, lasso_area))
        if area_ratio < INIT_AREA_RATIO_MIN or area_ratio > INIT_AREA_RATIO_MAX:
            continue
        area_sim = float(np.exp(-abs(np.log(max(1e-6, area_ratio))) / TRACK_AREA_SIM_SIGMA_LOG))

        cand_center = compute_mask_centroid(m)
        center_sim = 0.5
        if cand_center is not None and lasso_center is not None:
            cdist = float(np.hypot(cand_center[0] - lasso_center[0], cand_center[1] - lasso_center[1]))
            if cdist > (3.2 * init_center_sigma):
                continue
            center_sim = float(np.exp(-cdist / init_center_sigma))

        cand_depth = compute_mask_median_depth(depth_m, m)
        depth_sim = 1.0
        if lasso_depth_m is not None:
            if cand_depth is None:
                continue
            if abs(cand_depth - lasso_depth_m) > DEPTH_INIT_GATE_M:
                continue
            depth_sim = float(np.exp(-abs(cand_depth - lasso_depth_m) / DEPTH_CUE_SIGMA_M))

        score = (
            (5.0 * iou)
            + (2.0 * lasso_coverage)
            + (1.8 * center_sim)
            + (1.4 * area_sim)
            + (1.2 * conf)
            + (0.6 * white_ratio)
            + (1.3 * depth_sim)
        )
        if score > best_score:
            best_score = score
            best_mask = m
            best_conf = conf
            best_depth = cand_depth

    if best_mask is None:
        return None

    init_iou = mask_iou(best_mask, lasso_mask)
    if init_iou < MIN_INIT_IOU:
        return None

    init_white = float(np.mean(white_mask[best_mask])) if np.any(best_mask) else 0.0
    return best_mask, best_conf, init_white, best_depth


# ---------------------------------------------------------------------------
# Appearance gallery helpers
# ---------------------------------------------------------------------------

def compute_appearance_histogram(frame_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Compute a normalized HSV histogram for pixels inside mask.

    Uses hue (36 bins) + saturation (32 bins).  Rotation and scale invariant
    because we only count colour, not spatial layout.
    """
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask_u8 = mask.astype(np.uint8) * 255
    h_hist = cv2.calcHist([hsv], [0], mask_u8, [36], [0, 180]).flatten()
    s_hist = cv2.calcHist([hsv], [1], mask_u8, [32], [0, 256]).flatten()
    hist = np.concatenate([h_hist, s_hist]).astype(np.float32)
    total = hist.sum()
    if total > 0:
        hist /= total
    return hist


def gallery_best_similarity(hist: np.ndarray, gallery: list) -> float:
    """Return the highest Bhattacharyya-based similarity between hist and any gallery entry.

    Returns 0.5 (neutral) when gallery is empty so scoring is unaffected until
    a few entries are collected.
    """
    if not gallery:
        return 0.5
    best = 0.0
    for g in gallery:
        # HISTCMP_BHATTACHARYYA: 0 = identical, higher = more different
        dist = float(cv2.compareHist(hist, g, cv2.HISTCMP_BHATTACHARYYA))
        sim = float(np.exp(-2.5 * dist))  # map to 0..1, similar -> high
        if sim > best:
            best = sim
    return best


def update_appearance_gallery(
    gallery: list,
    frame_bgr: np.ndarray,
    mask: np.ndarray,
) -> None:
    """Add a histogram entry to the gallery.

    If the gallery is full, replaces the entry most similar to the new one
    (least novel) so diversity is maintained.
    """
    if int(np.count_nonzero(mask)) < GALLERY_MIN_MASK_PX:
        return
    new_hist = compute_appearance_histogram(frame_bgr, mask)
    if len(gallery) < GALLERY_MAX_ENTRIES:
        gallery.append(new_hist)
        return
    # Replace least-novel entry to keep gallery diverse
    similarities = [
        float(cv2.compareHist(new_hist, g, cv2.HISTCMP_BHATTACHARYYA))
        for g in gallery
    ]
    # Smallest distance = most similar = least novel → replace it
    replace_idx = int(np.argmin(similarities))
    gallery[replace_idx] = new_hist


def select_tracking_candidate(
    candidates: list[tuple[np.ndarray, float]],
    prev_mask: np.ndarray | None,
    white_mask: np.ndarray,
    ref_white_ratio: float | None,
    ref_center_xy: tuple[float, float] | None,
    ref_area_px: float | None,
    depth_m: np.ndarray | None,
    depth_target_m: float | None,
    expected_center_xy: tuple[float, float] | None,
    expected_area_px: float | None,
    frame_bgr: np.ndarray | None = None,
    appearance_gallery: list | None = None,
) -> tuple[np.ndarray, float, float | None, bool] | None:
    best_mask = None
    best_score = -1e9
    best_depth = None
    best_used_depth = False

    for m, conf in candidates:
        iou_prev = mask_iou(m, prev_mask) if prev_mask is not None else 0.0
        white_ratio = float(np.mean(white_mask[m])) if np.any(m) else 0.0

        cand_area = compute_mask_area_px(m)
        area_sim, area_ratio = compute_area_similarity(cand_area, expected_area_px)
        if expected_area_px is not None:
            if (area_ratio < TRACK_AREA_RATIO_HARD_MIN or area_ratio > TRACK_AREA_RATIO_HARD_MAX) and iou_prev < 0.35:
                continue
        ref_area_sim, ref_area_ratio = compute_area_similarity(cand_area, ref_area_px)
        if ref_area_px is not None and ref_area_px > 1.0:
            if (ref_area_ratio < TRACK_REF_AREA_HARD_MIN or ref_area_ratio > TRACK_REF_AREA_HARD_MAX) and iou_prev < 0.45:
                continue

        cand_center = compute_mask_centroid(m)
        center_sim, center_dist = compute_center_similarity(cand_center, expected_center_xy, expected_area_px)
        sigma_c = TRACK_CENTER_SIM_SIGMA_BASE
        if expected_area_px is not None and expected_area_px > 1.0:
            sigma_c += TRACK_CENTER_SIM_SIGMA_GAIN * float(np.sqrt(expected_area_px))
        if expected_center_xy is not None and center_dist > (TRACK_CENTER_HARD_MULT * sigma_c) and iou_prev < 0.20:
            continue
        ref_center_sim, ref_center_dist = compute_center_similarity(cand_center, ref_center_xy, ref_area_px)
        if ref_center_xy is not None and ref_center_dist > TRACK_REF_CENTER_HARD_PX and iou_prev < 0.45:
            continue

        white_sim = 1.0
        if ref_white_ratio is not None:
            white_sim = float(np.exp(-3.5 * abs(white_ratio - ref_white_ratio)))
        white_floor_score = float(
            np.clip(
                (white_ratio - WHITE_RATIO_FLOOR) / max(1e-6, 1.0 - WHITE_RATIO_FLOOR),
                0.0,
                1.0,
            )
        )

        gallery_sim = 0.5
        if frame_bgr is not None and appearance_gallery:
            cand_hist = compute_appearance_histogram(frame_bgr, m)
            gallery_sim = gallery_best_similarity(cand_hist, appearance_gallery)

        rgb_score = (
            (4.0 * iou_prev)
            + (1.0 * conf)
            + (1.2 * white_sim)
            + (0.6 * white_ratio)
            + (0.6 * white_floor_score)
            + (1.4 * center_sim)
            + (1.2 * area_sim)
            + (1.0 * ref_center_sim)
            + (0.9 * ref_area_sim)
            + (GALLERY_HIST_WEIGHT * gallery_sim)
        )
        cand_depth, depth_conf = compute_mask_depth_stats(depth_m, m)

        depth_score = 0.0
        used_depth = False
        if depth_target_m is not None and cand_depth is not None:
            depth_delta = abs(cand_depth - depth_target_m)
            depth_sim = float(np.exp(-depth_delta / DEPTH_CUE_SIGMA_M))
            depth_score = (1.6 * depth_conf * depth_sim)
            used_depth = depth_conf >= DEPTH_CONF_LOW
            if depth_conf >= DEPTH_CONF_STRICT and depth_delta > DEPTH_TRACK_GATE_M:
                # Reliable depth that disagrees strongly should reduce candidate score.
                depth_score -= (2.6 * depth_conf)

        score = rgb_score + depth_score
        if score > best_score:
            best_score = score
            best_mask = m
            best_depth = cand_depth
            best_used_depth = used_depth

    if best_mask is None:
        return None
    return best_mask, best_score, best_depth, best_used_depth


def select_tracking_candidate_relaxed(
    candidates: list[tuple[np.ndarray, float]],
    prev_mask: np.ndarray | None,
    ref_center_xy: tuple[float, float] | None,
    ref_area_px: float | None,
    expected_center_xy: tuple[float, float] | None,
    expected_area_px: float | None,
) -> tuple[np.ndarray, float] | None:
    """
    RGB-only fallback when primary fusion score cannot pick a stable candidate.
    """
    if prev_mask is None or not candidates:
        return None

    prev_area = float(np.count_nonzero(prev_mask))
    if prev_area <= 1.0:
        return None

    best_mask = None
    best_score = -1e9
    for m, conf in candidates:
        iou_prev = mask_iou(m, prev_mask)
        if iou_prev < RELAXED_RECOVERY_MIN_IOU:
            continue
        area = compute_mask_area_px(m)
        area_change = abs(area - prev_area) / prev_area

        area_sim, area_ratio = compute_area_similarity(area, expected_area_px)
        if expected_area_px is not None:
            if (area_ratio < TRACK_AREA_RATIO_HARD_MIN or area_ratio > TRACK_AREA_RATIO_HARD_MAX) and iou_prev < 0.28:
                continue
        ref_area_sim, ref_area_ratio = compute_area_similarity(area, ref_area_px)
        if ref_area_px is not None and ref_area_px > 1.0:
            if (ref_area_ratio < TRACK_REF_AREA_HARD_MIN or ref_area_ratio > TRACK_REF_AREA_HARD_MAX) and iou_prev < 0.55:
                continue

        cand_center = compute_mask_centroid(m)
        center_sim, center_dist = compute_center_similarity(cand_center, expected_center_xy, expected_area_px)
        sigma_c = TRACK_CENTER_SIM_SIGMA_BASE
        if expected_area_px is not None and expected_area_px > 1.0:
            sigma_c += TRACK_CENTER_SIM_SIGMA_GAIN * float(np.sqrt(expected_area_px))
        if expected_center_xy is not None and center_dist > (TRACK_CENTER_HARD_MULT * 1.25 * sigma_c) and iou_prev < 0.25:
            continue
        ref_center_sim, ref_center_dist = compute_center_similarity(cand_center, ref_center_xy, ref_area_px)
        if ref_center_xy is not None and ref_center_dist > (1.10 * TRACK_REF_CENTER_HARD_PX) and iou_prev < 0.55:
            continue

        score = (
            (3.4 * iou_prev)
            + (0.8 * conf)
            + (1.1 * center_sim)
            + (0.9 * area_sim)
            + (0.8 * ref_center_sim)
            + (0.7 * ref_area_sim)
            - (0.4 * min(2.5, area_change))
        )
        if score > best_score:
            best_score = score
            best_mask = m

    if best_mask is None:
        return None
    return best_mask, best_score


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


def get_projector_output_size(fallback_w: int, fallback_h: int) -> tuple[int, int]:
    if hasattr(cv2, "getWindowImageRect"):
        try:
            _x, _y, w, h = cv2.getWindowImageRect(PROJ_WIN)
            if w > 32 and h > 32:
                return int(w), int(h)
        except cv2.error:
            pass
    return fallback_w, fallback_h


def build_projector_dot_grid_points(projector_w: int, projector_h: int) -> np.ndarray:
    margin = max(12, int(round(min(projector_w, projector_h) * PROJ3D_MARGIN_RATIO)))
    xs = np.linspace(margin, projector_w - 1 - margin, PROJ3D_GRID_COLS, dtype=np.float32)
    ys = np.linspace(margin, projector_h - 1 - margin, PROJ3D_GRID_ROWS, dtype=np.float32)
    pts: list[list[float]] = []
    for r, y in enumerate(ys):
        if r % 2 == 0:
            xs_row = xs
        else:
            xs_row = xs[::-1]
        for x in xs_row:
            pts.append([float(x), float(y)])
    return np.array(pts, dtype=np.float32)


def render_projector_dot_frame(
    projector_w: int,
    projector_h: int,
    points: np.ndarray,
    active_idx: int,
) -> np.ndarray:
    img = np.zeros((projector_h, projector_w, 3), dtype=np.uint8)
    for i, p in enumerate(points.astype(np.int32)):
        center = (int(p[0]), int(p[1]))
        if i == active_idx:
            cv2.circle(img, center, PROJ3D_DOT_RADIUS, (255, 255, 255), -1)
            cv2.circle(img, center, max(2, PROJ3D_DOT_RADIUS // 3), (0, 0, 0), -1)
        else:
            cv2.circle(img, center, 2, (45, 45, 45), -1)
    cv2.putText(
        img,
        f"3D Calib Dot {active_idx + 1}/{len(points)}",
        (40, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (200, 200, 200),
        2,
    )
    return img


def detect_projected_dot_center(base_bgr: np.ndarray, lit_bgr: np.ndarray) -> tuple[int | None, int | None, float]:
    diff = np.clip(lit_bgr.astype(np.float32) - base_bgr.astype(np.float32), 0.0, 255.0).astype(np.uint8)
    diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    peak = float(np.max(diff_gray))
    if peak < PROJ3D_DIFF_ABS_THRESH:
        return None, None, peak

    thr = max(PROJ3D_DIFF_ABS_THRESH, PROJ3D_DIFF_REL_THRESH * peak)
    _, bw = cv2.threshold(diff_gray, thr, 255, cv2.THRESH_BINARY)
    bw = cv2.morphologyEx(
        bw,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=1,
    )
    bw = cv2.morphologyEx(
        bw,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        iterations=1,
    )

    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None, peak
    best = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(best))
    if area < PROJ3D_MIN_BLOB_AREA:
        return None, None, peak

    m = cv2.moments(best)
    if m["m00"] <= 1e-5:
        return None, None, peak
    cx = int(round(m["m10"] / m["m00"]))
    cy = int(round(m["m01"] / m["m00"]))
    return cx, cy, peak


def sample_depth_near_pixel(depth_m: np.ndarray, x: int, y: int, radius: int = 3) -> float | None:
    h, w = depth_m.shape[:2]
    x1 = max(0, x - radius)
    x2 = min(w, x + radius + 1)
    y1 = max(0, y - radius)
    y2 = min(h, y + radius + 1)
    patch = depth_m[y1:y2, x1:x2]
    if patch.size <= 0:
        return None
    valid = np.isfinite(patch) & (patch > DEPTH_MIN_M) & (patch < DEPTH_MAX_M)
    if int(np.count_nonzero(valid)) < 6:
        return None
    return float(np.median(patch[valid]))


def run_auto_3d_projector_calibration(
    pipeline: rs.pipeline,
    align: rs.align,
    projector_w: int,
    projector_h: int,
    depth_scale: float,
    camera_intr: CameraIntrinsics,
) -> tuple[np.ndarray | None, str]:
    proj_points = build_projector_dot_grid_points(projector_w, projector_h)
    cam_points_3d: list[list[float]] = []
    proj_points_used: list[list[float]] = []
    timeout_streak = 0

    print("\n3D projector calibration (auto dot-grid):")
    print("  Pastikan permukaan target terlihat kamera + kena projector.")
    print("  Jangan gerakkan kamera/proyektor selama kalibrasi.")
    print("  Q/Esc: cancel  H: fallback ke homography")

    for idx, p in enumerate(proj_points):
        matched = False
        for _attempt in range(PROJ3D_MAX_RETRY_PER_POINT):
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                return None, "cancel"
            if key in (ord("h"), ord("H")):
                return None, "fallback"

            cv2.imshow(PROJ_WIN, np.zeros((projector_h, projector_w, 3), dtype=np.uint8))
            cv2.waitKey(1)

            base_frames: list[np.ndarray] = []
            for _ in range(PROJ3D_SETTLE_FRAMES + PROJ3D_BASELINE_FRAMES):
                frame, _depth = grab_aligned_color_depth(pipeline, align, depth_scale)
                if frame is None:
                    timeout_streak += 1
                    if timeout_streak >= MAX_TIMEOUT_STREAK:
                        print("ERROR: Repeated frame timeouts during 3D calibration.")
                        return None, "fallback"
                    continue
                timeout_streak = 0
                base_frames.append(frame.astype(np.float32))
            if len(base_frames) < PROJ3D_BASELINE_FRAMES:
                continue
            base = np.mean(base_frames[-PROJ3D_BASELINE_FRAMES:], axis=0).astype(np.uint8)

            dot_frame = render_projector_dot_frame(projector_w, projector_h, proj_points, idx)
            cv2.imshow(PROJ_WIN, dot_frame)
            cv2.waitKey(1)

            lit_frames: list[np.ndarray] = []
            depth_last: np.ndarray | None = None
            for _ in range(PROJ3D_SETTLE_FRAMES + PROJ3D_CAPTURE_FRAMES):
                frame, depth_m = grab_aligned_color_depth(pipeline, align, depth_scale)
                if frame is None or depth_m is None:
                    timeout_streak += 1
                    if timeout_streak >= MAX_TIMEOUT_STREAK:
                        print("ERROR: Repeated frame timeouts during 3D calibration.")
                        return None, "fallback"
                    continue
                timeout_streak = 0
                lit_frames.append(frame.astype(np.float32))
                depth_last = depth_m
            if len(lit_frames) < PROJ3D_CAPTURE_FRAMES or depth_last is None:
                continue
            lit = np.mean(lit_frames[-PROJ3D_CAPTURE_FRAMES:], axis=0).astype(np.uint8)

            cx, cy, peak = detect_projected_dot_center(base, lit)
            preview = lit.copy()
            cv2.putText(
                preview,
                f"3D Calib point {idx + 1}/{len(proj_points)}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )
            if cx is None or cy is None:
                cv2.putText(
                    preview,
                    f"Dot not detected (peak={peak:.1f})",
                    (15, 58),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    (0, 255, 255),
                    2,
                )
                cv2.imshow(MAIN_WIN, preview)
                cv2.waitKey(1)
                continue

            z = sample_depth_near_pixel(depth_last, cx, cy, radius=3)
            if z is None:
                cv2.putText(
                    preview,
                    "Depth invalid at detected dot.",
                    (15, 58),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    (0, 255, 255),
                    2,
                )
                cv2.drawMarker(preview, (cx, cy), (0, 255, 255), markerType=cv2.MARKER_CROSS, markerSize=18, thickness=2)
                cv2.imshow(MAIN_WIN, preview)
                cv2.waitKey(1)
                continue

            x3 = ((float(cx) - camera_intr.ppx) / camera_intr.fx) * z
            y3 = ((float(cy) - camera_intr.ppy) / camera_intr.fy) * z
            cam_points_3d.append([x3, y3, float(z)])
            proj_points_used.append([float(p[0]), float(p[1])])
            matched = True

            cv2.drawMarker(preview, (cx, cy), (0, 255, 0), markerType=cv2.MARKER_CROSS, markerSize=18, thickness=2)
            cv2.putText(
                preview,
                f"Captured points: {len(cam_points_3d)}",
                (15, 58),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (0, 255, 0),
                2,
            )
            cv2.imshow(MAIN_WIN, preview)
            cv2.waitKey(1)
            break

        if not matched:
            cv2.imshow(PROJ_WIN, np.zeros((projector_h, projector_w, 3), dtype=np.uint8))
            cv2.waitKey(1)

    if len(cam_points_3d) < PROJ3D_MIN_POINTS:
        print(
            "WARNING: 3D calibration points too few "
            f"({len(cam_points_3d)}/{PROJ3D_MIN_POINTS}). Falling back to homography."
        )
        return None, "fallback"

    cam_arr = np.array(cam_points_3d, dtype=np.float32)
    proj_arr = np.array(proj_points_used, dtype=np.float32)
    proj_matrix, rmse = solve_projection_matrix_cam3d_to_proj(cam_arr, proj_arr)
    if proj_matrix is None:
        print("WARNING: failed to solve 3D projection matrix. Falling back to homography.")
        return None, "fallback"

    print(
        "3D projector calibration done | "
        f"points={len(cam_points_3d)} "
        f"reproj_rmse={rmse:.2f}px"
    )
    return proj_matrix, "ok"


def run_startup_projector_3d_calibration(
    pipeline: rs.pipeline,
    align: rs.align,
    projector_w: int,
    projector_h: int,
    depth_scale: float,
    camera_intr: CameraIntrinsics,
    calib_json_path: Path,
    force_recalibrate: bool,
) -> tuple[np.ndarray | None, str]:
    if not force_recalibrate:
        cached = load_projector_3d_calibration(
            calib_json_path,
            expected_projector_w=projector_w,
            expected_projector_h=projector_h,
        )
        if cached is not None:
            print(f"Loaded cached 3D projector calibration: {calib_json_path.resolve()}")
            return cached, "ok"

    proj_matrix, status = run_auto_3d_projector_calibration(
        pipeline=pipeline,
        align=align,
        projector_w=projector_w,
        projector_h=projector_h,
        depth_scale=depth_scale,
        camera_intr=camera_intr,
    )
    if proj_matrix is not None:
        try:
            save_projector_3d_calibration(
                calib_json_path,
                proj_matrix=proj_matrix,
                camera_intr=camera_intr,
                projector_w=projector_w,
                projector_h=projector_h,
            )
            print(f"Saved 3D projector calibration: {calib_json_path.resolve()}")
        except Exception as e:
            print(f"WARNING: failed to save 3D calibration: {e}")
    return proj_matrix, status


def build_projector_calibration_points(projector_w: int, projector_h: int) -> np.ndarray:
    margin = max(16, int(round(min(projector_w, projector_h) * HOMOGRAPHY_MARGIN_RATIO)))
    xs = np.linspace(margin, projector_w - 1 - margin, HOMOGRAPHY_GRID_COLS, dtype=np.float32)
    ys = np.linspace(margin, projector_h - 1 - margin, HOMOGRAPHY_GRID_ROWS, dtype=np.float32)

    pts: list[list[float]] = []
    # Row-major order: kiri->kanan, atas->bawah.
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
    pipeline: rs.pipeline,
    align: rs.align,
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
        cv2.imshow(PROJ_WIN, checker_img)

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
        if CAMERA_ROTATE_180:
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
        cv2.imshow(MAIN_WIN, preview)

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
    pipeline: rs.pipeline,
    align: rs.align,
    projector_w: int,
    projector_h: int,
) -> np.ndarray | None:
    projector_points = build_projector_calibration_points(projector_w, projector_h)
    calib_state = HomographyCalibState(camera_points=[], target_count=len(projector_points))
    cv2.setMouseCallback(MAIN_WIN, homography_mouse_cb, calib_state)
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
        if CAMERA_ROTATE_180:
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

        cv2.imshow(MAIN_WIN, main_view)
        cv2.imshow(PROJ_WIN, projector_view)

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
    pipeline: rs.pipeline,
    align: rs.align,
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


def mouse_cb(event, x, y, flags, param):
    del param
    global state, pending_auto_select_xy

    sx, sy = map_view_xy_to_source_xy(int(x), int(y))

    if event == cv2.EVENT_LBUTTONDOWN:
        if flags & cv2.EVENT_FLAG_SHIFTKEY:
            # Manual fallback: add polygon point with Shift + click.
            if not state.target_locked:
                pending_auto_select_xy = None
                state.lasso_points.append((sx, sy))
                state.lasso_done = False
        else:
            # Primary UX: one-click auto selection around the clicked object.
            pending_auto_select_xy = (int(sx), int(sy))
            state.lasso_points = []
            state.lasso_done = False
        return

    if state.target_locked:
        return

    elif event == cv2.EVENT_RBUTTONDOWN:
        if state.lasso_points:
            state.lasso_points.pop()



def load_sam2_predictor(device: str) -> Any | None:
    """Load SAM2 image predictor. Returns None if SAM2 is not installed or checkpoint is missing."""
    try:
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
    except ImportError:
        print("SAM2 not installed. Object selection/tracking unavailable.")
        print("  To install: pip install git+https://github.com/facebookresearch/segment-anything-2.git")
        return None
    ckpt = Path(SAM2_CHECKPOINT)
    if not ckpt.exists():
        print(f"SAM2 checkpoint '{SAM2_CHECKPOINT}' not found.")
        print("  Download from: https://github.com/facebookresearch/segment-anything-2/tree/main#model-checkpoints")
        return None
    try:
        import torch
        with torch.inference_mode():
            sam2_model = build_sam2(SAM2_MODEL_CFG, str(ckpt), device=device)
        predictor = SAM2ImagePredictor(sam2_model)
        print(f"SAM2 loaded: {SAM2_CHECKPOINT} on {device}")
        return predictor
    except Exception as e:
        print(f"SAM2 load failed: {e}.")
        return None


def extract_shape_template(mask: np.ndarray) -> np.ndarray | None:
    """Extract the largest contour from a boolean mask as a shape template."""
    mask_u8 = mask.astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def save_training_sample(
    frame_bgr: np.ndarray,
    mask: np.ndarray,
    source: str = "auto",
    out_dir: Path | None = None,
) -> None:
    """Save a (frame, mask) pair to disk for SAM2 fine-tuning.

    source: "auto"     — initial auto-select (model prediction)
            "manual"   — user-drawn lasso correction (ground truth)
    """
    try:
        if out_dir is None:
            out_dir = Path(__file__).resolve().parent / "training_data"
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = int(time.time() * 1000)
        stem = f"{source}_{ts}"
        cv2.imwrite(
            str(out_dir / f"{stem}_frame.jpg"),
            frame_bgr,
            [cv2.IMWRITE_JPEG_QUALITY, 95],
        )
        cv2.imwrite(str(out_dir / f"{stem}_mask.png"), mask.astype(np.uint8) * 255)
        meta = {
            "source": source,
            "timestamp_ms": ts,
            "mask_area_px": int(np.count_nonzero(mask)),
            "frame_shape": list(frame_bgr.shape),
        }
        (out_dir / f"{stem}_meta.json").write_text(json.dumps(meta, indent=2))
    except Exception as e:
        print(f"[training] save failed: {e}")


def track_white_object(
    frame_bgr: np.ndarray,
    white_model: Any,
    prev_mask: np.ndarray,
    shape_template: np.ndarray | None,
    ref_area_px: float,
) -> np.ndarray | None:
    """Track white object by searching only near its previous position.

    Dilates the previous mask into a search window, finds white blobs inside,
    picks the one with most overlap with the previous mask.  Shape matching is
    used as a secondary sanity check.  Hands / background that are spatially
    separate from the object are naturally excluded.
    """
    try:
        white = white_mask_hsv_lab(frame_bgr, white_model)

        # --- search region: dilate prev mask by a margin that scales with object size ---
        margin = int(max(40, np.sqrt(ref_area_px) * 0.6))
        k_big = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin * 2 + 1, margin * 2 + 1))
        search_region = cv2.dilate(prev_mask.astype(np.uint8), k_big).astype(bool)

        # White pixels inside search window only
        white_local = white & search_region
        k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        white_u8 = cv2.morphologyEx(white_local.astype(np.uint8) * 255, cv2.MORPH_CLOSE, k5)

        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(white_u8, connectivity=8)
        if n_labels <= 1:
            return None

        best_lbl = -1
        best_overlap = -1
        for lbl in range(1, n_labels):
            area = float(stats[lbl, cv2.CC_STAT_AREA])
            if area < MIN_MASK_AREA_PX:
                continue
            if area < ref_area_px / 3.0 or area > ref_area_px * 3.0:
                continue
            # Optional shape sanity check (allows rotation)
            if shape_template is not None:
                blob_mask_u8 = (labels == lbl).astype(np.uint8) * 255
                cnts, _ = cv2.findContours(blob_mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if cnts:
                    score = cv2.matchShapes(shape_template, max(cnts, key=cv2.contourArea),
                                            cv2.CONTOURS_MATCH_I2, 0.0)
                    if score > 0.6:      # wildly different shape — skip
                        continue
            overlap = int(np.count_nonzero((labels == lbl) & prev_mask))
            if overlap > best_overlap:
                best_overlap = overlap
                best_lbl = lbl

        if best_lbl < 0:
            return None
        return (labels == best_lbl)
    except Exception as e:
        print(f"Track error: {e}")
        return None


def sam2_segment_click(
    predictor: Any,
    frame_bgr: np.ndarray,
    click_xy: tuple[int, int],
) -> np.ndarray | None:
    """Use SAM2 to segment the object at the click point. Returns bool mask or None."""
    try:
        import torch
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        with torch.inference_mode():
            predictor.set_image(frame_rgb)
            masks, scores, _ = predictor.predict(
                point_coords=np.array([[click_xy[0], click_xy[1]]], dtype=np.float32),
                point_labels=np.array([1], dtype=np.int32),
                multimask_output=True,
            )
        if masks is None or len(masks) == 0:
            return None
        cx, cy = int(click_xy[0]), int(click_xy[1])
        # Pick the smallest mask that covers the click point (most specific object)
        candidates = []
        for m, s in zip(masks, scores):
            m_bool = m.astype(bool)
            area = int(np.count_nonzero(m_bool))
            if area < MIN_MASK_AREA_PX:
                continue
            h, w = m_bool.shape
            if 0 <= cy < h and 0 <= cx < w and m_bool[cy, cx]:
                candidates.append((area, float(s), m_bool))
        if not candidates:
            return None
        candidates.sort(key=lambda t: t[0])  # smallest area first
        m = candidates[0][2]
        # Stabilize initial mask: fill holes, remove scattered noise, keep main region
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        m_u8 = m.astype(np.uint8) * 255
        m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_CLOSE, k, iterations=2)
        m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_OPEN, k, iterations=1)
        m = keep_largest_component(m_u8 > 0)
        if int(np.count_nonzero(m)) < MIN_MASK_AREA_PX:
            return None
        return m
    except Exception as e:
        print(f"SAM2 segment error: {e}")
        return None


def sam2_track_frame(
    predictor: Any,
    frame_bgr: np.ndarray,
    prev_mask: np.ndarray,
    ref_mask: np.ndarray | None = None,
    shape_template: np.ndarray | None = None,
    _skip_set_image: bool = False,
) -> np.ndarray | None:
    """Re-segment object in new frame using SAM2, guided by previous mask.
    Returns the candidate whose shape best matches the initial shape_template."""
    try:
        import torch
        ys, xs = np.where(prev_mask)
        if len(xs) == 0:
            return None
        n = int(SAM2_TRACK_N_POINTS)
        idxs = np.linspace(0, len(xs) - 1, min(n, len(xs)), dtype=int)
        pts = np.stack([xs[idxs], ys[idxs]], axis=1).astype(np.float32)
        labels = np.ones(len(pts), dtype=np.int32)
        with torch.inference_mode():
            if not _skip_set_image:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                predictor.set_image(frame_rgb)
            masks, _scores, _ = predictor.predict(
                point_coords=pts,
                point_labels=labels,
                multimask_output=True,
            )
        if masks is None or len(masks) == 0:
            return None

        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        allowed = None
        if ref_mask is not None:
            allowed = cv2.dilate(ref_mask.astype(np.uint8) * 255, k_dil, iterations=3) > 0

        # Clean up each candidate then pick the one that best continues from prev_mask.
        # Primary score: IOU with prev_mask (tracks rotation frame-by-frame).
        # Shape template used as a soft penalty only — high mismatch slightly lowers
        # the score but cannot override good spatial overlap.
        best_m = None
        best_score = -float("inf")
        for raw in masks:
            m = raw.astype(bool)
            m_u8 = m.astype(np.uint8) * 255
            m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_CLOSE, k, iterations=1)
            m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_OPEN, k, iterations=1)
            m = keep_largest_component(m_u8 > 0)
            # Constrain to allowed region around initial ref mask
            if allowed is not None:
                m_c = m & allowed
                if int(np.count_nonzero(m_c)) >= MIN_MASK_AREA_PX:
                    m = keep_largest_component(m_c)
            if int(np.count_nonzero(m)) < MIN_MASK_AREA_PX:
                continue
            # IOU with prev_mask: primary driver (handles rotation naturally)
            inter = int(np.count_nonzero(m & prev_mask))
            union = int(np.count_nonzero(m | prev_mask))
            iou = inter / max(1, union)
            # Shape penalty: slightly down-score shapes very different from template
            shape_penalty = 0.0
            if shape_template is not None:
                cnts, _ = cv2.findContours(m.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if cnts:
                    shape_penalty = min(
                        cv2.matchShapes(shape_template, max(cnts, key=cv2.contourArea), cv2.CONTOURS_MATCH_I2, 0.0),
                        1.0,
                    )
            score = iou - 0.25 * shape_penalty
            if score > best_score:
                best_score = score
                best_m = m

        return best_m
    except Exception as e:
        print(f"SAM2 track error: {e}")
        return None


class _WebcamPipelineStub:
    """Minimal stub so pipeline.stop() calls are safe in webcam mode."""

    def __init__(self, cap: cv2.VideoCapture) -> None:
        self._cap = cap

    def stop(self) -> None:
        self._cap.release()


def main():
    global state, pending_auto_select_xy, camera_view_crop_for_input_xywh, camera_view_frame_for_input_wh, _lasso_source
    args = parse_args()
    show_main_window = bool(args.main_window) if args.main_window is not None else (not bool(args.web_ui))
    pointer_gesture_enabled = bool(args.pointer_gesture)
    camera_view_crop_for_input_xywh = None
    camera_view_frame_for_input_wh = None

    device = "cuda:0"

    webcam_cap: cv2.VideoCapture | None = None
    if args.webcam:
        _cap = cv2.VideoCapture(int(args.webcam_index))
        _cap.set(cv2.CAP_PROP_FRAME_WIDTH, COLOR_W)
        _cap.set(cv2.CAP_PROP_FRAME_HEIGHT, COLOR_H)
        if not _cap.isOpened():
            raise RuntimeError(f"Cannot open webcam index {args.webcam_index}")
        webcam_cap = _cap
        pipeline: rs.pipeline | _WebcamPipelineStub = _WebcamPipelineStub(webcam_cap)
        depth_scale = 1.0
        align = None
        camera_intr = CameraIntrinsics(
            fx=float(COLOR_W),
            fy=float(COLOR_W),
            ppx=float(COLOR_W) / 2.0,
            ppy=float(COLOR_H) / 2.0,
        )
        print(f"Webcam mode: using device index {args.webcam_index} (no depth data).")
    else:
        pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.color, COLOR_W, COLOR_H, rs.format.bgr8, FPS)
        config.enable_stream(rs.stream.depth, COLOR_W, COLOR_H, rs.format.z16, FPS)
        _profile, depth_scale, align, camera_intr = start_realsense_pipeline(pipeline, config)
    calib3d_path = Path(args.calib3d_json)
    homography_path = Path(args.homography_json)

    main_window_created = False

    def ensure_main_window() -> None:
        nonlocal main_window_created
        if main_window_created:
            return
        cv2.namedWindow(MAIN_WIN, cv2.WINDOW_AUTOSIZE)
        main_window_created = True

    cv2.namedWindow(PROJ_WIN, cv2.WINDOW_NORMAL)
    cv2.moveWindow(PROJ_WIN, int(args.projector_x), int(args.projector_y))
    cv2.setWindowProperty(PROJ_WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    # Let OpenCV finalize fullscreen sizing, then resolve projector render size.
    cv2.imshow(PROJ_WIN, np.zeros((COLOR_H, COLOR_W, 3), dtype=np.uint8))
    cv2.waitKey(1)
    projector_w, projector_h = get_projector_output_size(COLOR_W, COLOR_H)

    projection_cam3d_to_proj: np.ndarray | None = None
    homography_cam_to_proj: np.ndarray | None = None

    if args.webcam and (args.recalibrate_3d or args.calibrate_only):
        print("WARNING: Calibration flags are ignored in webcam mode (no RealSense).")
        args.recalibrate_3d = False
        args.calibrate_only = False

    if args.recalibrate_3d or args.calibrate_only:
        ensure_main_window()
        projection_cam3d_to_proj, calib3d_status = run_startup_projector_3d_calibration(
            pipeline=pipeline,
            align=align,
            projector_w=projector_w,
            projector_h=projector_h,
            depth_scale=depth_scale,
            camera_intr=camera_intr,
            calib_json_path=calib3d_path,
            force_recalibrate=True,
        )
        if projection_cam3d_to_proj is None:
            if calib3d_status == "cancel":
                pipeline.stop()
                cv2.destroyAllWindows()
                return
            ensure_main_window()
            homography_cam_to_proj = run_startup_homography_calibration(
                pipeline=pipeline,
                align=align,
                projector_w=projector_w,
                projector_h=projector_h,
            )
            if homography_cam_to_proj is None:
                pipeline.stop()
                cv2.destroyAllWindows()
                return
            try:
                save_homography_calibration(
                    homography_path,
                    homography_cam_to_proj=homography_cam_to_proj,
                    projector_w=projector_w,
                    projector_h=projector_h,
                )
                print(f"Saved homography calibration: {homography_path.resolve()}")
            except Exception as e:
                print(f"WARNING: failed to save homography calibration: {e}")
    else:
        projection_cam3d_to_proj = load_projector_3d_calibration(
            calib3d_path,
            expected_projector_w=projector_w,
            expected_projector_h=projector_h,
        )
        if projection_cam3d_to_proj is not None:
            print(f"Loaded cached 3D projector calibration: {calib3d_path.resolve()}")
        else:
            homography_cam_to_proj = load_homography_calibration(
                homography_path,
                expected_projector_w=projector_w,
                expected_projector_h=projector_h,
            )
            if homography_cam_to_proj is not None:
                print(f"Loaded cached homography calibration: {homography_path.resolve()}")
            elif args.webcam:
                scale_x = float(projector_w) / float(COLOR_W)
                scale_y = float(projector_h) / float(COLOR_H)
                homography_cam_to_proj = np.array(
                    [[scale_x, 0.0, 0.0], [0.0, scale_y, 0.0], [0.0, 0.0, 1.0]],
                    dtype=np.float64,
                )
                print("Webcam mode: no calibration file found — using identity homography.")
            elif args.startup_calibrate_if_missing:
                ensure_main_window()
                projection_cam3d_to_proj, calib3d_status = run_startup_projector_3d_calibration(
                    pipeline=pipeline,
                    align=align,
                    projector_w=projector_w,
                    projector_h=projector_h,
                    depth_scale=depth_scale,
                    camera_intr=camera_intr,
                    calib_json_path=calib3d_path,
                    force_recalibrate=False,
                )
                if projection_cam3d_to_proj is None:
                    if calib3d_status == "cancel":
                        pipeline.stop()
                        cv2.destroyAllWindows()
                        return
                    ensure_main_window()
                    homography_cam_to_proj = run_startup_homography_calibration(
                        pipeline=pipeline,
                        align=align,
                        projector_w=projector_w,
                        projector_h=projector_h,
                    )
                    if homography_cam_to_proj is None:
                        pipeline.stop()
                        cv2.destroyAllWindows()
                        return
                    try:
                        save_homography_calibration(
                            homography_path,
                            homography_cam_to_proj=homography_cam_to_proj,
                            projector_w=projector_w,
                            projector_h=projector_h,
                        )
                        print(f"Saved homography calibration: {homography_path.resolve()}")
                    except Exception as e:
                        print(f"WARNING: failed to save homography calibration: {e}")
            else:
                print("ERROR: Calibration file not found.")
                print(f"  3D JSON       : {calib3d_path.resolve()}")
                print(f"  Homography    : {homography_path.resolve()}")
                print("Run calibration first: python calibration.py")
                pipeline.stop()
                cv2.destroyAllWindows()
                return

    if args.calibrate_only:
        if projection_cam3d_to_proj is not None:
            print("Calibration finished: 3D projector calibration is ready.")
        elif homography_cam_to_proj is not None:
            print("Calibration finished: homography fallback calibration is ready.")
        else:
            print("Calibration ended without usable result.")
        pipeline.stop()
        cv2.destroyAllWindows()
        return

    if show_main_window:
        ensure_main_window()
    elif main_window_created:
        try:
            cv2.destroyWindow(MAIN_WIN)
        except Exception:
            pass
        main_window_created = False

    try:
        import torch
    except Exception as e:
        print("ERROR: torch not found. Install PyTorch with CUDA support.")
        raise e

    if not torch.cuda.is_available():
        pipeline.stop()
        cv2.destroyAllWindows()
        raise RuntimeError(
            "GPU-only mode enabled, but CUDA is not available. "
            "Install CUDA-enabled PyTorch and use an NVIDIA GPU."
        )
    torch.backends.cudnn.benchmark = True

    sam2_predictor = load_sam2_predictor(device)


    if projection_cam3d_to_proj is None and homography_cam_to_proj is None:
        # Should never happen because we validated calibration above.
        print("ERROR: No valid projector calibration available.")
        pipeline.stop()
        cv2.destroyAllWindows()
        return

    coverage_homography_cam_to_proj = homography_cam_to_proj
    if coverage_homography_cam_to_proj is None:
        cached_h = load_homography_calibration(
            homography_path,
            expected_projector_w=projector_w,
            expected_projector_h=projector_h,
        )
        if cached_h is not None:
            coverage_homography_cam_to_proj = cached_h
            print(f"Loaded cached homography for camera feed coverage mask: {homography_path.resolve()}")

    if show_main_window and main_window_created:
        cv2.setMouseCallback(MAIN_WIN, mouse_cb)
    dashboard: DashboardServer | None = None
    if bool(args.web_ui):
        try:
            dashboard = DashboardServer(host=str(args.web_host), port=int(args.web_port))
            dashboard.start()
            print(f"Web dashboard: {dashboard.url()}")
            print("  - Click feed camera di browser untuk auto-select target")
            print("  - Control panel web sinkron dengan shortcut keyboard")
            if bool(args.web_open_browser):
                try:
                    webbrowser.open(dashboard.url(), new=2)
                except Exception as browser_error:
                    print(f"WARNING: gagal auto-open browser: {browser_error}")
        except Exception as e:
            dashboard = None
            print(f"WARNING: web dashboard tidak bisa start: {e}")

    print("\nControls:")
    if show_main_window and main_window_created:
        print("  Left click  : auto-select/re-select white object near cursor")
        print("  Shift+Left  : add manual polygon point")
        print("  Right click : undo last manual point")
        print("  ENTER       : finish manual lasso (needs >=3 points)")
    else:
        print("  Web click   : click camera feed in dashboard to auto-select target")
        print("  Shift+Web click: manual lasso (ENTER/Double-click to finish)")
    print("  D           : toggle RGB/Depth view")
    print("  K           : toggle corner/surface 3D overlay")
    print("  G           : reset/re-arm combined tracker")
    print("  F           : toggle projection feedback")
    print("  X           : reset projection feedback offset")
    print("  P           : regenerate texture pakai prompt saat ini (set dari web)")
    print("  R           : reset lasso / target")
    print("  Q / ESC     : quit")
    print(f"\nInference device: {device} | segmentation=SAM2\n")
    print("Depth mode: ON (aligned to RGB). Distance is shown top-left and updates dynamically.\n")
    print(f"Texture mode: {args.texture_mode.upper()} (set prompt dari web dashboard)\n")
    if str(args.texture_mode).strip().lower() == "stream":
        print("Texture look: prompt-faithful mode.\n")
        print(
            "Texture generator: Diffusers-first "
            f"(model={args.texture_model_id}, steps={int(args.texture_steps)}, guidance={float(args.texture_guidance):.2f})\n"
        )
    elif str(args.texture_mode).strip().lower() == "krea":
        krea_url_val = str(getattr(args, "krea_url", "") or "").strip()
        if krea_url_val:
            print(f"Krea AI server: {krea_url_val}\n")
        else:
            print("WARNING: --krea-url not set. Provide the RunPod WebSocket URL via --krea-url.\n")
    else:
        print(
            "Texture generator: Diffusers-first "
            f"(model={args.texture_model_id}, steps={int(args.texture_steps)}, guidance={float(args.texture_guidance):.2f})\n"
        )
    print(f"Projector window: fullscreen at x={args.projector_x}, y={args.projector_y}")
    if show_main_window and main_window_created:
        print("Main window: ON (OpenCV camera preview).")
    else:
        print("Main window: OFF (web dashboard only).")
    if projection_cam3d_to_proj is not None:
        print(f"Projection mode: 3D reprojection enabled ({projector_w}x{projector_h} projector space).\n")
    else:
        print(f"Projection mode: homography fallback ({projector_w}x{projector_h} projector space).\n")
    print("Tracking pipeline: COMBINED (with ID bias). Press G to reset/re-arm combined mode.\n")
    projector_shape = (projector_h, projector_w, 3)
    texture_mode = str(args.texture_mode).strip().lower()
    texture_prompt = str(args.texture_prompt or "").strip()
    texture_generator: StreamDiffusionTextureGenerator | None = None
    projector_texture_bgr: np.ndarray | None = None
    texture_last_prompt_used: str = ""
    projection_layers: list[ProjectionLayer] = []
    next_projection_layer_id = 0
    active_projection_layer_id: int | None = None
    pending_layer_rebind_id: int | None = None
    pending_texture_request: dict[str, Any] | None = None
    texture_job: dict[str, Any] | None = None
    texture_generation_epoch = 0
    projector_generating_layer_id: int | None = None
    projector_generating_started_ts = 0.0
    manual_lasso_active = False
    pending_recalibration = False
    pending_self_calibration = False
    camera_coverage_mask: np.ndarray | None = None
    camera_coverage_source = "none"
    camera_view_crop_rect_xywh: tuple[int, int, int, int] | None = None
    hover_projection_layer_id: int | None = None
    pointer_projection_layer_id: int | None = None
    pointer_xy_smooth: tuple[float, float] | None = None
    pointer_miss_streak = 0
    pointer_index_only_active = False
    pointer_index_only_streak = 0
    pointer_hover_hold_layer_id: int | None = None
    pointer_hover_hold_frames = 0
    pointer_auto_select_last_ts = -1e9
    pointer_log_prev_detected = False
    pointer_log_prev_index_only = False
    pointer_log_last_ts = -1e9
    pointer_active_selected_by_finger = False
    mp_hands_detector: Any | None = None
    mp_hands_module: Any | None = None
    pointer_mediapipe_warned = False

    if pointer_gesture_enabled:
        mp_module = load_mediapipe(verbose=True)
        if mp_module is not None:
            try:
                mp_hands_module = mp_module.solutions.hands
                mp_hands_detector = mp_hands_module.Hands(
                    static_image_mode=False,
                    max_num_hands=int(max(1, POINTER_MEDIAPIPE_MAX_HANDS)),
                    model_complexity=0,
                    min_detection_confidence=float(POINTER_MEDIAPIPE_DET_CONF),
                    min_tracking_confidence=float(POINTER_MEDIAPIPE_TRACK_CONF),
                )
                print("Pointer mode: MediaPipe Hands (index fingertip).")
            except Exception as e:
                mp_hands_detector = None
                mp_hands_module = None
                print(f"WARNING: MediaPipe init failed, fallback pointer detector aktif: {e}")
    else:
        print("Pointer mode: gesture pointer disabled by flag.")

    try:
        show_depth_view = False
        show_geometry_overlay = False
        layer_states: dict[int, State] = {}  # layer_id -> per-layer tracking State
        auto_select_status_text: str | None = None
        auto_select_status_left = 0
        geom_last_update_frame = -999999
        geom_corners: list[tuple[int, int]] = []
        geom_surfaces: list[tuple[tuple[int, int], tuple[float, float, float], int]] = []
        feedback_enabled = bool(PROJ_FB_ENABLED)
        texture_status_text: str | None = None
        texture_status_left = 0
        loop_last_ts = time.perf_counter()
        loop_fps_ema = 0.0
        pending_sam2_lock_mask: np.ndarray | None = None
        prev_frame: np.ndarray | None = None

        while True:
            prev_frame = locals().get("frame", None)  # save before overwriting
            if webcam_cap is not None:
                ret, _wframe = webcam_cap.read()
                if not ret or _wframe is None:
                    frame, depth_m = None, None
                else:
                    _wframe = cv2.flip(_wframe, 0)
                    if CAMERA_ROTATE_180:
                        _wframe = cv2.flip(_wframe, -1)
                    frame = _wframe
                    depth_m = np.zeros((_wframe.shape[0], _wframe.shape[1]), dtype=np.float32)
            else:
                try:
                    frame, depth_m = grab_aligned_color_depth(
                        pipeline,
                        align,
                        depth_scale,
                    )
                except RuntimeError as e:
                    print(f"WARNING: RealSense frame error: {e}")
                    frame, depth_m = None, None

            if frame is None or depth_m is None:
                time.sleep(TIMEOUT_SLEEP_SEC)
                continue

            frame_h, frame_w = frame.shape[:2]
            if CAMERA_COVERAGE_MASK_ENABLED:
                needs_rebuild = (
                    camera_coverage_mask is None
                    or camera_coverage_mask.shape[0] != frame_h
                    or camera_coverage_mask.shape[1] != frame_w
                )
                if needs_rebuild:
                    camera_coverage_mask, camera_coverage_source = build_camera_projector_coverage_mask(
                        frame_w=frame_w,
                        frame_h=frame_h,
                        projector_w=projector_w,
                        projector_h=projector_h,
                        camera_intr=camera_intr,
                        projection_cam3d_to_proj=projection_cam3d_to_proj,
                        homography_cam_to_proj=coverage_homography_cam_to_proj,
                    )
                    if camera_coverage_mask is None:
                        print("WARNING: camera coverage mask unavailable; showing full frame.")
                        camera_view_crop_rect_xywh = (0, 0, frame_w, frame_h)
                    else:
                        cov = float(np.count_nonzero(camera_coverage_mask)) / float(max(1, frame_h * frame_w))
                        crop_rect = compute_camera_view_crop_rect(
                            camera_coverage_mask,
                            frame_w=frame_w,
                            frame_h=frame_h,
                            target_aspect=float(frame_w) / float(max(1, frame_h)),
                        )
                        if crop_rect is None:
                            camera_view_crop_rect_xywh = (0, 0, frame_w, frame_h)
                        else:
                            camera_view_crop_rect_xywh = crop_rect
                        x, y, w, h = camera_view_crop_rect_xywh
                        area_ratio = float((w * h) / float(max(1, frame_w * frame_h)))
                        print(
                            "Camera feed cropped rectangle ready "
                            f"(coverage={100.0 * cov:.1f}%, rect={100.0 * area_ratio:.1f}%, source={camera_coverage_source})."
                        )
            else:
                camera_view_crop_rect_xywh = (0, 0, frame_w, frame_h)

            if camera_view_crop_rect_xywh is None:
                camera_view_crop_rect_xywh = (0, 0, frame_w, frame_h)
            camera_view_crop_for_input_xywh = camera_view_crop_rect_xywh
            camera_view_frame_for_input_wh = (frame_w, frame_h)

            # Resolve state for the active layer (creates fresh state if first time)
            _cur_lid = active_projection_layer_id if active_projection_layer_id is not None else -1
            state = layer_states.setdefault(_cur_lid, make_new_state())

            focus_depth_m = state.curr_depth_m if state.curr_depth_m is not None else state.ref_depth_m

            if show_depth_view:
                display = make_depth_arctic_view(depth_m, focus_depth_m=focus_depth_m)
            else:
                display = frame.copy()
            was_target_locked = state.target_locked

            if pending_auto_select_xy is not None:
                if state.target_locked:
                    keep_off = state.proj_offset_xy
                    state = layer_states[_cur_lid] = make_new_state()
                    state.proj_offset_xy = keep_off
                    geom_corners = []
                    geom_surfaces = []
                    geom_last_update_frame = -999999
                    auto_select_status_text = "Re-selecting target..."
                    auto_select_status_left = max(10, AUTO_SELECT_STATUS_FRAMES // 2)
                click_xy = pending_auto_select_xy
                pending_auto_select_xy = None
                auto_mask = None
                pending_sam2_lock_mask = None
                # Priority 1: color similarity — any color, fast
                auto_mask = build_color_similarity_mask_from_click(frame, depth_m, click_xy)
                # Priority 2: SAM2 — neural net fallback
                if auto_mask is None and sam2_predictor is not None:
                    auto_mask = sam2_segment_click(sam2_predictor, frame, click_xy)
                    if auto_mask is not None:
                        pending_sam2_lock_mask = auto_mask
                # Priority 3: white-blob last resort
                if auto_mask is None:
                    auto_mask = build_auto_lasso_mask_from_click(frame, depth_m, click_xy)
                if auto_mask is None:
                    state.lasso_done = False
                    state.lasso_points = []
                    pending_layer_rebind_id = None
                    auto_select_status_text = "Auto-select failed. Try clicking directly on the object."
                    auto_select_status_left = AUTO_SELECT_STATUS_FRAMES
                else:
                    save_training_sample(prev_frame if prev_frame is not None else frame, auto_mask, source="auto")
                    auto_pts = mask_to_lasso_points(auto_mask)
                    if len(auto_pts) < 3:
                        state.lasso_done = False
                        state.lasso_points = []
                        pending_layer_rebind_id = None
                        auto_select_status_text = "Auto-select contour invalid. Try another click."
                        auto_select_status_left = AUTO_SELECT_STATUS_FRAMES
                    else:
                        state.lasso_points = auto_pts
                        state.lasso_done = True
                        auto_select_status_text = "Auto-select OK. Locking target..."
                        auto_select_status_left = max(12, AUTO_SELECT_STATUS_FRAMES // 2)

            if not state.target_locked:
                display = draw_lasso_preview(display, state.lasso_points)
                if auto_select_status_text and auto_select_status_left > 0:
                    cv2.putText(
                        display,
                        auto_select_status_text,
                        (18, 42),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.62,
                        (0, 255, 255),
                        2,
                    )
                    auto_select_status_left -= 1
                    if auto_select_status_left <= 0:
                        auto_select_status_text = None

            candidates: list[tuple[np.ndarray, float]] = []
            tracked_candidates: list[tuple[np.ndarray, float, int]] = []
            human_exclusion_mask: np.ndarray | None = None
            projector_mask: np.ndarray | None = None
            tracking_mode_text: str | None = None
            state.frame_idx += 1

            # Lock target from first lasso + detected instances
            if not state.target_locked and state.lasso_done:
                # SAM2 direct lock — skip YOLO candidate matching entirely
                if pending_sam2_lock_mask is not None:
                    _sm = pending_sam2_lock_mask
                    pending_sam2_lock_mask = None
                    _init_depth = compute_mask_median_depth(depth_m, _sm)
                    _white_model = estimate_white_model(frame, _sm)
                    _white = white_mask_hsv_lab(frame, _white_model)
                    _init_white = float(np.mean(_white[_sm])) if np.any(_sm) else 0.0
                    state.target_locked = True
                    state.prev_mask = _sm
                    state.track_prob = build_track_prob_from_mask(_sm)
                    state.prev_centroid_xy = None
                    state.velocity_xy = None
                    update_motion_from_mask(state, _sm)
                    state.ref_center_xy = compute_mask_centroid(_sm)
                    _init_area = compute_mask_area_px(_sm)
                    state.ref_area_px = _init_area
                    state.area_ema_px = _init_area
                    projector_mask = _sm
                    state.white_model = _white_model
                    state.ref_white_ratio = _init_white
                    state.ref_depth_m = _init_depth
                    state.curr_depth_m = _init_depth
                    state.lost_frames = 0
                    state.shape_template = extract_shape_template(_sm)
                    state.ref_mask = _sm.copy()
                    update_appearance_gallery(state.appearance_gallery, frame, _sm)
                    state.yolo_track_id = assign_track_id_from_mask(_sm, tracked_candidates)
                    print(f"Target locked via SAM2 | area={_init_area}px depth={'n/a' if _init_depth is None else f'{_init_depth:.2f}m'}")

                lasso_mask = make_polygon_mask(frame_h, frame_w, state.lasso_points)
                if HUMAN_EXCLUDE_ENABLED and human_exclusion_mask is not None and np.any(human_exclusion_mask):
                    lasso_without_human = lasso_mask & (~human_exclusion_mask)
                    if np.any(lasso_without_human):
                        lasso_without_human = keep_largest_component(lasso_without_human)
                    if int(np.count_nonzero(lasso_without_human)) >= max(60, MIN_MASK_AREA_PX // 2):
                        lasso_mask = lasso_without_human
                        state.lasso_points = mask_to_lasso_points(lasso_mask)
                    else:
                        lasso_mask = np.zeros_like(lasso_mask, dtype=bool)
                        state.lasso_done = False
                        state.lasso_points = []
                        auto_select_status_text = "Human body ignored. Klik object non-manusia."
                        auto_select_status_left = AUTO_SELECT_STATUS_FRAMES
                if int(lasso_mask.sum()) < MIN_MASK_AREA_PX:
                    cv2.putText(
                        display,
                        "Lasso too small. Draw a larger region.",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 255),
                        2,
                    )
                else:
                    lasso_depth_m = compute_mask_median_depth(depth_m, lasso_mask)
                    if lasso_depth_m is not None:
                        cv2.putText(
                            display,
                            f"Lasso depth: {lasso_depth_m:.2f} m",
                            (15, 25),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.65,
                            (255, 255, 255),
                            2,
                        )
                    white_model = estimate_white_model(frame, lasso_mask)
                    white = white_mask_hsv_lab(frame, white_model)
                    init = select_init_candidate(
                        candidates,
                        lasso_mask,
                        white,
                        depth_m=depth_m,
                        lasso_depth_m=lasso_depth_m,
                    )
                    if init is None:
                        fallback_mask = build_fallback_init_mask(
                            lasso_mask=lasso_mask,
                            white_mask=white,
                            depth_m=depth_m,
                            lasso_depth_m=lasso_depth_m,
                        )
                        fallback_mask = _exclude_human_from_mask(fallback_mask, human_exclusion_mask) if fallback_mask is not None else None
                        if fallback_mask is None:
                            cv2.putText(
                                display,
                                "No matching object near lasso. Relasso and try again.",
                                (20, 40),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.65,
                                (0, 255, 255),
                                2,
                            )
                            cv2.putText(
                                display,
                                f"Detections: {len(candidates)} | Tip: click closer to white model",
                                (20, 68),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.55,
                                (0, 255, 255),
                                2,
                            )
                        else:
                            init_white_ratio = float(np.mean(white[fallback_mask])) if np.any(fallback_mask) else 0.0
                            init_depth_m = compute_mask_median_depth(depth_m, fallback_mask)
                            state.target_locked = True
                            state.prev_mask = fallback_mask
                            state.track_prob = build_track_prob_from_mask(fallback_mask)
                            state.prev_centroid_xy = None
                            state.velocity_xy = None
                            update_motion_from_mask(state, fallback_mask)
                            state.ref_center_xy = compute_mask_centroid(fallback_mask)
                            init_area_px = compute_mask_area_px(fallback_mask)
                            state.ref_area_px = init_area_px
                            state.area_ema_px = init_area_px
                            projector_mask = fallback_mask
                            state.white_model = white_model
                            state.ref_white_ratio = init_white_ratio
                            state.ref_depth_m = init_depth_m
                            state.curr_depth_m = init_depth_m
                            state.lost_frames = 0
                            state.shape_template = extract_shape_template(fallback_mask)
                            state.ref_mask = fallback_mask.copy()
                            state.yolo_track_id = assign_track_id_from_mask(fallback_mask, tracked_candidates)
                            print(
                                "Target locked via lasso fallback | "
                                f"white_ref={init_white_ratio:.2f} "
                                f"depth={'n/a' if init_depth_m is None else f'{init_depth_m:.2f}m'}"
                            )
                    else:
                        mask, _conf, init_white_ratio, init_depth_m = init
                        if init_depth_m is None:
                            init_depth_m = compute_mask_median_depth(depth_m, mask)
                        state.target_locked = True
                        state.prev_mask = mask
                        state.track_prob = build_track_prob_from_mask(mask)
                        state.prev_centroid_xy = None
                        state.velocity_xy = None
                        update_motion_from_mask(state, mask)
                        state.ref_center_xy = compute_mask_centroid(mask)
                        init_area_px = compute_mask_area_px(mask)
                        state.ref_area_px = init_area_px
                        state.area_ema_px = init_area_px
                        projector_mask = mask
                        state.white_model = white_model
                        state.ref_white_ratio = init_white_ratio
                        state.ref_depth_m = init_depth_m
                        state.curr_depth_m = init_depth_m
                        state.lost_frames = 0
                        state.shape_template = extract_shape_template(mask)
                        state.ref_mask = mask.copy()
                        update_appearance_gallery(state.appearance_gallery, frame, mask)
                        state.yolo_track_id = assign_track_id_from_mask(mask, tracked_candidates)
                        depth_info = "depth=n/a"
                        if init_depth_m is not None:
                            depth_info = f"depth={init_depth_m:.2f}m"
                        print(
                            "Target locked | "
                            f"white_ref={init_white_ratio:.2f} "
                            f"{depth_info} "
                            f"(S<={white_model.s_max:.0f}, V>={white_model.v_min:.0f}, L>={white_model.l_min:.0f})"
                        )

            if state.target_locked:
                # SAM2 per-frame tracking: re-segment using prev mask points as prompt
                if sam2_predictor is not None and state.prev_mask is not None:
                    shape_mask = sam2_track_frame(sam2_predictor, frame, state.prev_mask, ref_mask=state.ref_mask, shape_template=state.shape_template)
                    if shape_mask is not None:
                        _valid = True
                        _new_area = compute_mask_area_px(shape_mask)
                        _ref_area = state.ref_area_px or _new_area
                        _ema_area = state.area_ema_px or _ref_area

                        # --- IOU with previous mask (computed first; used to bypass hard limits) ---
                        _iou = 0.0
                        if state.prev_mask is not None:
                            _inter = int(np.count_nonzero(shape_mask & state.prev_mask))
                            _union = int(np.count_nonzero(shape_mask | state.prev_mask))
                            _iou = _inter / max(1, _union)

                        # Per-frame area rate limit — hard cap, NOT bypassable by IOU.
                        # Prevents mask from rapidly expanding or shrinking between frames.
                        # At 30fps, ±30% per frame still allows doubling in ~3 seconds.
                        _area_ratio_ema = _new_area / max(1.0, _ema_area)
                        if _area_ratio_ema < 0.70 or _area_ratio_ema > 1.30:
                            _valid = False

                        # Hard lifetime area limits vs initial ref — bypassable with high IOU
                        if _valid:
                            _area_ratio_ref = _new_area / max(1.0, _ref_area)
                            if (_area_ratio_ref < 0.35 or _area_ratio_ref > 3.0) and _iou < 0.45:
                                _valid = False

                        # Center drift check — bypassable with high IOU
                        if _valid and state.ref_center_xy is not None:
                            _new_center = compute_mask_centroid(shape_mask)
                            if _new_center is not None:
                                _sigma_c = 55.0 + 0.38 * float(np.sqrt(max(1.0, _ema_area)))
                                _cx_dist = float(np.hypot(
                                    _new_center[0] - state.ref_center_xy[0],
                                    _new_center[1] - state.ref_center_xy[1],
                                ))
                                if _cx_dist > (3.4 * _sigma_c) and _iou < 0.20:
                                    _valid = False

                        # Absolute IOU floor — no bypass possible
                        if _valid and _iou < 0.03:
                            _valid = False

                        if not _valid:
                            state.lost_frames += 1
                            projector_mask = state.prev_mask
                        else:
                            state.prev_mask = shape_mask
                            projector_mask = shape_mask
                            update_motion_from_mask(state, shape_mask)
                            cand_tid = assign_track_id_from_mask(shape_mask, tracked_candidates)
                            if cand_tid is not None:
                                state.yolo_track_id = cand_tid
                            curr_area_px = compute_mask_area_px(shape_mask)
                            if state.area_ema_px is None:
                                state.area_ema_px = curr_area_px
                            else:
                                state.area_ema_px = float(
                                    (1.0 - TRACK_AREA_EMA_ALPHA) * state.area_ema_px
                                    + TRACK_AREA_EMA_ALPHA * curr_area_px
                                )
                            if state.ref_area_px is None:
                                state.ref_area_px = state.area_ema_px
                            if state.ref_center_xy is None:
                                state.ref_center_xy = compute_mask_centroid(shape_mask)
                            # Slowly adapt shape template to current orientation
                            # so rotation is handled gracefully over time.
                            if state.frame_idx % 10 == 0:
                                _new_tmpl = extract_shape_template(shape_mask)
                                if _new_tmpl is not None:
                                    state.shape_template = _new_tmpl
                            state.lost_frames = 0
                            if state.frame_idx % GALLERY_UPDATE_EVERY_N == 0:
                                update_appearance_gallery(state.appearance_gallery, frame, shape_mask)
                            shape_depth = compute_mask_median_depth(depth_m, shape_mask)
                            if shape_depth is not None:
                                if state.curr_depth_m is None:
                                    state.curr_depth_m = shape_depth
                                else:
                                    state.curr_depth_m = float(
                                        (1.0 - DEPTH_EMA_ALPHA) * state.curr_depth_m + DEPTH_EMA_ALPHA * shape_depth
                                    )
                                if state.ref_depth_m is None:
                                    state.ref_depth_m = state.curr_depth_m

                if state.white_model is None:
                    state.white_model = WhiteModel(
                        s_max=float(WHITE_HSV_S_MAX),
                        v_min=float(WHITE_HSV_V_MIN),
                        l_min=float(WHITE_LAB_L_MIN),
                        ab_dev_max=float(WHITE_LAB_AB_DEV_MAX),
                    )

                white = white_mask_hsv_lab(frame, state.white_model)

                picked = None
                if candidates and sam2_predictor is None:
                    depth_target_m = state.curr_depth_m if state.curr_depth_m is not None else state.ref_depth_m
                    if state.lost_frames > 0:
                        expected_center_xy = get_static_expected_center_xy(state)
                    else:
                        expected_center_xy = predict_expected_center_xy(state)
                    expected_area_px = state.area_ema_px if state.area_ema_px is not None else state.ref_area_px
                    picked = select_tracking_candidate(
                        candidates,
                        prev_mask=state.prev_mask,
                        white_mask=white,
                        ref_white_ratio=state.ref_white_ratio,
                        ref_center_xy=state.ref_center_xy,
                        ref_area_px=state.ref_area_px,
                        depth_m=depth_m,
                        depth_target_m=depth_target_m,
                        expected_center_xy=expected_center_xy,
                        expected_area_px=expected_area_px,
                        frame_bgr=frame,
                        appearance_gallery=state.appearance_gallery,
                    )
                    if picked is None:
                        relaxed = select_tracking_candidate_relaxed(
                            candidates,
                            state.prev_mask,
                            state.ref_center_xy,
                            state.ref_area_px,
                            expected_center_xy=expected_center_xy,
                            expected_area_px=expected_area_px,
                        )
                        if relaxed is not None:
                            r_mask, r_score = relaxed
                            r_depth_m, _r_depth_conf = compute_mask_depth_stats(depth_m, r_mask)
                            picked = (r_mask, r_score, r_depth_m, False)
                            tracking_mode_text = "Tracking mode: RGB recovery"

                if picked is not None:
                    mask, _score, cand_depth_m, used_depth = picked
                    state.prev_mask = mask
                    state.track_prob = update_track_prob_on_hit(state.track_prob, mask)
                    update_motion_from_mask(state, mask)
                    cand_tid = assign_track_id_from_mask(mask, tracked_candidates)
                    if cand_tid is not None:
                        state.yolo_track_id = cand_tid
                    projector_mask = mask
                    curr_area_px = compute_mask_area_px(mask)
                    if state.area_ema_px is None:
                        state.area_ema_px = curr_area_px
                    else:
                        a_area = TRACK_AREA_EMA_ALPHA
                        state.area_ema_px = float((1.0 - a_area) * state.area_ema_px + a_area * curr_area_px)
                    if state.ref_area_px is None:
                        state.ref_area_px = state.area_ema_px
                    if state.ref_center_xy is None:
                        state.ref_center_xy = compute_mask_centroid(mask)
                    state.lost_frames = 0
                    if state.frame_idx % GALLERY_UPDATE_EVERY_N == 0:
                        update_appearance_gallery(state.appearance_gallery, frame, mask)

                    if cand_depth_m is None:
                        cand_depth_m = compute_mask_median_depth(depth_m, mask)
                    if cand_depth_m is not None:
                        if state.curr_depth_m is None:
                            state.curr_depth_m = cand_depth_m
                        else:
                            a = DEPTH_EMA_ALPHA
                            state.curr_depth_m = float((1.0 - a) * state.curr_depth_m + a * cand_depth_m)
                        if state.ref_depth_m is None:
                            state.ref_depth_m = state.curr_depth_m

                    if tracking_mode_text is None:
                        tracking_mode_text = "Tracking mode: RGB+Depth" if used_depth else "Tracking mode: RGB fallback (depth low confidence)"

                    # Slow adaptation of white ratio only.
                    curr_white = float(np.mean(white[mask])) if np.any(mask) else 0.0
                    if state.ref_white_ratio is None:
                        state.ref_white_ratio = curr_white
                    else:
                        a = WHITE_RATIO_EMA_ALPHA
                        state.ref_white_ratio = float((1.0 - a) * state.ref_white_ratio + a * curr_white)

                    if show_depth_view:
                        focus_now = state.curr_depth_m if state.curr_depth_m is not None else state.ref_depth_m
                        display = paint_depth_target_red(display, depth_m, mask, focus_now)
                        display = draw_mask_outline(display, mask, color=(0, 0, 255), thickness=2)
                    else:
                        display = draw_mask_outline(display, mask, color=(0, 255, 0), thickness=2)
                else:
                    state.lost_frames += 1
                    if state.lost_frames == 1:
                        # Freeze-motion assumption while target is missing.
                        state.velocity_xy = None

                    hold_mask = state.prev_mask
                    if hold_mask is not None:
                        # Keep last confident shape as-is (no shrink) until reacquired.
                        state.track_prob = build_track_prob_from_mask(hold_mask)
                        projector_mask = hold_mask
                        tracking_mode_text = "Tracking mode: static hold (no shrink)"

                    if hold_mask is not None:
                        hold_depth_m = compute_mask_median_depth(depth_m, hold_mask)
                        if hold_depth_m is not None:
                            state.curr_depth_m = hold_depth_m
                        display = draw_mask_outline(display, hold_mask, color=(0, 255, 0), thickness=2)
                    lost_show = state.lost_frames
                    if TRACK_NEVER_DROP_ON_LOST:
                        lost_show = min(state.lost_frames, MAX_LOST_FRAMES)
                    cv2.putText(
                        display,
                        f"Object uncertain ({lost_show}/{MAX_LOST_FRAMES})",
                        (15, 52),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 255),
                        2,
                    )
                    if state.lost_frames > MAX_LOST_FRAMES:
                        if TRACK_NEVER_DROP_ON_LOST:
                            state.lost_frames = MAX_LOST_FRAMES
                        else:
                            print("Tracking lost. Please lasso again.")
                            keep_off = state.proj_offset_xy
                            state = layer_states[_cur_lid] = make_new_state()
                            state.proj_offset_xy = keep_off
                            pending_auto_select_xy = None
                            pending_layer_rebind_id = None
                            pointer_active_selected_by_finger = False
                            geom_corners = []
                            geom_surfaces = []
                            geom_last_update_frame = -999999

                depth_text = "Distance: n/a"
                if state.curr_depth_m is not None:
                    depth_text = f"Distance: {state.curr_depth_m:.2f} m"
                cv2.putText(
                    display,
                    depth_text,
                    (15, 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                )
                if tracking_mode_text:
                    cv2.putText(
                        display,
                        tracking_mode_text,
                        (15, 79),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.56,
                        (255, 255, 255),
                        2,
                    )

            # Secondary tracking: run SAM2 for all other locked layers (image already set by active layer)
            _sam2_set_for_secondary = state.target_locked and state.prev_mask is not None and sam2_predictor is not None
            for _sec_lid, _sec_ls in list(layer_states.items()):
                if _sec_lid == _cur_lid or not _sec_ls.target_locked or _sec_ls.prev_mask is None:
                    continue
                _sec_layer = get_projection_layer_by_id(projection_layers, _sec_lid)
                if _sec_layer is None:
                    continue
                if sam2_predictor is not None:
                    _sec_mask = sam2_track_frame(
                        sam2_predictor, frame, _sec_ls.prev_mask,
                        ref_mask=_sec_ls.ref_mask,
                        shape_template=_sec_ls.shape_template,
                        _skip_set_image=_sam2_set_for_secondary,
                    )
                    _sam2_set_for_secondary = True  # image set after first call
                    if _sec_mask is not None and mask_iou(_sec_mask, _sec_ls.prev_mask) >= 0.03:
                        _sec_ls.prev_mask = _sec_mask
                        _sec_layer.mask = _sec_mask
                        _sec_ls.lost_frames = 0
                        _sec_ls.frame_idx += 1
                        if _sec_ls.frame_idx % GALLERY_UPDATE_EVERY_N == 0:
                            update_appearance_gallery(_sec_ls.appearance_gallery, frame, _sec_mask)
                        _cand_tid = assign_track_id_from_mask(_sec_mask, tracked_candidates)
                        if _cand_tid is not None:
                            _sec_ls.yolo_track_id = _cand_tid
                            _sec_layer.track_id = _cand_tid
                        _sec_layer.lost_frames = 0
                    else:
                        _sec_ls.lost_frames += 1
                        _sec_layer.lost_frames += 1
                else:
                    # YOLO-only fallback for secondary layers
                    _sec_picked = select_tracking_candidate(
                        candidates,
                        prev_mask=_sec_ls.prev_mask,
                        white_mask=white_mask_hsv_lab(frame, _sec_ls.white_model) if _sec_ls.white_model else white_mask_hsv_lab(frame, state.white_model) if state.white_model else np.zeros(frame.shape[:2], dtype=bool),
                        ref_white_ratio=_sec_ls.ref_white_ratio,
                        ref_center_xy=_sec_ls.ref_center_xy,
                        ref_area_px=_sec_ls.ref_area_px,
                        depth_m=depth_m,
                        depth_target_m=_sec_ls.curr_depth_m,
                        expected_center_xy=predict_expected_center_xy(_sec_ls),
                        expected_area_px=_sec_ls.area_ema_px,
                        frame_bgr=frame,
                        appearance_gallery=_sec_ls.appearance_gallery,
                    )
                    if _sec_picked is not None:
                        _sm, _ss, _sd, _ = _sec_picked
                        _sec_ls.prev_mask = _sm
                        _sec_layer.mask = _sm
                        _sec_ls.lost_frames = 0
                        _sec_ls.frame_idx += 1
                        update_motion_from_mask(_sec_ls, _sm)
                        _cand_tid = assign_track_id_from_mask(_sm, tracked_candidates)
                        if _cand_tid is not None:
                            _sec_ls.yolo_track_id = _cand_tid
                            _sec_layer.track_id = _cand_tid
                        _sec_layer.lost_frames = 0
                    else:
                        _sec_ls.lost_frames += 1
                        _sec_layer.lost_frames += 1

            just_locked = (not was_target_locked) and state.target_locked
            if just_locked and texture_mode in ("stream", "krea"):
                projector_texture_bgr = None
                texture_status_text = "Area selected. Isi prompt dari web dashboard untuk generate texture."
                texture_status_left = TEXTURE_STATUS_FRAMES
            if pending_layer_rebind_id is not None and state.target_locked:
                rebind_layer = get_projection_layer_by_id(projection_layers, int(pending_layer_rebind_id))
                rebind_mask = projector_mask if projector_mask is not None else state.prev_mask
                if rebind_layer is None:
                    print(f"[LAYER] remap skipped: layer {int(pending_layer_rebind_id)} not found.")
                elif rebind_mask is None or (not np.any(rebind_mask)):
                    print(f"[LAYER] remap skipped: empty mask for layer {int(pending_layer_rebind_id)}.")
                else:
                    rebind_layer.mask = rebind_mask.copy()
                    rebind_layer.track_id = state.yolo_track_id
                    rebind_layer.lost_frames = 0
                    active_projection_layer_id = int(rebind_layer.layer_id)
                    auto_select_status_text = f"Layer {int(rebind_layer.layer_id)} mask updated."
                    auto_select_status_left = max(auto_select_status_left, max(12, AUTO_SELECT_STATUS_FRAMES // 2))
                    print(
                        f"[LAYER] remapped layer={int(rebind_layer.layer_id)} "
                        f"track_id={rebind_layer.track_id if rebind_layer.track_id is not None else 'none'} "
                        f"texture_kept={'yes' if rebind_layer.texture_bgr is not None else 'no'}"
                    )
                pending_layer_rebind_id = None

            # Keep active layer attached to the currently tracked target mask so
            # generated texture follows object motion continuously.
            if state.target_locked and active_projection_layer_id is not None:
                active_layer = get_projection_layer_by_id(projection_layers, int(active_projection_layer_id))
                live_mask = projector_mask if projector_mask is not None else state.prev_mask
                if active_layer is not None and live_mask is not None and np.any(live_mask):
                    active_layer.mask = live_mask.copy()
                    active_layer.track_id = state.yolo_track_id
                    active_layer.lost_frames = 0

            analysis_mask = projector_mask if projector_mask is not None else state.prev_mask
            if show_geometry_overlay and state.target_locked and analysis_mask is not None and np.any(analysis_mask):
                if (state.frame_idx - geom_last_update_frame) >= GEOM_UPDATE_EVERY:
                    geom_corners = detect_mask_corners(analysis_mask)
                    geom_surfaces = estimate_visible_surfaces_from_depth(
                        analysis_mask,
                        depth_m,
                        camera_intr,
                        max_planes=GEOM_MAX_PLANES,
                    )
                    geom_last_update_frame = state.frame_idx
                display = draw_corner_surface_overlay(display, geom_corners, geom_surfaces)
                cv2.putText(
                    display,
                    f"K geometry: corners={len(geom_corners)} surfaces={len(geom_surfaces)}",
                    (15, 132),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.53,
                    (255, 255, 255),
                    2,
                )
            else:
                geom_corners = []
                geom_surfaces = []
                geom_last_update_frame = -999999

            if not state.target_locked:
                cv2.putText(
                    display,
                    "Click white object to auto-select/re-select. Shift+Click=manual points. D=Depth  K=Geom  P=Regen  G=Reset  F=Feedback  X=ZeroOff  R=Reset  Q/Esc=Quit",
                    (15, frame_h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                )
            else:
                cv2.putText(
                    display,
                    "Tracking active. D=Toggle  K=Geom  P=Regen  G=Reset  F=Feedback  X=ZeroOff  R=Reset  Q/Esc=Quit",
                    (15, frame_h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                )

            view_text = "View: DEPTH" if show_depth_view else "View: RGB"
            cv2.putText(
                display,
                view_text,
                (max(10, frame_w - 155), 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (255, 255, 255),
                2,
            )
            pipeline_text = "Pipeline: Combined + ID bias"
            cv2.putText(
                display,
                pipeline_text,
                (max(10, frame_w - 230), 52),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                display,
                f"Geom K: {'ON' if show_geometry_overlay else 'OFF'}",
                (max(10, frame_w - 230), 79),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (255, 255, 255),
                2,
            )
            texture_mode_text = "Texture: RED"
            if texture_mode == "stream":
                has_stream_texture = (
                    projector_texture_bgr is not None
                    or any(layer.texture_bgr is not None for layer in projection_layers)
                )
                texture_mode_text = "Texture: STREAM" if has_stream_texture else "Texture: RED fallback"
            cv2.putText(
                display,
                texture_mode_text,
                (max(10, frame_w - 230), 106),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (255, 255, 255),
                2,
            )
            if state.yolo_track_id is not None:
                cv2.putText(
                    display,
                    f"Combined ID hint: {state.yolo_track_id}",
                    (max(10, frame_w - 230), 134),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (255, 255, 255),
                    2,
                )
            if texture_status_text and texture_status_left > 0:
                cv2.putText(
                    display,
                    texture_status_text,
                    (15, max(40, frame_h - 42)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.56,
                    (0, 255, 255),
                    2,
                )
                texture_status_left -= 1
                if texture_status_left <= 0:
                    texture_status_text = None

            has_any_texture_projection = (
                projector_texture_bgr is not None
                or any(layer.texture_bgr is not None for layer in projection_layers)
            )
            if (
                feedback_enabled
                and state.target_locked
                and state.lost_frames == 0
                and projector_mask is not None
                and (not has_any_texture_projection)
                and (state.frame_idx % max(1, PROJ_FB_UPDATE_EVERY) == 0)
            ):
                step = compute_projection_feedback_delta(
                    frame_bgr=frame,
                    expected_mask=projector_mask,
                    projector_w=projector_w,
                    projector_h=projector_h,
                )
                if step is not None:
                    ox, oy = state.proj_offset_xy
                    ox = float(np.clip(ox + step[0], -PROJ_FB_MAX_OFFSET_X, PROJ_FB_MAX_OFFSET_X))
                    oy = float(np.clip(oy + step[1], -PROJ_FB_MAX_OFFSET_Y, PROJ_FB_MAX_OFFSET_Y))
                    state.proj_offset_xy = (ox, oy)

            feedback_paused = feedback_enabled and has_any_texture_projection
            if feedback_paused:
                fb_state = "PAUSED(texture)"
            else:
                fb_state = "ON" if feedback_enabled else "OFF"
            cv2.putText(
                display,
                f"Proj feedback: {fb_state}  off=({state.proj_offset_xy[0]:+.1f},{state.proj_offset_xy[1]:+.1f})",
                (15, 106),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.53,
                (255, 255, 255),
                2,
            )


            pointer_index_only_raw = False
            pointer_detect_source = "none"
            if pointer_gesture_enabled and (not manual_lasso_active):
                pointer_raw, pointer_index_only_raw, pointer_detect_source = detect_hand_pointer(
                    frame,
                    depth_m,
                    mp_hands_detector=mp_hands_detector,
                    mp_hands_module=mp_hands_module,
                )
            else:
                pointer_raw = None
                pointer_index_only_raw = False
                pointer_detect_source = "none"
            if pointer_gesture_enabled and mp_hands_detector is None and (not pointer_mediapipe_warned):
                pointer_mediapipe_warned = True
                auto_select_status_text = "MediaPipe tidak ada, pakai fallback detector."
                auto_select_status_left = AUTO_SELECT_STATUS_FRAMES
            if pointer_raw is not None:
                px, py = int(pointer_raw[0]), int(pointer_raw[1])
                if pointer_xy_smooth is None:
                    pointer_xy_smooth = (float(px), float(py))
                else:
                    a_ptr = float(np.clip(POINTER_SMOOTH_ALPHA, 0.05, 1.0))
                    sx = (1.0 - a_ptr) * float(pointer_xy_smooth[0]) + a_ptr * float(px)
                    sy = (1.0 - a_ptr) * float(pointer_xy_smooth[1]) + a_ptr * float(py)
                    pointer_xy_smooth = (sx, sy)
                pointer_miss_streak = 0
                if pointer_index_only_raw:
                    pointer_index_only_streak += 1
                else:
                    pointer_index_only_streak = max(0, pointer_index_only_streak - 1)
            else:
                pointer_miss_streak += 1
                if pointer_miss_streak >= int(max(1, POINTER_MISS_MAX)):
                    pointer_xy_smooth = None
                pointer_index_only_streak = max(0, pointer_index_only_streak - 1)
            pointer_index_only_active = bool(
                pointer_xy_smooth is not None
                and pointer_index_only_streak >= int(max(1, POINTER_INDEX_ONLY_HOLD_FRAMES))
            )

            pointer_xy_int: tuple[int, int] | None = None
            if pointer_xy_smooth is not None:
                pointer_xy_int = (int(round(pointer_xy_smooth[0])), int(round(pointer_xy_smooth[1])))
            pointer_projection_layer_id = pick_layer_id_from_point(projection_layers, pointer_xy_int)

            pointer_on_active_mask = False
            if pointer_xy_int is not None and projector_mask is not None and np.any(projector_mask):
                ptx, pty = int(pointer_xy_int[0]), int(pointer_xy_int[1])
                mh, mw = projector_mask.shape[:2]
                if 0 <= ptx < mw and 0 <= pty < mh:
                    pointer_on_active_mask = bool(projector_mask[pty, ptx])
            if pointer_projection_layer_id is not None:
                if pointer_hover_hold_layer_id is not None and int(pointer_hover_hold_layer_id) == int(pointer_projection_layer_id):
                    pointer_hover_hold_frames += 1
                else:
                    pointer_hover_hold_layer_id = int(pointer_projection_layer_id)
                    pointer_hover_hold_frames = 1
            else:
                pointer_hover_hold_layer_id = None
                pointer_hover_hold_frames = 0

            now_ts = time.perf_counter()
            pointer_detected_now = pointer_xy_int is not None
            if pointer_detected_now:
                should_log_detect = (not pointer_log_prev_detected) or ((now_ts - pointer_log_last_ts) >= 1.0)
                if should_log_detect:
                    ltxt = "none" if pointer_projection_layer_id is None else str(int(pointer_projection_layer_id))
                    print(
                        f"[POINTER] detected x={int(pointer_xy_int[0])} y={int(pointer_xy_int[1])} "
                        f"layer={ltxt} index_only={'ON' if pointer_index_only_active else 'OFF'} "
                        f"source={pointer_detect_source}"
                    )
                    pointer_log_last_ts = now_ts
                if pointer_index_only_active != pointer_log_prev_index_only:
                    print(f"[POINTER] index-only {'ON' if pointer_index_only_active else 'OFF'}")
            elif pointer_log_prev_detected:
                print("[POINTER] lost")
                pointer_log_last_ts = now_ts
            pointer_log_prev_detected = bool(pointer_detected_now)
            pointer_log_prev_index_only = bool(pointer_index_only_active)

            if (
                pointer_gesture_enabled
                and (not manual_lasso_active)
                and pointer_hover_hold_layer_id is not None
                and pointer_hover_hold_frames >= int(max(1, POINTER_AUTO_SELECT_HOLD_FRAMES))
                and (now_ts - pointer_auto_select_last_ts) >= float(max(0.0, POINTER_AUTO_SELECT_COOLDOWN_SEC))
            ):
                selected_layer_id = int(pointer_hover_hold_layer_id)
                selected_layer = get_projection_layer_by_id(projection_layers, selected_layer_id)
                if selected_layer is not None:
                    if active_projection_layer_id != selected_layer_id:
                        active_projection_layer_id = selected_layer_id
                        auto_select_status_text = f"Finger select: layer {selected_layer_id}"
                        auto_select_status_left = max(12, AUTO_SELECT_STATUS_FRAMES // 2)
                    pointer_active_selected_by_finger = True
                    pointer_auto_select_last_ts = now_ts
                    pointer_hover_hold_frames = 0
            if (
                pointer_active_selected_by_finger
                and active_projection_layer_id is not None
                and pointer_projection_layer_id is None
            ):
                pointer_active_selected_by_finger = False
                auto_select_status_text = "Finger left object: keep texture layer active."
                auto_select_status_left = max(12, AUTO_SELECT_STATUS_FRAMES // 2)

            display_view = apply_camera_view_crop(
                display,
                camera_view_crop_rect_xywh,
                out_w=frame_w,
                out_h=frame_h,
            )
            if show_main_window and main_window_created:
                cv2.imshow(MAIN_WIN, display_view)
            projector_out, projector_layer_masks = compose_projector_layers(
                projector_shape=projector_shape,
                layers=projection_layers,
                depth_m=depth_m,
                camera_intr=camera_intr,
                projection_cam3d_to_proj=projection_cam3d_to_proj,
                homography_cam_to_proj=homography_cam_to_proj,
                projector_offset_xy=state.proj_offset_xy,
                use_texture=(texture_mode in ("stream", "krea")),
            )
            active_layer_exists = (
                active_projection_layer_id is not None
                and get_projection_layer_by_id(projection_layers, int(active_projection_layer_id)) is not None
            )
            active_proj_mask: np.ndarray | None = None
            active_layer_proj_mask: np.ndarray | None = None
            if projector_mask is not None and np.any(projector_mask) and not active_layer_exists:
                active_proj_mask = project_mask_to_projector_u8(
                    projector_shape,
                    projector_mask,
                    depth_m,
                    camera_intr,
                    projection_cam3d_to_proj,
                    homography_cam_to_proj,
                    state.proj_offset_xy,
                )
                if np.any(active_proj_mask):
                    projector_out = apply_projector_fill(
                        projector_out,
                        active_proj_mask,
                        None,  # always solid red on projector
                    )
            if active_projection_layer_id is not None:
                active_layer_proj_mask = projector_layer_masks.get(int(active_projection_layer_id))
                if active_layer_proj_mask is None:
                    active_layer_for_proj = get_projection_layer_by_id(projection_layers, int(active_projection_layer_id))
                    if (
                        active_layer_for_proj is not None
                        and active_layer_for_proj.mask is not None
                        and np.any(active_layer_for_proj.mask)
                    ):
                        active_layer_proj_mask = project_mask_to_projector_u8(
                            projector_shape,
                            active_layer_for_proj.mask,
                            depth_m,
                            camera_intr,
                            projection_cam3d_to_proj,
                            homography_cam_to_proj,
                            state.proj_offset_xy,
                        )

            generating_proj_mask: np.ndarray | None = None
            if projector_generating_layer_id is not None:
                generating_proj_mask = projector_layer_masks.get(int(projector_generating_layer_id))
                if generating_proj_mask is None:
                    generating_layer = get_projection_layer_by_id(projection_layers, int(projector_generating_layer_id))
                    if generating_layer is not None and generating_layer.mask is not None and np.any(generating_layer.mask):
                        generating_proj_mask = project_mask_to_projector_u8(
                            projector_shape,
                            generating_layer.mask,
                            depth_m,
                            camera_intr,
                            projection_cam3d_to_proj,
                            homography_cam_to_proj,
                            state.proj_offset_xy,
                        )
            if generating_proj_mask is not None and np.any(generating_proj_mask):
                projector_out = blend_projector_gradient_overlay(
                    projector_out,
                    generating_proj_mask,
                    phase_sec=(time.perf_counter() - float(projector_generating_started_ts)),
                    alpha=PROJECTOR_GENERATING_GRADIENT_ALPHA,
                )

            nothing_selected = (
                active_projection_layer_id is None
                and (projector_mask is None or not np.any(projector_mask))
            )
            if nothing_selected:
                projector_out = np.full(projector_shape, 179, dtype=np.uint8)
            cv2.imshow(PROJ_WIN, projector_out)

            injected_key: int | None = None
            if dashboard is not None:
                actions = dashboard.pop_actions(max_items=8)
                for action in actions:
                    action_name = str(action.get("action", "")).strip().lower()
                    if action_name == "select_point":
                        px = int(np.clip(int(action.get("x", 0)), 0, max(0, frame_w - 1)))
                        py = int(np.clip(int(action.get("y", 0)), 0, max(0, frame_h - 1)))
                        pending_auto_select_xy = (px, py)
                        _lasso_source = "auto"
                        manual_lasso_active = False
                        state.lasso_points = []
                        state.lasso_done = False
                        layer_id_raw = action.get("layer_id")
                        selected_layer_id: int | None = None
                        if layer_id_raw is not None:
                            try:
                                selected_layer_id = int(layer_id_raw)
                            except Exception:
                                selected_layer_id = None
                        active_projection_layer_id = selected_layer_id
                        pending_layer_rebind_id = selected_layer_id
                        pointer_active_selected_by_finger = False
                        auto_select_status_text = f"Web click @ ({px}, {py})"
                        auto_select_status_left = max(12, AUTO_SELECT_STATUS_FRAMES // 2)
                    elif action_name == "set_texture_prompt":
                        req_prompt = str(action.get("prompt", "")).strip()
                        layer_id_raw = action.get("layer_id")
                        layer_id_val: int | None = None
                        if layer_id_raw is not None:
                            try:
                                layer_id_val = int(layer_id_raw)
                            except Exception:
                                layer_id_val = None
                        pending_texture_request = {
                            "prompt": req_prompt,
                            "layer_id": layer_id_val,
                        }
                        if layer_id_val is not None:
                            active_projection_layer_id = layer_id_val
                            pointer_active_selected_by_finger = False
                    elif action_name == "set_hover_layer":
                        layer_id_raw = action.get("layer_id")
                        if layer_id_raw is None:
                            hover_projection_layer_id = None
                        else:
                            try:
                                hover_projection_layer_id = int(layer_id_raw)
                            except Exception:
                                hover_projection_layer_id = None
                    elif action_name == "clear_active_layer":
                        active_projection_layer_id = None
                        pending_layer_rebind_id = None
                        pointer_active_selected_by_finger = False
                    elif action_name == "manual_lasso_start":
                        manual_lasso_active = True
                        pending_auto_select_xy = None
                        pending_layer_rebind_id = None
                        pointer_active_selected_by_finger = False
                        pointer_hover_hold_layer_id = None
                        pointer_hover_hold_frames = 0
                        pointer_index_only_active = False
                        pointer_index_only_streak = 0
                        pointer_auto_select_last_ts = -1e9
                        pointer_log_prev_detected = False
                        pointer_log_prev_index_only = False
                        pointer_log_last_ts = -1e9
                        if state.target_locked:
                            keep_off = state.proj_offset_xy
                            _cur_lid = active_projection_layer_id if active_projection_layer_id is not None else -1
                            state = layer_states[_cur_lid] = make_new_state()
                            state.proj_offset_xy = keep_off
                            geom_corners = []
                            geom_surfaces = []
                            geom_last_update_frame = -999999
                        state.lasso_points = []
                        state.lasso_done = False
                        auto_select_status_text = "Manual lasso: Shift+click points, Enter/double-click to finish."
                        auto_select_status_left = AUTO_SELECT_STATUS_FRAMES
                    elif action_name == "manual_lasso_add":
                        if manual_lasso_active:
                            px = int(np.clip(int(action.get("x", 0)), 0, max(0, frame_w - 1)))
                            py = int(np.clip(int(action.get("y", 0)), 0, max(0, frame_h - 1)))
                            state.lasso_points.append((px, py))
                            state.lasso_done = False
                    elif action_name == "manual_lasso_finish":
                        if len(state.lasso_points) >= 3:
                            state.lasso_done = True
                            manual_lasso_active = False
                            auto_select_status_text = "Manual lasso OK. Locking target..."
                            auto_select_status_left = max(12, AUTO_SELECT_STATUS_FRAMES // 2)
                            # Save immediately using the raw polygon — this is the ground truth
                            _manual_mask = make_polygon_mask(frame_h, frame_w, state.lasso_points)
                            if np.any(_manual_mask):
                                save_training_sample(frame, _manual_mask, source="manual")
                        else:
                            auto_select_status_text = "Manual lasso needs >= 3 points."
                            auto_select_status_left = AUTO_SELECT_STATUS_FRAMES
                    elif action_name == "manual_lasso_cancel":
                        manual_lasso_active = False
                        state.lasso_points = []
                        state.lasso_done = False
                        auto_select_status_text = "Manual lasso canceled."
                        auto_select_status_left = max(12, AUTO_SELECT_STATUS_FRAMES // 2)
                    elif action_name == "run_calibration":
                        if not args.webcam:
                            pending_recalibration = True
                    elif action_name == "run_self_calibration":
                        if not args.webcam:
                            pending_self_calibration = True
                    elif action_name == "upload_texture":
                        _up_layer_id_raw = action.get("layer_id")
                        _up_b64 = str(action.get("image_b64", ""))
                        if _up_b64:
                            try:
                                _up_arr = np.frombuffer(base64.b64decode(_up_b64), dtype=np.uint8)
                                _up_img = cv2.imdecode(_up_arr, cv2.IMREAD_COLOR)
                                if _up_img is not None:
                                    _up_layer: ProjectionLayer | None = None
                                    if _up_layer_id_raw is not None:
                                        _up_layer = get_projection_layer_by_id(projection_layers, int(_up_layer_id_raw))
                                    if _up_layer is None:
                                        # Auto-create layer from current tracking state
                                        _up_new_id = next_projection_layer_id
                                        next_projection_layer_id += 1
                                        _up_mask = state.prev_mask
                                        _up_layer = ProjectionLayer(
                                            layer_id=_up_new_id,
                                            prompt="",
                                            texture_bgr=_up_img,
                                            mask=_up_mask.copy() if _up_mask is not None else None,
                                            track_id=state.yolo_track_id,
                                            lost_frames=0,
                                        )
                                        projection_layers.append(_up_layer)
                                    else:
                                        _up_layer.texture_bgr = _up_img
                                    active_projection_layer_id = int(_up_layer.layer_id)
                            except Exception as _up_err:
                                print(f"[UPLOAD] Failed to decode texture: {_up_err}")
                    else:
                        injected_key = WEB_UI_KEY_ACTIONS.get(action_name)

            if pending_recalibration:
                pending_recalibration = False
                print("[Calibration] Recalibration triggered from web UI.")
                ensure_main_window()
                new_3d, calib3d_status_new = run_startup_projector_3d_calibration(
                    pipeline=pipeline,
                    align=align,
                    projector_w=projector_w,
                    projector_h=projector_h,
                    depth_scale=depth_scale,
                    camera_intr=camera_intr,
                    calib_json_path=calib3d_path,
                    force_recalibrate=True,
                )
                if new_3d is not None:
                    projection_cam3d_to_proj = new_3d
                    print("[Calibration] 3D calibration updated.")
                elif calib3d_status_new != "cancel":
                    new_h = run_startup_homography_calibration(
                        pipeline=pipeline,
                        align=align,
                        projector_w=projector_w,
                        projector_h=projector_h,
                    )
                    if new_h is not None:
                        homography_cam_to_proj = new_h
                        print("[Calibration] Homography calibration updated.")
                else:
                    print("[Calibration] Recalibration canceled.")

            if pending_self_calibration:
                pending_self_calibration = False
                print("[SelfCalib] Self-calibration triggered from web UI.")
                ensure_main_window()

                def _self_calib_grab():
                    return grab_aligned_color_depth(pipeline, align, depth_scale)

                new_p = run_self_calibration(
                    pipeline=pipeline,
                    align=align,
                    projector_w=projector_w,
                    projector_h=projector_h,
                    depth_scale=depth_scale,
                    camera_intr=camera_intr,
                    proj_win=PROJ_WIN,
                    grab_fn=_self_calib_grab,
                    pop_actions_fn=dashboard.pop_actions if dashboard is not None else lambda max_items=1: [],
                    update_frames_fn=dashboard.update_frames if dashboard is not None else lambda *a, **kw: None,
                    update_state_fn=dashboard.update_state if dashboard is not None else lambda s: None,
                )
                if new_p is not None:
                    projection_cam3d_to_proj = new_p
                    print("[SelfCalib] projection_cam3d_to_proj updated from self-calibration.")
                else:
                    print("[SelfCalib] Self-calibration did not produce a result; keeping existing calibration.")

            if texture_job is not None:
                job_result: dict[str, Any] | None = None
                job_queue = texture_job.get("result_queue")
                if job_queue is not None:
                    try:
                        job_result = job_queue.get_nowait()
                    except queue.Empty:
                        job_result = None

                if job_result is not None:
                    texture_generator = job_result.get("generator", texture_generator)
                    job_status = str(job_result.get("status", "Texture generation finished."))
                    job_texture_raw = job_result.get("texture")
                    job_texture = job_texture_raw if isinstance(job_texture_raw, np.ndarray) else None
                    job_layer_id = int(texture_job.get("layer_id", -1))
                    job_prompt = str(texture_job.get("prompt", "")).strip()
                    job_epoch = int(texture_job.get("epoch", -1))
                    projector_generating_layer_id = None

                    if job_epoch != int(texture_generation_epoch):
                        print("[TEXTURE] stale generation result ignored (state changed).")
                        texture_job = None
                    else:
                        layer = get_projection_layer_by_id(projection_layers, job_layer_id)
                        if layer is None:
                            texture_status_text = f"Texture result ignored: layer {job_layer_id} missing."
                            texture_status_left = TEXTURE_STATUS_FRAMES
                            print(texture_status_text)
                        else:
                            layer.prompt = job_prompt
                            base_mask = projector_mask if projector_mask is not None else state.prev_mask
                            if base_mask is not None and np.any(base_mask):
                                layer.mask = base_mask.copy()
                            _job_ls = layer_states.get(job_layer_id)
                            layer.track_id = _job_ls.yolo_track_id if _job_ls is not None else state.yolo_track_id
                            layer.lost_frames = 0
                            active_projection_layer_id = int(layer.layer_id)

                            if job_prompt == "":
                                layer.texture_bgr = None
                                texture_last_prompt_used = ""
                                texture_status_text = "Texture OFF: projector pakai merah."
                            elif job_texture is None:
                                texture_status_text = (
                                    "Texture gen gagal, prompt tidak diterapkan. "
                                    f"Detail: {job_status}"
                                )
                            else:
                                layer.texture_bgr = job_texture.copy()
                                texture_last_prompt_used = job_prompt
                                texture_status_text = job_status
                            texture_status_left = TEXTURE_STATUS_FRAMES
                            print(texture_status_text)

                        texture_job = None

            if pending_texture_request is not None and texture_job is None:
                req_prompt = str(pending_texture_request.get("prompt", "")).strip()
                req_layer_id = pending_texture_request.get("layer_id")
                print(
                    "[TEXTURE] request "
                    f"layer={req_layer_id if req_layer_id is not None else 'new'} "
                    f"locked={'yes' if state.target_locked else 'no'} "
                    f"prompt=\"{req_prompt[:120]}{'...' if len(req_prompt) > 120 else ''}\""
                )
                if texture_mode not in ("stream", "krea"):
                    texture_status_text = "Texture prompt disabled (run with --texture-mode stream or krea)."
                    texture_status_left = TEXTURE_STATUS_FRAMES
                    print(texture_status_text)
                    pending_texture_request = None
                elif not state.target_locked:
                    texture_status_text = "Pilih object dulu sebelum generate texture."
                    texture_status_left = TEXTURE_STATUS_FRAMES
                    print(texture_status_text)
                    pending_texture_request = None
                else:
                    texture_prompt = req_prompt
                    base_mask = projector_mask if projector_mask is not None else state.prev_mask
                    if req_layer_id is None:
                        req_layer_id = next_projection_layer_id
                        next_projection_layer_id += 1
                    else:
                        next_projection_layer_id = max(next_projection_layer_id, int(req_layer_id) + 1)

                    active_projection_layer_id = int(req_layer_id)
                    layer = get_projection_layer_by_id(projection_layers, int(req_layer_id))
                    if layer is None:
                        layer = ProjectionLayer(
                            layer_id=int(req_layer_id),
                            prompt=texture_prompt,
                            texture_bgr=None,
                            mask=base_mask.copy() if base_mask is not None else None,
                            track_id=state.yolo_track_id,
                            lost_frames=0,
                        )
                        projection_layers.append(layer)
                    else:
                        layer.prompt = texture_prompt
                        if base_mask is not None and np.any(base_mask):
                            layer.mask = base_mask.copy()
                        layer.track_id = state.yolo_track_id
                        layer.lost_frames = 0

                    if texture_prompt == "":
                        layer.texture_bgr = None
                        texture_last_prompt_used = ""
                        projector_generating_layer_id = None
                        texture_status_text = "Texture OFF: projector pakai merah."
                        texture_status_left = TEXTURE_STATUS_FRAMES
                        print(texture_status_text)
                        pending_texture_request = None
                    else:
                        result_queue: "queue.Queue[dict[str, Any]]" = queue.Queue(maxsize=1)
                        worker = threading.Thread(
                            target=run_texture_generation_job,
                            args=(
                                result_queue,
                                texture_generator,
                                texture_prompt,
                                projector_w,
                                projector_h,
                                args,
                            ),
                            name="TextureGenWorker",
                            daemon=True,
                        )
                        texture_job = {
                            "thread": worker,
                            "result_queue": result_queue,
                            "layer_id": int(req_layer_id),
                            "prompt": texture_prompt,
                            "epoch": int(texture_generation_epoch),
                        }
                        projector_generating_layer_id = int(req_layer_id)
                        projector_generating_started_ts = time.perf_counter()
                        texture_status_text = f"Generating texture: layer {int(req_layer_id)}..."
                        texture_status_left = TEXTURE_STATUS_FRAMES
                        print(texture_status_text)
                        worker.start()
                        # Prevent active mask path from repainting over stored layer output.
                        projector_texture_bgr = None
                        pending_texture_request = None

            loop_now = time.perf_counter()
            dt = max(1e-6, loop_now - loop_last_ts)
            loop_last_ts = loop_now
            instant_fps = 1.0 / dt
            if loop_fps_ema <= 0.0:
                loop_fps_ema = instant_fps
            else:
                loop_fps_ema = (0.90 * loop_fps_ema) + (0.10 * instant_fps)

            if show_depth_view:
                dashboard_main = make_depth_arctic_view(depth_m, focus_depth_m=focus_depth_m)
            else:
                dashboard_main = frame.copy()

            # Overlay active layer textures onto camera feed at 60% opacity
            for _ol_layer in projection_layers:
                if _ol_layer.texture_bgr is None or _ol_layer.mask is None:
                    continue
                _ol_mask = np.asarray(_ol_layer.mask)
                if _ol_mask.ndim > 2:
                    _ol_mask = _ol_mask[:, :, 0]
                if np.issubdtype(_ol_mask.dtype, np.floating):
                    _ol_mask = np.nan_to_num(_ol_mask, nan=0.0) >= float(TRACK_PROB_RENDER_THRESH)
                else:
                    _ol_mask = _ol_mask > 0
                if not np.any(_ol_mask):
                    continue
                _ol_dh, _ol_dw = dashboard_main.shape[:2]
                if _ol_mask.shape[:2] != (_ol_dh, _ol_dw):
                    _ol_mask = cv2.resize(_ol_mask.astype(np.uint8), (_ol_dw, _ol_dh), interpolation=cv2.INTER_NEAREST) > 0
                _ol_tex = _ol_layer.texture_bgr
                if _ol_tex.ndim == 2:
                    _ol_tex = cv2.cvtColor(_ol_tex, cv2.COLOR_GRAY2BGR)
                elif _ol_tex.shape[2] > 3:
                    _ol_tex = _ol_tex[:, :, :3]
                if _ol_tex.shape[:2] != (_ol_dh, _ol_dw):
                    _ol_tex = cv2.resize(_ol_tex, (_ol_dw, _ol_dh), interpolation=cv2.INTER_LINEAR)
                dashboard_main[_ol_mask] = np.clip(
                    0.60 * _ol_tex[_ol_mask].astype(np.float32)
                    + 0.40 * dashboard_main[_ol_mask].astype(np.float32),
                    0, 255,
                ).astype(np.uint8)

            dashboard_main = apply_camera_view_crop(
                dashboard_main,
                camera_view_crop_rect_xywh,
                out_w=frame_w,
                out_h=frame_h,
            )
            dashboard_outline_points: list[list[int]] = []
            dashboard_layers_payload: list[dict[str, Any]] = []
            dashboard_mask_src: np.ndarray | None = projector_mask
            if dashboard_mask_src is None and state.prev_mask is not None and np.any(state.prev_mask):
                dashboard_mask_src = state.prev_mask
            if (
                dashboard_mask_src is None
                and state.track_prob is not None
                and np.any(state.track_prob >= TRACK_PROB_KEEP_MIN)
            ):
                dashboard_mask_src = state.track_prob

            dashboard_mask_bool: np.ndarray | None = None
            if dashboard_mask_src is not None:
                m = np.asarray(dashboard_mask_src)
                if m.ndim > 2:
                    m = m[:, :, 0]
                if np.issubdtype(m.dtype, np.floating):
                    m = np.nan_to_num(m, nan=0.0, posinf=1.0, neginf=0.0)
                    if float(np.max(m)) <= 1.05:
                        dashboard_mask_bool = m >= float(TRACK_PROB_RENDER_THRESH)
                    else:
                        dashboard_mask_bool = m >= 127.0
                else:
                    dashboard_mask_bool = m > 0

            if dashboard_mask_bool is not None and np.any(dashboard_mask_bool):
                mask_u8 = (dashboard_mask_bool.astype(np.uint8) * 255)
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, k, iterations=1)
                dashboard_mask_bool = mask_u8 > 0
                dashboard_outline_points = mask_to_outline_points(dashboard_mask_bool)

            for layer in projection_layers:
                layer_outline: list[list[int]] = []
                layer_mask = layer.mask
                if layer_mask is not None and np.any(layer_mask):
                    lm = np.asarray(layer_mask)
                    if lm.ndim > 2:
                        lm = lm[:, :, 0]
                    if np.issubdtype(lm.dtype, np.floating):
                        lm = np.nan_to_num(lm, nan=0.0, posinf=1.0, neginf=0.0)
                        if float(np.max(lm)) <= 1.05:
                            layer_mask_bool = lm >= float(TRACK_PROB_RENDER_THRESH)
                        else:
                            layer_mask_bool = lm >= 127.0
                    else:
                        layer_mask_bool = lm > 0
                    if np.any(layer_mask_bool):
                        layer_outline = mask_to_outline_points(layer_mask_bool)
                dashboard_layers_payload.append(
                    {
                        "id": int(layer.layer_id),
                        "prompt": str(layer.prompt),
                        "texture_active": bool(layer.texture_bgr is not None),
                        "lost_frames": int(layer.lost_frames),
                        "outline": layer_outline,
                    }
                )

            if dashboard is not None:
                if state.frame_idx % max(1, WEB_UI_STREAM_EVERY) == 0:
                    dashboard.update_frames(main_frame_bgr=dashboard_main, projector_frame_bgr=projector_out)
                dashboard_status = ""
                if texture_status_text:
                    dashboard_status = texture_status_text
                elif auto_select_status_text:
                    dashboard_status = auto_select_status_text
                if camera_view_crop_rect_xywh is None:
                    crop_x, crop_y, crop_w, crop_h = 0, 0, frame_w, frame_h
                else:
                    crop_x, crop_y, crop_w, crop_h = camera_view_crop_rect_xywh
                crop_active = not (crop_x == 0 and crop_y == 0 and crop_w == frame_w and crop_h == frame_h)
                dashboard.update_state(
                    {
                        "target_locked": bool(state.target_locked),
                        "lost_frames": int(state.lost_frames),
                        "distance_m": None if state.curr_depth_m is None else float(state.curr_depth_m),
                        "view_mode": "DEPTH" if show_depth_view else "RGB",
                        "geometry_on": bool(show_geometry_overlay),
                        "feedback_state": str(fb_state),
                        "texture_mode": str(texture_mode).upper(),
                        "texture_active": bool(
                            projector_texture_bgr is not None
                            or any(layer.texture_bgr is not None for layer in projection_layers)
                        ),
                        "status_text": dashboard_status,
                        "fps": float(loop_fps_ema),
                        "frame_idx": int(state.frame_idx),
                        "target_outline": dashboard_outline_points,
                        "active_layer_id": active_projection_layer_id,
                        "hover_layer_id": hover_projection_layer_id,
                        "pointer_layer_id": pointer_projection_layer_id,
                        "pointer_index_only": bool(pointer_index_only_active),
                        "pointer_detected": bool(pointer_xy_int is not None),
                        "pointer_x": None if pointer_xy_int is None else int(pointer_xy_int[0]),
                        "pointer_y": None if pointer_xy_int is None else int(pointer_xy_int[1]),
                        "pointer_source": str(pointer_detect_source),
                        "layers": dashboard_layers_payload,
                        "manual_lasso_active": bool(manual_lasso_active),
                        "manual_lasso_points": [[int(x), int(y)] for x, y in state.lasso_points],
                        "camera_view_crop": {
                            "active": bool(crop_active),
                            "x": int(crop_x),
                            "y": int(crop_y),
                            "w": int(crop_w),
                            "h": int(crop_h),
                            "src_w": int(frame_w),
                            "src_h": int(frame_h),
                        },
                    }
                )

            key = cv2.waitKey(1) & 0xFF
            if key == 255 and injected_key is not None:
                key = int(injected_key)
            if key in (27, ord("q")):
                break
            if key in (ord("d"), ord("D")):
                show_depth_view = not show_depth_view
                continue
            if key in (ord("k"), ord("K")):
                show_geometry_overlay = not show_geometry_overlay
                if not show_geometry_overlay:
                    geom_corners = []
                    geom_surfaces = []
                    geom_last_update_frame = -999999
                print(f"Corner/surface overlay: {'ON' if show_geometry_overlay else 'OFF'}")
                continue
            if key in (ord("p"), ord("P")):
                if texture_mode not in ("stream", "krea"):
                    texture_status_text = "Texture prompt disabled (run with --texture-mode stream or krea)."
                    texture_status_left = TEXTURE_STATUS_FRAMES
                    print(texture_status_text)
                    continue
                if not state.target_locked:
                    texture_status_text = "Lock target dulu sebelum generate texture."
                    texture_status_left = TEXTURE_STATUS_FRAMES
                    print(texture_status_text)
                    continue
                prompt_for_regen = texture_prompt
                if prompt_for_regen == "" and active_projection_layer_id is not None:
                    active_layer = get_projection_layer_by_id(projection_layers, int(active_projection_layer_id))
                    if active_layer is not None:
                        prompt_for_regen = str(active_layer.prompt or "").strip()
                if prompt_for_regen == "":
                    texture_status_text = "Prompt kosong. Isi prompt dari web dashboard dulu."
                    texture_status_left = TEXTURE_STATUS_FRAMES
                    print(texture_status_text)
                    continue
                pending_texture_request = {
                    "prompt": prompt_for_regen,
                    "layer_id": active_projection_layer_id,
                }
                if texture_job is not None:
                    texture_status_text = "Texture generator busy. Request queued."
                else:
                    texture_status_text = "Texture request queued."
                texture_status_left = TEXTURE_STATUS_FRAMES
                print(texture_status_text)
                continue
            if key in (ord("g"), ord("G")):
                keep_off = state.proj_offset_xy
                layer_states.clear()
                _cur_lid = -1
                state = layer_states[_cur_lid] = make_new_state()
                state.proj_offset_xy = keep_off
                pending_auto_select_xy = None
                pending_layer_rebind_id = None
                pointer_active_selected_by_finger = False
                manual_lasso_active = False
                pending_texture_request = None
                texture_job = None
                texture_generation_epoch += 1
                projector_generating_layer_id = None
                projector_generating_started_ts = 0.0
                active_projection_layer_id = None
                projection_layers = []
                next_projection_layer_id = 0
                hover_projection_layer_id = None
                pointer_projection_layer_id = None
                pointer_xy_smooth = None
                pointer_miss_streak = 0
                pointer_index_only_active = False
                pointer_index_only_streak = 0
                pointer_hover_hold_layer_id = None
                pointer_hover_hold_frames = 0
                pointer_auto_select_last_ts = -1e9
                pointer_log_prev_detected = False
                pointer_log_prev_index_only = False
                pointer_log_last_ts = -1e9
                geom_corners = []
                geom_surfaces = []
                geom_last_update_frame = -999999
                print("Combined tracking re-armed. Click object to auto-select again.")
                continue
            if key in (ord("f"), ord("F")):
                feedback_enabled = not feedback_enabled
                print(f"Projection feedback: {'ON' if feedback_enabled else 'OFF'}")
                continue
            if key in (ord("x"), ord("X")):
                state.proj_offset_xy = (0.0, 0.0)
                print("Projection feedback offset reset to zero.")
                continue
            if key == ord("r"):
                keep_off = state.proj_offset_xy
                layer_states.clear()
                _cur_lid = -1
                state = layer_states[_cur_lid] = make_new_state()
                state.proj_offset_xy = keep_off
                pending_auto_select_xy = None
                pending_layer_rebind_id = None
                pointer_active_selected_by_finger = False
                manual_lasso_active = False
                pending_texture_request = None
                texture_job = None
                texture_generation_epoch += 1
                projector_generating_layer_id = None
                projector_generating_started_ts = 0.0
                active_projection_layer_id = None
                projection_layers = []
                next_projection_layer_id = 0
                hover_projection_layer_id = None
                pointer_projection_layer_id = None
                pointer_xy_smooth = None
                pointer_miss_streak = 0
                pointer_index_only_active = False
                pointer_index_only_streak = 0
                pointer_hover_hold_layer_id = None
                pointer_hover_hold_frames = 0
                pointer_auto_select_last_ts = -1e9
                pointer_log_prev_detected = False
                pointer_log_prev_index_only = False
                pointer_log_last_ts = -1e9
                geom_corners = []
                geom_surfaces = []
                geom_last_update_frame = -999999
            if key in (13, 10):
                if not state.target_locked and len(state.lasso_points) >= 3:
                    state.lasso_done = True

    finally:
        if mp_hands_detector is not None:
            try:
                mp_hands_detector.close()
            except Exception:
                pass
        if dashboard is not None:
            dashboard.stop()
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
