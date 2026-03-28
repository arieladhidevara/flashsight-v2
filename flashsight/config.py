from dataclasses import dataclass

import numpy as np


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
