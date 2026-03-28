import cv2
import numpy as np

from flashsight.config import (
    MIN_MASK_AREA_PX,
    TRACK_PROB_BLUR_SIGMA,
    TRACK_PROB_DECAY,
    TRACK_PROB_HIT_ALPHA,
    TRACK_PROB_RENDER_THRESH,
    TRACK_PROB_KEEP_MIN,
    TRACK_MAX_SHIFT_PX,
    TRACK_VEL_EMA,
    TRACK_AREA_SIM_SIGMA_LOG,
    TRACK_CENTER_SIM_SIGMA_BASE,
    TRACK_CENTER_SIM_SIGMA_GAIN,
    PROJ_FB_GAIN,
    PROJ_FB_MAX_STEP_PX,
    PROJ_FB_DEADZONE_CAM_PX,
    PROJ_FB_RED_MIN_PIXELS,
    PROJ_FB_SEARCH_DILATE,
    DEPTH_MIN_M,
    DEPTH_MAX_M,
    DEPTH_MIN_VALID_PIXELS,
    DEPTH_CONF_MIN_VALID_RATIO,
    DEPTH_CONF_GOOD_PIXELS,
    DEPTH_CONF_IQR_SCALE_M,
    State,
)
from flashsight.utils.mask import keep_largest_component


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    if union <= 0:
        return 0.0
    return float(inter / union)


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

    obs_center, _obs_pixels = detect_projected_red_center(frame_bgr, expected_mask)
    if obs_center is None:
        return None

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

__all__ = [
    "mask_iou",
    "compute_mask_centroid",
    "compute_mask_area_px",
    "compute_center_similarity",
    "compute_area_similarity",
    "predict_expected_center_xy",
    "get_static_expected_center_xy",
    "update_motion_from_mask",
    "build_track_prob_from_mask",
    "update_track_prob_on_hit",
    "predict_track_prob",
    "prob_map_to_mask",
    "detect_projected_red_center",
    "compute_projection_feedback_delta",
    "compute_mask_median_depth",
    "compute_mask_depth_stats",
]
