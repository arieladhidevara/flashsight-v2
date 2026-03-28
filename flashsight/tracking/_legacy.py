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
    TRACK_AREA_EMA_ALPHA,
    TRACK_AREA_SIM_SIGMA_LOG,
    TRACK_CENTER_SIM_SIGMA_BASE,
    TRACK_CENTER_SIM_SIGMA_GAIN,
    TRACK_CENTER_HARD_MULT,
    TRACK_AREA_RATIO_HARD_MIN,
    TRACK_AREA_RATIO_HARD_MAX,
    TRACK_REF_AREA_HARD_MIN,
    TRACK_REF_AREA_HARD_MAX,
    TRACK_REF_CENTER_HARD_PX,
    RELAXED_RECOVERY_MIN_IOU,
    COMBINED_ID_MATCH_BONUS,
    COMBINED_ID_MISMATCH_PENALTY,
    COMBINED_ID_ASSIGN_MIN_IOU,
    INIT_CENTER_SIGMA_FRAC,
    INIT_AREA_RATIO_MIN,
    INIT_AREA_RATIO_MAX,
    MIN_INIT_IOU,
    DEPTH_CUE_SIGMA_M,
    DEPTH_INIT_GATE_M,
    DEPTH_TRACK_GATE_M,
    DEPTH_CONF_LOW,
    DEPTH_CONF_STRICT,
    WHITE_RATIO_FLOOR,
    GALLERY_HIST_WEIGHT,
    GALLERY_UPDATE_EVERY_N,
    GALLERY_MAX_ENTRIES,
    GALLERY_MIN_MASK_PX,
    PROJ_FB_ENABLED,
    PROJ_FB_UPDATE_EVERY,
    PROJ_FB_GAIN,
    PROJ_FB_MAX_STEP_PX,
    PROJ_FB_MAX_OFFSET_X,
    PROJ_FB_MAX_OFFSET_Y,
    PROJ_FB_DEADZONE_CAM_PX,
    PROJ_FB_RED_MIN_PIXELS,
    PROJ_FB_SEARCH_DILATE,
    POINTER_LAYER_NEAR_RADIUS_PX,
    State,
    ProjectionLayer,
)
from flashsight.mask_utils import keep_largest_component
from flashsight.depth_utils import compute_mask_median_depth, compute_mask_depth_stats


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
