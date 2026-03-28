import numpy as np

from flashsight.config import (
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
    TRACK_AREA_SIM_SIGMA_LOG,
    TRACK_AREA_RATIO_HARD_MIN,
    TRACK_AREA_RATIO_HARD_MAX,
    TRACK_REF_AREA_HARD_MIN,
    TRACK_REF_AREA_HARD_MAX,
    TRACK_REF_CENTER_HARD_PX,
    TRACK_CENTER_SIM_SIGMA_BASE,
    TRACK_CENTER_SIM_SIGMA_GAIN,
    TRACK_CENTER_HARD_MULT,
    POINTER_LAYER_NEAR_RADIUS_PX,
    ProjectionLayer,
)
from flashsight.tracking.appearance import (
    compute_appearance_histogram,
    gallery_best_similarity,
)
from flashsight.tracking.motion import (
    compute_area_similarity,
    compute_center_similarity,
    compute_mask_area_px,
    compute_mask_centroid,
    compute_mask_depth_stats,
    compute_mask_median_depth,
    mask_iou,
)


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

__all__ = [
    "select_tracking_candidate",
    "select_tracking_candidate_relaxed",
    "assign_track_id_from_mask",
    "get_projection_layer_by_id",
    "update_projection_layers_from_tracked_candidates",
    "build_combined_candidates_with_id_bias",
    "select_init_candidate",
    "pick_layer_id_from_point",
]
