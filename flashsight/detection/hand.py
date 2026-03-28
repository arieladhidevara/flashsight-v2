from typing import Any

import cv2
import numpy as np

from flashsight.config import (
    DEPTH_MIN_M,
    DEPTH_MAX_M,
    POINTER_MAX_DEPTH_M,
    POINTER_MIN_CONTOUR_AREA,
    POINTER_MAX_CONTOUR_AREA,
)
from flashsight.mask_utils import sample_depth_near_pixel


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
