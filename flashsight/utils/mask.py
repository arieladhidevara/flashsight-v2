import cv2
import numpy as np

from flashsight.config import (
    MIN_MASK_AREA_PX,
    AUTO_SELECT_COLOR_LAB_THRESH,
    AUTO_SELECT_COLOR_SAMPLE_RADIUS,
    AUTO_SELECT_DEPTH_GATE_M,
    AUTO_SELECT_SEARCH_RADIUS_PX,
    AUTO_SELECT_PATCH_RADIUS_PX,
    DEPTH_MIN_M,
    DEPTH_MAX_M,
    WHITE_HSV_S_MAX,
    WHITE_HSV_V_MIN,
    WHITE_LAB_L_MIN,
    WHITE_LAB_AB_DEV_MAX,
    WHITE_HSV_S_MAX as _WHITE_HSV_S_MAX,
    WHITE_HSV_V_MIN as _WHITE_HSV_V_MIN,
    WHITE_LAB_L_MIN as _WHITE_LAB_L_MIN,
    WHITE_LAB_AB_DEV_MAX as _WHITE_LAB_AB_DEV_MAX,
    WhiteModel,
)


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


def keep_largest_component(mask_bool: np.ndarray) -> np.ndarray:
    m_u8 = (mask_bool.astype(np.uint8) * 255)
    if int(m_u8.sum()) <= 0:
        return mask_bool
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(m_u8, connectivity=8)
    if num_labels <= 1:
        return mask_bool
    largest_idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == largest_idx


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
