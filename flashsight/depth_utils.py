import cv2
import numpy as np

from flashsight.config import (
    DEPTH_MIN_M,
    DEPTH_MAX_M,
    DEPTH_MIN_VALID_PIXELS,
    DEPTH_VIEW_NEAR_M,
    DEPTH_VIEW_FAR_M,
    DEPTH_VIEW_FOCUS_BELOW_M,
    DEPTH_VIEW_FOCUS_ABOVE_M,
    DEPTH_RENDER_BAND_M,
    DEPTH_RED_ALPHA,
    DEPTH_CONF_MIN_VALID_RATIO,
    DEPTH_CONF_GOOD_PIXELS,
    DEPTH_CONF_IQR_SCALE_M,
)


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
