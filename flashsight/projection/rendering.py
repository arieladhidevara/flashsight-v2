import cv2
import numpy as np

from flashsight.config import ProjectionLayer
from flashsight.texture_gen import apply_projector_fill
from flashsight.projection import project_mask_to_projector_u8
from flashsight.config import CameraIntrinsics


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
