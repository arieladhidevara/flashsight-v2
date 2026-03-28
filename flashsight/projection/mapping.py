import cv2
import numpy as np

from flashsight.config import (
    DEPTH_MIN_M,
    DEPTH_MAX_M,
    CAMERA_COVERAGE_MASK_ENABLED,
    CAMERA_COVERAGE_3D_STRIDE,
    CAMERA_COVERAGE_3D_DEPTH_SAMPLES_M,
    CAMERA_COVERAGE_MASK_ERODE_PX,
    CAMERA_VIEW_RECT_PAD_RATIO,
    CAMERA_VIEW_RECT_PAD_MIN_PX,
    CameraIntrinsics,
    COLOR_W,
    COLOR_H,
)
from flashsight.utils.mask import keep_largest_component

# Global mutable references used by map_view_xy_to_source_xy.
# These are set from main.py at runtime.
camera_view_crop_for_input_xywh: tuple[int, int, int, int] | None = None
camera_view_frame_for_input_wh: tuple[int, int] | None = None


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
    from flashsight.texture.generator import apply_projector_fill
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
