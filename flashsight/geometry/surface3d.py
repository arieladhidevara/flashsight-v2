import cv2
import numpy as np

from flashsight.config import (
    DEPTH_MIN_M,
    DEPTH_MAX_M,
    GEOM_MAX_PLANES,
    GEOM_MAX_POINTS,
    GEOM_MIN_PLANE_POINTS,
    GEOM_RANSAC_ITERS,
    GEOM_RANSAC_DIST_M,
    MIN_MASK_AREA_PX,
    CameraIntrinsics,
)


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
