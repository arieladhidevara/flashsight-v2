from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from flashsight.config import CameraIntrinsics


def save_projector_3d_calibration(
    path: Path,
    proj_matrix: np.ndarray,
    camera_intr: CameraIntrinsics,
    projector_w: int,
    projector_h: int,
) -> None:
    payload = {
        "version": 1,
        "projector_w": int(projector_w),
        "projector_h": int(projector_h),
        "camera_intrinsics": {
            "fx": float(camera_intr.fx),
            "fy": float(camera_intr.fy),
            "ppx": float(camera_intr.ppx),
            "ppy": float(camera_intr.ppy),
        },
        "projection_matrix_cam3d_to_proj": proj_matrix.tolist(),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _build_projector_rescale_transform(
    saved_w: int,
    saved_h: int,
    expected_w: int,
    expected_h: int,
) -> np.ndarray | None:
    if saved_w <= 0 or saved_h <= 0 or expected_w <= 0 or expected_h <= 0:
        return None
    sx = float(expected_w) / float(saved_w)
    sy = float(expected_h) / float(saved_h)
    if (not np.isfinite(sx)) or (not np.isfinite(sy)) or sx <= 0.0 or sy <= 0.0:
        return None
    return np.array(
        [
            [sx, 0.0, 0.0],
            [0.0, sy, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def _maybe_rescale_projector_mapping(
    matrix: np.ndarray,
    *,
    saved_w: int | None,
    saved_h: int | None,
    expected_w: int | None,
    expected_h: int | None,
    calibration_label: str,
    path: Path,
) -> np.ndarray | None:
    if expected_w is None or expected_h is None:
        return matrix
    if not isinstance(saved_w, int) or not isinstance(saved_h, int):
        return matrix
    exp_w = int(expected_w)
    exp_h = int(expected_h)
    if saved_w == exp_w and saved_h == exp_h:
        return matrix

    scale_mat = _build_projector_rescale_transform(saved_w, saved_h, exp_w, exp_h)
    if scale_mat is None:
        return None

    sx = float(scale_mat[0, 0])
    sy = float(scale_mat[1, 1])
    print(
        f"WARNING: {calibration_label} resolution mismatch ({saved_w}x{saved_h} -> {exp_w}x{exp_h}) "
        f"for {path.resolve()}; applying cached calibration scale x={sx:.4f}, y={sy:.4f}."
    )
    return scale_mat @ matrix


def load_projector_3d_calibration(
    path: Path,
    expected_projector_w: int | None = None,
    expected_projector_h: int | None = None,
) -> np.ndarray | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None

    mat = payload.get("projection_matrix_cam3d_to_proj")
    if not isinstance(mat, list):
        return None
    arr = np.array(mat, dtype=np.float32)
    if arr.shape != (3, 4) or not np.all(np.isfinite(arr)):
        return None

    arr = _maybe_rescale_projector_mapping(
        arr,
        saved_w=payload.get("projector_w"),
        saved_h=payload.get("projector_h"),
        expected_w=expected_projector_w,
        expected_h=expected_projector_h,
        calibration_label="3D calibration",
        path=path,
    )
    if arr is None:
        return None
    return arr


def save_homography_calibration(
    path: Path,
    homography_cam_to_proj: np.ndarray,
    projector_w: int,
    projector_h: int,
) -> None:
    payload = {
        "version": 1,
        "projector_w": int(projector_w),
        "projector_h": int(projector_h),
        "homography_cam_to_proj": homography_cam_to_proj.tolist(),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_homography_calibration(
    path: Path,
    expected_projector_w: int | None = None,
    expected_projector_h: int | None = None,
) -> np.ndarray | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None

    mat = payload.get("homography_cam_to_proj")
    if not isinstance(mat, list):
        return None
    arr = np.array(mat, dtype=np.float32)
    if arr.shape != (3, 3) or not np.all(np.isfinite(arr)):
        return None

    arr = _maybe_rescale_projector_mapping(
        arr,
        saved_w=payload.get("projector_w"),
        saved_h=payload.get("projector_h"),
        expected_w=expected_projector_w,
        expected_h=expected_projector_h,
        calibration_label="Homography calibration",
        path=path,
    )
    if arr is None:
        return None
    return arr


def _normalize_points_2d(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centroid = np.mean(pts, axis=0)
    centered = pts - centroid
    mean_dist = float(np.mean(np.sqrt(np.sum(centered * centered, axis=1))))
    scale = np.sqrt(2.0) / max(1e-6, mean_dist)
    t = np.array(
        [
            [scale, 0.0, -scale * centroid[0]],
            [0.0, scale, -scale * centroid[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    pts_h = np.concatenate([pts, np.ones((pts.shape[0], 1), dtype=np.float64)], axis=1)
    pts_n = (t @ pts_h.T).T
    return pts_n[:, :2], t


def _normalize_points_3d(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centroid = np.mean(pts, axis=0)
    centered = pts - centroid
    mean_dist = float(np.mean(np.sqrt(np.sum(centered * centered, axis=1))))
    scale = np.sqrt(3.0) / max(1e-6, mean_dist)
    t = np.array(
        [
            [scale, 0.0, 0.0, -scale * centroid[0]],
            [0.0, scale, 0.0, -scale * centroid[1]],
            [0.0, 0.0, scale, -scale * centroid[2]],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    pts_h = np.concatenate([pts, np.ones((pts.shape[0], 1), dtype=np.float64)], axis=1)
    pts_n = (t @ pts_h.T).T
    return pts_n[:, :3], t


def solve_projection_matrix_cam3d_to_proj(cam_pts_3d: np.ndarray, proj_pts_2d: np.ndarray) -> tuple[np.ndarray | None, float]:
    if cam_pts_3d.shape[0] < 6 or proj_pts_2d.shape[0] != cam_pts_3d.shape[0]:
        return None, float("inf")

    cam_n, t3 = _normalize_points_3d(cam_pts_3d.astype(np.float64))
    proj_n, t2 = _normalize_points_2d(proj_pts_2d.astype(np.float64))

    rows = []
    for i in range(cam_n.shape[0]):
        x, y, z = cam_n[i]
        u, v = proj_n[i]
        rows.append([x, y, z, 1.0, 0.0, 0.0, 0.0, 0.0, -u * x, -u * y, -u * z, -u])
        rows.append([0.0, 0.0, 0.0, 0.0, x, y, z, 1.0, -v * x, -v * y, -v * z, -v])
    a = np.array(rows, dtype=np.float64)

    try:
        _, _, vt = np.linalg.svd(a)
    except np.linalg.LinAlgError:
        return None, float("inf")

    p_n = vt[-1].reshape(3, 4)
    try:
        p = np.linalg.inv(t2) @ p_n @ t3
    except np.linalg.LinAlgError:
        return None, float("inf")

    scale = float(np.linalg.norm(p[2, :3]))
    if scale > 1e-9:
        p = p / scale

    pts4 = np.concatenate([cam_pts_3d.astype(np.float64), np.ones((cam_pts_3d.shape[0], 1), dtype=np.float64)], axis=1).T
    uvw = p @ pts4
    w = uvw[2, :]
    good = np.isfinite(w) & (np.abs(w) > 1e-9)
    if not np.any(good):
        return None, float("inf")

    pred_u = uvw[0, good] / w[good]
    pred_v = uvw[1, good] / w[good]
    gt = proj_pts_2d[good]
    err = np.sqrt((pred_u - gt[:, 0]) ** 2 + (pred_v - gt[:, 1]) ** 2)
    rmse = float(np.sqrt(np.mean(err * err)))
    return p.astype(np.float32), rmse
