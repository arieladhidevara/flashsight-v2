from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from flashsight.calibration.io import (
    load_projector_3d_calibration,
    save_projector_3d_calibration,
    solve_projection_matrix_cam3d_to_proj,
)
from flashsight.capture.realsense import grab_aligned_color_depth
from flashsight.config import (
    DEPTH_MIN_M,
    DEPTH_MAX_M,
    MAIN_WIN,
    PROJ_WIN,
    MAX_TIMEOUT_STREAK,
    PROJ3D_GRID_COLS,
    PROJ3D_GRID_ROWS,
    PROJ3D_MARGIN_RATIO,
    PROJ3D_DOT_RADIUS,
    PROJ3D_SETTLE_FRAMES,
    PROJ3D_BASELINE_FRAMES,
    PROJ3D_CAPTURE_FRAMES,
    PROJ3D_MAX_RETRY_PER_POINT,
    PROJ3D_MIN_POINTS,
    PROJ3D_DIFF_ABS_THRESH,
    PROJ3D_DIFF_REL_THRESH,
    PROJ3D_MIN_BLOB_AREA,
    CameraIntrinsics,
)
from flashsight.utils.mask import sample_depth_near_pixel


def get_projector_output_size(fallback_w: int, fallback_h: int) -> tuple[int, int]:
    if hasattr(cv2, "getWindowImageRect"):
        try:
            _x, _y, w, h = cv2.getWindowImageRect(PROJ_WIN)
            if w > 32 and h > 32:
                return int(w), int(h)
        except cv2.error:
            pass
    return fallback_w, fallback_h


def build_projector_dot_grid_points(projector_w: int, projector_h: int) -> np.ndarray:
    margin = max(12, int(round(min(projector_w, projector_h) * PROJ3D_MARGIN_RATIO)))
    xs = np.linspace(margin, projector_w - 1 - margin, PROJ3D_GRID_COLS, dtype=np.float32)
    ys = np.linspace(margin, projector_h - 1 - margin, PROJ3D_GRID_ROWS, dtype=np.float32)
    pts: list[list[float]] = []
    for r, y in enumerate(ys):
        xs_row = xs if (r % 2 == 0) else xs[::-1]
        for x in xs_row:
            pts.append([float(x), float(y)])
    return np.array(pts, dtype=np.float32)


def render_projector_dot_frame(
    projector_w: int,
    projector_h: int,
    points: np.ndarray,
    active_idx: int,
) -> np.ndarray:
    img = np.zeros((projector_h, projector_w, 3), dtype=np.uint8)
    for i, p in enumerate(points.astype(np.int32)):
        center = (int(p[0]), int(p[1]))
        if i == active_idx:
            cv2.circle(img, center, PROJ3D_DOT_RADIUS, (255, 255, 255), -1)
            cv2.circle(img, center, max(2, PROJ3D_DOT_RADIUS // 3), (0, 0, 0), -1)
        else:
            cv2.circle(img, center, 2, (45, 45, 45), -1)
    cv2.putText(
        img,
        f"3D Calib Dot {active_idx + 1}/{len(points)}",
        (40, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (200, 200, 200),
        2,
    )
    return img


def detect_projected_dot_center(base_bgr: np.ndarray, lit_bgr: np.ndarray) -> tuple[int | None, int | None, float]:
    diff = np.clip(lit_bgr.astype(np.float32) - base_bgr.astype(np.float32), 0.0, 255.0).astype(np.uint8)
    diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    peak = float(np.max(diff_gray))
    if peak < PROJ3D_DIFF_ABS_THRESH:
        return None, None, peak

    thr = max(PROJ3D_DIFF_ABS_THRESH, PROJ3D_DIFF_REL_THRESH * peak)
    _, bw = cv2.threshold(diff_gray, thr, 255, cv2.THRESH_BINARY)
    bw = cv2.morphologyEx(
        bw,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=1,
    )
    bw = cv2.morphologyEx(
        bw,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        iterations=1,
    )

    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None, peak
    best = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(best))
    if area < PROJ3D_MIN_BLOB_AREA:
        return None, None, peak

    m = cv2.moments(best)
    if m["m00"] <= 1e-5:
        return None, None, peak
    cx = int(round(m["m10"] / m["m00"]))
    cy = int(round(m["m01"] / m["m00"]))
    return cx, cy, peak


def run_auto_3d_projector_calibration(
    pipeline: object,
    align: object,
    projector_w: int,
    projector_h: int,
    depth_scale: float,
    camera_intr: CameraIntrinsics,
) -> tuple[np.ndarray | None, str]:
    proj_points = build_projector_dot_grid_points(projector_w, projector_h)
    cam_points_3d: list[list[float]] = []
    proj_points_used: list[list[float]] = []
    timeout_streak = 0

    print("\n3D projector calibration (auto dot-grid):")
    print("  Pastikan permukaan target terlihat kamera + kena projector.")
    print("  Jangan gerakkan kamera/proyektor selama kalibrasi.")
    print("  Q/Esc: cancel  H: fallback ke homography")

    for idx, p in enumerate(proj_points):
        matched = False
        for _attempt in range(PROJ3D_MAX_RETRY_PER_POINT):
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                return None, "cancel"
            if key in (ord("h"), ord("H")):
                return None, "fallback"

            cv2.imshow(PROJ_WIN, np.zeros((projector_h, projector_w, 3), dtype=np.uint8))
            cv2.waitKey(1)

            base_frames: list[np.ndarray] = []
            for _ in range(PROJ3D_SETTLE_FRAMES + PROJ3D_BASELINE_FRAMES):
                frame, _depth = grab_aligned_color_depth(pipeline, align, depth_scale)
                if frame is None:
                    timeout_streak += 1
                    if timeout_streak >= MAX_TIMEOUT_STREAK:
                        print("ERROR: Repeated frame timeouts during 3D calibration.")
                        return None, "fallback"
                    continue
                timeout_streak = 0
                base_frames.append(frame.astype(np.float32))
            if len(base_frames) < PROJ3D_BASELINE_FRAMES:
                continue
            base = np.mean(base_frames[-PROJ3D_BASELINE_FRAMES:], axis=0).astype(np.uint8)

            dot_frame = render_projector_dot_frame(projector_w, projector_h, proj_points, idx)
            cv2.imshow(PROJ_WIN, dot_frame)
            cv2.waitKey(1)

            lit_frames: list[np.ndarray] = []
            depth_last: np.ndarray | None = None
            for _ in range(PROJ3D_SETTLE_FRAMES + PROJ3D_CAPTURE_FRAMES):
                frame, depth_m = grab_aligned_color_depth(pipeline, align, depth_scale)
                if frame is None or depth_m is None:
                    timeout_streak += 1
                    if timeout_streak >= MAX_TIMEOUT_STREAK:
                        print("ERROR: Repeated frame timeouts during 3D calibration.")
                        return None, "fallback"
                    continue
                timeout_streak = 0
                lit_frames.append(frame.astype(np.float32))
                depth_last = depth_m
            if len(lit_frames) < PROJ3D_CAPTURE_FRAMES or depth_last is None:
                continue
            lit = np.mean(lit_frames[-PROJ3D_CAPTURE_FRAMES:], axis=0).astype(np.uint8)

            cx, cy, peak = detect_projected_dot_center(base, lit)
            preview = lit.copy()
            cv2.putText(
                preview,
                f"3D Calib point {idx + 1}/{len(proj_points)}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )
            if cx is None or cy is None:
                cv2.putText(
                    preview,
                    f"Dot not detected (peak={peak:.1f})",
                    (15, 58),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    (0, 255, 255),
                    2,
                )
                cv2.imshow(MAIN_WIN, preview)
                cv2.waitKey(1)
                continue

            z = sample_depth_near_pixel(depth_last, cx, cy, radius=3)
            if z is None or not (DEPTH_MIN_M < float(z) < DEPTH_MAX_M):
                cv2.putText(
                    preview,
                    "Depth invalid at detected dot.",
                    (15, 58),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    (0, 255, 255),
                    2,
                )
                cv2.drawMarker(preview, (cx, cy), (0, 255, 255), markerType=cv2.MARKER_CROSS, markerSize=18, thickness=2)
                cv2.imshow(MAIN_WIN, preview)
                cv2.waitKey(1)
                continue

            x3 = ((float(cx) - camera_intr.ppx) / camera_intr.fx) * z
            y3 = ((float(cy) - camera_intr.ppy) / camera_intr.fy) * z
            cam_points_3d.append([x3, y3, float(z)])
            proj_points_used.append([float(p[0]), float(p[1])])
            matched = True

            cv2.drawMarker(preview, (cx, cy), (0, 255, 0), markerType=cv2.MARKER_CROSS, markerSize=18, thickness=2)
            cv2.putText(
                preview,
                f"Captured points: {len(cam_points_3d)}",
                (15, 58),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (0, 255, 0),
                2,
            )
            cv2.imshow(MAIN_WIN, preview)
            cv2.waitKey(1)
            break

        if not matched:
            cv2.imshow(PROJ_WIN, np.zeros((projector_h, projector_w, 3), dtype=np.uint8))
            cv2.waitKey(1)

    if len(cam_points_3d) < PROJ3D_MIN_POINTS:
        print(
            "WARNING: 3D calibration points too few "
            f"({len(cam_points_3d)}/{PROJ3D_MIN_POINTS}). Falling back to homography."
        )
        return None, "fallback"

    cam_arr = np.array(cam_points_3d, dtype=np.float32)
    proj_arr = np.array(proj_points_used, dtype=np.float32)
    proj_matrix, rmse = solve_projection_matrix_cam3d_to_proj(cam_arr, proj_arr)
    if proj_matrix is None:
        print("WARNING: failed to solve 3D projection matrix. Falling back to homography.")
        return None, "fallback"

    print(
        "3D projector calibration done | "
        f"points={len(cam_points_3d)} "
        f"reproj_rmse={rmse:.2f}px"
    )
    return proj_matrix, "ok"


def run_startup_projector_3d_calibration(
    pipeline: object,
    align: object,
    projector_w: int,
    projector_h: int,
    depth_scale: float,
    camera_intr: CameraIntrinsics,
    calib_json_path: Path,
    force_recalibrate: bool,
) -> tuple[np.ndarray | None, str]:
    if not force_recalibrate:
        cached = load_projector_3d_calibration(
            calib_json_path,
            expected_projector_w=projector_w,
            expected_projector_h=projector_h,
        )
        if cached is not None:
            print(f"Loaded cached 3D projector calibration: {calib_json_path.resolve()}")
            return cached, "ok"

    proj_matrix, status = run_auto_3d_projector_calibration(
        pipeline=pipeline,
        align=align,
        projector_w=projector_w,
        projector_h=projector_h,
        depth_scale=depth_scale,
        camera_intr=camera_intr,
    )
    if proj_matrix is not None:
        try:
            save_projector_3d_calibration(
                calib_json_path,
                proj_matrix=proj_matrix,
                camera_intr=camera_intr,
                projector_w=projector_w,
                projector_h=projector_h,
            )
            print(f"Saved 3D projector calibration: {calib_json_path.resolve()}")
        except Exception as e:
            print(f"WARNING: failed to save 3D calibration: {e}")
    return proj_matrix, status


__all__ = [
    "get_projector_output_size",
    "build_projector_dot_grid_points",
    "render_projector_dot_frame",
    "detect_projected_dot_center",
    "run_auto_3d_projector_calibration",
    "run_startup_projector_3d_calibration",
]

