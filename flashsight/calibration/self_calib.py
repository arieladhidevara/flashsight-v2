"""
Self-Calibrating Dynamic Projection Mapping
Based on: Ibrahim et al., "Self-Calibrating Dynamic Projection Mapping System
for Dynamic, Deformable Surfaces with Jitter Correction and Occlusion Handling"
ISMAR 2023.

Projects ArUCo markers onto a moving/deformable surface and uses the captured
RGB-D data to automatically calibrate the projector-camera system without any
physical calibration props.

Pipeline:
  1. Project multiple grids of ArUCo markers onto the surface.
  2. Detect markers in RGB frames; get 3D coords from aligned depth.
  3. Calibrate camera intrinsics by minimising reprojection error.
  4. Estimate projector pose (coarse) via plane fitting on grouped 3D points.
  5. Refine projector intrinsics + extrinsics via non-linear least squares.
  6. Return 3x4 projection matrix compatible with FlashSight's pipeline.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import cv2
import numpy as np
from scipy.optimize import least_squares

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

ARUCO_DICT_ID         = cv2.aruco.DICT_4X4_250  # supports up to 250 unique IDs
NUM_GRIDS             = 3      # number of different grid layouts
GRID_COLS             = 6      # ArUCo marker columns per grid
GRID_ROWS             = 4      # ArUCo marker rows per grid
MARGIN_RATIO          = 0.07   # border margin (fraction of projector dimension)
MARKER_GAP_RATIO      = 0.15   # gap between markers (fraction of cell size)
MIN_CAPTURES_PER_GRID = 3      # minimum captures before user can advance to next grid
MIN_CORRESPONDENCES   = 40     # minimum total 2D-3D-2D correspondences needed
DEPTH_MIN_M           = 0.20   # minimum valid depth (m)
DEPTH_MAX_M           = 6.0    # maximum valid depth (m)
DEPTH_WINDOW          = 3      # pixel radius for depth median sampling
REPROJ_WARN_PX        = 8.0    # reprojection error threshold for user warning


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class Correspondence:
    """One 2D-3D-2D correspondence: camera 2D, camera-space 3D, projector 2D."""
    cam_pt:   tuple[float, float]           # (cx, cy) in camera image
    world_pt: tuple[float, float, float]    # (X, Y, Z) in camera coordinate space
    proj_pt:  tuple[float, float]           # (px, py) in projector image
    proj_row: int                           # projector marker row index
    proj_col: int                           # projector marker column index


@dataclass
class SelfCalibResult:
    """Output of the self-calibration pipeline."""
    P: np.ndarray                   # 3x4 projection matrix (cam3d -> proj2d)
    camera_K: np.ndarray            # 3x3 refined camera intrinsics
    camera_dist: np.ndarray         # refined camera distortion (5 coeffs)
    proj_K: np.ndarray              # 3x3 projector intrinsics
    proj_dist: np.ndarray           # projector distortion (5 coeffs)
    proj_R: np.ndarray              # 3x3 projector rotation (camera -> projector)
    proj_T: np.ndarray              # 3x1 projector translation
    reprojection_rmse_px: float     # final projector reprojection RMSE (pixels)
    num_correspondences: int        # total number of correspondences used


# ---------------------------------------------------------------------------
# Core calibrator
# ---------------------------------------------------------------------------

class SelfCalibrator:
    """
    Automated projector-camera calibration using ArUCo markers projected
    onto a moving or deformable surface.

    The surface movement is *beneficial*: it provides 3D variation which is
    required to disambiguate projector extrinsics (the plane-fitting method
    is degenerate for a completely static, flat surface).
    """

    def __init__(self, projector_w: int, projector_h: int) -> None:
        self.proj_w = projector_w
        self.proj_h = projector_h
        self._aruco_dict   = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_ID)

        # Tuned for projected markers captured by camera:
        # - larger adaptive threshold window for projected light variation
        # - more lenient perimeter/area limits for markers at various sizes
        # - subpixel corner refinement for accuracy
        params = cv2.aruco.DetectorParameters()
        params.adaptiveThreshWinSizeMin  = 5
        params.adaptiveThreshWinSizeMax  = 25
        params.adaptiveThreshWinSizeStep = 4
        params.adaptiveThreshConstant    = 7
        params.minMarkerPerimeterRate    = 0.02
        params.maxMarkerPerimeterRate    = 4.0
        params.polygonalApproxAccuracyRate = 0.05
        params.errorCorrectionRate       = 0.8
        params.cornerRefinementMethod    = cv2.aruco.CORNER_REFINE_SUBPIX
        params.cornerRefinementWinSize   = 5
        self._aruco_params = params
        self._detector     = cv2.aruco.ArucoDetector(self._aruco_dict, self._aruco_params)

    # ------------------------------------------------------------------
    # Grid generation
    # ------------------------------------------------------------------

    def _build_grid(
        self, grid_idx: int
    ) -> tuple[np.ndarray, dict[int, list[tuple[float, float]]], int]:
        """
        Build a projector image containing a grid of ArUCo markers.

        Returns:
            proj_img          – BGR image to display on projector
            corner_map        – {marker_id: [tl, tr, br, bl] in projector px}
            id_offset         – starting marker ID for this grid
        """
        w, h = self.proj_w, self.proj_h
        mx = int(w * MARGIN_RATIO)
        my = int(h * MARGIN_RATIO)

        # Cell size so all markers fit inside the margin-reduced area
        cell_w = (w - 2 * mx) // GRID_COLS
        cell_h = (h - 2 * my) // GRID_ROWS
        gap_w  = max(4, int(cell_w * MARKER_GAP_RATIO))
        gap_h  = max(4, int(cell_h * MARKER_GAP_RATIO))
        ms_w   = cell_w - gap_w   # marker size in x
        ms_h   = cell_h - gap_h   # marker size in y
        ms     = min(ms_w, ms_h, 120)  # square, capped
        ms     = max(ms, 24)

        img       = np.full((h, w, 3), 255, dtype=np.uint8)   # white bg — needed for ArUCo border detection
        id_offset = grid_idx * GRID_ROWS * GRID_COLS
        corner_map: dict[int, list[tuple[float, float]]] = {}

        for row in range(GRID_ROWS):
            for col in range(GRID_COLS):
                mid = id_offset + row * GRID_COLS + col

                x0 = mx + col * cell_w + (cell_w - ms) // 2
                y0 = my + row * cell_h + (cell_h - ms) // 2

                marker_gray = np.zeros((ms, ms), dtype=np.uint8)
                cv2.aruco.generateImageMarker(self._aruco_dict, mid, ms, marker_gray)

                img[y0:y0+ms, x0:x0+ms, 0] = marker_gray
                img[y0:y0+ms, x0:x0+ms, 1] = marker_gray
                img[y0:y0+ms, x0:x0+ms, 2] = marker_gray

                # Record projector-space corners (tl, tr, br, bl)
                corner_map[mid] = [
                    (float(x0),      float(y0)),
                    (float(x0 + ms), float(y0)),
                    (float(x0 + ms), float(y0 + ms)),
                    (float(x0),      float(y0 + ms)),
                ]

        # Overlay guidance text
        cv2.putText(
            img,
            f"Self-Calibrate  (grid {grid_idx + 1}/{NUM_GRIDS})",
            (20, h - 40),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (160, 160, 255), 2, cv2.LINE_AA,
        )
        cv2.putText(
            img,
            "Move / deform the surface for best results  |  ESC to cancel",
            (20, h - 16),
            cv2.FONT_HERSHEY_SIMPLEX, 0.40, (110, 110, 180), 1, cv2.LINE_AA,
        )
        return img, corner_map, id_offset

    # ------------------------------------------------------------------
    # Detection helpers
    # ------------------------------------------------------------------

    def _detect_markers(
        self, bgr: np.ndarray
    ) -> tuple[list[int], list[np.ndarray]]:
        """Detect ArUCo markers; return (ids, corner_arrays)."""
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        corners_raw, ids_raw, _ = self._detector.detectMarkers(gray)
        if ids_raw is None:
            return [], []
        ids     = [int(i[0]) for i in ids_raw]
        corners = [c[0] for c in corners_raw]   # each shape (4, 2)
        return ids, corners

    def _sample_depth(
        self, depth_m: np.ndarray, x: float, y: float
    ) -> Optional[float]:
        """Median depth in a small window around (x, y). None if no valid data."""
        h, w = depth_m.shape
        xi, yi = int(round(x)), int(round(y))
        x0 = max(0, xi - DEPTH_WINDOW)
        x1 = min(w, xi + DEPTH_WINDOW + 1)
        y0 = max(0, yi - DEPTH_WINDOW)
        y1 = min(h, yi + DEPTH_WINDOW + 1)
        patch = depth_m[y0:y1, x0:x1]
        valid = patch[(patch > DEPTH_MIN_M) & (patch < DEPTH_MAX_M)]
        if len(valid) == 0:
            return None
        return float(np.median(valid))

    @staticmethod
    def _backproject(
        cx: float, cy: float, z: float, K: np.ndarray
    ) -> tuple[float, float, float]:
        """Pinhole back-projection: camera pixel + depth -> 3D point."""
        X = (cx - K[0, 2]) * z / K[0, 0]
        Y = (cy - K[1, 2]) * z / K[1, 1]
        return (X, Y, z)

    # ------------------------------------------------------------------
    # Step 1 – Collect correspondences
    # ------------------------------------------------------------------

    def collect_correspondences(
        self,
        capture_fn:       Callable[[], Optional[tuple[np.ndarray, np.ndarray]]],
        show_fn:          Callable[[np.ndarray], None],
        wait_fn:          Callable[[int], int],
        camera_K:         np.ndarray,
        pop_actions_fn:   Callable[[], list[dict]],
        update_frames_fn: Callable[[np.ndarray], None],
        update_state_fn:  Callable[[dict], None],
        status_fn:        Optional[Callable[[str], None]] = None,
    ) -> list[Correspondence]:
        """
        Web-UI-driven manual capture.

        The web UI shows a panel with:
          • Capture  – snapshot current box position → adds correspondences
          • Next →   – advance to next grid (enabled after MIN_CAPTURES_PER_GRID)
          • Cancel   – abort

        Actions polled from pop_actions_fn:
          "self_calib_capture"  – take a snapshot
          "self_calib_next"     – next grid / finish
          "self_calib_cancel"   – abort

        State pushed via update_state_fn:
          self_calib_active, self_calib_grid, self_calib_captures,
          self_calib_total_pts, self_calib_markers, self_calib_depth,
          self_calib_can_next
        """
        def log(msg: str) -> None:
            print(f"[SelfCalib] {msg}")
            if status_fn:
                status_fn(msg)

        def push_state(grid_idx: int, n_captured: int, markers: int,
                       depth_str: str, can_next: bool) -> None:
            update_state_fn({
                "self_calib_active":    True,
                "self_calib_grid":      grid_idx + 1,
                "self_calib_captures":  n_captured,
                "self_calib_total_pts": len(correspondences),
                "self_calib_markers":   markers,
                "self_calib_depth":     depth_str,
                "self_calib_can_next":  can_next,
            })

        correspondences: list[Correspondence] = []
        last_bgr:    Optional[np.ndarray] = None
        last_depth_m: Optional[np.ndarray] = None
        last_ids:    list = []
        last_corners: list = []

        for grid_idx in range(NUM_GRIDS):
            proj_img, corner_map, id_offset = self._build_grid(grid_idx)
            show_fn(proj_img)
            wait_fn(500)

            n_captured = 0
            log(f"Grid {grid_idx + 1}/{NUM_GRIDS}: move box to a position then click Capture "
                f"(min {MIN_CAPTURES_PER_GRID} captures, then Next Grid)")

            while True:
                wait_fn(30)

                # Refresh camera frame continuously for live feed
                result = capture_fn()
                if result is not None:
                    last_bgr, last_depth_m = result
                    last_ids, last_corners = self._detect_markers(last_bgr)

                # Compute depth from detected markers
                depths: list[float] = []
                if last_depth_m is not None:
                    for corners_cam in last_corners:
                        for ci in range(4):
                            z = self._sample_depth(last_depth_m,
                                                   float(corners_cam[ci][0]),
                                                   float(corners_cam[ci][1]))
                            if z is not None:
                                depths.append(z)
                depth_str = f"{np.mean(depths):.2f} m" if depths else "---"

                # Draw detected markers onto camera preview and push to web feed
                if last_bgr is not None:
                    preview = last_bgr.copy()
                    if last_ids:
                        cv2.aruco.drawDetectedMarkers(
                            preview, [np.array([c]) for c in last_corners]
                        )
                    update_frames_fn(preview)

                can_next = n_captured >= MIN_CAPTURES_PER_GRID
                push_state(grid_idx, n_captured, len(last_ids), depth_str, can_next)

                # Poll web UI actions
                for action in pop_actions_fn():
                    aname = action.get("action", "")

                    if aname == "self_calib_cancel":
                        log("Canceled from web UI.")
                        update_state_fn({"self_calib_active": False})
                        return []

                    elif aname == "self_calib_next":
                        if not can_next:
                            log(f"  Need {MIN_CAPTURES_PER_GRID} captures first "
                                f"(have {n_captured}).")
                        else:
                            log(f"  Grid {grid_idx + 1} done: {n_captured} captures.")
                            break  # inner for-loop break only; need to break while too

                    elif aname == "self_calib_capture":
                        if last_bgr is None or last_depth_m is None:
                            log("  No frame yet — try again.")
                            continue

                        ids, corners_list = self._detect_markers(last_bgr)
                        n_added = 0
                        for mid, corners_cam in zip(ids, corners_list):
                            if mid not in corner_map:
                                continue
                            proj_corners = corner_map[mid]
                            local_id = mid - id_offset
                            mrow = local_id // GRID_COLS
                            mcol = local_id % GRID_COLS
                            for ci in range(4):
                                cx = float(corners_cam[ci][0])
                                cy = float(corners_cam[ci][1])
                                px, py = proj_corners[ci]
                                z = self._sample_depth(last_depth_m, cx, cy)
                                if z is None:
                                    continue
                                world = self._backproject(cx, cy, z, camera_K)
                                correspondences.append(Correspondence(
                                    cam_pt=(cx, cy),
                                    world_pt=world,
                                    proj_pt=(px, py),
                                    proj_row=mrow,
                                    proj_col=mcol,
                                ))
                                n_added += 1

                        n_captured += 1
                        if n_added > 0:
                            log(f"  Capture #{n_captured}: +{n_added} pts "
                                f"at {depth_str}  (total: {len(correspondences)})")
                        else:
                            log(f"  Capture #{n_captured}: no markers on box — "
                                f"make sure projected grid covers the box surface.")
                else:
                    continue   # no self_calib_next → keep inner while running
                break           # self_calib_next was pressed → exit while

        update_state_fn({"self_calib_active": False})
        return correspondences

    # ------------------------------------------------------------------
    # Step 2 – Camera calibration
    # ------------------------------------------------------------------

    def calibrate_camera(
        self,
        correspondences: list[Correspondence],
        camera_K_init:   np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """
        Refine camera intrinsics and distortion from depth-anchored correspondences.

        Minimises reprojection error:
            Σ ||ci - project(di; Kc, Dc)||²
        where the extrinsic is identity (camera at origin).

        Returns (K_refined, dist_coeffs [5], rmse_px).
        """
        pts_3d = np.array([c.world_pt for c in correspondences], dtype=np.float64)
        pts_2d = np.array([c.cam_pt  for c in correspondences], dtype=np.float64)

        rvec0 = np.zeros(3, dtype=np.float64)
        tvec0 = np.zeros(3, dtype=np.float64)

        def _residuals(params: np.ndarray) -> np.ndarray:
            fx, fy, cx, cy = params[:4]
            dist = params[4:9]
            K    = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
            proj, _ = cv2.projectPoints(
                pts_3d.reshape(-1, 1, 3), rvec0, tvec0, K, dist
            )
            return (proj.reshape(-1, 2) - pts_2d).ravel()

        p0 = np.array([
            camera_K_init[0, 0], camera_K_init[1, 1],
            camera_K_init[0, 2], camera_K_init[1, 2],
            0.0, 0.0, 0.0, 0.0, 0.0,
        ], dtype=np.float64)

        try:
            res    = least_squares(_residuals, p0, method="lm", max_nfev=2000)
            params = res.x
        except Exception:
            params = p0

        fx, fy, cx, cy = params[:4]
        dist = params[4:9]
        K_ref = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)

        proj, _ = cv2.projectPoints(
            pts_3d.reshape(-1, 1, 3), rvec0, tvec0, K_ref, dist
        )
        rmse = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - pts_2d) ** 2, axis=1))))
        return K_ref, dist, rmse

    # ------------------------------------------------------------------
    # Step 3 – Coarse projector estimation (plane fitting)
    # ------------------------------------------------------------------

    @staticmethod
    def _fit_plane(
        pts: np.ndarray,
    ) -> Optional[tuple[np.ndarray, float]]:
        """
        Fit best plane through N>=3 3D points via SVD.
        Returns (unit_normal, offset) where normal·x = offset.
        """
        if len(pts) < 3:
            return None
        centroid = pts.mean(axis=0)
        _, _, Vt = np.linalg.svd(pts - centroid, full_matrices=False)
        n = Vt[-1]
        return n, float(n @ centroid)

    @staticmethod
    def _planes_line_direction(
        planes: list[tuple[np.ndarray, float]],
    ) -> np.ndarray:
        """
        Direction shared by a set of planes (smallest eigenvector of Σ n n^T).
        """
        M = sum(np.outer(n, n) for n, _ in planes)
        _, _, Vt = np.linalg.svd(M)
        return Vt[-1]

    @staticmethod
    def _planes_intersection_point(
        planes: list[tuple[np.ndarray, float]],
    ) -> Optional[np.ndarray]:
        """Least-squares intersection of multiple planes: argmin Σ(n·x - d)²."""
        if len(planes) < 3:
            return None
        N = np.array([p[0] for p in planes], dtype=np.float64)
        d = np.array([p[1] for p in planes], dtype=np.float64)
        try:
            x, _, _, _ = np.linalg.lstsq(N, d, rcond=None)
            return x
        except np.linalg.LinAlgError:
            return None

    def estimate_projector_coarse(
        self,
        correspondences: list[Correspondence],
    ) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """
        Coarse projector extrinsic and intrinsic estimation via plane fitting.

        Following the paper:
          • 3D points sharing a projector row -> lie on a plane
          • Intersection of all row-planes -> X-axis of projector
          • Intersection of all col-planes -> Y-axis of projector
          • Z = X × Y
          • COP (T_p) = intersection of all row/col/diagonal planes

        Returns (K0, R0, T0) or None if insufficient data.
        """
        by_row: dict[int, list[np.ndarray]] = {}
        by_col: dict[int, list[np.ndarray]] = {}
        by_diag_m: dict[int, list[np.ndarray]] = {}   # row - col
        by_diag_p: dict[int, list[np.ndarray]] = {}   # row + col

        for c in correspondences:
            p = np.array(c.world_pt, dtype=np.float64)
            by_row.setdefault(c.proj_row, []).append(p)
            by_col.setdefault(c.proj_col, []).append(p)
            by_diag_m.setdefault(c.proj_row - c.proj_col, []).append(p)
            by_diag_p.setdefault(c.proj_row + c.proj_col, []).append(p)

        min_pts = 4

        row_planes = [
            pl for pts in by_row.values()
            if len(pts) >= min_pts
            for pl in [self._fit_plane(np.array(pts))]
            if pl is not None
        ]
        col_planes = [
            pl for pts in by_col.values()
            if len(pts) >= min_pts
            for pl in [self._fit_plane(np.array(pts))]
            if pl is not None
        ]

        if len(row_planes) < 2 or len(col_planes) < 2:
            return None

        # Projector axes
        x_axis = self._planes_line_direction(row_planes)
        y_axis = self._planes_line_direction(col_planes)
        z_axis = np.cross(x_axis, y_axis)
        norm   = np.linalg.norm(z_axis)
        if norm < 1e-6:
            return None
        z_axis /= norm
        y_axis  = np.cross(z_axis, x_axis)
        y_axis /= (np.linalg.norm(y_axis) + 1e-12)
        x_axis /= (np.linalg.norm(x_axis) + 1e-12)
        R0 = np.stack([x_axis, y_axis, z_axis], axis=1)   # cols = axes

        # COP: intersection of all planes
        all_planes = row_planes + col_planes
        for group in [by_diag_m, by_diag_p]:
            for pts in group.values():
                if len(pts) >= min_pts:
                    pl = self._fit_plane(np.array(pts))
                    if pl is not None:
                        all_planes.append(pl)

        T0_vec = self._planes_intersection_point(all_planes)
        if T0_vec is None:
            return None
        T0 = T0_vec.reshape(3, 1)

        # Estimate projector intrinsics (assume zero distortion initially)
        pts_3d   = np.array([c.world_pt for c in correspondences], dtype=np.float64)
        pts_2d_p = np.array([c.proj_pt  for c in correspondences], dtype=np.float64)
        pts_proj = (R0 @ pts_3d.T).T + T0_vec   # (N, 3) in projector space

        Zi    = pts_proj[:, 2]
        valid = Zi > 0.01
        if not np.any(valid):
            return None

        xi_n  = pts_proj[valid, 0] / Zi[valid]
        yi_n  = pts_proj[valid, 1] / Zi[valid]
        pi_x  = pts_2d_p[valid, 0]
        pi_y  = pts_2d_p[valid, 1]

        Ax = np.stack([xi_n, np.ones_like(xi_n)], axis=1)
        Ay = np.stack([yi_n, np.ones_like(yi_n)], axis=1)
        try:
            px, _, _, _ = np.linalg.lstsq(Ax, pi_x, rcond=None)
            py, _, _, _ = np.linalg.lstsq(Ay, pi_y, rcond=None)
        except np.linalg.LinAlgError:
            px = np.array([float(self.proj_w) * 0.9, float(self.proj_w) / 2])
            py = np.array([float(self.proj_h) * 0.9, float(self.proj_h) / 2])

        K0 = np.array([
            [abs(px[0]), 0.0,       px[1]],
            [0.0,        abs(py[0]), py[1]],
            [0.0,        0.0,        1.0  ],
        ], dtype=np.float64)

        return K0, R0, T0

    # ------------------------------------------------------------------
    # Step 4 – Projector parameter refinement
    # ------------------------------------------------------------------

    def refine_projector(
        self,
        correspondences: list[Correspondence],
        K0: np.ndarray,
        R0: np.ndarray,
        T0: np.ndarray,
    ) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]:
        """
        Non-linear refinement of projector intrinsics + extrinsics.

        Minimises Σ ||pi - project(di; Kp, Dp, Rp, Tp)||²

        Returns (K_proj, dist_proj [5], R_proj, T_proj, rmse_px) or None.
        """
        pts_3d   = np.array([c.world_pt for c in correspondences], dtype=np.float64)
        pts_2d_p = np.array([c.proj_pt  for c in correspondences], dtype=np.float64)

        rvec0, _ = cv2.Rodrigues(R0)
        p0 = np.concatenate([
            [K0[0, 0], K0[1, 1], K0[0, 2], K0[1, 2]],
            [0.0, 0.0, 0.0, 0.0, 0.0],   # distortion
            rvec0.ravel(),
            T0.ravel(),
        ])

        def _residuals(params: np.ndarray) -> np.ndarray:
            fx, fy, cx, cy = params[:4]
            dist  = params[4:9]
            rvec  = params[9:12].reshape(3, 1)
            tvec  = params[12:15].reshape(3, 1)
            K     = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
            proj, _ = cv2.projectPoints(pts_3d.reshape(-1, 1, 3), rvec, tvec, K, dist)
            return (proj.reshape(-1, 2) - pts_2d_p).ravel()

        try:
            res    = least_squares(
                _residuals, p0,
                method="lm",
                max_nfev=8000,
                ftol=1e-8,
                xtol=1e-8,
            )
            params = res.x
        except Exception as exc:
            print(f"[SelfCalib] Refinement failed: {exc}")
            return None

        fx, fy, cx, cy = params[:4]
        dist  = params[4:9]
        rvec  = params[9:12].reshape(3, 1)
        tvec  = params[12:15].reshape(3, 1)
        K_ref = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
        R_ref, _ = cv2.Rodrigues(rvec)
        T_ref    = tvec

        proj, _ = cv2.projectPoints(pts_3d.reshape(-1, 1, 3), rvec, tvec, K_ref, dist)
        rmse = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - pts_2d_p) ** 2, axis=1))))
        return K_ref, dist, R_ref, T_ref, rmse

    # ------------------------------------------------------------------
    # Full pipeline
    # ------------------------------------------------------------------

    def run(
        self,
        capture_fn:       Callable[[], Optional[tuple[np.ndarray, np.ndarray]]],
        show_fn:          Callable[[np.ndarray], None],
        wait_fn:          Callable[[int], int],
        camera_K:         np.ndarray,
        frame_size:       tuple[int, int],
        pop_actions_fn:   Callable[[], list[dict]],
        update_frames_fn: Callable[[np.ndarray], None],
        update_state_fn:  Callable[[dict], None],
        status_fn:        Optional[Callable[[str], None]] = None,
    ) -> Optional[SelfCalibResult]:
        """
        Run the full self-calibration pipeline.

        Returns SelfCalibResult on success, None on failure or cancellation.
        """
        def log(msg: str) -> None:
            print(f"[SelfCalib] {msg}")
            if status_fn:
                status_fn(msg)

        log("Starting self-calibration pipeline...")

        # 1. Collect correspondences
        corr = self.collect_correspondences(
            capture_fn=capture_fn,
            show_fn=show_fn,
            wait_fn=wait_fn,
            camera_K=camera_K,
            pop_actions_fn=pop_actions_fn,
            update_frames_fn=update_frames_fn,
            update_state_fn=update_state_fn,
            status_fn=status_fn,
        )
        if not corr:
            log("No correspondences collected (canceled or no detections).")
            return None
        if len(corr) < MIN_CORRESPONDENCES:
            log(
                f"Too few correspondences: {len(corr)} < {MIN_CORRESPONDENCES}. "
                "Ensure the surface has enough 3D variation (deformation / movement)."
            )
            return None
        log(f"Collected {len(corr)} correspondences across {NUM_GRIDS} grids.")

        # 2. Camera calibration
        log("Refining camera intrinsics...")
        cam_K, cam_dist, cam_rmse = self.calibrate_camera(corr, camera_K)
        log(f"Camera reprojection RMSE: {cam_rmse:.3f} px")

        # 3. Coarse projector estimation
        log("Estimating projector parameters (plane fitting)...")
        coarse = self.estimate_projector_coarse(corr)
        if coarse is None:
            log(
                "Coarse projector estimation failed. "
                "The surface may be too flat or stationary – "
                "move/deform it more during calibration."
            )
            return None
        K0, R0, T0 = coarse
        log(f"Coarse projector COP: {T0.ravel()}")

        # 4. Refine projector parameters
        log("Refining projector parameters (non-linear optimisation)...")
        refined = self.refine_projector(corr, K0, R0, T0)
        if refined is None:
            log("Projector refinement failed.")
            return None
        K_proj, dist_proj, R_proj, T_proj, proj_rmse = refined
        log(f"Projector reprojection RMSE: {proj_rmse:.3f} px")

        if proj_rmse > REPROJ_WARN_PX:
            log(
                f"WARNING: reprojection error {proj_rmse:.1f} px is above "
                f"{REPROJ_WARN_PX} px. Consider re-running with more surface movement."
            )

        # 5. Build 3x4 projection matrix  P = K_proj @ [R_proj | T_proj]
        P = K_proj @ np.hstack([R_proj, T_proj.reshape(3, 1)])

        return SelfCalibResult(
            P=P,
            camera_K=cam_K,
            camera_dist=cam_dist,
            proj_K=K_proj,
            proj_dist=dist_proj,
            proj_R=R_proj,
            proj_T=T_proj,
            reprojection_rmse_px=proj_rmse,
            num_correspondences=len(corr),
        )


# ---------------------------------------------------------------------------
# High-level entry point (called from main.py)
# ---------------------------------------------------------------------------

def run_self_calibration(
    pipeline,
    align,
    projector_w:      int,
    projector_h:      int,
    depth_scale:      float,
    camera_intr,
    proj_win:         str,
    grab_fn:          Callable[[], Optional[tuple[np.ndarray, np.ndarray]]],
    pop_actions_fn:   Callable[[], list[dict]],
    update_frames_fn: Callable[[np.ndarray], None],
    update_state_fn:  Callable[[dict], None],
) -> Optional[np.ndarray]:
    """
    High-level entry point that integrates with the existing FlashSight pipeline.

    Returns the 3x4 projection matrix if successful, otherwise None.
    """
    camera_K = np.array([
        [camera_intr.fx,  0.0,             camera_intr.ppx],
        [0.0,             camera_intr.fy,  camera_intr.ppy],
        [0.0,             0.0,             1.0             ],
    ], dtype=np.float64)

    calibrator = SelfCalibrator(projector_w=projector_w, projector_h=projector_h)

    def show_fn(img: np.ndarray) -> None:
        cv2.imshow(proj_win, img)
        cv2.waitKey(1)

    def wait_fn(ms: int) -> int:
        return cv2.waitKey(max(1, ms))

    result = calibrator.run(
        capture_fn=grab_fn,
        show_fn=show_fn,
        wait_fn=wait_fn,
        camera_K=camera_K,
        frame_size=(640, 480),
        pop_actions_fn=pop_actions_fn,
        update_frames_fn=update_frames_fn,
        update_state_fn=update_state_fn,
        status_fn=None,
    )

    if result is None:
        print("[SelfCalib] Self-calibration failed or was canceled.")
        return None

    print(
        f"[SelfCalib] Done. RMSE={result.reprojection_rmse_px:.2f} px, "
        f"N={result.num_correspondences} correspondences."
    )
    return result.P
