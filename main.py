import base64
import inspect
import json
import queue
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from flashsight.web import DashboardServer

from flashsight.cli import parse_args
from flashsight.config import *  # noqa: F401,F403
from flashsight.capture import *  # noqa: F401,F403
from flashsight.calibration import *  # noqa: F401,F403
from flashsight.calibration.projection3d import get_projector_output_size
from flashsight.detection import *  # noqa: F401,F403
from flashsight.geometry import *  # noqa: F401,F403
from flashsight.projection import *  # noqa: F401,F403
from flashsight.projection import mapping as projection_mapping
from flashsight.texture import *  # noqa: F401,F403
from flashsight.tracking import *  # noqa: F401,F403
from flashsight.tracking.motion import compute_mask_depth_stats, compute_mask_median_depth
from flashsight.tracking.segmentation import _exclude_human_from_mask
from flashsight.utils import *  # noqa: F401,F403


mp: Any | None = None
_mediapipe_import_attempted = False
_mediapipe_import_error: BaseException | None = None


try:
    import pyrealsense2 as rs
except Exception as e:
    print("ERROR: pyrealsense2 not found. Install Intel RealSense SDK Python bindings.")
    raise e


def load_mediapipe(verbose: bool = False) -> Any | None:
    global mp, _mediapipe_import_attempted, _mediapipe_import_error

    if _mediapipe_import_attempted:
        return mp

    _mediapipe_import_attempted = True
    if verbose:
        print("Pointer mode: loading MediaPipe Hands...")

    t0 = time.perf_counter()
    try:
        import mediapipe as mediapipe_module

        mp = mediapipe_module
        if verbose:
            print(f"Pointer mode: MediaPipe import ready in {time.perf_counter() - t0:.1f}s.")
    except KeyboardInterrupt as e:
        _mediapipe_import_error = e
        mp = None
        if verbose:
            print("WARNING: MediaPipe import interrupted, fallback pointer detector aktif.")
    except Exception as e:
        _mediapipe_import_error = e
        mp = None
        if verbose:
            print(f"WARNING: mediapipe import failed, fallback pointer detector aktif: {e}")

    return mp


state = make_new_state()
pending_auto_select_xy: tuple[int, int] | None = None
last_mouse_main_xy: tuple[int, int] | None = None
recal_mode_active = False
_lasso_source: str = "auto"
camera_view_crop_for_input_xywh: tuple[int, int, int, int] | None = None
camera_view_frame_for_input_wh: tuple[int, int] | None = None
WEB_UI_KEY_ACTIONS: dict[str, int] = {
    "toggle_depth": ord("d"),
    "toggle_geometry": ord("k"),
    "toggle_feedback": ord("f"),
    "zero_offset": ord("x"),
    "reset_tracking": ord("g"),
    "reset_lasso": ord("r"),
    "quit": ord("q"),
}


def _sync_camera_view_mapping(
    crop_xywh: tuple[int, int, int, int] | None,
    frame_wh: tuple[int, int] | None,
) -> None:
    projection_mapping.camera_view_crop_for_input_xywh = crop_xywh
    projection_mapping.camera_view_frame_for_input_wh = frame_wh

def mouse_cb(event, x, y, flags, param):
    del param
    global state, pending_auto_select_xy

    sx, sy = map_view_xy_to_source_xy(int(x), int(y))

    if event == cv2.EVENT_LBUTTONDOWN:
        if flags & cv2.EVENT_FLAG_SHIFTKEY:
            # Manual fallback: add polygon point with Shift + click.
            if not state.target_locked:
                pending_auto_select_xy = None
                state.lasso_points.append((sx, sy))
                state.lasso_done = False
        else:
            # Primary UX: one-click auto selection around the clicked object.
            pending_auto_select_xy = (int(sx), int(sy))
            state.lasso_points = []
            state.lasso_done = False
        return

    if state.target_locked:
        return

    elif event == cv2.EVENT_RBUTTONDOWN:
        if state.lasso_points:
            state.lasso_points.pop()



class _WebcamPipelineStub:
    """Minimal stub so pipeline.stop() calls are safe in webcam mode."""

    def __init__(self, cap: cv2.VideoCapture) -> None:
        self._cap = cap

    def stop(self) -> None:
        self._cap.release()



def main():
    global state, pending_auto_select_xy, camera_view_crop_for_input_xywh, camera_view_frame_for_input_wh, _lasso_source
    args = parse_args()
    show_main_window = bool(args.main_window) if args.main_window is not None else (not bool(args.web_ui))
    pointer_gesture_enabled = bool(args.pointer_gesture)
    camera_view_crop_for_input_xywh = None
    camera_view_frame_for_input_wh = None
    _sync_camera_view_mapping(None, None)

    device = "cuda:0"

    webcam_cap: cv2.VideoCapture | None = None
    if args.webcam:
        _cap = cv2.VideoCapture(int(args.webcam_index))
        _cap.set(cv2.CAP_PROP_FRAME_WIDTH, COLOR_W)
        _cap.set(cv2.CAP_PROP_FRAME_HEIGHT, COLOR_H)
        if not _cap.isOpened():
            raise RuntimeError(f"Cannot open webcam index {args.webcam_index}")
        webcam_cap = _cap
        pipeline: rs.pipeline | _WebcamPipelineStub = _WebcamPipelineStub(webcam_cap)
        depth_scale = 1.0
        align = None
        camera_intr = CameraIntrinsics(
            fx=float(COLOR_W),
            fy=float(COLOR_W),
            ppx=float(COLOR_W) / 2.0,
            ppy=float(COLOR_H) / 2.0,
        )
        print(f"Webcam mode: using device index {args.webcam_index} (no depth data).")
    else:
        pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.color, COLOR_W, COLOR_H, rs.format.bgr8, FPS)
        config.enable_stream(rs.stream.depth, COLOR_W, COLOR_H, rs.format.z16, FPS)
        _profile, depth_scale, align, camera_intr = start_realsense_pipeline(pipeline, config)
    calib3d_path = Path(args.calib3d_json)
    homography_path = Path(args.homography_json)

    main_window_created = False

    def ensure_main_window() -> None:
        nonlocal main_window_created
        if main_window_created:
            return
        cv2.namedWindow(MAIN_WIN, cv2.WINDOW_AUTOSIZE)
        main_window_created = True

    cv2.namedWindow(PROJ_WIN, cv2.WINDOW_NORMAL)
    cv2.moveWindow(PROJ_WIN, int(args.projector_x), int(args.projector_y))
    cv2.setWindowProperty(PROJ_WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    # Let OpenCV finalize fullscreen sizing, then resolve projector render size.
    cv2.imshow(PROJ_WIN, np.zeros((COLOR_H, COLOR_W, 3), dtype=np.uint8))
    cv2.waitKey(1)
    projector_w, projector_h = get_projector_output_size(COLOR_W, COLOR_H)

    projection_cam3d_to_proj: np.ndarray | None = None
    homography_cam_to_proj: np.ndarray | None = None

    if args.webcam and (args.recalibrate_3d or args.calibrate_only):
        print("WARNING: Calibration flags are ignored in webcam mode (no RealSense).")
        args.recalibrate_3d = False
        args.calibrate_only = False

    if args.recalibrate_3d or args.calibrate_only:
        ensure_main_window()
        projection_cam3d_to_proj, calib3d_status = run_startup_projector_3d_calibration(
            pipeline=pipeline,
            align=align,
            projector_w=projector_w,
            projector_h=projector_h,
            depth_scale=depth_scale,
            camera_intr=camera_intr,
            calib_json_path=calib3d_path,
            force_recalibrate=True,
        )
        if projection_cam3d_to_proj is None:
            if calib3d_status == "cancel":
                pipeline.stop()
                cv2.destroyAllWindows()
                return
            ensure_main_window()
            homography_cam_to_proj = run_startup_homography_calibration(
                pipeline=pipeline,
                align=align,
                projector_w=projector_w,
                projector_h=projector_h,
            )
            if homography_cam_to_proj is None:
                pipeline.stop()
                cv2.destroyAllWindows()
                return
            try:
                save_homography_calibration(
                    homography_path,
                    homography_cam_to_proj=homography_cam_to_proj,
                    projector_w=projector_w,
                    projector_h=projector_h,
                )
                print(f"Saved homography calibration: {homography_path.resolve()}")
            except Exception as e:
                print(f"WARNING: failed to save homography calibration: {e}")
    else:
        projection_cam3d_to_proj = load_projector_3d_calibration(
            calib3d_path,
            expected_projector_w=projector_w,
            expected_projector_h=projector_h,
        )
        if projection_cam3d_to_proj is not None:
            print(f"Loaded cached 3D projector calibration: {calib3d_path.resolve()}")
        else:
            homography_cam_to_proj = load_homography_calibration(
                homography_path,
                expected_projector_w=projector_w,
                expected_projector_h=projector_h,
            )
            if homography_cam_to_proj is not None:
                print(f"Loaded cached homography calibration: {homography_path.resolve()}")
            elif args.webcam:
                scale_x = float(projector_w) / float(COLOR_W)
                scale_y = float(projector_h) / float(COLOR_H)
                homography_cam_to_proj = np.array(
                    [[scale_x, 0.0, 0.0], [0.0, scale_y, 0.0], [0.0, 0.0, 1.0]],
                    dtype=np.float64,
                )
                print("Webcam mode: no calibration file found — using identity homography.")
            elif args.startup_calibrate_if_missing:
                ensure_main_window()
                projection_cam3d_to_proj, calib3d_status = run_startup_projector_3d_calibration(
                    pipeline=pipeline,
                    align=align,
                    projector_w=projector_w,
                    projector_h=projector_h,
                    depth_scale=depth_scale,
                    camera_intr=camera_intr,
                    calib_json_path=calib3d_path,
                    force_recalibrate=False,
                )
                if projection_cam3d_to_proj is None:
                    if calib3d_status == "cancel":
                        pipeline.stop()
                        cv2.destroyAllWindows()
                        return
                    ensure_main_window()
                    homography_cam_to_proj = run_startup_homography_calibration(
                        pipeline=pipeline,
                        align=align,
                        projector_w=projector_w,
                        projector_h=projector_h,
                    )
                    if homography_cam_to_proj is None:
                        pipeline.stop()
                        cv2.destroyAllWindows()
                        return
                    try:
                        save_homography_calibration(
                            homography_path,
                            homography_cam_to_proj=homography_cam_to_proj,
                            projector_w=projector_w,
                            projector_h=projector_h,
                        )
                        print(f"Saved homography calibration: {homography_path.resolve()}")
                    except Exception as e:
                        print(f"WARNING: failed to save homography calibration: {e}")
            else:
                print("ERROR: Calibration file not found.")
                print(f"  3D JSON       : {calib3d_path.resolve()}")
                print(f"  Homography    : {homography_path.resolve()}")
                print("Run calibration first: python calibration.py")
                pipeline.stop()
                cv2.destroyAllWindows()
                return

    if args.calibrate_only:
        if projection_cam3d_to_proj is not None:
            print("Calibration finished: 3D projector calibration is ready.")
        elif homography_cam_to_proj is not None:
            print("Calibration finished: homography fallback calibration is ready.")
        else:
            print("Calibration ended without usable result.")
        pipeline.stop()
        cv2.destroyAllWindows()
        return

    if show_main_window:
        ensure_main_window()
    elif main_window_created:
        try:
            cv2.destroyWindow(MAIN_WIN)
        except Exception:
            pass
        main_window_created = False

    try:
        import torch
    except Exception as e:
        print("ERROR: torch not found. Install PyTorch with CUDA support.")
        raise e

    if not torch.cuda.is_available():
        pipeline.stop()
        cv2.destroyAllWindows()
        raise RuntimeError(
            "GPU-only mode enabled, but CUDA is not available. "
            "Install CUDA-enabled PyTorch and use an NVIDIA GPU."
        )
    torch.backends.cudnn.benchmark = True

    sam2_predictor = load_sam2_predictor(device)


    if projection_cam3d_to_proj is None and homography_cam_to_proj is None:
        # Should never happen because we validated calibration above.
        print("ERROR: No valid projector calibration available.")
        pipeline.stop()
        cv2.destroyAllWindows()
        return

    coverage_homography_cam_to_proj = homography_cam_to_proj
    if coverage_homography_cam_to_proj is None:
        cached_h = load_homography_calibration(
            homography_path,
            expected_projector_w=projector_w,
            expected_projector_h=projector_h,
        )
        if cached_h is not None:
            coverage_homography_cam_to_proj = cached_h
            print(f"Loaded cached homography for camera feed coverage mask: {homography_path.resolve()}")

    if show_main_window and main_window_created:
        cv2.setMouseCallback(MAIN_WIN, mouse_cb)
    dashboard: DashboardServer | None = None
    if bool(args.web_ui):
        try:
            dashboard = DashboardServer(host=str(args.web_host), port=int(args.web_port))
            dashboard.start()
            print(f"Web dashboard: {dashboard.url()}")
            print("  - Click feed camera di browser untuk auto-select target")
            print("  - Control panel web sinkron dengan shortcut keyboard")
            if bool(args.web_open_browser):
                try:
                    webbrowser.open(dashboard.url(), new=2)
                except Exception as browser_error:
                    print(f"WARNING: gagal auto-open browser: {browser_error}")
        except Exception as e:
            dashboard = None
            print(f"WARNING: web dashboard tidak bisa start: {e}")

    print("\nControls:")
    if show_main_window and main_window_created:
        print("  Left click  : auto-select/re-select white object near cursor")
        print("  Shift+Left  : add manual polygon point")
        print("  Right click : undo last manual point")
        print("  ENTER       : finish manual lasso (needs >=3 points)")
    else:
        print("  Web click   : click camera feed in dashboard to auto-select target")
        print("  Shift+Web click: manual lasso (ENTER/Double-click to finish)")
    print("  D           : toggle RGB/Depth view")
    print("  K           : toggle corner/surface 3D overlay")
    print("  G           : reset/re-arm combined tracker")
    print("  F           : toggle projection feedback")
    print("  X           : reset projection feedback offset")
    print("  P           : regenerate texture pakai prompt saat ini (set dari web)")
    print("  R           : reset lasso / target")
    print("  Q / ESC     : quit")
    print(f"\nInference device: {device} | segmentation=SAM2\n")
    print("Depth mode: ON (aligned to RGB). Distance is shown top-left and updates dynamically.\n")
    print(f"Texture mode: {args.texture_mode.upper()} (set prompt dari web dashboard)\n")
    if str(args.texture_mode).strip().lower() == "stream":
        print("Texture look: prompt-faithful mode.\n")
        print(
            "Texture generator: Diffusers-first "
            f"(model={args.texture_model_id}, steps={int(args.texture_steps)}, guidance={float(args.texture_guidance):.2f})\n"
        )
    elif str(args.texture_mode).strip().lower() == "krea":
        krea_url_val = str(getattr(args, "krea_url", "") or "").strip()
        if krea_url_val:
            print(f"Krea AI server: {krea_url_val}\n")
        else:
            print("WARNING: --krea-url not set. Provide the RunPod WebSocket URL via --krea-url.\n")
    else:
        print(
            "Texture generator: Diffusers-first "
            f"(model={args.texture_model_id}, steps={int(args.texture_steps)}, guidance={float(args.texture_guidance):.2f})\n"
        )
    print(f"Projector window: fullscreen at x={args.projector_x}, y={args.projector_y}")
    if show_main_window and main_window_created:
        print("Main window: ON (OpenCV camera preview).")
    else:
        print("Main window: OFF (web dashboard only).")
    if projection_cam3d_to_proj is not None:
        print(f"Projection mode: 3D reprojection enabled ({projector_w}x{projector_h} projector space).\n")
    else:
        print(f"Projection mode: homography fallback ({projector_w}x{projector_h} projector space).\n")
    print("Tracking pipeline: COMBINED (with ID bias). Press G to reset/re-arm combined mode.\n")
    projector_shape = (projector_h, projector_w, 3)
    texture_mode = str(args.texture_mode).strip().lower()
    texture_prompt = str(args.texture_prompt or "").strip()
    texture_generator: StreamDiffusionTextureGenerator | None = None
    projector_texture_bgr: np.ndarray | None = None
    texture_last_prompt_used: str = ""
    projection_layers: list[ProjectionLayer] = []
    next_projection_layer_id = 0
    active_projection_layer_id: int | None = None
    pending_layer_rebind_id: int | None = None
    pending_texture_request: dict[str, Any] | None = None
    texture_job: dict[str, Any] | None = None
    texture_generation_epoch = 0
    projector_generating_layer_id: int | None = None
    projector_generating_started_ts = 0.0
    manual_lasso_active = False
    pending_recalibration = False
    pending_self_calibration = False
    camera_coverage_mask: np.ndarray | None = None
    camera_coverage_source = "none"
    camera_view_crop_rect_xywh: tuple[int, int, int, int] | None = None
    hover_projection_layer_id: int | None = None
    pointer_projection_layer_id: int | None = None
    pointer_xy_smooth: tuple[float, float] | None = None
    pointer_miss_streak = 0
    pointer_index_only_active = False
    pointer_index_only_streak = 0
    pointer_hover_hold_layer_id: int | None = None
    pointer_hover_hold_frames = 0
    pointer_auto_select_last_ts = -1e9
    pointer_log_prev_detected = False
    pointer_log_prev_index_only = False
    pointer_log_last_ts = -1e9
    pointer_active_selected_by_finger = False
    mp_hands_detector: Any | None = None
    mp_hands_module: Any | None = None
    pointer_mediapipe_warned = False

    if pointer_gesture_enabled:
        mp_module = load_mediapipe(verbose=True)
        if mp_module is not None:
            try:
                mp_hands_module = mp_module.solutions.hands
                mp_hands_detector = mp_hands_module.Hands(
                    static_image_mode=False,
                    max_num_hands=int(max(1, POINTER_MEDIAPIPE_MAX_HANDS)),
                    model_complexity=0,
                    min_detection_confidence=float(POINTER_MEDIAPIPE_DET_CONF),
                    min_tracking_confidence=float(POINTER_MEDIAPIPE_TRACK_CONF),
                )
                print("Pointer mode: MediaPipe Hands (index fingertip).")
            except Exception as e:
                mp_hands_detector = None
                mp_hands_module = None
                print(f"WARNING: MediaPipe init failed, fallback pointer detector aktif: {e}")
    else:
        print("Pointer mode: gesture pointer disabled by flag.")

    try:
        show_depth_view = False
        show_geometry_overlay = False
        layer_states: dict[int, State] = {}  # layer_id -> per-layer tracking State
        auto_select_status_text: str | None = None
        auto_select_status_left = 0
        geom_last_update_frame = -999999
        geom_corners: list[tuple[int, int]] = []
        geom_surfaces: list[tuple[tuple[int, int], tuple[float, float, float], int]] = []
        feedback_enabled = bool(PROJ_FB_ENABLED)
        texture_status_text: str | None = None
        texture_status_left = 0
        loop_last_ts = time.perf_counter()
        loop_fps_ema = 0.0
        pending_sam2_lock_mask: np.ndarray | None = None
        prev_frame: np.ndarray | None = None

        while True:
            prev_frame = locals().get("frame", None)  # save before overwriting
            if webcam_cap is not None:
                ret, _wframe = webcam_cap.read()
                if not ret or _wframe is None:
                    frame, depth_m = None, None
                else:
                    _wframe = cv2.flip(_wframe, 0)
                    if CAMERA_ROTATE_180:
                        _wframe = cv2.flip(_wframe, -1)
                    frame = _wframe
                    depth_m = np.zeros((_wframe.shape[0], _wframe.shape[1]), dtype=np.float32)
            else:
                try:
                    frame, depth_m = grab_aligned_color_depth(
                        pipeline,
                        align,
                        depth_scale,
                    )
                except RuntimeError as e:
                    print(f"WARNING: RealSense frame error: {e}")
                    frame, depth_m = None, None

            if frame is None or depth_m is None:
                time.sleep(TIMEOUT_SLEEP_SEC)
                continue

            frame_h, frame_w = frame.shape[:2]
            if CAMERA_COVERAGE_MASK_ENABLED:
                needs_rebuild = (
                    camera_coverage_mask is None
                    or camera_coverage_mask.shape[0] != frame_h
                    or camera_coverage_mask.shape[1] != frame_w
                )
                if needs_rebuild:
                    camera_coverage_mask, camera_coverage_source = build_camera_projector_coverage_mask(
                        frame_w=frame_w,
                        frame_h=frame_h,
                        projector_w=projector_w,
                        projector_h=projector_h,
                        camera_intr=camera_intr,
                        projection_cam3d_to_proj=projection_cam3d_to_proj,
                        homography_cam_to_proj=coverage_homography_cam_to_proj,
                    )
                    if camera_coverage_mask is None:
                        print("WARNING: camera coverage mask unavailable; showing full frame.")
                        camera_view_crop_rect_xywh = (0, 0, frame_w, frame_h)
                    else:
                        cov = float(np.count_nonzero(camera_coverage_mask)) / float(max(1, frame_h * frame_w))
                        crop_rect = compute_camera_view_crop_rect(
                            camera_coverage_mask,
                            frame_w=frame_w,
                            frame_h=frame_h,
                            target_aspect=float(frame_w) / float(max(1, frame_h)),
                        )
                        if crop_rect is None:
                            camera_view_crop_rect_xywh = (0, 0, frame_w, frame_h)
                        else:
                            camera_view_crop_rect_xywh = crop_rect
                        x, y, w, h = camera_view_crop_rect_xywh
                        area_ratio = float((w * h) / float(max(1, frame_w * frame_h)))
                        print(
                            "Camera feed cropped rectangle ready "
                            f"(coverage={100.0 * cov:.1f}%, rect={100.0 * area_ratio:.1f}%, source={camera_coverage_source})."
                        )
            else:
                camera_view_crop_rect_xywh = (0, 0, frame_w, frame_h)

            if camera_view_crop_rect_xywh is None:
                camera_view_crop_rect_xywh = (0, 0, frame_w, frame_h)
            camera_view_crop_for_input_xywh = camera_view_crop_rect_xywh
            camera_view_frame_for_input_wh = (frame_w, frame_h)
            _sync_camera_view_mapping(camera_view_crop_for_input_xywh, camera_view_frame_for_input_wh)

            # Resolve state for the active layer (creates fresh state if first time)
            _cur_lid = active_projection_layer_id if active_projection_layer_id is not None else -1
            state = layer_states.setdefault(_cur_lid, make_new_state())

            focus_depth_m = state.curr_depth_m if state.curr_depth_m is not None else state.ref_depth_m

            if show_depth_view:
                display = make_depth_arctic_view(depth_m, focus_depth_m=focus_depth_m)
            else:
                display = frame.copy()
            was_target_locked = state.target_locked

            if pending_auto_select_xy is not None:
                if state.target_locked:
                    keep_off = state.proj_offset_xy
                    state = layer_states[_cur_lid] = make_new_state()
                    state.proj_offset_xy = keep_off
                    geom_corners = []
                    geom_surfaces = []
                    geom_last_update_frame = -999999
                    auto_select_status_text = "Re-selecting target..."
                    auto_select_status_left = max(10, AUTO_SELECT_STATUS_FRAMES // 2)
                click_xy = pending_auto_select_xy
                pending_auto_select_xy = None
                auto_mask = None
                pending_sam2_lock_mask = None
                # Priority 1: color similarity — any color, fast
                auto_mask = build_color_similarity_mask_from_click(frame, depth_m, click_xy)
                # Priority 2: SAM2 — neural net fallback
                if auto_mask is None and sam2_predictor is not None:
                    auto_mask = sam2_segment_click(sam2_predictor, frame, click_xy)
                    if auto_mask is not None:
                        pending_sam2_lock_mask = auto_mask
                # Priority 3: white-blob last resort
                if auto_mask is None:
                    auto_mask = build_auto_lasso_mask_from_click(frame, depth_m, click_xy)
                if auto_mask is None:
                    state.lasso_done = False
                    state.lasso_points = []
                    pending_layer_rebind_id = None
                    auto_select_status_text = "Auto-select failed. Try clicking directly on the object."
                    auto_select_status_left = AUTO_SELECT_STATUS_FRAMES
                else:
                    save_training_sample(prev_frame if prev_frame is not None else frame, auto_mask, source="auto")
                    auto_pts = mask_to_lasso_points(auto_mask)
                    if len(auto_pts) < 3:
                        state.lasso_done = False
                        state.lasso_points = []
                        pending_layer_rebind_id = None
                        auto_select_status_text = "Auto-select contour invalid. Try another click."
                        auto_select_status_left = AUTO_SELECT_STATUS_FRAMES
                    else:
                        state.lasso_points = auto_pts
                        state.lasso_done = True
                        auto_select_status_text = "Auto-select OK. Locking target..."
                        auto_select_status_left = max(12, AUTO_SELECT_STATUS_FRAMES // 2)

            if not state.target_locked:
                display = draw_lasso_preview(display, state.lasso_points)
                if auto_select_status_text and auto_select_status_left > 0:
                    cv2.putText(
                        display,
                        auto_select_status_text,
                        (18, 42),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.62,
                        (0, 255, 255),
                        2,
                    )
                    auto_select_status_left -= 1
                    if auto_select_status_left <= 0:
                        auto_select_status_text = None

            candidates: list[tuple[np.ndarray, float]] = []
            tracked_candidates: list[tuple[np.ndarray, float, int]] = []
            human_exclusion_mask: np.ndarray | None = None
            projector_mask: np.ndarray | None = None
            tracking_mode_text: str | None = None
            state.frame_idx += 1

            # Lock target from first lasso + detected instances
            if not state.target_locked and state.lasso_done:
                # SAM2 direct lock — skip YOLO candidate matching entirely
                if pending_sam2_lock_mask is not None:
                    _sm = pending_sam2_lock_mask
                    pending_sam2_lock_mask = None
                    _init_depth = compute_mask_median_depth(depth_m, _sm)
                    _white_model = estimate_white_model(frame, _sm)
                    _white = white_mask_hsv_lab(frame, _white_model)
                    _init_white = float(np.mean(_white[_sm])) if np.any(_sm) else 0.0
                    state.target_locked = True
                    state.prev_mask = _sm
                    state.track_prob = build_track_prob_from_mask(_sm)
                    state.prev_centroid_xy = None
                    state.velocity_xy = None
                    update_motion_from_mask(state, _sm)
                    state.ref_center_xy = compute_mask_centroid(_sm)
                    _init_area = compute_mask_area_px(_sm)
                    state.ref_area_px = _init_area
                    state.area_ema_px = _init_area
                    projector_mask = _sm
                    state.white_model = _white_model
                    state.ref_white_ratio = _init_white
                    state.ref_depth_m = _init_depth
                    state.curr_depth_m = _init_depth
                    state.lost_frames = 0
                    state.shape_template = extract_shape_template(_sm)
                    state.ref_mask = _sm.copy()
                    update_appearance_gallery(state.appearance_gallery, frame, _sm)
                    state.yolo_track_id = assign_track_id_from_mask(_sm, tracked_candidates)
                    print(f"Target locked via SAM2 | area={_init_area}px depth={'n/a' if _init_depth is None else f'{_init_depth:.2f}m'}")

                lasso_mask = make_polygon_mask(frame_h, frame_w, state.lasso_points)
                if HUMAN_EXCLUDE_ENABLED and human_exclusion_mask is not None and np.any(human_exclusion_mask):
                    lasso_without_human = lasso_mask & (~human_exclusion_mask)
                    if np.any(lasso_without_human):
                        lasso_without_human = keep_largest_component(lasso_without_human)
                    if int(np.count_nonzero(lasso_without_human)) >= max(60, MIN_MASK_AREA_PX // 2):
                        lasso_mask = lasso_without_human
                        state.lasso_points = mask_to_lasso_points(lasso_mask)
                    else:
                        lasso_mask = np.zeros_like(lasso_mask, dtype=bool)
                        state.lasso_done = False
                        state.lasso_points = []
                        auto_select_status_text = "Human body ignored. Klik object non-manusia."
                        auto_select_status_left = AUTO_SELECT_STATUS_FRAMES
                if int(lasso_mask.sum()) < MIN_MASK_AREA_PX:
                    cv2.putText(
                        display,
                        "Lasso too small. Draw a larger region.",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 255),
                        2,
                    )
                else:
                    lasso_depth_m = compute_mask_median_depth(depth_m, lasso_mask)
                    if lasso_depth_m is not None:
                        cv2.putText(
                            display,
                            f"Lasso depth: {lasso_depth_m:.2f} m",
                            (15, 25),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.65,
                            (255, 255, 255),
                            2,
                        )
                    white_model = estimate_white_model(frame, lasso_mask)
                    white = white_mask_hsv_lab(frame, white_model)
                    init = select_init_candidate(
                        candidates,
                        lasso_mask,
                        white,
                        depth_m=depth_m,
                        lasso_depth_m=lasso_depth_m,
                    )
                    if init is None:
                        fallback_mask = build_fallback_init_mask(
                            lasso_mask=lasso_mask,
                            white_mask=white,
                            depth_m=depth_m,
                            lasso_depth_m=lasso_depth_m,
                        )
                        fallback_mask = _exclude_human_from_mask(fallback_mask, human_exclusion_mask) if fallback_mask is not None else None
                        if fallback_mask is None:
                            cv2.putText(
                                display,
                                "No matching object near lasso. Relasso and try again.",
                                (20, 40),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.65,
                                (0, 255, 255),
                                2,
                            )
                            cv2.putText(
                                display,
                                f"Detections: {len(candidates)} | Tip: click closer to white model",
                                (20, 68),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.55,
                                (0, 255, 255),
                                2,
                            )
                        else:
                            init_white_ratio = float(np.mean(white[fallback_mask])) if np.any(fallback_mask) else 0.0
                            init_depth_m = compute_mask_median_depth(depth_m, fallback_mask)
                            state.target_locked = True
                            state.prev_mask = fallback_mask
                            state.track_prob = build_track_prob_from_mask(fallback_mask)
                            state.prev_centroid_xy = None
                            state.velocity_xy = None
                            update_motion_from_mask(state, fallback_mask)
                            state.ref_center_xy = compute_mask_centroid(fallback_mask)
                            init_area_px = compute_mask_area_px(fallback_mask)
                            state.ref_area_px = init_area_px
                            state.area_ema_px = init_area_px
                            projector_mask = fallback_mask
                            state.white_model = white_model
                            state.ref_white_ratio = init_white_ratio
                            state.ref_depth_m = init_depth_m
                            state.curr_depth_m = init_depth_m
                            state.lost_frames = 0
                            state.shape_template = extract_shape_template(fallback_mask)
                            state.ref_mask = fallback_mask.copy()
                            state.yolo_track_id = assign_track_id_from_mask(fallback_mask, tracked_candidates)
                            print(
                                "Target locked via lasso fallback | "
                                f"white_ref={init_white_ratio:.2f} "
                                f"depth={'n/a' if init_depth_m is None else f'{init_depth_m:.2f}m'}"
                            )
                    else:
                        mask, _conf, init_white_ratio, init_depth_m = init
                        if init_depth_m is None:
                            init_depth_m = compute_mask_median_depth(depth_m, mask)
                        state.target_locked = True
                        state.prev_mask = mask
                        state.track_prob = build_track_prob_from_mask(mask)
                        state.prev_centroid_xy = None
                        state.velocity_xy = None
                        update_motion_from_mask(state, mask)
                        state.ref_center_xy = compute_mask_centroid(mask)
                        init_area_px = compute_mask_area_px(mask)
                        state.ref_area_px = init_area_px
                        state.area_ema_px = init_area_px
                        projector_mask = mask
                        state.white_model = white_model
                        state.ref_white_ratio = init_white_ratio
                        state.ref_depth_m = init_depth_m
                        state.curr_depth_m = init_depth_m
                        state.lost_frames = 0
                        state.shape_template = extract_shape_template(mask)
                        state.ref_mask = mask.copy()
                        update_appearance_gallery(state.appearance_gallery, frame, mask)
                        state.yolo_track_id = assign_track_id_from_mask(mask, tracked_candidates)
                        depth_info = "depth=n/a"
                        if init_depth_m is not None:
                            depth_info = f"depth={init_depth_m:.2f}m"
                        print(
                            "Target locked | "
                            f"white_ref={init_white_ratio:.2f} "
                            f"{depth_info} "
                            f"(S<={white_model.s_max:.0f}, V>={white_model.v_min:.0f}, L>={white_model.l_min:.0f})"
                        )

            if state.target_locked:
                # SAM2 per-frame tracking: re-segment using prev mask points as prompt
                if sam2_predictor is not None and state.prev_mask is not None:
                    shape_mask = sam2_track_frame(sam2_predictor, frame, state.prev_mask, ref_mask=state.ref_mask, shape_template=state.shape_template)
                    if shape_mask is not None:
                        _valid = True
                        _new_area = compute_mask_area_px(shape_mask)
                        _ref_area = state.ref_area_px or _new_area
                        _ema_area = state.area_ema_px or _ref_area

                        # --- IOU with previous mask (computed first; used to bypass hard limits) ---
                        _iou = 0.0
                        if state.prev_mask is not None:
                            _inter = int(np.count_nonzero(shape_mask & state.prev_mask))
                            _union = int(np.count_nonzero(shape_mask | state.prev_mask))
                            _iou = _inter / max(1, _union)

                        # Per-frame area rate limit — hard cap, NOT bypassable by IOU.
                        # Prevents mask from rapidly expanding or shrinking between frames.
                        # At 30fps, ±30% per frame still allows doubling in ~3 seconds.
                        _area_ratio_ema = _new_area / max(1.0, _ema_area)
                        if _area_ratio_ema < 0.70 or _area_ratio_ema > 1.30:
                            _valid = False

                        # Hard lifetime area limits vs initial ref — bypassable with high IOU
                        if _valid:
                            _area_ratio_ref = _new_area / max(1.0, _ref_area)
                            if (_area_ratio_ref < 0.35 or _area_ratio_ref > 3.0) and _iou < 0.45:
                                _valid = False

                        # Center drift check — bypassable with high IOU
                        if _valid and state.ref_center_xy is not None:
                            _new_center = compute_mask_centroid(shape_mask)
                            if _new_center is not None:
                                _sigma_c = 55.0 + 0.38 * float(np.sqrt(max(1.0, _ema_area)))
                                _cx_dist = float(np.hypot(
                                    _new_center[0] - state.ref_center_xy[0],
                                    _new_center[1] - state.ref_center_xy[1],
                                ))
                                if _cx_dist > (3.4 * _sigma_c) and _iou < 0.20:
                                    _valid = False

                        # Absolute IOU floor — no bypass possible
                        if _valid and _iou < 0.03:
                            _valid = False

                        if not _valid:
                            state.lost_frames += 1
                            projector_mask = state.prev_mask
                        else:
                            state.prev_mask = shape_mask
                            projector_mask = shape_mask
                            update_motion_from_mask(state, shape_mask)
                            cand_tid = assign_track_id_from_mask(shape_mask, tracked_candidates)
                            if cand_tid is not None:
                                state.yolo_track_id = cand_tid
                            curr_area_px = compute_mask_area_px(shape_mask)
                            if state.area_ema_px is None:
                                state.area_ema_px = curr_area_px
                            else:
                                state.area_ema_px = float(
                                    (1.0 - TRACK_AREA_EMA_ALPHA) * state.area_ema_px
                                    + TRACK_AREA_EMA_ALPHA * curr_area_px
                                )
                            if state.ref_area_px is None:
                                state.ref_area_px = state.area_ema_px
                            if state.ref_center_xy is None:
                                state.ref_center_xy = compute_mask_centroid(shape_mask)
                            # Slowly adapt shape template to current orientation
                            # so rotation is handled gracefully over time.
                            if state.frame_idx % 10 == 0:
                                _new_tmpl = extract_shape_template(shape_mask)
                                if _new_tmpl is not None:
                                    state.shape_template = _new_tmpl
                            state.lost_frames = 0
                            if state.frame_idx % GALLERY_UPDATE_EVERY_N == 0:
                                update_appearance_gallery(state.appearance_gallery, frame, shape_mask)
                            shape_depth = compute_mask_median_depth(depth_m, shape_mask)
                            if shape_depth is not None:
                                if state.curr_depth_m is None:
                                    state.curr_depth_m = shape_depth
                                else:
                                    state.curr_depth_m = float(
                                        (1.0 - DEPTH_EMA_ALPHA) * state.curr_depth_m + DEPTH_EMA_ALPHA * shape_depth
                                    )
                                if state.ref_depth_m is None:
                                    state.ref_depth_m = state.curr_depth_m

                if state.white_model is None:
                    state.white_model = WhiteModel(
                        s_max=float(WHITE_HSV_S_MAX),
                        v_min=float(WHITE_HSV_V_MIN),
                        l_min=float(WHITE_LAB_L_MIN),
                        ab_dev_max=float(WHITE_LAB_AB_DEV_MAX),
                    )

                white = white_mask_hsv_lab(frame, state.white_model)

                picked = None
                if candidates and sam2_predictor is None:
                    depth_target_m = state.curr_depth_m if state.curr_depth_m is not None else state.ref_depth_m
                    if state.lost_frames > 0:
                        expected_center_xy = get_static_expected_center_xy(state)
                    else:
                        expected_center_xy = predict_expected_center_xy(state)
                    expected_area_px = state.area_ema_px if state.area_ema_px is not None else state.ref_area_px
                    picked = select_tracking_candidate(
                        candidates,
                        prev_mask=state.prev_mask,
                        white_mask=white,
                        ref_white_ratio=state.ref_white_ratio,
                        ref_center_xy=state.ref_center_xy,
                        ref_area_px=state.ref_area_px,
                        depth_m=depth_m,
                        depth_target_m=depth_target_m,
                        expected_center_xy=expected_center_xy,
                        expected_area_px=expected_area_px,
                        frame_bgr=frame,
                        appearance_gallery=state.appearance_gallery,
                    )
                    if picked is None:
                        relaxed = select_tracking_candidate_relaxed(
                            candidates,
                            state.prev_mask,
                            state.ref_center_xy,
                            state.ref_area_px,
                            expected_center_xy=expected_center_xy,
                            expected_area_px=expected_area_px,
                        )
                        if relaxed is not None:
                            r_mask, r_score = relaxed
                            r_depth_m, _r_depth_conf = compute_mask_depth_stats(depth_m, r_mask)
                            picked = (r_mask, r_score, r_depth_m, False)
                            tracking_mode_text = "Tracking mode: RGB recovery"

                if picked is not None:
                    mask, _score, cand_depth_m, used_depth = picked
                    state.prev_mask = mask
                    state.track_prob = update_track_prob_on_hit(state.track_prob, mask)
                    update_motion_from_mask(state, mask)
                    cand_tid = assign_track_id_from_mask(mask, tracked_candidates)
                    if cand_tid is not None:
                        state.yolo_track_id = cand_tid
                    projector_mask = mask
                    curr_area_px = compute_mask_area_px(mask)
                    if state.area_ema_px is None:
                        state.area_ema_px = curr_area_px
                    else:
                        a_area = TRACK_AREA_EMA_ALPHA
                        state.area_ema_px = float((1.0 - a_area) * state.area_ema_px + a_area * curr_area_px)
                    if state.ref_area_px is None:
                        state.ref_area_px = state.area_ema_px
                    if state.ref_center_xy is None:
                        state.ref_center_xy = compute_mask_centroid(mask)
                    state.lost_frames = 0
                    if state.frame_idx % GALLERY_UPDATE_EVERY_N == 0:
                        update_appearance_gallery(state.appearance_gallery, frame, mask)

                    if cand_depth_m is None:
                        cand_depth_m = compute_mask_median_depth(depth_m, mask)
                    if cand_depth_m is not None:
                        if state.curr_depth_m is None:
                            state.curr_depth_m = cand_depth_m
                        else:
                            a = DEPTH_EMA_ALPHA
                            state.curr_depth_m = float((1.0 - a) * state.curr_depth_m + a * cand_depth_m)
                        if state.ref_depth_m is None:
                            state.ref_depth_m = state.curr_depth_m

                    if tracking_mode_text is None:
                        tracking_mode_text = "Tracking mode: RGB+Depth" if used_depth else "Tracking mode: RGB fallback (depth low confidence)"

                    # Slow adaptation of white ratio only.
                    curr_white = float(np.mean(white[mask])) if np.any(mask) else 0.0
                    if state.ref_white_ratio is None:
                        state.ref_white_ratio = curr_white
                    else:
                        a = WHITE_RATIO_EMA_ALPHA
                        state.ref_white_ratio = float((1.0 - a) * state.ref_white_ratio + a * curr_white)

                    if show_depth_view:
                        focus_now = state.curr_depth_m if state.curr_depth_m is not None else state.ref_depth_m
                        display = paint_depth_target_red(display, depth_m, mask, focus_now)
                        display = draw_mask_outline(display, mask, color=(0, 0, 255), thickness=2)
                    else:
                        display = draw_mask_outline(display, mask, color=(0, 255, 0), thickness=2)
                else:
                    state.lost_frames += 1
                    if state.lost_frames == 1:
                        # Freeze-motion assumption while target is missing.
                        state.velocity_xy = None

                    hold_mask = state.prev_mask
                    if hold_mask is not None:
                        # Keep last confident shape as-is (no shrink) until reacquired.
                        state.track_prob = build_track_prob_from_mask(hold_mask)
                        projector_mask = hold_mask
                        tracking_mode_text = "Tracking mode: static hold (no shrink)"

                    if hold_mask is not None:
                        hold_depth_m = compute_mask_median_depth(depth_m, hold_mask)
                        if hold_depth_m is not None:
                            state.curr_depth_m = hold_depth_m
                        display = draw_mask_outline(display, hold_mask, color=(0, 255, 0), thickness=2)
                    lost_show = state.lost_frames
                    if TRACK_NEVER_DROP_ON_LOST:
                        lost_show = min(state.lost_frames, MAX_LOST_FRAMES)
                    cv2.putText(
                        display,
                        f"Object uncertain ({lost_show}/{MAX_LOST_FRAMES})",
                        (15, 52),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 255),
                        2,
                    )
                    if state.lost_frames > MAX_LOST_FRAMES:
                        if TRACK_NEVER_DROP_ON_LOST:
                            state.lost_frames = MAX_LOST_FRAMES
                        else:
                            print("Tracking lost. Please lasso again.")
                            keep_off = state.proj_offset_xy
                            state = layer_states[_cur_lid] = make_new_state()
                            state.proj_offset_xy = keep_off
                            pending_auto_select_xy = None
                            pending_layer_rebind_id = None
                            pointer_active_selected_by_finger = False
                            geom_corners = []
                            geom_surfaces = []
                            geom_last_update_frame = -999999

                depth_text = "Distance: n/a"
                if state.curr_depth_m is not None:
                    depth_text = f"Distance: {state.curr_depth_m:.2f} m"
                cv2.putText(
                    display,
                    depth_text,
                    (15, 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                )
                if tracking_mode_text:
                    cv2.putText(
                        display,
                        tracking_mode_text,
                        (15, 79),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.56,
                        (255, 255, 255),
                        2,
                    )

            # Secondary tracking: run SAM2 for all other locked layers (image already set by active layer)
            _sam2_set_for_secondary = state.target_locked and state.prev_mask is not None and sam2_predictor is not None
            for _sec_lid, _sec_ls in list(layer_states.items()):
                if _sec_lid == _cur_lid or not _sec_ls.target_locked or _sec_ls.prev_mask is None:
                    continue
                _sec_layer = get_projection_layer_by_id(projection_layers, _sec_lid)
                if _sec_layer is None:
                    continue
                if sam2_predictor is not None:
                    _sec_mask = sam2_track_frame(
                        sam2_predictor, frame, _sec_ls.prev_mask,
                        ref_mask=_sec_ls.ref_mask,
                        shape_template=_sec_ls.shape_template,
                        _skip_set_image=_sam2_set_for_secondary,
                    )
                    _sam2_set_for_secondary = True  # image set after first call
                    if _sec_mask is not None and mask_iou(_sec_mask, _sec_ls.prev_mask) >= 0.03:
                        _sec_ls.prev_mask = _sec_mask
                        _sec_layer.mask = _sec_mask
                        _sec_ls.lost_frames = 0
                        _sec_ls.frame_idx += 1
                        if _sec_ls.frame_idx % GALLERY_UPDATE_EVERY_N == 0:
                            update_appearance_gallery(_sec_ls.appearance_gallery, frame, _sec_mask)
                        _cand_tid = assign_track_id_from_mask(_sec_mask, tracked_candidates)
                        if _cand_tid is not None:
                            _sec_ls.yolo_track_id = _cand_tid
                            _sec_layer.track_id = _cand_tid
                        _sec_layer.lost_frames = 0
                    else:
                        _sec_ls.lost_frames += 1
                        _sec_layer.lost_frames += 1
                else:
                    # YOLO-only fallback for secondary layers
                    _sec_picked = select_tracking_candidate(
                        candidates,
                        prev_mask=_sec_ls.prev_mask,
                        white_mask=white_mask_hsv_lab(frame, _sec_ls.white_model) if _sec_ls.white_model else white_mask_hsv_lab(frame, state.white_model) if state.white_model else np.zeros(frame.shape[:2], dtype=bool),
                        ref_white_ratio=_sec_ls.ref_white_ratio,
                        ref_center_xy=_sec_ls.ref_center_xy,
                        ref_area_px=_sec_ls.ref_area_px,
                        depth_m=depth_m,
                        depth_target_m=_sec_ls.curr_depth_m,
                        expected_center_xy=predict_expected_center_xy(_sec_ls),
                        expected_area_px=_sec_ls.area_ema_px,
                        frame_bgr=frame,
                        appearance_gallery=_sec_ls.appearance_gallery,
                    )
                    if _sec_picked is not None:
                        _sm, _ss, _sd, _ = _sec_picked
                        _sec_ls.prev_mask = _sm
                        _sec_layer.mask = _sm
                        _sec_ls.lost_frames = 0
                        _sec_ls.frame_idx += 1
                        update_motion_from_mask(_sec_ls, _sm)
                        _cand_tid = assign_track_id_from_mask(_sm, tracked_candidates)
                        if _cand_tid is not None:
                            _sec_ls.yolo_track_id = _cand_tid
                            _sec_layer.track_id = _cand_tid
                        _sec_layer.lost_frames = 0
                    else:
                        _sec_ls.lost_frames += 1
                        _sec_layer.lost_frames += 1

            just_locked = (not was_target_locked) and state.target_locked
            if just_locked and texture_mode in ("stream", "krea"):
                projector_texture_bgr = None
                texture_status_text = "Area selected. Isi prompt dari web dashboard untuk generate texture."
                texture_status_left = TEXTURE_STATUS_FRAMES
            if pending_layer_rebind_id is not None and state.target_locked:
                rebind_layer = get_projection_layer_by_id(projection_layers, int(pending_layer_rebind_id))
                rebind_mask = projector_mask if projector_mask is not None else state.prev_mask
                if rebind_layer is None:
                    print(f"[LAYER] remap skipped: layer {int(pending_layer_rebind_id)} not found.")
                elif rebind_mask is None or (not np.any(rebind_mask)):
                    print(f"[LAYER] remap skipped: empty mask for layer {int(pending_layer_rebind_id)}.")
                else:
                    rebind_layer.mask = rebind_mask.copy()
                    rebind_layer.track_id = state.yolo_track_id
                    rebind_layer.lost_frames = 0
                    active_projection_layer_id = int(rebind_layer.layer_id)
                    auto_select_status_text = f"Layer {int(rebind_layer.layer_id)} mask updated."
                    auto_select_status_left = max(auto_select_status_left, max(12, AUTO_SELECT_STATUS_FRAMES // 2))
                    print(
                        f"[LAYER] remapped layer={int(rebind_layer.layer_id)} "
                        f"track_id={rebind_layer.track_id if rebind_layer.track_id is not None else 'none'} "
                        f"texture_kept={'yes' if rebind_layer.texture_bgr is not None else 'no'}"
                    )
                pending_layer_rebind_id = None

            # Keep active layer attached to the currently tracked target mask so
            # generated texture follows object motion continuously.
            if state.target_locked and active_projection_layer_id is not None:
                active_layer = get_projection_layer_by_id(projection_layers, int(active_projection_layer_id))
                live_mask = projector_mask if projector_mask is not None else state.prev_mask
                if active_layer is not None and live_mask is not None and np.any(live_mask):
                    active_layer.mask = live_mask.copy()
                    active_layer.track_id = state.yolo_track_id
                    active_layer.lost_frames = 0

            analysis_mask = projector_mask if projector_mask is not None else state.prev_mask
            if show_geometry_overlay and state.target_locked and analysis_mask is not None and np.any(analysis_mask):
                if (state.frame_idx - geom_last_update_frame) >= GEOM_UPDATE_EVERY:
                    geom_corners = detect_mask_corners(analysis_mask)
                    geom_surfaces = estimate_visible_surfaces_from_depth(
                        analysis_mask,
                        depth_m,
                        camera_intr,
                        max_planes=GEOM_MAX_PLANES,
                    )
                    geom_last_update_frame = state.frame_idx
                display = draw_corner_surface_overlay(display, geom_corners, geom_surfaces)
                cv2.putText(
                    display,
                    f"K geometry: corners={len(geom_corners)} surfaces={len(geom_surfaces)}",
                    (15, 132),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.53,
                    (255, 255, 255),
                    2,
                )
            else:
                geom_corners = []
                geom_surfaces = []
                geom_last_update_frame = -999999

            if not state.target_locked:
                cv2.putText(
                    display,
                    "Click white object to auto-select/re-select. Shift+Click=manual points. D=Depth  K=Geom  P=Regen  G=Reset  F=Feedback  X=ZeroOff  R=Reset  Q/Esc=Quit",
                    (15, frame_h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                )
            else:
                cv2.putText(
                    display,
                    "Tracking active. D=Toggle  K=Geom  P=Regen  G=Reset  F=Feedback  X=ZeroOff  R=Reset  Q/Esc=Quit",
                    (15, frame_h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                )

            view_text = "View: DEPTH" if show_depth_view else "View: RGB"
            cv2.putText(
                display,
                view_text,
                (max(10, frame_w - 155), 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (255, 255, 255),
                2,
            )
            pipeline_text = "Pipeline: Combined + ID bias"
            cv2.putText(
                display,
                pipeline_text,
                (max(10, frame_w - 230), 52),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                display,
                f"Geom K: {'ON' if show_geometry_overlay else 'OFF'}",
                (max(10, frame_w - 230), 79),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (255, 255, 255),
                2,
            )
            texture_mode_text = "Texture: RED"
            if texture_mode == "stream":
                has_stream_texture = (
                    projector_texture_bgr is not None
                    or any(layer.texture_bgr is not None for layer in projection_layers)
                )
                texture_mode_text = "Texture: STREAM" if has_stream_texture else "Texture: RED fallback"
            cv2.putText(
                display,
                texture_mode_text,
                (max(10, frame_w - 230), 106),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (255, 255, 255),
                2,
            )
            if state.yolo_track_id is not None:
                cv2.putText(
                    display,
                    f"Combined ID hint: {state.yolo_track_id}",
                    (max(10, frame_w - 230), 134),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (255, 255, 255),
                    2,
                )
            if texture_status_text and texture_status_left > 0:
                cv2.putText(
                    display,
                    texture_status_text,
                    (15, max(40, frame_h - 42)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.56,
                    (0, 255, 255),
                    2,
                )
                texture_status_left -= 1
                if texture_status_left <= 0:
                    texture_status_text = None

            has_any_texture_projection = (
                projector_texture_bgr is not None
                or any(layer.texture_bgr is not None for layer in projection_layers)
            )
            if (
                feedback_enabled
                and state.target_locked
                and state.lost_frames == 0
                and projector_mask is not None
                and (not has_any_texture_projection)
                and (state.frame_idx % max(1, PROJ_FB_UPDATE_EVERY) == 0)
            ):
                step = compute_projection_feedback_delta(
                    frame_bgr=frame,
                    expected_mask=projector_mask,
                    projector_w=projector_w,
                    projector_h=projector_h,
                )
                if step is not None:
                    ox, oy = state.proj_offset_xy
                    ox = float(np.clip(ox + step[0], -PROJ_FB_MAX_OFFSET_X, PROJ_FB_MAX_OFFSET_X))
                    oy = float(np.clip(oy + step[1], -PROJ_FB_MAX_OFFSET_Y, PROJ_FB_MAX_OFFSET_Y))
                    state.proj_offset_xy = (ox, oy)

            feedback_paused = feedback_enabled and has_any_texture_projection
            if feedback_paused:
                fb_state = "PAUSED(texture)"
            else:
                fb_state = "ON" if feedback_enabled else "OFF"
            cv2.putText(
                display,
                f"Proj feedback: {fb_state}  off=({state.proj_offset_xy[0]:+.1f},{state.proj_offset_xy[1]:+.1f})",
                (15, 106),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.53,
                (255, 255, 255),
                2,
            )


            pointer_index_only_raw = False
            pointer_detect_source = "none"
            if pointer_gesture_enabled and (not manual_lasso_active):
                pointer_raw, pointer_index_only_raw, pointer_detect_source = detect_hand_pointer(
                    frame,
                    depth_m,
                    mp_hands_detector=mp_hands_detector,
                    mp_hands_module=mp_hands_module,
                )
            else:
                pointer_raw = None
                pointer_index_only_raw = False
                pointer_detect_source = "none"
            if pointer_gesture_enabled and mp_hands_detector is None and (not pointer_mediapipe_warned):
                pointer_mediapipe_warned = True
                auto_select_status_text = "MediaPipe tidak ada, pakai fallback detector."
                auto_select_status_left = AUTO_SELECT_STATUS_FRAMES
            if pointer_raw is not None:
                px, py = int(pointer_raw[0]), int(pointer_raw[1])
                if pointer_xy_smooth is None:
                    pointer_xy_smooth = (float(px), float(py))
                else:
                    a_ptr = float(np.clip(POINTER_SMOOTH_ALPHA, 0.05, 1.0))
                    sx = (1.0 - a_ptr) * float(pointer_xy_smooth[0]) + a_ptr * float(px)
                    sy = (1.0 - a_ptr) * float(pointer_xy_smooth[1]) + a_ptr * float(py)
                    pointer_xy_smooth = (sx, sy)
                pointer_miss_streak = 0
                if pointer_index_only_raw:
                    pointer_index_only_streak += 1
                else:
                    pointer_index_only_streak = max(0, pointer_index_only_streak - 1)
            else:
                pointer_miss_streak += 1
                if pointer_miss_streak >= int(max(1, POINTER_MISS_MAX)):
                    pointer_xy_smooth = None
                pointer_index_only_streak = max(0, pointer_index_only_streak - 1)
            pointer_index_only_active = bool(
                pointer_xy_smooth is not None
                and pointer_index_only_streak >= int(max(1, POINTER_INDEX_ONLY_HOLD_FRAMES))
            )

            pointer_xy_int: tuple[int, int] | None = None
            if pointer_xy_smooth is not None:
                pointer_xy_int = (int(round(pointer_xy_smooth[0])), int(round(pointer_xy_smooth[1])))
            pointer_projection_layer_id = pick_layer_id_from_point(projection_layers, pointer_xy_int)

            pointer_on_active_mask = False
            if pointer_xy_int is not None and projector_mask is not None and np.any(projector_mask):
                ptx, pty = int(pointer_xy_int[0]), int(pointer_xy_int[1])
                mh, mw = projector_mask.shape[:2]
                if 0 <= ptx < mw and 0 <= pty < mh:
                    pointer_on_active_mask = bool(projector_mask[pty, ptx])
            if pointer_projection_layer_id is not None:
                if pointer_hover_hold_layer_id is not None and int(pointer_hover_hold_layer_id) == int(pointer_projection_layer_id):
                    pointer_hover_hold_frames += 1
                else:
                    pointer_hover_hold_layer_id = int(pointer_projection_layer_id)
                    pointer_hover_hold_frames = 1
            else:
                pointer_hover_hold_layer_id = None
                pointer_hover_hold_frames = 0

            now_ts = time.perf_counter()
            pointer_detected_now = pointer_xy_int is not None
            if pointer_detected_now:
                should_log_detect = (not pointer_log_prev_detected) or ((now_ts - pointer_log_last_ts) >= 1.0)
                if should_log_detect:
                    ltxt = "none" if pointer_projection_layer_id is None else str(int(pointer_projection_layer_id))
                    print(
                        f"[POINTER] detected x={int(pointer_xy_int[0])} y={int(pointer_xy_int[1])} "
                        f"layer={ltxt} index_only={'ON' if pointer_index_only_active else 'OFF'} "
                        f"source={pointer_detect_source}"
                    )
                    pointer_log_last_ts = now_ts
                if pointer_index_only_active != pointer_log_prev_index_only:
                    print(f"[POINTER] index-only {'ON' if pointer_index_only_active else 'OFF'}")
            elif pointer_log_prev_detected:
                print("[POINTER] lost")
                pointer_log_last_ts = now_ts
            pointer_log_prev_detected = bool(pointer_detected_now)
            pointer_log_prev_index_only = bool(pointer_index_only_active)

            if (
                pointer_gesture_enabled
                and (not manual_lasso_active)
                and pointer_hover_hold_layer_id is not None
                and pointer_hover_hold_frames >= int(max(1, POINTER_AUTO_SELECT_HOLD_FRAMES))
                and (now_ts - pointer_auto_select_last_ts) >= float(max(0.0, POINTER_AUTO_SELECT_COOLDOWN_SEC))
            ):
                selected_layer_id = int(pointer_hover_hold_layer_id)
                selected_layer = get_projection_layer_by_id(projection_layers, selected_layer_id)
                if selected_layer is not None:
                    if active_projection_layer_id != selected_layer_id:
                        active_projection_layer_id = selected_layer_id
                        auto_select_status_text = f"Finger select: layer {selected_layer_id}"
                        auto_select_status_left = max(12, AUTO_SELECT_STATUS_FRAMES // 2)
                    pointer_active_selected_by_finger = True
                    pointer_auto_select_last_ts = now_ts
                    pointer_hover_hold_frames = 0
            if (
                pointer_active_selected_by_finger
                and active_projection_layer_id is not None
                and pointer_projection_layer_id is None
            ):
                pointer_active_selected_by_finger = False
                auto_select_status_text = "Finger left object: keep texture layer active."
                auto_select_status_left = max(12, AUTO_SELECT_STATUS_FRAMES // 2)

            display_view = apply_camera_view_crop(
                display,
                camera_view_crop_rect_xywh,
                out_w=frame_w,
                out_h=frame_h,
            )
            if show_main_window and main_window_created:
                cv2.imshow(MAIN_WIN, display_view)
            projector_out, projector_layer_masks = compose_projector_layers(
                projector_shape=projector_shape,
                layers=projection_layers,
                depth_m=depth_m,
                camera_intr=camera_intr,
                projection_cam3d_to_proj=projection_cam3d_to_proj,
                homography_cam_to_proj=homography_cam_to_proj,
                projector_offset_xy=state.proj_offset_xy,
                use_texture=(texture_mode in ("stream", "krea")),
            )
            active_layer_exists = (
                active_projection_layer_id is not None
                and get_projection_layer_by_id(projection_layers, int(active_projection_layer_id)) is not None
            )
            active_proj_mask: np.ndarray | None = None
            active_layer_proj_mask: np.ndarray | None = None
            if projector_mask is not None and np.any(projector_mask) and not active_layer_exists:
                active_proj_mask = project_mask_to_projector_u8(
                    projector_shape,
                    projector_mask,
                    depth_m,
                    camera_intr,
                    projection_cam3d_to_proj,
                    homography_cam_to_proj,
                    state.proj_offset_xy,
                )
                if np.any(active_proj_mask):
                    projector_out = apply_projector_fill(
                        projector_out,
                        active_proj_mask,
                        None,  # always solid red on projector
                    )
            if active_projection_layer_id is not None:
                active_layer_proj_mask = projector_layer_masks.get(int(active_projection_layer_id))
                if active_layer_proj_mask is None:
                    active_layer_for_proj = get_projection_layer_by_id(projection_layers, int(active_projection_layer_id))
                    if (
                        active_layer_for_proj is not None
                        and active_layer_for_proj.mask is not None
                        and np.any(active_layer_for_proj.mask)
                    ):
                        active_layer_proj_mask = project_mask_to_projector_u8(
                            projector_shape,
                            active_layer_for_proj.mask,
                            depth_m,
                            camera_intr,
                            projection_cam3d_to_proj,
                            homography_cam_to_proj,
                            state.proj_offset_xy,
                        )

            generating_proj_mask: np.ndarray | None = None
            if projector_generating_layer_id is not None:
                generating_proj_mask = projector_layer_masks.get(int(projector_generating_layer_id))
                if generating_proj_mask is None:
                    generating_layer = get_projection_layer_by_id(projection_layers, int(projector_generating_layer_id))
                    if generating_layer is not None and generating_layer.mask is not None and np.any(generating_layer.mask):
                        generating_proj_mask = project_mask_to_projector_u8(
                            projector_shape,
                            generating_layer.mask,
                            depth_m,
                            camera_intr,
                            projection_cam3d_to_proj,
                            homography_cam_to_proj,
                            state.proj_offset_xy,
                        )
            if generating_proj_mask is not None and np.any(generating_proj_mask):
                projector_out = blend_projector_gradient_overlay(
                    projector_out,
                    generating_proj_mask,
                    phase_sec=(time.perf_counter() - float(projector_generating_started_ts)),
                    alpha=PROJECTOR_GENERATING_GRADIENT_ALPHA,
                )

            nothing_selected = (
                active_projection_layer_id is None
                and (projector_mask is None or not np.any(projector_mask))
            )
            if nothing_selected:
                projector_out = np.full(projector_shape, 179, dtype=np.uint8)
            cv2.imshow(PROJ_WIN, projector_out)

            injected_key: int | None = None
            if dashboard is not None:
                actions = dashboard.pop_actions(max_items=8)
                for action in actions:
                    action_name = str(action.get("action", "")).strip().lower()
                    if action_name == "select_point":
                        px = int(np.clip(int(action.get("x", 0)), 0, max(0, frame_w - 1)))
                        py = int(np.clip(int(action.get("y", 0)), 0, max(0, frame_h - 1)))
                        pending_auto_select_xy = (px, py)
                        _lasso_source = "auto"
                        manual_lasso_active = False
                        state.lasso_points = []
                        state.lasso_done = False
                        layer_id_raw = action.get("layer_id")
                        selected_layer_id: int | None = None
                        if layer_id_raw is not None:
                            try:
                                selected_layer_id = int(layer_id_raw)
                            except Exception:
                                selected_layer_id = None
                        active_projection_layer_id = selected_layer_id
                        pending_layer_rebind_id = selected_layer_id
                        pointer_active_selected_by_finger = False
                        auto_select_status_text = f"Web click @ ({px}, {py})"
                        auto_select_status_left = max(12, AUTO_SELECT_STATUS_FRAMES // 2)
                    elif action_name == "set_texture_prompt":
                        req_prompt = str(action.get("prompt", "")).strip()
                        layer_id_raw = action.get("layer_id")
                        layer_id_val: int | None = None
                        if layer_id_raw is not None:
                            try:
                                layer_id_val = int(layer_id_raw)
                            except Exception:
                                layer_id_val = None
                        pending_texture_request = {
                            "prompt": req_prompt,
                            "layer_id": layer_id_val,
                        }
                        if layer_id_val is not None:
                            active_projection_layer_id = layer_id_val
                            pointer_active_selected_by_finger = False
                    elif action_name == "set_hover_layer":
                        layer_id_raw = action.get("layer_id")
                        if layer_id_raw is None:
                            hover_projection_layer_id = None
                        else:
                            try:
                                hover_projection_layer_id = int(layer_id_raw)
                            except Exception:
                                hover_projection_layer_id = None
                    elif action_name == "clear_active_layer":
                        active_projection_layer_id = None
                        pending_layer_rebind_id = None
                        pointer_active_selected_by_finger = False
                    elif action_name == "manual_lasso_start":
                        manual_lasso_active = True
                        pending_auto_select_xy = None
                        pending_layer_rebind_id = None
                        pointer_active_selected_by_finger = False
                        pointer_hover_hold_layer_id = None
                        pointer_hover_hold_frames = 0
                        pointer_index_only_active = False
                        pointer_index_only_streak = 0
                        pointer_auto_select_last_ts = -1e9
                        pointer_log_prev_detected = False
                        pointer_log_prev_index_only = False
                        pointer_log_last_ts = -1e9
                        if state.target_locked:
                            keep_off = state.proj_offset_xy
                            _cur_lid = active_projection_layer_id if active_projection_layer_id is not None else -1
                            state = layer_states[_cur_lid] = make_new_state()
                            state.proj_offset_xy = keep_off
                            geom_corners = []
                            geom_surfaces = []
                            geom_last_update_frame = -999999
                        state.lasso_points = []
                        state.lasso_done = False
                        auto_select_status_text = "Manual lasso: Shift+click points, Enter/double-click to finish."
                        auto_select_status_left = AUTO_SELECT_STATUS_FRAMES
                    elif action_name == "manual_lasso_add":
                        if manual_lasso_active:
                            px = int(np.clip(int(action.get("x", 0)), 0, max(0, frame_w - 1)))
                            py = int(np.clip(int(action.get("y", 0)), 0, max(0, frame_h - 1)))
                            state.lasso_points.append((px, py))
                            state.lasso_done = False
                    elif action_name == "manual_lasso_finish":
                        if len(state.lasso_points) >= 3:
                            state.lasso_done = True
                            manual_lasso_active = False
                            auto_select_status_text = "Manual lasso OK. Locking target..."
                            auto_select_status_left = max(12, AUTO_SELECT_STATUS_FRAMES // 2)
                            # Save immediately using the raw polygon — this is the ground truth
                            _manual_mask = make_polygon_mask(frame_h, frame_w, state.lasso_points)
                            if np.any(_manual_mask):
                                save_training_sample(frame, _manual_mask, source="manual")
                        else:
                            auto_select_status_text = "Manual lasso needs >= 3 points."
                            auto_select_status_left = AUTO_SELECT_STATUS_FRAMES
                    elif action_name == "manual_lasso_cancel":
                        manual_lasso_active = False
                        state.lasso_points = []
                        state.lasso_done = False
                        auto_select_status_text = "Manual lasso canceled."
                        auto_select_status_left = max(12, AUTO_SELECT_STATUS_FRAMES // 2)
                    elif action_name == "run_calibration":
                        if not args.webcam:
                            pending_recalibration = True
                    elif action_name == "run_self_calibration":
                        if not args.webcam:
                            pending_self_calibration = True
                    elif action_name == "upload_texture":
                        _up_layer_id_raw = action.get("layer_id")
                        _up_b64 = str(action.get("image_b64", ""))
                        if _up_b64:
                            try:
                                _up_arr = np.frombuffer(base64.b64decode(_up_b64), dtype=np.uint8)
                                _up_img = cv2.imdecode(_up_arr, cv2.IMREAD_COLOR)
                                if _up_img is not None:
                                    _up_layer: ProjectionLayer | None = None
                                    if _up_layer_id_raw is not None:
                                        _up_layer = get_projection_layer_by_id(projection_layers, int(_up_layer_id_raw))
                                    if _up_layer is None:
                                        # Auto-create layer from current tracking state
                                        _up_new_id = next_projection_layer_id
                                        next_projection_layer_id += 1
                                        _up_mask = state.prev_mask
                                        _up_layer = ProjectionLayer(
                                            layer_id=_up_new_id,
                                            prompt="",
                                            texture_bgr=_up_img,
                                            mask=_up_mask.copy() if _up_mask is not None else None,
                                            track_id=state.yolo_track_id,
                                            lost_frames=0,
                                        )
                                        projection_layers.append(_up_layer)
                                    else:
                                        _up_layer.texture_bgr = _up_img
                                    active_projection_layer_id = int(_up_layer.layer_id)
                            except Exception as _up_err:
                                print(f"[UPLOAD] Failed to decode texture: {_up_err}")
                    else:
                        injected_key = WEB_UI_KEY_ACTIONS.get(action_name)

            if pending_recalibration:
                pending_recalibration = False
                print("[Calibration] Recalibration triggered from web UI.")
                ensure_main_window()
                new_3d, calib3d_status_new = run_startup_projector_3d_calibration(
                    pipeline=pipeline,
                    align=align,
                    projector_w=projector_w,
                    projector_h=projector_h,
                    depth_scale=depth_scale,
                    camera_intr=camera_intr,
                    calib_json_path=calib3d_path,
                    force_recalibrate=True,
                )
                if new_3d is not None:
                    projection_cam3d_to_proj = new_3d
                    print("[Calibration] 3D calibration updated.")
                elif calib3d_status_new != "cancel":
                    new_h = run_startup_homography_calibration(
                        pipeline=pipeline,
                        align=align,
                        projector_w=projector_w,
                        projector_h=projector_h,
                    )
                    if new_h is not None:
                        homography_cam_to_proj = new_h
                        print("[Calibration] Homography calibration updated.")
                else:
                    print("[Calibration] Recalibration canceled.")

            if pending_self_calibration:
                pending_self_calibration = False
                print("[SelfCalib] Self-calibration triggered from web UI.")
                ensure_main_window()

                def _self_calib_grab():
                    return grab_aligned_color_depth(pipeline, align, depth_scale)

                new_p = run_self_calibration(
                    pipeline=pipeline,
                    align=align,
                    projector_w=projector_w,
                    projector_h=projector_h,
                    depth_scale=depth_scale,
                    camera_intr=camera_intr,
                    proj_win=PROJ_WIN,
                    grab_fn=_self_calib_grab,
                    pop_actions_fn=dashboard.pop_actions if dashboard is not None else lambda max_items=1: [],
                    update_frames_fn=dashboard.update_frames if dashboard is not None else lambda *a, **kw: None,
                    update_state_fn=dashboard.update_state if dashboard is not None else lambda s: None,
                )
                if new_p is not None:
                    projection_cam3d_to_proj = new_p
                    print("[SelfCalib] projection_cam3d_to_proj updated from self-calibration.")
                else:
                    print("[SelfCalib] Self-calibration did not produce a result; keeping existing calibration.")

            if texture_job is not None:
                job_result: dict[str, Any] | None = None
                job_queue = texture_job.get("result_queue")
                if job_queue is not None:
                    try:
                        job_result = job_queue.get_nowait()
                    except queue.Empty:
                        job_result = None

                if job_result is not None:
                    texture_generator = job_result.get("generator", texture_generator)
                    job_status = str(job_result.get("status", "Texture generation finished."))
                    job_texture_raw = job_result.get("texture")
                    job_texture = job_texture_raw if isinstance(job_texture_raw, np.ndarray) else None
                    job_layer_id = int(texture_job.get("layer_id", -1))
                    job_prompt = str(texture_job.get("prompt", "")).strip()
                    job_epoch = int(texture_job.get("epoch", -1))
                    projector_generating_layer_id = None

                    if job_epoch != int(texture_generation_epoch):
                        print("[TEXTURE] stale generation result ignored (state changed).")
                        texture_job = None
                    else:
                        layer = get_projection_layer_by_id(projection_layers, job_layer_id)
                        if layer is None:
                            texture_status_text = f"Texture result ignored: layer {job_layer_id} missing."
                            texture_status_left = TEXTURE_STATUS_FRAMES
                            print(texture_status_text)
                        else:
                            layer.prompt = job_prompt
                            base_mask = projector_mask if projector_mask is not None else state.prev_mask
                            if base_mask is not None and np.any(base_mask):
                                layer.mask = base_mask.copy()
                            _job_ls = layer_states.get(job_layer_id)
                            layer.track_id = _job_ls.yolo_track_id if _job_ls is not None else state.yolo_track_id
                            layer.lost_frames = 0
                            active_projection_layer_id = int(layer.layer_id)

                            if job_prompt == "":
                                layer.texture_bgr = None
                                texture_last_prompt_used = ""
                                texture_status_text = "Texture OFF: projector pakai merah."
                            elif job_texture is None:
                                texture_status_text = (
                                    "Texture gen gagal, prompt tidak diterapkan. "
                                    f"Detail: {job_status}"
                                )
                            else:
                                layer.texture_bgr = job_texture.copy()
                                texture_last_prompt_used = job_prompt
                                texture_status_text = job_status
                            texture_status_left = TEXTURE_STATUS_FRAMES
                            print(texture_status_text)

                        texture_job = None

            if pending_texture_request is not None and texture_job is None:
                req_prompt = str(pending_texture_request.get("prompt", "")).strip()
                req_layer_id = pending_texture_request.get("layer_id")
                print(
                    "[TEXTURE] request "
                    f"layer={req_layer_id if req_layer_id is not None else 'new'} "
                    f"locked={'yes' if state.target_locked else 'no'} "
                    f"prompt=\"{req_prompt[:120]}{'...' if len(req_prompt) > 120 else ''}\""
                )
                if texture_mode not in ("stream", "krea"):
                    texture_status_text = "Texture prompt disabled (run with --texture-mode stream or krea)."
                    texture_status_left = TEXTURE_STATUS_FRAMES
                    print(texture_status_text)
                    pending_texture_request = None
                elif not state.target_locked:
                    texture_status_text = "Pilih object dulu sebelum generate texture."
                    texture_status_left = TEXTURE_STATUS_FRAMES
                    print(texture_status_text)
                    pending_texture_request = None
                else:
                    texture_prompt = req_prompt
                    base_mask = projector_mask if projector_mask is not None else state.prev_mask
                    if req_layer_id is None:
                        req_layer_id = next_projection_layer_id
                        next_projection_layer_id += 1
                    else:
                        next_projection_layer_id = max(next_projection_layer_id, int(req_layer_id) + 1)

                    active_projection_layer_id = int(req_layer_id)
                    layer = get_projection_layer_by_id(projection_layers, int(req_layer_id))
                    if layer is None:
                        layer = ProjectionLayer(
                            layer_id=int(req_layer_id),
                            prompt=texture_prompt,
                            texture_bgr=None,
                            mask=base_mask.copy() if base_mask is not None else None,
                            track_id=state.yolo_track_id,
                            lost_frames=0,
                        )
                        projection_layers.append(layer)
                    else:
                        layer.prompt = texture_prompt
                        if base_mask is not None and np.any(base_mask):
                            layer.mask = base_mask.copy()
                        layer.track_id = state.yolo_track_id
                        layer.lost_frames = 0

                    if texture_prompt == "":
                        layer.texture_bgr = None
                        texture_last_prompt_used = ""
                        projector_generating_layer_id = None
                        texture_status_text = "Texture OFF: projector pakai merah."
                        texture_status_left = TEXTURE_STATUS_FRAMES
                        print(texture_status_text)
                        pending_texture_request = None
                    else:
                        result_queue: "queue.Queue[dict[str, Any]]" = queue.Queue(maxsize=1)
                        worker = threading.Thread(
                            target=run_texture_generation_job,
                            args=(
                                result_queue,
                                texture_generator,
                                texture_prompt,
                                projector_w,
                                projector_h,
                                args,
                            ),
                            name="TextureGenWorker",
                            daemon=True,
                        )
                        texture_job = {
                            "thread": worker,
                            "result_queue": result_queue,
                            "layer_id": int(req_layer_id),
                            "prompt": texture_prompt,
                            "epoch": int(texture_generation_epoch),
                        }
                        projector_generating_layer_id = int(req_layer_id)
                        projector_generating_started_ts = time.perf_counter()
                        texture_status_text = f"Generating texture: layer {int(req_layer_id)}..."
                        texture_status_left = TEXTURE_STATUS_FRAMES
                        print(texture_status_text)
                        worker.start()
                        # Prevent active mask path from repainting over stored layer output.
                        projector_texture_bgr = None
                        pending_texture_request = None

            loop_now = time.perf_counter()
            dt = max(1e-6, loop_now - loop_last_ts)
            loop_last_ts = loop_now
            instant_fps = 1.0 / dt
            if loop_fps_ema <= 0.0:
                loop_fps_ema = instant_fps
            else:
                loop_fps_ema = (0.90 * loop_fps_ema) + (0.10 * instant_fps)

            if show_depth_view:
                dashboard_main = make_depth_arctic_view(depth_m, focus_depth_m=focus_depth_m)
            else:
                dashboard_main = frame.copy()

            # Overlay active layer textures onto camera feed at 60% opacity
            for _ol_layer in projection_layers:
                if _ol_layer.texture_bgr is None or _ol_layer.mask is None:
                    continue
                _ol_mask = np.asarray(_ol_layer.mask)
                if _ol_mask.ndim > 2:
                    _ol_mask = _ol_mask[:, :, 0]
                if np.issubdtype(_ol_mask.dtype, np.floating):
                    _ol_mask = np.nan_to_num(_ol_mask, nan=0.0) >= float(TRACK_PROB_RENDER_THRESH)
                else:
                    _ol_mask = _ol_mask > 0
                if not np.any(_ol_mask):
                    continue
                _ol_dh, _ol_dw = dashboard_main.shape[:2]
                if _ol_mask.shape[:2] != (_ol_dh, _ol_dw):
                    _ol_mask = cv2.resize(_ol_mask.astype(np.uint8), (_ol_dw, _ol_dh), interpolation=cv2.INTER_NEAREST) > 0
                _ol_tex = _ol_layer.texture_bgr
                if _ol_tex.ndim == 2:
                    _ol_tex = cv2.cvtColor(_ol_tex, cv2.COLOR_GRAY2BGR)
                elif _ol_tex.shape[2] > 3:
                    _ol_tex = _ol_tex[:, :, :3]
                if _ol_tex.shape[:2] != (_ol_dh, _ol_dw):
                    _ol_tex = cv2.resize(_ol_tex, (_ol_dw, _ol_dh), interpolation=cv2.INTER_LINEAR)
                dashboard_main[_ol_mask] = np.clip(
                    0.60 * _ol_tex[_ol_mask].astype(np.float32)
                    + 0.40 * dashboard_main[_ol_mask].astype(np.float32),
                    0, 255,
                ).astype(np.uint8)

            dashboard_main = apply_camera_view_crop(
                dashboard_main,
                camera_view_crop_rect_xywh,
                out_w=frame_w,
                out_h=frame_h,
            )
            dashboard_outline_points: list[list[int]] = []
            dashboard_layers_payload: list[dict[str, Any]] = []
            dashboard_mask_src: np.ndarray | None = projector_mask
            if dashboard_mask_src is None and state.prev_mask is not None and np.any(state.prev_mask):
                dashboard_mask_src = state.prev_mask
            if (
                dashboard_mask_src is None
                and state.track_prob is not None
                and np.any(state.track_prob >= TRACK_PROB_KEEP_MIN)
            ):
                dashboard_mask_src = state.track_prob

            dashboard_mask_bool: np.ndarray | None = None
            if dashboard_mask_src is not None:
                m = np.asarray(dashboard_mask_src)
                if m.ndim > 2:
                    m = m[:, :, 0]
                if np.issubdtype(m.dtype, np.floating):
                    m = np.nan_to_num(m, nan=0.0, posinf=1.0, neginf=0.0)
                    if float(np.max(m)) <= 1.05:
                        dashboard_mask_bool = m >= float(TRACK_PROB_RENDER_THRESH)
                    else:
                        dashboard_mask_bool = m >= 127.0
                else:
                    dashboard_mask_bool = m > 0

            if dashboard_mask_bool is not None and np.any(dashboard_mask_bool):
                mask_u8 = (dashboard_mask_bool.astype(np.uint8) * 255)
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, k, iterations=1)
                dashboard_mask_bool = mask_u8 > 0
                dashboard_outline_points = mask_to_outline_points(dashboard_mask_bool)

            for layer in projection_layers:
                layer_outline: list[list[int]] = []
                layer_mask = layer.mask
                if layer_mask is not None and np.any(layer_mask):
                    lm = np.asarray(layer_mask)
                    if lm.ndim > 2:
                        lm = lm[:, :, 0]
                    if np.issubdtype(lm.dtype, np.floating):
                        lm = np.nan_to_num(lm, nan=0.0, posinf=1.0, neginf=0.0)
                        if float(np.max(lm)) <= 1.05:
                            layer_mask_bool = lm >= float(TRACK_PROB_RENDER_THRESH)
                        else:
                            layer_mask_bool = lm >= 127.0
                    else:
                        layer_mask_bool = lm > 0
                    if np.any(layer_mask_bool):
                        layer_outline = mask_to_outline_points(layer_mask_bool)
                dashboard_layers_payload.append(
                    {
                        "id": int(layer.layer_id),
                        "prompt": str(layer.prompt),
                        "texture_active": bool(layer.texture_bgr is not None),
                        "lost_frames": int(layer.lost_frames),
                        "outline": layer_outline,
                    }
                )

            if dashboard is not None:
                if state.frame_idx % max(1, WEB_UI_STREAM_EVERY) == 0:
                    dashboard.update_frames(main_frame_bgr=dashboard_main, projector_frame_bgr=projector_out)
                dashboard_status = ""
                if texture_status_text:
                    dashboard_status = texture_status_text
                elif auto_select_status_text:
                    dashboard_status = auto_select_status_text
                if camera_view_crop_rect_xywh is None:
                    crop_x, crop_y, crop_w, crop_h = 0, 0, frame_w, frame_h
                else:
                    crop_x, crop_y, crop_w, crop_h = camera_view_crop_rect_xywh
                crop_active = not (crop_x == 0 and crop_y == 0 and crop_w == frame_w and crop_h == frame_h)
                dashboard.update_state(
                    {
                        "target_locked": bool(state.target_locked),
                        "lost_frames": int(state.lost_frames),
                        "distance_m": None if state.curr_depth_m is None else float(state.curr_depth_m),
                        "view_mode": "DEPTH" if show_depth_view else "RGB",
                        "geometry_on": bool(show_geometry_overlay),
                        "feedback_state": str(fb_state),
                        "texture_mode": str(texture_mode).upper(),
                        "texture_active": bool(
                            projector_texture_bgr is not None
                            or any(layer.texture_bgr is not None for layer in projection_layers)
                        ),
                        "status_text": dashboard_status,
                        "fps": float(loop_fps_ema),
                        "frame_idx": int(state.frame_idx),
                        "target_outline": dashboard_outline_points,
                        "active_layer_id": active_projection_layer_id,
                        "hover_layer_id": hover_projection_layer_id,
                        "pointer_layer_id": pointer_projection_layer_id,
                        "pointer_index_only": bool(pointer_index_only_active),
                        "pointer_detected": bool(pointer_xy_int is not None),
                        "pointer_x": None if pointer_xy_int is None else int(pointer_xy_int[0]),
                        "pointer_y": None if pointer_xy_int is None else int(pointer_xy_int[1]),
                        "pointer_source": str(pointer_detect_source),
                        "layers": dashboard_layers_payload,
                        "manual_lasso_active": bool(manual_lasso_active),
                        "manual_lasso_points": [[int(x), int(y)] for x, y in state.lasso_points],
                        "camera_view_crop": {
                            "active": bool(crop_active),
                            "x": int(crop_x),
                            "y": int(crop_y),
                            "w": int(crop_w),
                            "h": int(crop_h),
                            "src_w": int(frame_w),
                            "src_h": int(frame_h),
                        },
                    }
                )

            key = cv2.waitKey(1) & 0xFF
            if key == 255 and injected_key is not None:
                key = int(injected_key)
            if key in (27, ord("q")):
                break
            if key in (ord("d"), ord("D")):
                show_depth_view = not show_depth_view
                continue
            if key in (ord("k"), ord("K")):
                show_geometry_overlay = not show_geometry_overlay
                if not show_geometry_overlay:
                    geom_corners = []
                    geom_surfaces = []
                    geom_last_update_frame = -999999
                print(f"Corner/surface overlay: {'ON' if show_geometry_overlay else 'OFF'}")
                continue
            if key in (ord("p"), ord("P")):
                if texture_mode not in ("stream", "krea"):
                    texture_status_text = "Texture prompt disabled (run with --texture-mode stream or krea)."
                    texture_status_left = TEXTURE_STATUS_FRAMES
                    print(texture_status_text)
                    continue
                if not state.target_locked:
                    texture_status_text = "Lock target dulu sebelum generate texture."
                    texture_status_left = TEXTURE_STATUS_FRAMES
                    print(texture_status_text)
                    continue
                prompt_for_regen = texture_prompt
                if prompt_for_regen == "" and active_projection_layer_id is not None:
                    active_layer = get_projection_layer_by_id(projection_layers, int(active_projection_layer_id))
                    if active_layer is not None:
                        prompt_for_regen = str(active_layer.prompt or "").strip()
                if prompt_for_regen == "":
                    texture_status_text = "Prompt kosong. Isi prompt dari web dashboard dulu."
                    texture_status_left = TEXTURE_STATUS_FRAMES
                    print(texture_status_text)
                    continue
                pending_texture_request = {
                    "prompt": prompt_for_regen,
                    "layer_id": active_projection_layer_id,
                }
                if texture_job is not None:
                    texture_status_text = "Texture generator busy. Request queued."
                else:
                    texture_status_text = "Texture request queued."
                texture_status_left = TEXTURE_STATUS_FRAMES
                print(texture_status_text)
                continue
            if key in (ord("g"), ord("G")):
                keep_off = state.proj_offset_xy
                layer_states.clear()
                _cur_lid = -1
                state = layer_states[_cur_lid] = make_new_state()
                state.proj_offset_xy = keep_off
                pending_auto_select_xy = None
                pending_layer_rebind_id = None
                pointer_active_selected_by_finger = False
                manual_lasso_active = False
                pending_texture_request = None
                texture_job = None
                texture_generation_epoch += 1
                projector_generating_layer_id = None
                projector_generating_started_ts = 0.0
                active_projection_layer_id = None
                projection_layers = []
                next_projection_layer_id = 0
                hover_projection_layer_id = None
                pointer_projection_layer_id = None
                pointer_xy_smooth = None
                pointer_miss_streak = 0
                pointer_index_only_active = False
                pointer_index_only_streak = 0
                pointer_hover_hold_layer_id = None
                pointer_hover_hold_frames = 0
                pointer_auto_select_last_ts = -1e9
                pointer_log_prev_detected = False
                pointer_log_prev_index_only = False
                pointer_log_last_ts = -1e9
                geom_corners = []
                geom_surfaces = []
                geom_last_update_frame = -999999
                print("Combined tracking re-armed. Click object to auto-select again.")
                continue
            if key in (ord("f"), ord("F")):
                feedback_enabled = not feedback_enabled
                print(f"Projection feedback: {'ON' if feedback_enabled else 'OFF'}")
                continue
            if key in (ord("x"), ord("X")):
                state.proj_offset_xy = (0.0, 0.0)
                print("Projection feedback offset reset to zero.")
                continue
            if key == ord("r"):
                keep_off = state.proj_offset_xy
                layer_states.clear()
                _cur_lid = -1
                state = layer_states[_cur_lid] = make_new_state()
                state.proj_offset_xy = keep_off
                pending_auto_select_xy = None
                pending_layer_rebind_id = None
                pointer_active_selected_by_finger = False
                manual_lasso_active = False
                pending_texture_request = None
                texture_job = None
                texture_generation_epoch += 1
                projector_generating_layer_id = None
                projector_generating_started_ts = 0.0
                active_projection_layer_id = None
                projection_layers = []
                next_projection_layer_id = 0
                hover_projection_layer_id = None
                pointer_projection_layer_id = None
                pointer_xy_smooth = None
                pointer_miss_streak = 0
                pointer_index_only_active = False
                pointer_index_only_streak = 0
                pointer_hover_hold_layer_id = None
                pointer_hover_hold_frames = 0
                pointer_auto_select_last_ts = -1e9
                pointer_log_prev_detected = False
                pointer_log_prev_index_only = False
                pointer_log_last_ts = -1e9
                geom_corners = []
                geom_surfaces = []
                geom_last_update_frame = -999999
            if key in (13, 10):
                if not state.target_locked and len(state.lasso_points) >= 3:
                    state.lasso_done = True

    finally:
        if mp_hands_detector is not None:
            try:
                mp_hands_detector.close()
            except Exception:
                pass
        if dashboard is not None:
            dashboard.stop()
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

