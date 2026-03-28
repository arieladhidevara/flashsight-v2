import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from flashsight.config import (
    MIN_MASK_AREA_PX,
    DEPTH_MIN_M,
    DEPTH_MAX_M,
    AUTO_SELECT_DEPTH_GATE_M,
    AUTO_SELECT_COLOR_LAB_THRESH,
    AUTO_SELECT_COLOR_SAMPLE_RADIUS,
    AUTO_SELECT_SEARCH_RADIUS_PX,
    AUTO_SELECT_PATCH_RADIUS_PX,
    HUMAN_EXCLUDE_ENABLED,
    HUMAN_CLASS_ID,
    HUMAN_EXCLUDE_DILATE_PX,
    SAM2_MODEL_CFG,
    SAM2_CHECKPOINT,
    SAM2_TRACK_N_POINTS,
    WHITE_HSV_S_MAX,
    WHITE_HSV_V_MIN,
    WHITE_LAB_L_MIN,
    WHITE_LAB_AB_DEV_MAX,
    MODEL_IMG_SIZE,
    MODEL_CONF,
    MODEL_IOU,
    MODEL_MAX_DET,
    TRACKER_CFG,
    WhiteModel,
)
from flashsight.utils.mask import (
    keep_largest_component,
    find_nearest_true_pixel,
    sample_depth_near_pixel,
    estimate_white_model,
    white_mask_hsv_lab,
)
from flashsight.tracking.motion import compute_mask_median_depth


def build_color_similarity_mask_from_click(
    frame_bgr: np.ndarray,
    depth_m: np.ndarray | None,
    click_xy: tuple[int, int],
    lab_thresh: float = AUTO_SELECT_COLOR_LAB_THRESH,
) -> np.ndarray | None:
    """Segment object at click using LAB color similarity — works for any color."""
    h, w = frame_bgr.shape[:2]
    cx = int(np.clip(click_xy[0], 0, max(0, w - 1)))
    cy = int(np.clip(click_xy[1], 0, max(0, h - 1)))

    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2Lab).astype(np.float32)

    r = int(AUTO_SELECT_COLOR_SAMPLE_RADIUS)
    x1, x2 = max(0, cx - r), min(w, cx + r + 1)
    y1, y2 = max(0, cy - r), min(h, cy + r + 1)
    seed_lab = lab[y1:y2, x1:x2].reshape(-1, 3).mean(axis=0)

    diff = lab - seed_lab[np.newaxis, np.newaxis, :]
    dist = np.sqrt((diff ** 2).sum(axis=2))
    color_mask = dist <= lab_thresh

    color_u8 = color_mask.astype(np.uint8) * 255
    n_labels, labels, _, _ = cv2.connectedComponentsWithStats(color_u8, connectivity=8)
    if n_labels <= 1:
        return None
    lbl = int(labels[cy, cx])
    if lbl <= 0:
        return None
    m = labels == lbl

    if depth_m is not None:
        seed_depth = sample_depth_near_pixel(depth_m, cx, cy, radius=3)
        if seed_depth is not None:
            valid_d = np.isfinite(depth_m) & (depth_m > DEPTH_MIN_M) & (depth_m < DEPTH_MAX_M)
            gate = valid_d & (np.abs(depth_m - float(seed_depth)) <= AUTO_SELECT_DEPTH_GATE_M)
            m_gate = m & gate
            if int(np.count_nonzero(m_gate)) >= max(60, MIN_MASK_AREA_PX // 2):
                m = m_gate

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m_u8 = cv2.morphologyEx(m.astype(np.uint8) * 255, cv2.MORPH_CLOSE, k, iterations=1)
    m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_OPEN, k, iterations=1)
    m = keep_largest_component(m_u8 > 0)

    if int(np.count_nonzero(m)) < MIN_MASK_AREA_PX:
        return None
    return m


def build_auto_lasso_mask_from_click(
    frame_bgr: np.ndarray,
    depth_m: np.ndarray | None,
    click_xy: tuple[int, int],
) -> np.ndarray | None:
    h, w = frame_bgr.shape[:2]
    cx = int(np.clip(click_xy[0], 0, max(0, w - 1)))
    cy = int(np.clip(click_xy[1], 0, max(0, h - 1)))

    # Adapt white model from local patch around click so threshold follows current lighting.
    patch_mask = np.zeros((h, w), dtype=bool)
    r = int(max(2, AUTO_SELECT_PATCH_RADIUS_PX))
    x1, x2 = max(0, cx - r), min(w, cx + r + 1)
    y1, y2 = max(0, cy - r), min(h, cy + r + 1)
    patch_mask[y1:y2, x1:x2] = True
    model_local = estimate_white_model(frame_bgr, patch_mask)
    white = white_mask_hsv_lab(frame_bgr, model_local)

    seed = find_nearest_true_pixel(white, cx, cy, AUTO_SELECT_SEARCH_RADIUS_PX)
    if seed is None:
        # Fallback to default white thresholds if local patch estimate misses.
        white_default = white_mask_hsv_lab(
            frame_bgr,
            WhiteModel(
                s_max=float(WHITE_HSV_S_MAX),
                v_min=float(WHITE_HSV_V_MIN),
                l_min=float(WHITE_LAB_L_MIN),
                ab_dev_max=float(WHITE_LAB_AB_DEV_MAX),
            ),
        )
        white = white_default
        seed = find_nearest_true_pixel(white, cx, cy, AUTO_SELECT_SEARCH_RADIUS_PX)
        if seed is None:
            return None

    sx, sy = seed
    white_u8 = (white.astype(np.uint8) * 255)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(white_u8, connectivity=8)
    if num_labels <= 1:
        return None
    lbl = int(labels[sy, sx])
    if lbl <= 0:
        return None
    m = labels == lbl

    # Keep only depth-near pixels around the clicked seed when depth is valid.
    if depth_m is not None:
        seed_depth = sample_depth_near_pixel(depth_m, sx, sy, radius=3)
        if seed_depth is not None:
            valid_d = np.isfinite(depth_m) & (depth_m > DEPTH_MIN_M) & (depth_m < DEPTH_MAX_M)
            gate = valid_d & (np.abs(depth_m - float(seed_depth)) <= AUTO_SELECT_DEPTH_GATE_M)
            m_gate = m & gate
            if int(np.count_nonzero(m_gate)) >= max(60, MIN_MASK_AREA_PX // 2):
                m = m_gate

    m_u8 = (m.astype(np.uint8) * 255)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_CLOSE, k, iterations=1)
    m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_OPEN, k, iterations=1)
    m = keep_largest_component(m_u8 > 0)
    if int(np.count_nonzero(m)) < MIN_MASK_AREA_PX:
        return None
    return m


def _build_human_exclusion_mask(
    masks_xy: list[np.ndarray],
    classes: np.ndarray | None,
    h: int,
    w: int,
) -> np.ndarray | None:
    if (not HUMAN_EXCLUDE_ENABLED) or classes is None or len(masks_xy) <= 0:
        return None

    n = min(len(masks_xy), int(classes.shape[0]))
    if n <= 0:
        return None

    human_mask = np.zeros((h, w), dtype=bool)
    for i in range(n):
        try:
            cls_val = float(np.asarray(classes[i]).reshape(-1)[0])
        except Exception:
            cls_val = float("nan")
        if (not np.isfinite(cls_val)) or int(cls_val) != int(HUMAN_CLASS_ID):
            continue
        poly = masks_xy[i]
        if poly is None or poly.shape[0] < 3:
            continue
        poly_i = np.round(poly).astype(np.int32).reshape((-1, 1, 2))
        tmp_u8 = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(tmp_u8, [poly_i], 255)
        human_mask |= (tmp_u8 > 0)

    if not np.any(human_mask):
        return None

    ksz = int(max(1, HUMAN_EXCLUDE_DILATE_PX))
    if (ksz % 2) == 0:
        ksz += 1
    if ksz > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))
        human_u8 = cv2.dilate((human_mask.astype(np.uint8) * 255), k, iterations=1)
        human_mask = human_u8 > 0
    return human_mask


def _exclude_human_from_mask(mask_bool: np.ndarray, human_mask: np.ndarray | None) -> np.ndarray | None:
    if human_mask is None or (not np.any(human_mask)):
        return mask_bool
    out = mask_bool & (~human_mask)
    if int(np.count_nonzero(out)) < MIN_MASK_AREA_PX:
        return None
    out = keep_largest_component(out)
    if int(np.count_nonzero(out)) < MIN_MASK_AREA_PX:
        return None
    return out


def infer_instance_masks(
    model: Any,
    frame_bgr: np.ndarray,
    device: str,
    use_half: bool,
) -> tuple[list[tuple[np.ndarray, float]], np.ndarray | None]:
    result = model.predict(
        source=frame_bgr,
        device=device,
        imgsz=MODEL_IMG_SIZE,
        conf=MODEL_CONF,
        iou=MODEL_IOU,
        max_det=MODEL_MAX_DET,
        half=use_half,
        verbose=False,
        retina_masks=True,
    )[0]

    if result.masks is None or result.boxes is None:
        return [], None

    confs = result.boxes.conf.detach().cpu().numpy()
    classes = result.boxes.cls.detach().cpu().numpy() if getattr(result.boxes, "cls", None) is not None else None
    masks_xy = result.masks.xy
    h, w = frame_bgr.shape[:2]
    out: list[tuple[np.ndarray, float]] = []
    human_mask = _build_human_exclusion_mask(masks_xy, classes, h, w)
    n = min(len(masks_xy), len(confs), len(classes) if classes is not None else len(masks_xy))

    for i in range(n):
        if classes is not None:
            try:
                cls_val = float(np.asarray(classes[i]).reshape(-1)[0])
            except Exception:
                cls_val = float("nan")
        else:
            cls_val = -1.0
        if np.isfinite(cls_val) and int(cls_val) == int(HUMAN_CLASS_ID):
            continue
        poly = masks_xy[i]
        if poly.shape[0] < 3:
            continue
        poly_i = np.round(poly).astype(np.int32).reshape((-1, 1, 2))
        mask_u8 = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask_u8, [poly_i], 255)
        mask_bool = mask_u8 > 0
        mask_bool = _exclude_human_from_mask(mask_bool, human_mask)
        if mask_bool is None:
            continue
        if int(mask_bool.sum()) < MIN_MASK_AREA_PX:
            continue
        out.append((mask_bool, float(confs[i])))
    return out, human_mask


def infer_tracked_instance_masks(
    model: Any,
    frame_bgr: np.ndarray,
    device: str,
    use_half: bool,
) -> tuple[list[tuple[np.ndarray, float, int]], np.ndarray | None]:
    result = model.track(
        source=frame_bgr,
        device=device,
        imgsz=MODEL_IMG_SIZE,
        conf=MODEL_CONF,
        iou=MODEL_IOU,
        max_det=MODEL_MAX_DET,
        half=use_half,
        verbose=False,
        retina_masks=True,
        persist=True,
        tracker=TRACKER_CFG,
    )[0]

    if result.masks is None or result.boxes is None or result.boxes.id is None:
        return [], None

    confs = result.boxes.conf.detach().cpu().numpy()
    track_ids = result.boxes.id.detach().cpu().numpy()
    classes = result.boxes.cls.detach().cpu().numpy() if getattr(result.boxes, "cls", None) is not None else None
    masks_xy = result.masks.xy
    h, w = frame_bgr.shape[:2]
    n = min(len(masks_xy), len(confs), len(track_ids), len(classes) if classes is not None else len(masks_xy))
    out: list[tuple[np.ndarray, float, int]] = []
    human_mask = _build_human_exclusion_mask(masks_xy, classes, h, w)

    for i in range(n):
        if classes is not None:
            try:
                cls_val = float(np.asarray(classes[i]).reshape(-1)[0])
            except Exception:
                cls_val = float("nan")
        else:
            cls_val = -1.0
        if np.isfinite(cls_val) and int(cls_val) == int(HUMAN_CLASS_ID):
            continue
        poly = masks_xy[i]
        if poly.shape[0] < 3:
            continue
        tid_raw = track_ids[i]
        if not np.isfinite(tid_raw):
            continue
        track_id = int(tid_raw)
        poly_i = np.round(poly).astype(np.int32).reshape((-1, 1, 2))
        mask_u8 = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask_u8, [poly_i], 255)
        mask_bool = mask_u8 > 0
        mask_bool = _exclude_human_from_mask(mask_bool, human_mask)
        if mask_bool is None:
            continue
        if int(mask_bool.sum()) < MIN_MASK_AREA_PX:
            continue
        out.append((mask_bool, float(confs[i]), track_id))
    return out, human_mask


def load_sam2_predictor(device: str) -> Any | None:
    """Load SAM2 image predictor. Returns None if SAM2 is not installed or checkpoint is missing."""
    try:
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
    except ImportError:
        print("SAM2 not installed. Object selection/tracking unavailable.")
        print("  To install: pip install git+https://github.com/facebookresearch/segment-anything-2.git")
        return None
    ckpt = Path(SAM2_CHECKPOINT)
    if not ckpt.exists():
        print(f"SAM2 checkpoint '{SAM2_CHECKPOINT}' not found.")
        print("  Download from: https://github.com/facebookresearch/segment-anything-2/tree/main#model-checkpoints")
        return None
    try:
        import torch
        with torch.inference_mode():
            sam2_model = build_sam2(SAM2_MODEL_CFG, str(ckpt), device=device)
        predictor = SAM2ImagePredictor(sam2_model)
        print(f"SAM2 loaded: {SAM2_CHECKPOINT} on {device}")
        return predictor
    except Exception as e:
        print(f"SAM2 load failed: {e}.")
        return None


def track_white_object(
    frame_bgr: np.ndarray,
    white_model: Any,
    prev_mask: np.ndarray,
    shape_template: np.ndarray | None,
    ref_area_px: float,
) -> np.ndarray | None:
    """Track white object by searching only near its previous position.

    Dilates the previous mask into a search window, finds white blobs inside,
    picks the one with most overlap with the previous mask.  Shape matching is
    used as a secondary sanity check.  Hands / background that are spatially
    separate from the object are naturally excluded.
    """
    try:
        white = white_mask_hsv_lab(frame_bgr, white_model)

        # --- search region: dilate prev mask by a margin that scales with object size ---
        margin = int(max(40, np.sqrt(ref_area_px) * 0.6))
        k_big = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin * 2 + 1, margin * 2 + 1))
        search_region = cv2.dilate(prev_mask.astype(np.uint8), k_big).astype(bool)

        # White pixels inside search window only
        white_local = white & search_region
        k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        white_u8 = cv2.morphologyEx(white_local.astype(np.uint8) * 255, cv2.MORPH_CLOSE, k5)

        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(white_u8, connectivity=8)
        if n_labels <= 1:
            return None

        best_lbl = -1
        best_overlap = -1
        for lbl in range(1, n_labels):
            area = float(stats[lbl, cv2.CC_STAT_AREA])
            if area < MIN_MASK_AREA_PX:
                continue
            if area < ref_area_px / 3.0 or area > ref_area_px * 3.0:
                continue
            # Optional shape sanity check (allows rotation)
            if shape_template is not None:
                blob_mask_u8 = (labels == lbl).astype(np.uint8) * 255
                cnts, _ = cv2.findContours(blob_mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if cnts:
                    score = cv2.matchShapes(shape_template, max(cnts, key=cv2.contourArea),
                                            cv2.CONTOURS_MATCH_I2, 0.0)
                    if score > 0.6:      # wildly different shape — skip
                        continue
            overlap = int(np.count_nonzero((labels == lbl) & prev_mask))
            if overlap > best_overlap:
                best_overlap = overlap
                best_lbl = lbl

        if best_lbl < 0:
            return None
        return (labels == best_lbl)
    except Exception as e:
        print(f"Track error: {e}")
        return None


def sam2_segment_click(
    predictor: Any,
    frame_bgr: np.ndarray,
    click_xy: tuple[int, int],
) -> np.ndarray | None:
    """Use SAM2 to segment the object at the click point. Returns bool mask or None."""
    try:
        import torch
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        with torch.inference_mode():
            predictor.set_image(frame_rgb)
            masks, scores, _ = predictor.predict(
                point_coords=np.array([[click_xy[0], click_xy[1]]], dtype=np.float32),
                point_labels=np.array([1], dtype=np.int32),
                multimask_output=True,
            )
        if masks is None or len(masks) == 0:
            return None
        cx, cy = int(click_xy[0]), int(click_xy[1])
        # Pick the smallest mask that covers the click point (most specific object)
        candidates = []
        for m, s in zip(masks, scores):
            m_bool = m.astype(bool)
            area = int(np.count_nonzero(m_bool))
            if area < MIN_MASK_AREA_PX:
                continue
            h, w = m_bool.shape
            if 0 <= cy < h and 0 <= cx < w and m_bool[cy, cx]:
                candidates.append((area, float(s), m_bool))
        if not candidates:
            return None
        candidates.sort(key=lambda t: t[0])  # smallest area first
        m = candidates[0][2]
        # Stabilize initial mask: fill holes, remove scattered noise, keep main region
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        m_u8 = m.astype(np.uint8) * 255
        m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_CLOSE, k, iterations=2)
        m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_OPEN, k, iterations=1)
        m = keep_largest_component(m_u8 > 0)
        if int(np.count_nonzero(m)) < MIN_MASK_AREA_PX:
            return None
        return m
    except Exception as e:
        print(f"SAM2 segment error: {e}")
        return None


def sam2_track_frame(
    predictor: Any,
    frame_bgr: np.ndarray,
    prev_mask: np.ndarray,
    ref_mask: np.ndarray | None = None,
    shape_template: np.ndarray | None = None,
    _skip_set_image: bool = False,
) -> np.ndarray | None:
    """Re-segment object in new frame using SAM2, guided by previous mask.
    Returns the candidate whose shape best matches the initial shape_template."""
    try:
        import torch
        ys, xs = np.where(prev_mask)
        if len(xs) == 0:
            return None
        n = int(SAM2_TRACK_N_POINTS)
        idxs = np.linspace(0, len(xs) - 1, min(n, len(xs)), dtype=int)
        pts = np.stack([xs[idxs], ys[idxs]], axis=1).astype(np.float32)
        labels = np.ones(len(pts), dtype=np.int32)
        with torch.inference_mode():
            if not _skip_set_image:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                predictor.set_image(frame_rgb)
            masks, _scores, _ = predictor.predict(
                point_coords=pts,
                point_labels=labels,
                multimask_output=True,
            )
        if masks is None or len(masks) == 0:
            return None

        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        allowed = None
        if ref_mask is not None:
            allowed = cv2.dilate(ref_mask.astype(np.uint8) * 255, k_dil, iterations=3) > 0

        # Clean up each candidate then pick the one that best continues from prev_mask.
        # Primary score: IOU with prev_mask (tracks rotation frame-by-frame).
        # Shape template used as a soft penalty only — high mismatch slightly lowers
        # the score but cannot override good spatial overlap.
        best_m = None
        best_score = -float("inf")
        for raw in masks:
            m = raw.astype(bool)
            m_u8 = m.astype(np.uint8) * 255
            m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_CLOSE, k, iterations=1)
            m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_OPEN, k, iterations=1)
            m = keep_largest_component(m_u8 > 0)
            # Constrain to allowed region around initial ref mask
            if allowed is not None:
                m_c = m & allowed
                if int(np.count_nonzero(m_c)) >= MIN_MASK_AREA_PX:
                    m = keep_largest_component(m_c)
            if int(np.count_nonzero(m)) < MIN_MASK_AREA_PX:
                continue
            # IOU with prev_mask: primary driver (handles rotation naturally)
            inter = int(np.count_nonzero(m & prev_mask))
            union = int(np.count_nonzero(m | prev_mask))
            iou = inter / max(1, union)
            # Shape penalty: slightly down-score shapes very different from template
            shape_penalty = 0.0
            if shape_template is not None:
                cnts, _ = cv2.findContours(m.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if cnts:
                    shape_penalty = min(
                        cv2.matchShapes(shape_template, max(cnts, key=cv2.contourArea), cv2.CONTOURS_MATCH_I2, 0.0),
                        1.0,
                    )
            score = iou - 0.25 * shape_penalty
            if score > best_score:
                best_score = score
                best_m = m

        return best_m
    except Exception as e:
        print(f"SAM2 track error: {e}")
        return None


def extract_shape_template(mask: np.ndarray) -> np.ndarray | None:
    """Extract the largest contour from a boolean mask as a shape template."""
    mask_u8 = mask.astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def save_training_sample(
    frame_bgr: np.ndarray,
    mask: np.ndarray,
    source: str = "auto",
    out_dir: Path | None = None,
) -> None:
    """Save a (frame, mask) pair to disk for SAM2 fine-tuning.

    source: "auto"     — initial auto-select (model prediction)
            "manual"   — user-drawn lasso correction (ground truth)
    """
    try:
        if out_dir is None:
            out_dir = Path(__file__).resolve().parent.parent / "training_data"
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = int(time.time() * 1000)
        stem = f"{source}_{ts}"
        cv2.imwrite(
            str(out_dir / f"{stem}_frame.jpg"),
            frame_bgr,
            [cv2.IMWRITE_JPEG_QUALITY, 95],
        )
        cv2.imwrite(str(out_dir / f"{stem}_mask.png"), mask.astype(np.uint8) * 255)
        meta = {
            "source": source,
            "timestamp_ms": ts,
            "mask_area_px": int(np.count_nonzero(mask)),
            "frame_shape": list(frame_bgr.shape),
        }
        (out_dir / f"{stem}_meta.json").write_text(json.dumps(meta, indent=2))
    except Exception as e:
        print(f"[training] save failed: {e}")


def build_fallback_init_mask(
    lasso_mask: np.ndarray,
    white_mask: np.ndarray,
    depth_m: np.ndarray | None,
    lasso_depth_m: float | None,
) -> np.ndarray | None:
    from flashsight.config import DEPTH_INIT_GATE_M
    # Start from lasso and tighten using white cue when enough pixels exist.
    m = lasso_mask.copy()
    white_in_lasso = lasso_mask & white_mask
    if int(white_in_lasso.sum()) >= max(MIN_MASK_AREA_PX, int(0.15 * lasso_mask.sum())):
        m = white_in_lasso

    # If depth is available, keep pixels near lasso depth.
    if depth_m is not None and lasso_depth_m is not None and np.isfinite(lasso_depth_m):
        gate = np.isfinite(depth_m) & (np.abs(depth_m - float(lasso_depth_m)) <= DEPTH_INIT_GATE_M)
        m_depth = m & gate
        if int(m_depth.sum()) >= MIN_MASK_AREA_PX:
            m = m_depth

    m_u8 = (m.astype(np.uint8) * 255)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_CLOSE, k, iterations=1)
    m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_OPEN, k, iterations=1)
    m = m_u8 > 0
    m = keep_largest_component(m)
    if int(m.sum()) < MIN_MASK_AREA_PX:
        return None
    return m
