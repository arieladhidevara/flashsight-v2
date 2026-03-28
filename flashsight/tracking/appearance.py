import cv2
import numpy as np

from flashsight.config import GALLERY_MAX_ENTRIES, GALLERY_MIN_MASK_PX


def compute_appearance_histogram(frame_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Compute a normalized HSV histogram for pixels inside mask."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask_u8 = mask.astype(np.uint8) * 255
    h_hist = cv2.calcHist([hsv], [0], mask_u8, [36], [0, 180]).flatten()
    s_hist = cv2.calcHist([hsv], [1], mask_u8, [32], [0, 256]).flatten()
    hist = np.concatenate([h_hist, s_hist]).astype(np.float32)
    total = hist.sum()
    if total > 0:
        hist /= total
    return hist


def gallery_best_similarity(hist: np.ndarray, gallery: list) -> float:
    """Return the highest similarity between hist and gallery entries."""
    if not gallery:
        return 0.5
    best = 0.0
    for g in gallery:
        dist = float(cv2.compareHist(hist, g, cv2.HISTCMP_BHATTACHARYYA))
        sim = float(np.exp(-2.5 * dist))
        if sim > best:
            best = sim
    return best


def update_appearance_gallery(
    gallery: list,
    frame_bgr: np.ndarray,
    mask: np.ndarray,
) -> None:
    """Add histogram entry and keep gallery diverse."""
    if int(np.count_nonzero(mask)) < GALLERY_MIN_MASK_PX:
        return
    new_hist = compute_appearance_histogram(frame_bgr, mask)
    if len(gallery) < GALLERY_MAX_ENTRIES:
        gallery.append(new_hist)
        return
    similarities = [
        float(cv2.compareHist(new_hist, g, cv2.HISTCMP_BHATTACHARYYA))
        for g in gallery
    ]
    replace_idx = int(np.argmin(similarities))
    gallery[replace_idx] = new_hist

__all__ = [
    "compute_appearance_histogram",
    "gallery_best_similarity",
    "update_appearance_gallery",
]
