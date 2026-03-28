"""
Offline SAM2 fine-tuning script for FlashSight.

Usage:
    python train_sam2.py

Reads training data from ./training_data/ (collected during app sessions),
fine-tunes the SAM2 mask decoder, and saves updated weights alongside the
original checkpoint so the app can load it next run.

Only the mask decoder is trained — the image encoder and prompt encoder stay
frozen. This keeps training fast and prevents catastrophic forgetting of
SAM2's general segmentation ability.

Output: models/sam2_hiera_tiny_finetuned.pt  (drop-in replacement checkpoint)
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

# ── config ────────────────────────────────────────────────────────────────────
SAM2_MODEL_CFG  = "configs/sam2/sam2_hiera_t.yaml"
SAM2_CHECKPOINT = "models/sam2_hiera_tiny.pt"
OUTPUT_CHECKPOINT = "models/sam2_hiera_tiny_finetuned.pt"
TRAINING_DATA_DIR = Path("training_data")

EPOCHS          = 20       # full passes over the dataset
LR              = 2e-5     # small LR to avoid overwriting general knowledge
WEIGHT_DECAY    = 1e-4
N_PROMPT_POINTS = 5        # positive points sampled from GT mask as prompts
FOCAL_ALPHA     = 0.25
FOCAL_GAMMA     = 2.0
DICE_WEIGHT     = 0.5      # weight of dice loss vs focal loss
DEVICE          = "cuda" if torch.cuda.is_available() else "cpu"
# ──────────────────────────────────────────────────────────────────────────────


# ── losses ────────────────────────────────────────────────────────────────────

def focal_loss(pred_logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    p = torch.sigmoid(pred_logits)
    ce = F.binary_cross_entropy_with_logits(pred_logits, targets, reduction="none")
    p_t = p * targets + (1 - p) * (1 - targets)
    alpha_t = FOCAL_ALPHA * targets + (1 - FOCAL_ALPHA) * (1 - targets)
    loss = alpha_t * (1 - p_t) ** FOCAL_GAMMA * ce
    return loss.mean()


def dice_loss(pred_logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    p = torch.sigmoid(pred_logits).flatten(1)
    t = targets.flatten(1)
    inter = (p * t).sum(1)
    denom = p.sum(1) + t.sum(1)
    return (1 - (2 * inter + 1) / (denom + 1)).mean()


def seg_loss(pred_logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return focal_loss(pred_logits, targets) + DICE_WEIGHT * dice_loss(pred_logits, targets)


# ── data ──────────────────────────────────────────────────────────────────────

def load_dataset(data_dir: Path) -> list[dict]:
    """Return list of {frame_path, mask_path, source} dicts."""
    samples = []
    for meta_path in sorted(data_dir.glob("*_meta.json")):
        meta = json.loads(meta_path.read_text())
        stem = meta_path.stem.replace("_meta", "")
        frame_path = data_dir / f"{stem}_frame.jpg"
        mask_path  = data_dir / f"{stem}_mask.png"
        if frame_path.exists() and mask_path.exists():
            samples.append({
                "frame": frame_path,
                "mask":  mask_path,
                "source": meta.get("source", "auto"),
            })
    return samples


def sample_prompt_points(
    mask: np.ndarray, n: int = N_PROMPT_POINTS
) -> np.ndarray:
    """Sample N positive points from inside the GT mask."""
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        h, w = mask.shape
        return np.array([[w // 2, h // 2]], dtype=np.float32)
    idxs = np.linspace(0, len(xs) - 1, min(n, len(xs)), dtype=int)
    return np.stack([xs[idxs], ys[idxs]], axis=1).astype(np.float32)


# ── train ─────────────────────────────────────────────────────────────────────

def main() -> None:
    print(f"Device: {DEVICE}")

    # Load dataset
    if not TRAINING_DATA_DIR.exists():
        print(f"No training data found at '{TRAINING_DATA_DIR}'. Run the app first.")
        return
    samples = load_dataset(TRAINING_DATA_DIR)
    if not samples:
        print("No valid samples found. Collect some auto/manual selections first.")
        return

    # Prefer manual (ground truth) samples; weight them 3× during sampling
    weighted = []
    for s in samples:
        w = 3 if s["source"] == "manual" else 1
        weighted.extend([s] * w)

    n_auto   = sum(1 for s in samples if s["source"] == "auto")
    n_manual = sum(1 for s in samples if s["source"] == "manual")
    print(f"Dataset: {len(samples)} samples  (auto={n_auto}, manual={n_manual})")

    # Build SAM2
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    ckpt = Path(SAM2_CHECKPOINT)
    if not ckpt.exists():
        print(f"Checkpoint '{SAM2_CHECKPOINT}' not found.")
        return

    print("Loading SAM2...")
    sam2_model = build_sam2(SAM2_MODEL_CFG, str(ckpt), device=DEVICE)
    predictor  = SAM2ImagePredictor(sam2_model)

    # Freeze everything except the mask decoder
    for name, param in sam2_model.named_parameters():
        param.requires_grad = "mask_decoder" in name
    trainable = sum(p.numel() for p in sam2_model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in sam2_model.parameters())
    print(f"Trainable params: {trainable:,} / {total:,}  (mask decoder only)")

    optimizer = AdamW(
        [p for p in sam2_model.parameters() if p.requires_grad],
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=LR / 10)

    best_loss = float("inf")

    for epoch in range(1, EPOCHS + 1):
        random.shuffle(weighted)
        epoch_loss = 0.0
        n_steps = 0

        for sample in weighted:
            # Load frame + mask
            frame_bgr = cv2.imread(str(sample["frame"]))
            mask_u8   = cv2.imread(str(sample["mask"]), cv2.IMREAD_GRAYSCALE)
            if frame_bgr is None or mask_u8 is None:
                continue
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            gt_mask   = (mask_u8 > 127).astype(np.float32)   # H×W float

            # Build prompts from GT mask
            pts    = sample_prompt_points(gt_mask.astype(np.uint8))
            labels = np.ones(len(pts), dtype=np.int32)

            # Encode image with frozen encoder (no grad needed here)
            with torch.no_grad():
                predictor.set_image(frame_rgb)

            # --- Manual decoder forward so gradients flow through mask decoder ---
            pts_t    = torch.from_numpy(pts).unsqueeze(0).to(DEVICE)      # (1, N, 2)
            labels_t = torch.from_numpy(labels).unsqueeze(0).to(DEVICE)   # (1, N)

            optimizer.zero_grad()
            with torch.enable_grad():
                # Prompt encoder (frozen weights but we still need its output)
                sparse_emb, dense_emb = sam2_model.sam_prompt_encoder(
                    points=(pts_t, labels_t), boxes=None, masks=None
                )

                # Pull stored image features from predictor
                img_embed    = predictor._features["image_embed"][-1].unsqueeze(0)
                high_res_feats = [
                    f[-1].unsqueeze(0) for f in predictor._features["high_res_feats"]
                ]

                # Mask decoder — only this part has requires_grad=True
                low_res_masks, _, _, _ = sam2_model.sam_mask_decoder(
                    image_embeddings=img_embed,
                    image_pe=sam2_model.sam_prompt_encoder.get_dense_pe(),
                    sparse_prompt_embeddings=sparse_emb,
                    dense_prompt_embeddings=dense_emb,
                    multimask_output=False,
                    repeat_image=False,
                    high_res_features=high_res_feats,
                )
                # low_res_masks: (1, 1, H_low, W_low)
                pred   = low_res_masks.squeeze(1)   # (1, H_low, W_low)
                gt_h, gt_w = pred.shape[-2], pred.shape[-1]
                gt_resized = torch.from_numpy(
                    cv2.resize(gt_mask, (gt_w, gt_h), interpolation=cv2.INTER_NEAREST)
                ).float().to(DEVICE).unsqueeze(0)   # (1, H_low, W_low)

                loss = seg_loss(pred, gt_resized)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in sam2_model.parameters() if p.requires_grad], 1.0
            )
            optimizer.step()

            epoch_loss += loss.item()
            n_steps += 1

        scheduler.step()
        avg_loss = epoch_loss / max(1, n_steps)
        print(f"Epoch {epoch:02d}/{EPOCHS}  loss={avg_loss:.4f}  lr={scheduler.get_last_lr()[0]:.2e}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(sam2_model.state_dict(), OUTPUT_CHECKPOINT)
            print(f"  [best] Saved model -> {OUTPUT_CHECKPOINT}")

    print(f"\nDone. Best loss: {best_loss:.4f}")
    print(f"Fine-tuned checkpoint: {OUTPUT_CHECKPOINT}")
    print(f"\nTo use: set SAM2_CHECKPOINT = \"{OUTPUT_CHECKPOINT}\" in main.py")


if __name__ == "__main__":
    main()
