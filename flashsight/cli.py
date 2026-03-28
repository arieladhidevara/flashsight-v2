import argparse

from flashsight.config import (
    PROJECTOR_X,
    PROJECTOR_Y,
    CALIB3D_JSON_PATH,
    HOMOGRAPHY_JSON_PATH,
    TEXTURE_MODE_DEFAULT,
    TEXTURE_MODEL_ID,
    TEXTURE_NEG_PROMPT,
    TEXTURE_NUM_STEPS,
    TEXTURE_GUIDANCE_SCALE,
    TEXTURE_SEED,
    TEXTURE_WARMUP_STEPS,
    WEB_UI_HOST,
    WEB_UI_PORT,
    POINTER_GESTURE_ENABLED,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FlashSight runtime")
    parser.add_argument("--projector-x", type=int, default=PROJECTOR_X, help="Projector window X position")
    parser.add_argument("--projector-y", type=int, default=PROJECTOR_Y, help="Projector window Y position")
    parser.add_argument("--calib3d-json", type=str, default=CALIB3D_JSON_PATH, help="Path for saved 3D projector calibration JSON")
    parser.add_argument("--homography-json", type=str, default=HOMOGRAPHY_JSON_PATH, help="Path for saved homography calibration JSON")
    parser.add_argument("--recalibrate-3d", action="store_true", help="Force recalibration mode (3D first, then homography fallback)")
    parser.add_argument(
        "--startup-calibrate-if-missing",
        action="store_true",
        help="If calibration files are missing, run interactive calibration during startup",
    )
    parser.add_argument(
        "--calibrate-only",
        action="store_true",
        help="Run calibration flow only (save files, then exit without tracking)",
    )
    parser.add_argument(
        "--texture-mode",
        type=str,
        default=TEXTURE_MODE_DEFAULT,
        choices=("red", "stream", "krea"),
        help="Projection style: legacy red mask, StreamDiffusion texture, or Krea AI realtime.",
    )
    parser.add_argument(
        "--texture-prompt",
        type=str,
        default="",
        help="Initial texture prompt. If empty, prompt is asked after first lock.",
    )
    parser.add_argument(
        "--texture-model-id",
        type=str,
        default=TEXTURE_MODEL_ID,
        help="Diffusion model id/path used by StreamDiffusion.",
    )
    parser.add_argument(
        "--texture-negative-prompt",
        type=str,
        default=TEXTURE_NEG_PROMPT,
        help="Negative prompt for texture generation.",
    )
    parser.add_argument(
        "--texture-steps",
        type=int,
        default=TEXTURE_NUM_STEPS,
        help="Inference steps used when generating texture.",
    )
    parser.add_argument(
        "--texture-guidance",
        type=float,
        default=TEXTURE_GUIDANCE_SCALE,
        help="CFG guidance scale for texture generation.",
    )
    parser.add_argument(
        "--texture-seed",
        type=int,
        default=TEXTURE_SEED,
        help="Random seed for texture generation (-1 keeps random).",
    )
    parser.add_argument(
        "--texture-warmup",
        type=int,
        default=TEXTURE_WARMUP_STEPS,
        help="Warmup iterations after preparing a prompt.",
    )
    parser.add_argument(
        "--krea-url",
        type=str,
        default="",
        help="Krea AI realtime-video server URL (e.g. https://xxx-8000.proxy.runpod.net). Required for --texture-mode krea.",
    )
    parser.add_argument(
        "--krea-strength",
        type=float,
        default=0.70,
        help="Video-to-video denoising strength for Krea AI (0.0–1.0, default 0.70).",
    )
    parser.add_argument(
        "--krea-steps",
        type=int,
        default=4,
        help="Denoising steps for Krea AI generation (default 4).",
    )
    parser.add_argument(
        "--web-ui",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable modern web dashboard UI.",
    )
    parser.add_argument(
        "--web-host",
        type=str,
        default=WEB_UI_HOST,
        help="Web dashboard host (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--web-port",
        type=int,
        default=WEB_UI_PORT,
        help="Web dashboard port.",
    )
    parser.add_argument(
        "--web-open-browser",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Auto-open browser tab for web dashboard.",
    )
    parser.add_argument(
        "--main-window",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Show OpenCV main camera window (default off when web UI is enabled).",
    )
    parser.add_argument(
        "--pointer-gesture",
        action=argparse.BooleanOptionalAction,
        default=POINTER_GESTURE_ENABLED,
        help="Enable optional MediaPipe-assisted hand pointer control.",
    )
    parser.add_argument(
        "--webcam",
        action="store_true",
        help="Use webcam instead of Intel RealSense (no depth data; for testing without hardware).",
    )
    parser.add_argument(
        "--webcam-index",
        type=int,
        default=0,
        help="Webcam device index (default: 0).",
    )
    return parser.parse_args()
