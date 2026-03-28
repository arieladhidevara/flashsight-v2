import argparse
import inspect
import queue
import threading
from typing import Any

import cv2
import numpy as np

from flashsight.config import (
    TEXTURE_STYLE_SUFFIX,
    TEXTURE_CLAHE_CLIP_LIMIT,
    TEXTURE_CHROMA_GAIN,
    TEXTURE_SATURATION_GAIN,
    TEXTURE_VALUE_CONTRAST_GAIN,
    TEXTURE_S_CURVE_STEEPNESS,
    TEXTURE_UNSHARP_SIGMA,
    TEXTURE_UNSHARP_AMOUNT,
)


class StreamDiffusionTextureGenerator:
    """Lazy text-to-texture generator (Diffusers-first, StreamDiffusion fallback)."""

    def __init__(
        self,
        model_id: str,
        negative_prompt: str,
        num_steps: int,
        guidance_scale: float,
        seed: int,
        warmup_steps: int,
        style_suffix: str = TEXTURE_STYLE_SUFFIX,
        device: str = "cuda:0",
        base_width: int = 512,
        base_height: int = 512,
    ) -> None:
        self.model_id = model_id
        self.negative_prompt = negative_prompt
        self.num_steps = max(1, int(num_steps))
        self.guidance_scale = float(guidance_scale)
        self.seed = int(seed)
        self.warmup_steps = max(0, int(warmup_steps))
        self.style_suffix = (style_suffix or "").strip()
        self.device = device
        self.base_width = max(64, int(base_width))
        self.base_height = max(64, int(base_height))
        self._init_attempted = False
        self._init_error: str | None = None
        self._pipe: Any = None
        self._stream: Any = None
        self._postprocess_image: Any = None
        self._torch: Any = None

    def _compose_prompt(self, prompt: str) -> str:
        p = (prompt or "").strip()
        if p == "":
            return p
        if self.style_suffix == "":
            return p
        return f"{p}, {self.style_suffix}"

    def _stylize_texture_rgb(self, rgb_u8: np.ndarray) -> np.ndarray:
        """Keep texture photorealistic while improving local detail readability."""
        rgb = np.asarray(rgb_u8)
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb.astype(np.float32), 0.0, 255.0).astype(np.uint8)

        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        # Gentle local contrast boost on luminance.
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=float(TEXTURE_CLAHE_CLIP_LIMIT), tileGridSize=(8, 8))
        l_chan = clahe.apply(l_chan)
        # Mild chroma expansion so material variation is visible but still realistic.
        a_f = (a_chan.astype(np.float32) - 128.0) * float(TEXTURE_CHROMA_GAIN) + 128.0
        b_f = (b_chan.astype(np.float32) - 128.0) * float(TEXTURE_CHROMA_GAIN) + 128.0
        a_chan = np.clip(a_f, 0.0, 255.0).astype(np.uint8)
        b_chan = np.clip(b_f, 0.0, 255.0).astype(np.uint8)
        bgr = cv2.cvtColor(cv2.merge((l_chan, a_chan, b_chan)), cv2.COLOR_LAB2BGR)

        # Controlled global saturation + contrast boost.
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * float(TEXTURE_SATURATION_GAIN), 0.0, 255.0)
        v = hsv[:, :, 2]
        v = ((v - 127.5) * float(TEXTURE_VALUE_CONTRAST_GAIN)) + 127.5
        # Soft S-curve for realistic shadow/highlight separation.
        v_norm = np.clip(v / 255.0, 0.0, 1.0)
        steep = float(TEXTURE_S_CURVE_STEEPNESS)
        v_norm = 1.0 / (1.0 + np.exp(-steep * (v_norm - 0.5)))
        v = v_norm * 255.0
        hsv[:, :, 2] = np.clip(v, 0.0, 255.0)
        bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        # Mild unsharp mask to reveal micro-detail without harsh halos.
        blur = cv2.GaussianBlur(bgr, (0, 0), sigmaX=float(TEXTURE_UNSHARP_SIGMA), sigmaY=float(TEXTURE_UNSHARP_SIGMA))
        bgr = cv2.addWeighted(
            bgr,
            1.0 + float(TEXTURE_UNSHARP_AMOUNT),
            blur,
            -float(TEXTURE_UNSHARP_AMOUNT),
            0.0,
        )
        bgr = np.clip(bgr, 0, 255).astype(np.uint8)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def _build_stream_kwargs(self, stream_ctor: Any, pipe: Any, torch_dtype: Any) -> dict[str, Any]:
        params = inspect.signature(stream_ctor).parameters
        kwargs: dict[str, Any] = {}
        if "pipe" in params:
            kwargs["pipe"] = pipe
        if "t_index_list" in params:
            # Keep timestep indexes inside [0, num_steps-1] to avoid OOB on low-step configs.
            n = max(1, int(self.num_steps))
            if n <= 4:
                t_list = list(range(n))
            else:
                t_arr = np.linspace(0, n - 1, num=4, dtype=np.int32)
                t_list = [int(v) for v in np.unique(t_arr)]
                if t_list[-1] != (n - 1):
                    t_list.append(n - 1)
            kwargs["t_index_list"] = t_list
        if "torch_dtype" in params:
            kwargs["torch_dtype"] = torch_dtype
        if "width" in params:
            kwargs["width"] = self.base_width
        if "height" in params:
            kwargs["height"] = self.base_height
        if "frame_buffer_size" in params:
            kwargs["frame_buffer_size"] = 1
        if "use_denoising_batch" in params:
            kwargs["use_denoising_batch"] = True
        if "cfg_type" in params:
            kwargs["cfg_type"] = "none" if self.guidance_scale <= 0.0 else "self"
        return kwargs

    def _lazy_init(self) -> None:
        if self._init_attempted:
            return
        self._init_attempted = True
        try:
            import torch
            from diffusers import StableDiffusionPipeline
        except Exception as e:
            self._init_error = (
                "Diffusers dependencies belum siap. "
                "Install `diffusers` dulu. "
                f"Detail: {e}"
            )
            return

        try:
            torch_dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
            pipe = StableDiffusionPipeline.from_pretrained(
                self.model_id,
                torch_dtype=torch_dtype,
                safety_checker=None,
            )
            pipe = pipe.to(self.device)
            if hasattr(pipe, "enable_xformers_memory_efficient_attention"):
                try:
                    pipe.enable_xformers_memory_efficient_attention()
                except Exception:
                    pass
            if hasattr(pipe, "enable_attention_slicing"):
                try:
                    pipe.enable_attention_slicing()
                except Exception:
                    pass

            self._pipe = pipe
            self._torch = torch
            self._init_error = None
        except Exception as e:
            self._pipe = None
            self._stream = None
            self._init_error = f"Gagal init Diffusers pipeline: {e}"
            return

        # Optional StreamDiffusion setup (kept as fallback path).
        try:
            from streamdiffusion import StreamDiffusion
            from streamdiffusion.image_utils import postprocess_image

            kwargs = self._build_stream_kwargs(StreamDiffusion.__init__, self._pipe, torch_dtype)
            self._stream = StreamDiffusion(**kwargs)
            if hasattr(self._stream, "load_lcm_lora"):
                try:
                    self._stream.load_lcm_lora()
                except Exception:
                    pass
            if hasattr(self._stream, "fuse_lora"):
                try:
                    self._stream.fuse_lora()
                except Exception:
                    pass
            self._postprocess_image = postprocess_image
        except Exception:
            self._stream = None

    def _prepare_prompt(self, prompt: str) -> None:
        if self._stream is None or not hasattr(self._stream, "prepare"):
            raise RuntimeError("StreamDiffusion object belum siap (prepare missing).")

        prepare_fn = self._stream.prepare
        neg = self.negative_prompt
        attempts = [
            lambda: prepare_fn(
                prompt=prompt,
                negative_prompt=neg,
                num_inference_steps=self.num_steps,
                guidance_scale=self.guidance_scale,
            ),
            lambda: prepare_fn(prompt, neg, self.num_steps, self.guidance_scale),
            lambda: prepare_fn(prompt),
        ]
        last_type_error: Exception | None = None
        for fn in attempts:
            try:
                fn()
                return
            except TypeError as e:
                last_type_error = e
                continue
        if last_type_error is not None:
            raise RuntimeError(f"Gagal prepare prompt: {last_type_error}") from last_type_error
        raise RuntimeError("Gagal prepare prompt.")

    def _invoke_stream(self) -> Any:
        if self._stream is None:
            raise RuntimeError("StreamDiffusion object belum siap.")

        run_errors: list[str] = []
        txt2img_fn = getattr(self._stream, "txt2img", None)
        if callable(txt2img_fn):
            for args in ((), (1,)):
                try:
                    return txt2img_fn(*args)
                except TypeError as e:
                    run_errors.append(f"txt2img{args} type-error: {e}")
                except Exception as e:
                    run_errors.append(f"txt2img{args} runtime-error: {e}")
                    break

        if callable(self._stream):
            try:
                return self._stream()
            except Exception as e:
                run_errors.append(f"stream() runtime-error: {e}")

        msg = "; ".join(run_errors[-3:]) if run_errors else "no callable inference method"
        raise RuntimeError(f"Gagal run StreamDiffusion: {msg}")

    def _to_rgb_uint8(self, output: Any) -> np.ndarray:
        arr_any: Any = output
        if self._postprocess_image is not None:
            try:
                arr_any = self._postprocess_image(output, output_type="np")
            except TypeError:
                arr_any = self._postprocess_image(output)

        if isinstance(arr_any, (list, tuple)):
            if len(arr_any) <= 0:
                raise RuntimeError("Output StreamDiffusion kosong.")
            arr_any = arr_any[0]

        arr = np.asarray(arr_any)
        if arr.ndim == 4:
            arr = arr[0]
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=2)
        if arr.ndim != 3:
            raise RuntimeError(f"Bentuk output texture tidak valid: {arr.shape}")
        if arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=2)
        elif arr.shape[2] > 3:
            arr = arr[:, :, :3]

        if arr.dtype != np.uint8:
            arr = arr.astype(np.float32)
            arr = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
            vmax = float(np.max(arr)) if arr.size > 0 else 255.0
            if vmax <= 1.1:
                arr *= 255.0
            arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)
        return arr

    def generate_texture(self, prompt: str, out_w: int, out_h: int) -> tuple[np.ndarray | None, str | None]:
        prompt = (prompt or "").strip()
        if prompt == "":
            return None, "Prompt kosong, texture dimatikan."
        prompt_effective = self._compose_prompt(prompt)

        self._lazy_init()
        if self._pipe is None and self._stream is None:
            return None, self._init_error or "Texture pipeline tidak tersedia."

        try:
            if self._pipe is not None:
                pipe = self._pipe
                gen = None
                if self.seed >= 0 and self._torch is not None:
                    try:
                        gen = self._torch.Generator(device=self.device).manual_seed(int(self.seed))
                    except Exception:
                        gen = self._torch.Generator().manual_seed(int(self.seed))
                call_params = {
                    "prompt": prompt_effective,
                    "negative_prompt": self.negative_prompt,
                    "num_inference_steps": int(self.num_steps),
                    "guidance_scale": float(self.guidance_scale),
                    "width": int(self.base_width),
                    "height": int(self.base_height),
                }
                if gen is not None and "generator" in inspect.signature(pipe.__call__).parameters:
                    call_params["generator"] = gen
                if self._torch is not None:
                    with self._torch.inference_mode():
                        out = pipe(**call_params)
                else:
                    out = pipe(**call_params)
                image = None
                if hasattr(out, "images") and isinstance(out.images, list) and len(out.images) > 0:
                    image = out.images[0]
                elif isinstance(out, list) and len(out) > 0:
                    image = out[0]
                if image is None:
                    raise RuntimeError("Diffusers output kosong.")
                if hasattr(image, "convert"):
                    rgb = np.asarray(image.convert("RGB"))
                else:
                    rgb = np.asarray(image)
                    if rgb.ndim == 2:
                        rgb = np.repeat(rgb[:, :, None], 3, axis=2)
                    if rgb.shape[-1] > 3:
                        rgb = rgb[:, :, :3]
                    if rgb.dtype != np.uint8:
                        rgb = np.clip(rgb.astype(np.float32), 0.0, 255.0).astype(np.uint8)
                if rgb.shape[:2] != (out_h, out_w):
                    rgb = cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                return bgr, None

            if self._stream is None:
                return None, self._init_error or "StreamDiffusion tidak tersedia."

            if self.seed >= 0 and self._torch is not None:
                self._torch.manual_seed(self.seed)
            self._prepare_prompt(prompt_effective)
            for _ in range(self.warmup_steps):
                _ = self._invoke_stream()
            out = self._invoke_stream()
            rgb = self._to_rgb_uint8(out)
            if rgb.shape[:2] != (out_h, out_w):
                rgb = cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            return bgr, None
        except Exception as e:
            return None, str(e)


def regenerate_texture_from_prompt(
    generator: StreamDiffusionTextureGenerator | None,
    prompt: str,
    projector_w: int,
    projector_h: int,
    args: argparse.Namespace,
) -> tuple[StreamDiffusionTextureGenerator | None, np.ndarray | None, str]:
    prompt = (prompt or "").strip()
    if prompt == "":
        return generator, None, "Texture OFF: projector pakai merah."
    prompt_short = prompt[:120] + ("..." if len(prompt) > 120 else "")
    print(f"[TEXTURE] generate start prompt=\"{prompt_short}\"")

    if generator is None:
        max_side = 768.0
        scale = max_side / float(max(projector_w, projector_h, 1))
        base_w = int(max(256, round((float(projector_w) * scale) / 8.0) * 8))
        base_h = int(max(256, round((float(projector_h) * scale) / 8.0) * 8))
        generator = StreamDiffusionTextureGenerator(
            model_id=str(args.texture_model_id),
            negative_prompt=str(args.texture_negative_prompt or ""),
            num_steps=int(args.texture_steps),
            guidance_scale=float(args.texture_guidance),
            seed=int(args.texture_seed),
            warmup_steps=int(args.texture_warmup),
            device="cuda:0",
            base_width=base_w,
            base_height=base_h,
        )

    tex, err = generator.generate_texture(prompt=prompt, out_w=projector_w, out_h=projector_h)
    if tex is None:
        print(f"[TEXTURE] generate failed prompt=\"{prompt_short}\" err={err}")
        return generator, None, f"Texture gen gagal: {err}"
    print(f"[TEXTURE] generate ok prompt=\"{prompt_short}\"")
    return generator, tex, f"Texture applied: \"{prompt}\""


def run_texture_generation_job(
    result_queue: "queue.Queue[dict[str, Any]]",
    generator: StreamDiffusionTextureGenerator | None,
    prompt: str,
    projector_w: int,
    projector_h: int,
    args: argparse.Namespace,
) -> None:
    try:
        out_generator, out_texture, out_status = regenerate_texture_from_prompt(
            generator,
            prompt,
            projector_w,
            projector_h,
            args,
        )
        result_queue.put(
            {
                "generator": out_generator,
                "texture": out_texture,
                "status": str(out_status),
            }
        )
    except Exception as e:
        result_queue.put(
            {
                "generator": generator,
                "texture": None,
                "status": f"Texture gen gagal: {e}",
            }
        )


def apply_projector_fill(
    out_bgr: np.ndarray,
    proj_mask_u8: np.ndarray,
    texture_bgr: np.ndarray | None,
) -> np.ndarray:
    out = out_bgr
    if texture_bgr is None:
        out[proj_mask_u8 > 0] = (0, 0, 255)
        return out

    tex = texture_bgr
    if tex.ndim == 2:
        tex = cv2.cvtColor(tex, cv2.COLOR_GRAY2BGR)
    elif tex.ndim == 3 and tex.shape[2] > 3:
        tex = tex[:, :, :3]
    if tex.dtype != np.uint8:
        tex = tex.astype(np.float32)
        tex = np.nan_to_num(tex, nan=0.0, posinf=255.0, neginf=0.0)
        vmax = float(np.max(tex)) if tex.size > 0 else 255.0
        if vmax <= 1.1:
            tex *= 255.0
        tex = np.clip(tex, 0.0, 255.0).astype(np.uint8)
    if tex.shape[:2] != out.shape[:2]:
        tex = cv2.resize(tex, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_CUBIC)

    out[proj_mask_u8 > 0] = tex[proj_mask_u8 > 0]
    return out
