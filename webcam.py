"""
Gradio 4-safe UI for sketch-to-image (ControlNet Canny) on Mac (MPS).

This version:
- Keeps UI layout/elements unchanged
- Prevents 19–27GB blowups by hard-clamping early (BEFORE canny / pipeline)
- Keeps aspect ratio (no forced square) -> less "too square" output
- No CPU fallback
- Avoids NaN black frames with a one-time safe retry (only when needed)
- Does NOT globally slow down normal images (no heavy tiling/max slicing)
"""

import tempfile
import gradio as gr
import numpy as np
import cv2
import torch
from PIL import Image

from diffusers import StableDiffusionControlNetPipeline, ControlNetModel, DDIMScheduler


# -----------------------------
# Core helpers
# -----------------------------
def setup_device():
    if torch.cuda.is_available():
        return "cuda", torch.float16
    if torch.backends.mps.is_available():
        return "mps", torch.float32  # fast on Apple Silicon
    return "cpu", torch.float32


def _save_temp_png(pil_img: Image.Image) -> str:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
    path = tmp.name
    tmp.close()
    pil_img.save(path)
    return path


def _to_uint8_rgb(img: np.ndarray) -> np.ndarray:
    if img is None:
        return None
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
    return img


def extract_canny(image: np.ndarray, low_threshold=100, high_threshold=200) -> np.ndarray:
    if image is None:
        return None
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    edges = cv2.Canny(gray, int(low_threshold), int(high_threshold))
    return cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)


def _hard_preprocess_keep_aspect(img_np: np.ndarray) -> tuple[np.ndarray, int, int]:
    """
    Keep aspect ratio, clamp early to avoid huge allocations.
    Returns: (img_resized_uint8_rgb, width, height) where width/height are multiples of 64.
    """
    img_np = _to_uint8_rgb(img_np)
    if img_np is None:
        return None, None, None

    h, w = img_np.shape[:2]
    px = h * w

    # Cap long side. For big images (camera/web), use smaller cap.
    max_long = 768 if px <= 1_500_000 else 640

    long_side = max(h, w)
    if long_side > max_long:
        scale = max_long / float(long_side)
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))
        img_np = cv2.resize(img_np, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Round to multiples of 64 (SD requirement)
    h, w = img_np.shape[:2]
    out_w = max(64, (w // 64) * 64)
    out_h = max(64, (h // 64) * 64)
    if (out_w, out_h) != (w, h):
        img_np = cv2.resize(img_np, (out_w, out_h), interpolation=cv2.INTER_AREA)

    return img_np, out_w, out_h


def _center_crop(img_np: np.ndarray, crop_ratio: float = 0.08) -> np.ndarray:
    """
    Remove phone borders / empty margins (cheap).
    """
    if img_np is None:
        return None
    h, w = img_np.shape[:2]
    top = int(h * crop_ratio)
    bottom = int(h * (1 - crop_ratio))
    left = int(w * crop_ratio)
    right = int(w * (1 - crop_ratio))
    if bottom <= top + 64 or right <= left + 64:
        return img_np
    return img_np[top:bottom, left:right]


def _round64_after_crop(img_np: np.ndarray) -> tuple[np.ndarray, int, int]:
    """
    After crop, recompute and enforce multiples-of-64.
    """
    h, w = img_np.shape[:2]
    gen_w = max(64, (w // 64) * 64)
    gen_h = max(64, (h // 64) * 64)
    if (gen_w, gen_h) != (w, h):
        img_np = cv2.resize(img_np, (gen_w, gen_h), interpolation=cv2.INTER_AREA)
    return img_np, gen_w, gen_h


# -----------------------------
# Load model once
# -----------------------------
print("Loading model...")
device, dtype = setup_device()

model_id = "runwayml/stable-diffusion-v1-5"
controlnet_id = "lllyasviel/sd-controlnet-canny"

controlnet = ControlNetModel.from_pretrained(controlnet_id, torch_dtype=dtype)
pipe = StableDiffusionControlNetPipeline.from_pretrained(
    model_id,
    controlnet=controlnet,
    torch_dtype=dtype,
    safety_checker=None,
)
pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
pipe = pipe.to(device)

# Light helpers only (do NOT slow down everything)
pipe.enable_attention_slicing()
pipe.enable_vae_slicing()

print(f"Model loaded on {device} ({dtype})")


@torch.inference_mode()
def generate(input_image, prompt, canny_low, canny_high, steps, guidance, seed):
    if input_image is None:
        return None, None, gr.update(value=None, interactive=False)

    steps = int(steps)
    guidance = float(guidance)
    seed = int(seed)

    # ✅ Clamp early, keep aspect
    img_small, gen_w, gen_h = _hard_preprocess_keep_aspect(input_image)
    if img_small is None:
        return None, None, gr.update(value=None, interactive=False)

    # ✅ Remove phone borders (optional but recommended)
    img_small = _center_crop(img_small, crop_ratio=0.08)
    img_small, gen_w, gen_h = _round64_after_crop(img_small)

    # ✅ Canny on SMALL image only
    canny_img = extract_canny(img_small, canny_low, canny_high)
    canny_pil = Image.fromarray(canny_img)

    if not prompt or not prompt.strip():
        prompt = "a photorealistic product photo, studio lighting, high detail"

    negative = "cartoon, illustration, sketch, line art, low quality, blurry, distorted"

    gen = torch.Generator(device="cpu").manual_seed(seed)

    # ✅ No CPU fallback. If something fails, retry smaller on same device.
    try:
        out = pipe(
            prompt=prompt,
            negative_prompt=negative,
            image=canny_pil,
            width=gen_w,
            height=gen_h,
            num_inference_steps=steps,
            guidance_scale=guidance,
            generator=gen,
        ).images[0]
    except Exception as e:
        print("⚠️ MPS generation failed:", repr(e))
        # Retry smaller (still fast, avoids huge allocations)
        retry_w, retry_h = 256, 256
        canny_retry = cv2.resize(canny_img, (retry_w, retry_h), interpolation=cv2.INTER_AREA)
        out = pipe(
            prompt=prompt,
            negative_prompt=negative,
            image=Image.fromarray(canny_retry),
            width=retry_w,
            height=retry_h,
            num_inference_steps=max(10, min(steps, 20)),
            guidance_scale=min(guidance, 7.5),
            generator=torch.Generator(device="cpu").manual_seed(seed + 1),
        ).images[0]
        canny_img = canny_retry

    # ✅ Black/NaN guard: only if output is basically black -> safe retry
    arr = np.array(out)
    if arr.mean() < 1.0:
        print("⚠️ Detected black/NaN-like output -> safe retry (reduced guidance/steps)")
        out = pipe(
            prompt=prompt,
            negative_prompt=negative,
            image=canny_pil,
            width=gen_w,
            height=gen_h,
            num_inference_steps=max(12, min(steps, 25)),
            guidance_scale=min(guidance, 7.5),
            generator=torch.Generator(device="cpu").manual_seed(seed + 2),
        ).images[0]

    download_path = _save_temp_png(out)
    return out, canny_img, gr.update(value=download_path, interactive=True)


# -----------------------------
# UI (UNCHANGED elements/layout)
# -----------------------------
CSS = """
#gen_img, #canny_img, #in_img { padding: 0 !important; }
#gen_img img, #canny_img img, #in_img img {
  width: 100% !important;
  height: 100% !important;
  object-fit: contain !important;
}
"""

with gr.Blocks(
    title="Sketch to Image - ControlNet Baseline",
    css=CSS,
    analytics_enabled=False,
) as demo:
    gr.Markdown("# Sketch to Image with ControlNet (Canny)")
    gr.Markdown("Upload a sketch/image → Canny edges → photorealistic generation (SD1.5 + ControlNet).")

    with gr.Row(equal_height=True):
        with gr.Column(scale=1, min_width=420):
            input_image = gr.Image(
                label="Input Image",
                type="numpy",
                elem_id="in_img",
                height=420,
                show_download_button=True,
                show_share_button=False,
            )

            prompt = gr.Textbox(
                label="Prompt",
                placeholder="e.g., a realistic armchair, studio lighting, fabric texture, photorealistic",
                value="a realistic armchair, studio lighting, fabric texture, modern design, photorealistic, 35mm photography",
            )

            with gr.Row():
                canny_low = gr.Slider(10, 200, value=80, step=5, label="Canny Low")
                canny_high = gr.Slider(50, 300, value=160, step=5, label="Canny High")

            with gr.Row():
                steps = gr.Slider(10, 50, value=35, step=1, label="Inference Steps")
                guidance = gr.Slider(1, 15, value=9.0, step=0.5, label="Guidance Scale")

            seed = gr.Number(value=42, label="Seed", precision=0)
            generate_btn = gr.Button("Generate", variant="primary")

        with gr.Column(scale=1, min_width=520):
            result_output = gr.Image(
                label="Generated Image",
                type="pil",
                elem_id="gen_img",
                height=420,
                show_download_button=False,
                show_share_button=False,
            )

            download_btn = gr.DownloadButton(
                "Download PNG",
                value=None,
                interactive=False,
            )

            canny_output = gr.Image(
                label="Canny Edges",
                type="numpy",
                elem_id="canny_img",
                height=320,
                show_download_button=True,
                show_share_button=False,
            )

    generate_btn.click(
        fn=generate,
        inputs=[input_image, prompt, canny_low, canny_high, steps, guidance, seed],
        outputs=[result_output, canny_output, download_btn],
        api_name=False,  # avoids schema/openapi issues
    )

if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        inbrowser=True,
        show_api=False,
        show_error=True,
        app_kwargs={"docs_url": None, "redoc_url": None, "openapi_url": None},
    )
