"""
Gradio UI for sketch-to-image (ControlNet Canny) on Mac (MPS)
+ LoRA
+ reduced progress bars
+ LoRA debug prints
"""

# -----------------------------
# SILENCE HUGGINGFACE / DIFFUSERS NOISE
# -----------------------------
import os
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["DIFFUSERS_VERBOSITY"] = "error"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import tempfile
import gradio as gr
import numpy as np
import cv2
import torch
from PIL import Image

from diffusers import (
    StableDiffusionControlNetPipeline,
    ControlNetModel,
    DDIMScheduler,
)

# -----------------------------
# DEVICE
# -----------------------------
def setup_device():
    # CUDA kontrolünü atlasın, direkt Mac birimine baksın
    if torch.backends.mps.is_available():
        return "mps", torch.float32 # Mac'te hız için float16 önemli
    return "cpu", torch.float32


# -----------------------------
# CANNY
# -----------------------------
def extract_canny(image: np.ndarray, low=100, high=200):
    if image is None:
        return None
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image
    edges = cv2.Canny(gray, int(low), int(high))
    return cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)


def _save_tmp(pil):
    f = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
    pil.save(f.name)
    return f.name


# -----------------------------
# LOAD MODEL
# -----------------------------
print("🔹 Loading model...")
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

pipe.enable_attention_slicing()
pipe.enable_vae_slicing()

# -----------------------------
# LOAD LORA
# -----------------------------
LORA_PATH = "/Users/esma/Documents/lora/output/texture_lora_500.safetensors"
print("🔹 Loading LoRA:", LORA_PATH)

pipe.load_lora_weights(LORA_PATH, adapter_name = "my_lora")

# 🔍 HARD CHECK: is LoRA actually attached?
lora_modules = [
    n for n, m in pipe.unet.named_modules()
    if hasattr(m, "lora_A") or hasattr(m, "lora_B")
]

print("✅ LoRA module count:", len(lora_modules))
if len(lora_modules) == 0:
    print("❌ WARNING: LoRA NOT attached to UNet")
else:
    print("✅ LoRA successfully injected into UNet")

print(f"✅ Model ready on {device} ({dtype})")


# -----------------------------
# GENERATE
# -----------------------------
@torch.inference_mode()
def generate(
    input_image,
    prompt,
    canny_low,
    canny_high,
    steps,
    guidance,
    seed,
    lora_scale,
):
    
    # prompt boşsa otomatik doldur
    if not prompt or not prompt.strip():
        prompt = "a realistic product photo, studio lighting, high detail, photorealistic"

    if input_image is None:
        return None, None, gr.update(value=None, interactive=False)

    print(f"\n🧪 GENERATE | seed={seed} | lora_scale={lora_scale}")

    # apply LoRA scale (diffusers >=0.25)
    try:
        pipe.set_adapters(["my_lora"], adapter_weights=[float(lora_scale)])
        print("🔧 LoRA scale applied:", lora_scale)
    except Exception as e:
        print("⚠️ LoRA scale NOT applied:", e)

    canny = extract_canny(input_image, canny_low, canny_high)
    canny_pil = Image.fromarray(canny)

    if not prompt.strip():
        prompt = "a realistic product photo, studio lighting, high detail"

    negative = "cartoon, illustration, sketch, blurry, low quality"

    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    out = pipe(
        prompt=prompt,
        negative_prompt=negative,
        image=canny_pil,
        num_inference_steps=int(steps),
        guidance_scale=float(guidance),
        generator=gen,
    ).images[0]

    path = _save_tmp(out)
    return out, canny, gr.update(value=path, interactive=True)


# -----------------------------
# UI
# -----------------------------
with gr.Blocks(title="Sketch → Image (ControlNet + LoRA)") as demo:
    gr.Markdown("### Sketch → Image (ControlNet + LoRA)")

    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="numpy", label="Input")
            prompt = gr.Textbox(
                value="a realistic armchair, studio lighting, fabric texture"
            )
            canny_low = gr.Slider(10, 200, 80)
            canny_high = gr.Slider(50, 300, 160)
            steps = gr.Slider(10, 50, 35)
            guidance = gr.Slider(1, 15, 9)
            seed = gr.Number(42, precision=0)
            lora = gr.Slider(0.0, 1.5, 0.7, step=0.05, label="LoRA Strength")
            btn = gr.Button("Generate")

        with gr.Column():
            out = gr.Image(type="pil", label="Generated")
            canny_out = gr.Image(type="numpy", label="Canny")
            dl = gr.DownloadButton("Download PNG")

    btn.click(
        generate,
        [inp, prompt, canny_low, canny_high, steps, guidance, seed, lora],
        [out, canny_out, dl],
        api_name=False,
    )


if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
        show_error=True,
        show_api=False,
        app_kwargs={
            "docs_url": None,
            "redoc_url": None,
            "openapi_url": None,
        },
    )
