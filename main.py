# main.py
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"

import argparse
from pathlib import Path

import numpy as np
import cv2
import torch
from PIL import Image
from diffusers import (
    StableDiffusionControlNetPipeline,
    ControlNetModel,
    StableDiffusionImg2ImgPipeline,
)
from diffusers import DDIMScheduler

from resizer import preprocess_input


def setup_device():
    if torch.cuda.is_available():
        return "cuda", torch.float16
    if torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.float32


def extract_canny(image: Image.Image, low_threshold=100, high_threshold=200) -> Image.Image:
    np_image = np.array(image)
    gray = cv2.cvtColor(np_image, cv2.COLOR_RGB2GRAY) if np_image.ndim == 3 else np_image
    edges = cv2.Canny(gray, int(low_threshold), int(high_threshold))
    edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
    return Image.fromarray(edges)


def create_grid(images):
    widths, heights = zip(*(img.size for img in images))
    max_height = max(heights)
    total_width = sum(widths)
    grid = Image.new("RGB", (total_width, max_height), "white")
    x = 0
    for img in images:
        y = (max_height - img.size[1]) // 2
        grid.paste(img, (x, y))
        x += img.size[0]
    return grid


def load_pipelines(device, dtype, mem_saver=False, lora_path="", lora_scale=0.7):
    model_id = "runwayml/stable-diffusion-v1-5"
    controlnet_id = "lllyasviel/sd-controlnet-canny"

    controlnet = ControlNetModel.from_pretrained(controlnet_id, torch_dtype=dtype)

    pipe_controlnet = StableDiffusionControlNetPipeline.from_pretrained(
        model_id,
        controlnet=controlnet,
        torch_dtype=dtype,
        safety_checker=None,
    ).to(device)
    pipe_controlnet.scheduler = DDIMScheduler.from_config(pipe_controlnet.scheduler.config)

    pipe_baseline = StableDiffusionImg2ImgPipeline.from_pretrained(
        model_id,
        torch_dtype=dtype,
        safety_checker=None,
    ).to(device)
    pipe_baseline.scheduler = DDIMScheduler.from_config(pipe_baseline.scheduler.config)

    if mem_saver:
        pipe_controlnet.enable_attention_slicing("max")
        pipe_baseline.enable_attention_slicing("max")
        pipe_controlnet.enable_vae_slicing()
        pipe_baseline.enable_vae_slicing()
        pipe_controlnet.enable_vae_tiling()
        pipe_baseline.enable_vae_tiling()

    # LoRA (minimal)
    if lora_path:
        print("Loading LoRA:", lora_path)
        pipe_controlnet.load_lora_weights(lora_path, adapter_name="my_lora")
        pipe_baseline.load_lora_weights(lora_path, adapter_name="my_lora")
        try:
            pipe_controlnet.set_adapters(["my_lora"], adapter_weights=[float(lora_scale)])
            pipe_baseline.set_adapters(["my_lora"], adapter_weights=[float(lora_scale)])
        except Exception:
            pass

    return pipe_controlnet, pipe_baseline


def process_image(image_path, output_dir, pipe_controlnet, pipe_baseline, args):
    name = Path(image_path).stem
    out_dir = Path(output_dir) / name
    out_dir.mkdir(parents=True, exist_ok=True)

    input_image, (w, h), info, safe_mode = preprocess_input(
        str(image_path),
        target_size=(args.width, args.height),
        max_side=args.max_side,
        multiple_of=64,
        pixel_limit=args.pixel_limit,
        use_sips_for_big=not args.no_sips,
    )
    print(f"[{name}] {info}")

    if safe_mode and args.per_image_mem_saver:
        pipe_controlnet.enable_attention_slicing("max")
        pipe_baseline.enable_attention_slicing("max")
        pipe_controlnet.enable_vae_slicing()
        pipe_baseline.enable_vae_slicing()
        pipe_controlnet.enable_vae_tiling()
        pipe_baseline.enable_vae_tiling()

    canny_image = extract_canny(input_image, args.canny_low, args.canny_high)

    input_image.save(out_dir / "input.png")
    canny_image.save(out_dir / "canny.png")

    prompt = args.prompt or "high quality, detailed, realistic photograph"
    negative = "low quality, blurry, distorted, ugly"
    gen = torch.Generator(device="cpu").manual_seed(args.seed)

    # Apply LoRA scale per run (safe)
    if args.lora_path:
        try:
            pipe_controlnet.set_adapters(["default"], adapter_weights=[float(args.lora_scale)])
            pipe_baseline.set_adapters(["default"], adapter_weights=[float(args.lora_scale)])
        except Exception:
            pass

    out_control = pipe_controlnet(
        prompt=prompt,
        negative_prompt=negative,
        image=canny_image,
        width=w,
        height=h,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        generator=gen,
        controlnet_conditioning_scale=args.controlnet_scale,
    ).images[0]
    out_control.save(out_dir / "out_controlnet.png")

    out_base = pipe_baseline(
        prompt=prompt,
        negative_prompt=negative,
        image=input_image,
        strength=args.strength,
        width=w,
        height=h,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        generator=gen,
    ).images[0]
    out_base.save(out_dir / "out_nocontrol.png")

    grid = create_grid([input_image, canny_image, out_control, out_base])
    grid.save(out_dir / "grid.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", default="./eval_inputs")
    parser.add_argument("--out_dir", default="./outputs")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--guidance", type=float, default=7.0)
    parser.add_argument("--strength", type=float, default=0.8)
    parser.add_argument("--controlnet_scale", type=float, default=1.0)
    parser.add_argument("--canny_low", type=int, default=100)
    parser.add_argument("--canny_high", type=int, default=200)

    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--max_side", type=int, default=1024)
    parser.add_argument("--pixel_limit", type=int, default=14_000_000)

    parser.add_argument("--mem_saver", action="store_true")
    parser.add_argument("--per_image_mem_saver", action="store_true")
    parser.add_argument("--no_sips", action="store_true")

    # LoRA args (minimal)
    parser.add_argument("--lora_path", default="", help="Path to .safetensors LoRA")
    parser.add_argument("--lora_scale", type=float, default=0.7, help="LoRA strength (0..1.5)")

    args = parser.parse_args()

    device, dtype = setup_device()
    print("DEVICE:", device, "DTYPE:", dtype)

    pipe_controlnet, pipe_baseline = load_pipelines(
        device, dtype,
        mem_saver=args.mem_saver,
        lora_path=args.lora_path,
        lora_scale=args.lora_scale,
    )

    imgs = []
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.PNG", "*.JPG", "*.JPEG", "*.heic", "*.HEIC", "*.heif", "*.HEIF"):
        imgs.extend(Path(args.input_dir).glob(ext))

    for img in sorted(imgs):
        try:
            process_image(img, args.out_dir, pipe_controlnet, pipe_baseline, args)
        except Exception as e:
            print("ERROR:", img, e)


if __name__ == "__main__":
    main()
