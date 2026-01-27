# resizer.py
import os
import subprocess
import tempfile
from pathlib import Path
from PIL import Image, ImageOps

def _is_camera_like(filename: str) -> bool:
    ext = Path(filename).suffix.lower()
    return ext in [".heic", ".heif", ".jpg", ".jpeg", ".png", ".tif", ".tiff"]

def _sips_downscale_to_jpeg(src_path: str, max_side: int) -> str:
    """
    Use macOS 'sips' to create a resized JPEG *without* loading full-res into Python memory.
    This is the key fix for iPhone camera photos causing 19-27GB spikes.
    Returns path to a temp JPEG.
    """
    tmp_dir = tempfile.mkdtemp(prefix="sd_pre_")
    out_path = os.path.join(tmp_dir, "input_resized.jpg")

    # -Z: resize so that max dimension == max_side
    # -s format jpeg: force JPEG output (8-bit RGB-ish)
    # --out: output file
    cmd = ["sips", "-Z", str(max_side), "-s", "format", "jpeg", src_path, "--out", out_path]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"sips failed: {p.stderr.strip() or p.stdout.strip()}")

    return out_path

def preprocess_input(
    image_path: str,
    target_size=(512, 512),
    max_side=1024,
    multiple_of=64,
    pixel_limit=14_000_000,
    use_sips_for_big=True,
):
    """
    Returns: (PIL.Image, (final_w, final_h), info_str, used_safe_mode: bool)

    Strategy:
    1) Read dimensions cheaply.
    2) If huge (camera) and use_sips_for_big => downscale outside Python with sips to JPEG.
    3) EXIF fix + RGB normalize.
    4) If still huge => switch to safe_mode (384x384).
    5) Final resize to target.
    """

    # Step A: open to read size (lightweight; for HEIC this might still be heavy in some setups,
    # but on macOS it usually works; sips will be the real protection).
    img = Image.open(image_path)
    w0, h0 = img.size
    px = w0 * h0

    used_sips = False
    tmp_jpg = None

    # Step B: if huge, do external downscale FIRST (fixes 27GB)
    if use_sips_for_big and px >= pixel_limit and _is_camera_like(image_path):
        tmp_jpg = _sips_downscale_to_jpeg(image_path, max_side=max_side)
        img = Image.open(tmp_jpg)
        used_sips = True

    # Step C: normalize orientation + colors
    img = ImageOps.exif_transpose(img)
    img = img.convert("RGB")

    # Recompute after possible sips
    w1, h1 = img.size
    px1 = w1 * h1

    # Step D: safe mode if still big (extra protection)
    safe_mode = False
    eff_target = target_size
    if px1 >= pixel_limit:
        safe_mode = True
        eff_target = (384, 384)

    # Step E: cap long side inside Python (cheap now, since sips already reduced)
    w, h = img.size
    long_side = max(w, h)
    if long_side > max_side:
        scale = max_side / float(long_side)
        w = int(round(w * scale))
        h = int(round(h * scale))

    # multiples-of-64
    w = max(multiple_of, (w // multiple_of) * multiple_of)
    h = max(multiple_of, (h // multiple_of) * multiple_of)

    if img.size != (w, h):
        img = img.resize((w, h), Image.LANCZOS)
    if img.size != eff_target:
        img = img.resize(eff_target, Image.LANCZOS)

    info = (
        f"orig={w0}x{h0} ({px/1e6:.1f}MP) "
        f"after={'sips' if used_sips else 'direct'}={w1}x{h1} ({px1/1e6:.1f}MP) "
        f"-> final={eff_target[0]}x{eff_target[1]} safe_mode={safe_mode}"
    )
    return img, eff_target, info, safe_mode
