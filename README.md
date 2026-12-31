# Sketch-to-Image Baseline: Stable Diffusion + ControlNet (Canny)

Minimal reproducible baseline for sketch/contour to realistic image generation using Stable Diffusion 1.5 with ControlNet (Canny edge detection).

## Purpose

This is a design project baseline demonstrating:
- Edge extraction via OpenCV Canny
- Controlled generation with ControlNet (Canny)
- Baseline comparison using standard img2img
- Reproducible evaluation setup
- Optional custom LoRA weights on top of ControlNet

## Custom LoRA

I trained a texture LoRA for Stable Diffusion 1.5 to use with this pipeline: rank 8, 500 steps at 512×512 on a small set of texture images, using kohya-ss `sd-scripts`. The weights and training data are not in this repository.

To use your own LoRA:
```bash
python main.py --lora_path /path/to/lora.safetensors --lora_scale 0.7
```

## Installation
```bash
# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

**System Requirements**:
- Python 3.8+
- CUDA GPU (recommended), Apple MPS, or CPU
- ~10GB disk space for models (downloaded automatically on first run)
- ~6GB GPU memory for 512×512 generation

## Setup

1. Create input directory and add 10-15 evaluation images:
```bash
mkdir eval_inputs
# Add your sketch images (.png, .jpg) to eval_inputs/
```

**Recommended test images**:
- Simple sketches (objects, faces, landscapes)
- Line drawings with clear contours
- Architectural sketches
- Mix of thick and thin lines

2. First run will download models from Hugging Face (~5-10 minutes):
   - `runwayml/stable-diffusion-v1-5`
   - `lllyasviel/sd-controlnet-canny`

## Usage

### Command Line

Basic usage:
```bash
python main.py
```

With custom parameters:
```bash
python main.py \
  --input_dir ./eval_inputs \
  --out_dir ./outputs \
  --steps 30 \
  --guidance 7.5 \
  --seed 42 \
  --canny_low 100 \
  --canny_high 200
```

**Parameters**:
- `--input_dir`: Directory containing input images (default: `./eval_inputs`)
- `--out_dir`: Output directory (default: `./outputs`)
- `--prompt`: Optional text prompt for generation (default: generic quality prompt)
- `--seed`: Random seed for reproducibility (default: 42)
- `--steps`: Number of inference steps (default: 25)
- `--guidance`: Classifier-free guidance scale (default: 7.5)
- `--strength`: Denoising strength for baseline img2img (default: 0.8)
- `--controlnet_scale`: ControlNet conditioning strength (default: 1.0)
- `--canny_low`: Canny edge detection low threshold (default: 100)
- `--canny_high`: Canny edge detection high threshold (default: 200)
- `--width`: Output width in pixels (default: 512)
- `--height`: Output height in pixels (default: 512)

### Gradio Interface

Launch interactive web interface:
```bash
python gradio_app.py
```

Navigate to `http://localhost:7860` and:
1. Upload an image
2. View extracted Canny edges
3. Adjust parameters
4. Generate controlled output

## Output Structure

For each input image, outputs are saved to `outputs/<image_name>/`:
```
outputs/
  sketch_001/
    input.png          # Original input (resized to 512×512)
    canny.png          # Extracted Canny edges
    out_controlnet.png # Generated with ControlNet guidance
    out_nocontrol.png  # Generated with img2img baseline
    grid.png           # Side-by-side comparison
  sketch_002/
    ...
```

## Evaluation

Compare `out_controlnet.png` vs `out_nocontrol.png`:

**Expected ControlNet advantages**:
- Better structural preservation from input sketch
- More consistent edge alignment
- Reduced hallucination of unintended structures

**Limitations** (documented baseline behavior):
1. **Thin line handling**: Very thin sketch lines may be lost or thickened
2. **Noisy edges**: Canny can produce fragmented edges on textured inputs
3. **Semantic ambiguity**: Abstract sketches may produce unexpected interpretations
4. **Detail loss**: Fine details below edge detection threshold are not preserved
5. **Color/texture**: No control over appearance beyond prompt text

## Technical Details

**Models**:
- Base: Stable Diffusion 1.5 (`runwayml/stable-diffusion-v1-5`)
- ControlNet: Canny edge model (`lllyasviel/sd-controlnet-canny`)
- Scheduler: DDIM (25 steps default)

**Edge Detection**:
- OpenCV Canny with configurable thresholds
- Default: low=100, high=200
- Grayscale conversion for color inputs

**Device Support**:
- Auto-detection: CUDA > MPS > CPU
- Half precision (float16) on GPU/MPS
- Full precision (float32) fallback for CPU
- Attention slicing enabled for memory efficiency

**Reproducibility**:
- Fixed random seed across runs
- Deterministic generation with same parameters
- Platform-specific variations possible (CUDA vs CPU)

## Troubleshooting

**Out of memory**:
- Reduce `--width` and `--height` to 384 or 256
- Decrease `--steps`
- Use CPU mode (slower): `export CUDA_VISIBLE_DEVICES=""`

**Poor edge detection**:
- Adjust `--canny_low` and `--canny_high`
- Lower thresholds detect more edges (noisier)
- Higher thresholds detect fewer edges (cleaner)

**Unexpected outputs**:
- Add descriptive `--prompt`: "photo of a house, architectural"
- Increase `--guidance` for stronger prompt adherence
- Adjust `--controlnet_scale` (0.5-1.5 range)

## Known Limitations

This baseline demonstrates fundamental capabilities and limitations:

1. **No semantic understanding**: Only edge structure is preserved, not conceptual meaning
2. **Single control dimension**: Canny edges only (no depth, pose, segmentation)
3. **Prompt dependency**: Output quality relies heavily on text prompt effectiveness
4. **Resolution constraints**: SD 1.5 trained on 512×512, larger sizes may degrade
5. **Artistic style bias**: Model trained on realistic photos, may struggle with artistic styles

## Citation

Models used:
- Stable Diffusion 1.5: Rombach et al., "High-Resolution Image Synthesis with Latent Diffusion Models"
- ControlNet: Zhang et al., "Adding Conditional Control to Text-to-Image Diffusion Models"

## License

Code: MIT License

Models retain their original licenses:
- Stable Diffusion 1.5: CreativeML Open RAIL-M
- ControlNet: Apache 2.0