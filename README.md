# unwatermark

An experimental image-processing pipeline for bypassing Google's SynthID image watermarking. It runs a collection of configurations - powered by simple image operations (blurs, dithers, etc.) combined with Stable Diffusion XL img2img against an input image and saves their outputs.

![Gemini reporting that no SynthID watermark was found](.assets/bypassed_hot.png)

This project is described in my article [Tackling Google's SynthID Watermarking](https://gumienik.pl/blog/synthid), which documents the experiments, observations, and trade-offs behind the implementation. The approach does not reverse SynthID: it regenerates enough of the image through diffusion to disrupt the embedded signal, inevitably altering visual details in the process.

## How it works

- `engine.py` provides a small, chainable image-processing DSL.
- `configs/` contains processing pipelines.
- `main.py` discovers every configuration and runs it against the input image.
- Large images are processed in overlapping tiles and blended back together.
- The stock configurations use Stability AI's [`stable-diffusion-xl-base-1.0`](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) through Diffusers.

Diffusion is nondeterministic, so the same configuration can produce a different detection result between runs (and might need multiple runs before an output actually bypasses - this also changes with time as Google tweaks their checks).

The DSL also includes conventional operations such as blur, noise, median filtering, JPEG round-tripping, FFT noise, resizing, sharpening, Real-ESRGAN, and waifu2x.

## Requirements

- Python 3.10 or newer
- [`uv`](https://docs.astral.sh/uv/)
- A CUDA-capable GPU is strongly recommended; CPU execution is supported but will be very slow.
- Enough disk space for the SDXL model cache

The optional `realesrgan()` and `waifu2x()` operations expect their respective NCNN Vulkan executables and model directories to be installed locally. Their paths in `engine.py` may need adjustment. They are not used by the stock configurations.

## Setup

```bash
uv sync
```

The model is downloaded to the local `.cache/` directory on first use. Make sure to export `HF_TOKEN` before running the pipeline for the first time for faster download of the model.

## Usage

Run all configurations against the included example (the results will be saved to `sweep/`):

```bash
./main.py in_example.png
```

Or provide an input image and a custom output directory:

```bash
./main.py path/to/input.png path/to/output
```
