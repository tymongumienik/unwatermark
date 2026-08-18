# unwatermark

An experimental image-processing pipeline for probing the resilience of
Google's SynthID image watermarking. It runs a collection of Stable Diffusion
XL img2img configurations against an input image and saves their outputs for
side-by-side comparison.

This project accompanies the article
[Tackling Google's SynthID Watermarking](https://gumienik.pl/blog/synthid),
which documents the experiments, observations, and trade-offs behind the
implementation. The approach does not reverse SynthID: it regenerates enough
of the image through diffusion to disrupt the embedded signal, inevitably
altering visual details in the process.

## Demonstration

The `hot` configuration produced an image for which Gemini did not detect a
SynthID watermark during testing:

![Gemini reporting that no SynthID watermark was found](.assets/bypassed_hot.png)

Diffusion is nondeterministic, so the same configuration can produce a
different detection result between runs.

## How it works

- `engine.py` provides a small, chainable image-processing DSL.
- `configs/` contains alternative processing pipelines.
- `main.py` discovers every configuration and runs it against the input image.
- Large images are processed in overlapping tiles and blended back together.
- The stock configurations use Stability AI's
  [`stable-diffusion-xl-base-1.0`](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)
  through Diffusers.

The DSL also includes conventional operations such as blur, noise, median
filtering, JPEG round-tripping, FFT noise, resizing, sharpening, Real-ESRGAN,
and waifu2x.

## Requirements

- Python 3.10 or newer
- [`uv`](https://docs.astral.sh/uv/)
- A CUDA-capable GPU is strongly recommended; CPU execution is supported but
  will be very slow.
- Enough disk space for the SDXL model cache

The optional `realesrgan()` and `waifu2x()` operations expect their respective
NCNN Vulkan executables and model directories to be installed locally. Their
paths in `engine.py` may need adjustment. They are not used by the stock
configurations.

## Setup

```bash
uv sync
```

The model is downloaded to the local `.cache/` directory on first use. If your
Hugging Face setup requires authentication, export `HF_TOKEN` before running
the pipeline.

## Usage

Run all configurations against the included example:

```bash
./main.py in_example.png
```

Or provide an input image and a custom output directory:

```bash
./main.py path/to/input.png path/to/output
```

Without the second argument, results are written to `sweep/`. Generated sweep
output and downloaded model files are ignored by Git. Reference outputs are
available in `sweep_example/`.

Each configuration exposes a `pipeline()` function built from chainable
operations:

```python
from engine import Img


def pipeline(img: Img) -> Img:
    return img.img2img(temp=0.44, times=3)
```

Add another Python file to `configs/` to include a new pipeline in the next
sweep.

## Project structure

```text
.
├── .assets/        # README media
├── configs/        # Processing pipeline definitions
├── sweep_example/  # Reference results
├── engine.py       # Image DSL and model integration
├── in_example.png  # Example input
└── main.py         # Sweep runner
```

This repository is an exploratory research artifact. Detection behavior may
change as SynthID and Gemini evolve.
