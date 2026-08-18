import os
import subprocess
import tempfile

os.environ.setdefault(
    "HF_HOME", os.path.join(os.path.dirname(__file__) or ".", ".cache")
)

import torch
import numpy as np
from PIL import Image, ImageFilter
from diffusers import AutoPipelineForImage2Image

MODEL = "stabilityai/stable-diffusion-xl-base-1.0"


def _hf_token() -> str | None:
    t = os.environ.get("HF_TOKEN")
    if t:
        return t
    return None


def _build_pipe():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    token = _hf_token()
    kw = dict(torch_dtype=dtype, token=token)
    if device == "cuda" and dtype is torch.float16:
        kw["variant"] = "fp16"
    pipe = AutoPipelineForImage2Image.from_pretrained(MODEL, **kw)
    if device == "cuda":
        pipe.enable_attention_slicing()
        pipe.vae.enable_tiling()
        pipe.enable_model_cpu_offload()
    pipe.set_progress_bar_config(disable=True)
    return pipe


_PIPE = None


def pipe():
    global _PIPE
    if _PIPE is None:
        _PIPE = _build_pipe()
    return _PIPE


# tiling


def _split_tiles(image: Image.Image, tile_size: int, overlap: int):
    w, h = image.size
    stride = tile_size - overlap
    xs = list(range(0, max(w - overlap, 0), stride)) or [0]
    ys = list(range(0, max(h - overlap, 0), stride)) or [0]
    if xs[-1] + tile_size < w:
        xs.append(w - tile_size)
    if ys[-1] + tile_size < h:
        ys.append(h - tile_size)
    xs, ys = sorted(set(xs)), sorted(set(ys))
    tiles, positions = [], []
    for y in ys:
        for x in xs:
            tile = image.crop((x, y, min(x + tile_size, w), min(y + tile_size, h)))
            if tile.size != (tile_size, tile_size):
                p = Image.new("RGB", (tile_size, tile_size))
                p.paste(tile, (0, 0))
                tile = p
            tiles.append(tile)
            positions.append((x, y))
    return tiles, positions


def _feather_mask(tile_size: int, overlap: int) -> np.ndarray:
    ramp = np.ones(tile_size, dtype=np.float32)
    for i in range(min(overlap, tile_size // 2)):
        t = (i + 0.5) / overlap
        w = 0.5 * (1.0 - np.cos(np.pi * t))
        ramp[i] = w
        ramp[tile_size - 1 - i] = w
    return ramp[:, None] * ramp[None, :]


def _blend_tiles(tiles, positions, image_size, tile_size, overlap, original):
    w, h = image_size
    orig = np.array(original, dtype=np.float32) / 255.0
    base_mask = _feather_mask(tile_size, overlap)
    gray = orig.mean(axis=2)
    gy, gx = np.gradient(gray)
    grad = np.sqrt(gx**2 + gy**2)
    g_max = grad.max()
    if g_max > 0:
        grad = grad / g_max
    grad_img = Image.fromarray((grad * 255).astype(np.uint8)).filter(
        ImageFilter.BoxBlur(5)
    )
    grad = np.array(grad_img, dtype=np.float32) / 255.0
    acc = np.zeros((h, w, 3), dtype=np.float64)
    wsum = np.zeros((h, w), dtype=np.float64)
    for tile_arr, (x, y) in zip(tiles, positions):
        a = np.array(tile_arr, dtype=np.float64) / 255.0
        th, tw = min(tile_size, h - y), min(tile_size, w - x)
        a = a[:th, :tw]
        m = base_mask[:th, :tw].copy()
        m = (m * (1.0 + 0.5 * grad[y : y + th, x : x + tw])).clip(0, 1)
        acc[y : y + th, x : x + tw] += a * m[:, :, None]
        wsum[y : y + th, x : x + tw] += m
    wsum = np.maximum(wsum, 1e-10)
    return ((acc / wsum[..., None]).clip(0, 1) * 255).astype(np.uint8)


# DSL


class Img:
    def __init__(self, source):
        if isinstance(source, str):
            self.arr = (
                np.array(Image.open(source).convert("RGB"), dtype=np.float32) / 255.0
            )
        elif isinstance(source, np.ndarray):
            self.arr = source.astype(np.float32, copy=False)
        elif isinstance(source, Image.Image):
            self.arr = np.array(source.convert("RGB"), dtype=np.float32) / 255.0
        elif isinstance(source, Img):
            self.arr = source.arr.copy()
        else:
            raise TypeError(type(source))

    @property
    def shape(self):
        return self.arr.shape

    @property
    def size(self):
        return self.arr.shape[1], self.arr.shape[0]

    def _pil(self) -> Image.Image:
        return Image.fromarray((self.arr.clip(0, 1) * 255).astype(np.uint8))

    def save(self, path):
        self._pil().save(path)
        return self

    def show(self):
        self._pil().show()
        return self

    def copy(self):
        return Img(self.arr.copy())

    def resize(
        self,
        width: int | None = None,
        height: int | None = None,
        scale: float | None = None,
    ):
        """Resize to exact w*h, or by scale factor (e.g. scale=0.5)."""
        if scale is not None:
            w, h = self.size
            width, height = int(w * scale), int(h * scale)
        if width is None or height is None:
            raise ValueError("provide width+height or scale")
        return Img(self._pil().resize((width, height), Image.LANCZOS))

    # image operations

    def blur(self, radius: float = 0.5):
        """Gaussian blur."""
        if radius <= 0:
            return self
        return Img(self._pil().filter(ImageFilter.GaussianBlur(radius=radius)))

    def noise(self, std: float = 0.01):
        """Add Gaussian noise (in [0,1] space)."""
        if std <= 0:
            return self
        return Img(
            (
                self.arr + np.random.normal(0, std, self.arr.shape).astype(np.float32)
            ).clip(0, 1)
        )

    def dither(self, std: float = 1.0):
        """Add tiny pixel noise (in 0-255 space). Equivalent to noise(std/255)."""
        return self.noise(std / 255.0)

    def median(self, radius: int = 1):
        """Median filter."""
        if radius <= 0:
            return self
        return Img(self._pil().filter(ImageFilter.MedianFilter(size=radius * 2 + 1)))

    def posterize(self, bits: int = 6):
        """Reduce color depth."""
        levels = 2**bits - 1
        return Img((self.arr * levels).round() / levels)

    def blend(self, other: "Img", alpha: float = 0.5):
        """Alpha blend: self * alpha + other * (1-alpha)."""
        return Img(self.arr * alpha + other.arr * (1 - alpha))

    def img2img(
        self,
        temp: float = 0.3,
        times: int = 3,
        prompt: str = "",
        tile_size: int = 256,
        overlap: int = 64,
        batch: int = 4,
        quiet: bool = False,
    ):
        """Diffusion img2img with ensemble averaging.

        temp:   0-1 strength
        times:  how many runs to average
        prompt: optional text prompt
        """
        if temp < 0.01:
            return self

        p = pipe()
        strength = 0.05 + temp * 0.65
        guidance = temp * 3.0 + 0.5
        steps = max(6, int(temp * 18))
        # ensure at least 1 timestep in the scheduler
        if int(steps * strength) < 1:
            steps = int(1.0 / strength) + 1
        w, h = self.size
        ts = min(tile_size, max(w, h))
        ov = min(overlap, ts // 2)
        if not quiet:
            print(
                f"  img2img(temp={temp}, strength={strength:.3f}, steps={steps}, guidance={guidance:.1f}, {times}x ensemble)"
            )

        # preprocess
        img = self
        if temp * 0.5 > 0:
            img = img.blur(temp * 0.5)
        if temp * 0.04 > 0:
            img = img.noise(temp * 0.04)

        accumulator = np.zeros(
            (self.arr.shape[0], self.arr.shape[1], 3), dtype=np.float64
        )

        for r in range(times):
            if w <= ts and h <= ts:
                with torch.inference_mode():
                    result = p(
                        prompt=prompt,
                        image=img._pil(),
                        strength=strength,
                        num_inference_steps=steps,
                        guidance_scale=guidance,
                    ).images[0]
                accumulator += np.array(result, dtype=np.float64)
            else:
                tiles, positions = _split_tiles(img._pil(), ts, ov)
                if not quiet and r == 0:
                    n_batches = (len(tiles) + batch - 1) // batch
                    print(
                        f"    {w}*{h} -> {len(tiles)} tiles ({ts}px, overlap={ov}, {n_batches} batches)"
                    )
                processed = []
                for i in range(0, len(tiles), batch):
                    with torch.inference_mode():
                        outs = p(
                            prompt=[prompt] * min(batch, len(tiles) - i),
                            image=tiles[i : i + batch],
                            strength=strength,
                            num_inference_steps=steps,
                            guidance_scale=guidance,
                        ).images
                    processed.extend(outs)
                accumulator += _blend_tiles(
                    processed, positions, (w, h), ts, ov, img._pil()
                ).astype(np.float64)

        return Img(((accumulator / times).clip(0, 255) / 255.0).astype(np.float32))

    def fragments(
        self, fn, tile_size: int = 256, overlap: int = 64, quiet: bool = False
    ):
        """Split into tiles, apply fn(tile_img) to each, blend back."""
        w, h = self.size
        ts = min(tile_size, max(w, h))
        ov = min(overlap, ts // 2)
        tiles, positions = _split_tiles(self._pil(), ts, ov)
        if not quiet:
            n = len(tiles)
            print(f"  fragments: {w}×{h} → {n} tiles ({ts}px, overlap={ov})")
        processed = [fn(Img(t))._pil() for t in tiles]
        return Img(_blend_tiles(processed, positions, (w, h), ts, ov, self._pil()))

    def jpeg_roundtrip(self, quality: int = 85):
        """Re-encode through JPEG at given quality."""
        import io

        buf = io.BytesIO()
        self._pil().save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        return Img(Image.open(buf).convert("RGB"))

    def fft_scrub(
        self, strength: float = 0.02, low_cut: float = 0.05, high_cut: float = 0.45
    ):
        """Add targeted FFT noise."""
        result = np.zeros_like(self.arr)
        for c in range(3):
            channel = self.arr[:, :, c]
            f = np.fft.fft2(channel)
            fshift = np.fft.fftshift(f)

            h, w = channel.shape
            cy, cx = h // 2, w // 2
            Y, X = np.ogrid[:h, :w]
            dist = np.sqrt((Y - cy) ** 2 + (X - cx) ** 2)
            max_r = np.sqrt(cy**2 + cx**2)
            norm_dist = dist / max_r

            # Build band mask: 1 in the target mid-frequency band, 0 outside
            band = ((norm_dist >= low_cut) & (norm_dist <= high_cut)).astype(np.float32)

            # Add noise to magnitude in the band, preserve phase
            mag = np.abs(fshift)
            phase = np.angle(fshift)
            noise = np.random.normal(0, strength, mag.shape).astype(np.float32)
            mag = mag * (1.0 + noise * band)

            fshift_new = mag * np.exp(1j * phase)
            f_new = np.fft.ifftshift(fshift_new)
            result[:, :, c] = np.fft.ifft2(f_new).real

        return Img(result.clip(0, 1))

    def resize_roundtrip(self, scale: float = 0.87):
        """Downscale then upscale back to original size with Lanczos."""
        w, h = self.size
        small_w, small_h = int(w * scale), int(h * scale)
        pil = self._pil()
        small = pil.resize((small_w, small_h), Image.LANCZOS)
        back = small.resize((w, h), Image.LANCZOS)
        return Img(back)

    def sharpen(self, amount: float = 1.0, radius: float = 1.0):
        """Unsharp mask sharpening - recovers edge crispness lost in diffusion."""
        from PIL import ImageFilter

        blurred = self._pil().filter(ImageFilter.GaussianBlur(radius=radius))
        sharp_arr = self.arr + amount * (
            self.arr - np.array(blurred, dtype=np.float32) / 255.0
        )
        return Img(sharp_arr.clip(0, 1))

    # external tools

    def realesrgan(
        self, scale: int = 2, model: str = "realesrgan-x4plus", tile: int = 0
    ):
        """Upscale via realesrgan-ncnn-vulkan."""
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as fin:
            in_path = fin.name
        out_path = in_path.replace(".png", "_out.png")
        try:
            self.save(in_path)
            subprocess.run(
                [
                    "realesrgan-ncnn-vulkan",
                    "-i",
                    in_path,
                    "-o",
                    out_path,
                    "-s",
                    str(scale),
                    "-m",
                    "/usr/share/realesrgan-ncnn-vulkan/models",
                    "-n",
                    model,
                    "-t",
                    str(tile),
                ],
                check=True,
                capture_output=True,
            )
            return Img(out_path)
        finally:
            for path in (in_path, out_path):
                try:
                    os.unlink(path)
                except FileNotFoundError:
                    pass

    def waifu2x(
        self,
        noise: int = 2,
        scale: int = 1,
        tile: int = 0,
        model: str = "/usr/share/waifu2x-ncnn-vulkan/models-cunet",
    ):
        """Denoise / upscale via waifu2x-ncnn-vulkan. noise=2 default removes img2img artifacts."""
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as fin:
            in_path = fin.name
        out_path = in_path.replace(".png", "_out.png")
        try:
            self.save(in_path)
            subprocess.run(
                [
                    "waifu2x-ncnn-vulkan",
                    "-i",
                    in_path,
                    "-o",
                    out_path,
                    "-n",
                    str(noise),
                    "-s",
                    str(scale),
                    "-t",
                    str(tile),
                    "-m",
                    model,
                ],
                check=True,
                capture_output=True,
            )
            return Img(out_path)
        finally:
            for path in (in_path, out_path):
                try:
                    os.unlink(path)
                except FileNotFoundError:
                    pass
