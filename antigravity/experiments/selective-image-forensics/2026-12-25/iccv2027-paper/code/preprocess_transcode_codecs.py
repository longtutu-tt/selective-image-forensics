"""
Deterministic Preprocessing & Codec Transcoding Helper (ICCV 2027 Anonymous Package).

Provides reproducible image preprocessing matching our paper's evaluation protocol:
  - Deterministic 5-crop extraction (`extract_5crops_pil`) and square 768x768 zero-confound crops.
  - Lossy codec transcoding across in-bank JPEG/WebP stress codecs and unseen modern codecs
    (AVIF-50, AVIF-35, HEIC-40; requires optional `pillow-avif-plugin` / `pillow-heif` for AVIF/HEIC).
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

from PIL import Image

from zero_fake_plugin.patch_pooling import extract_5crops_pil

UNSEEN_MODERN_CODECS: dict[str, tuple[str, int, dict[str, Any]]] = {
    "cf_avif50": ("AVIF", 50, {"speed": 6}),
    "cf_avif35": ("AVIF", 35, {"speed": 6}),
    "cf_heic40": ("HEIF", 40, {}),
}

IN_BANK_STRESS_CODECS: dict[str, tuple[str, int, dict[str, Any]]] = {
    "cf_webp50": ("WEBP", 50, {}),
    "jpeg_q75": ("JPEG", 75, {"subsampling": 2}),
    "jpeg_q50": ("JPEG", 50, {"subsampling": 2}),
}


def center_square_crop(im: Image.Image, size: int = 768) -> Image.Image:
    """Deterministic matched-geometry square crop used for zero-confound 768x768 controls."""
    im = im.convert("RGB")
    w, h = im.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    sq = im.crop((left, top, left + side, top + side))
    if side != size:
        sq = sq.resize((size, size), Image.Resampling.BICUBIC)
    return sq


def transcode_image(im: Image.Image, fmt: str, quality: int, **save_kwargs: Any) -> tuple[Image.Image, bytes]:
    """Transcode a PIL image in memory and decode back to RGB."""
    if fmt.upper() == "AVIF":
        import pillow_avif  # noqa: F401
    elif fmt.upper() in {"HEIF", "HEIC"}:
        import pillow_heif

        pillow_heif.register_heif_opener()

    buf = io.BytesIO()
    im.convert("RGB").save(buf, format=fmt, quality=int(quality), **save_kwargs)
    enc = buf.getvalue()
    decoded = Image.open(io.BytesIO(enc)).convert("RGB")
    decoded.load()
    return decoded, enc


def prepare_5crops_from_path(path: str | Path, crop_size: int) -> list[Image.Image]:
    """Load an image from disk and extract deterministic 5 native crops (center + 4 corners)."""
    with Image.open(path) as im:
        return extract_5crops_pil(im, crop_size=crop_size)
