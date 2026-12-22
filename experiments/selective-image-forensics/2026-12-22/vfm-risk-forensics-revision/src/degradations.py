"""Deterministic image degradations, format grid (for See), and compound propagation chains."""

from __future__ import annotations
import io
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

# 5 short-side sizes x 7 codecs = 35 format conditions (compact grid covering SaySee Fig. 3c)
FORMAT_SIZES = [336, 512, 768, 1024, None]  # None = native size
FORMAT_CODECS = [
    ("lossless", None),
    ("jpeg", 95),
    ("jpeg", 85),
    ("jpeg", 75),
    ("jpeg", 50),
    ("webp", 80),
    ("webp", 50),
]

FORMAT_CONDITIONS: list[tuple[str, int | None, str, int | None]] = []
for _sz in FORMAT_SIZES:
    for _codec, _q in FORMAT_CODECS:
        _sz_name = "native" if _sz is None else str(_sz)
        _c_name = _codec if _q is None else f"{_codec}{_q}"
        FORMAT_CONDITIONS.append((f"{_sz_name}_{_c_name}", _sz, _codec, _q))

REF_CONDITION_NAME = "1024_lossless"


def resize_short_side(img: Image.Image, short_side: int | None, resample=Image.Resampling.BICUBIC) -> Image.Image:
    if short_side is None:
        return img
    w, h = img.size
    cur_short = min(w, h)
    if cur_short == short_side:
        return img
    scale = short_side / float(cur_short)
    nw = max(16, int(round(w * scale)))
    nh = max(16, int(round(h * scale)))
    return img.resize((nw, nh), resample=resample)


def reencode(img: Image.Image, codec: str, quality: int | None) -> Image.Image:
    if codec == "lossless":
        return img
    buf = io.BytesIO()
    if codec == "jpeg":
        img.convert("RGB").save(buf, format="JPEG", quality=int(quality))
    elif codec == "webp":
        img.convert("RGB").save(buf, format="WEBP", quality=int(quality))
    else:
        raise ValueError(f"Unknown codec: {codec}")
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def apply_format_condition(img: Image.Image, short_side: int | None, codec: str, quality: int | None) -> Image.Image:
    out = resize_short_side(img.convert("RGB"), short_side)
    return reencode(out, codec, quality)


def apply_compound_chain(img: Image.Image, seed: int) -> Image.Image:
    """Unseen multi-step social media propagation chain (not in single-step See bank)."""
    rng = np.random.default_rng(seed)
    x = img.convert("RGB")
    w, h = x.size
    # Step 1: initial JPEG upload
    x = reencode(x, "jpeg", int(rng.choice([85, 90, 92])))
    # Step 2: platform downscale
    frac = float(rng.uniform(0.60, 0.85))
    nw, nh = max(256, int(round(w * frac))), max(256, int(round(h * frac)))
    x = x.resize((nw, nh), resample=Image.Resampling.BICUBIC)
    # Step 3: subtle tone/contrast or sharpen
    if rng.random() < 0.5:
        x = ImageEnhance.Contrast(x).enhance(float(rng.uniform(0.92, 1.12)))
    else:
        x = ImageEnhance.Sharpness(x).enhance(float(rng.uniform(0.85, 1.25)))
    # Step 4: intermediate JPEG
    x = reencode(x, "jpeg", int(rng.choice([65, 70, 75])))
    # Step 5: re-upscale / rescale
    x = x.resize((w, h), resample=Image.Resampling.BILINEAR)
    # Step 6: final platform codec (JPEG or WebP)
    if rng.random() < 0.5:
        x = reencode(x, "webp", int(rng.choice([70, 75, 80])))
    else:
        x = reencode(x, "jpeg", int(rng.choice([70, 75, 80])))
    return x


def apply_non_edited_rescale(img: Image.Image) -> Image.Image:
    """Round-9 killer counterfactual: pure 0.5x bicubic downscale -> 2x bicubic upscale."""
    x = img.convert("RGB")
    w, h = x.size
    dw, dh = max(64, w // 2), max(64, h // 2)
    return x.resize((dw, dh), Image.Resampling.BICUBIC).resize((w, h), Image.Resampling.BICUBIC)


def apply_triple_repost(img: Image.Image) -> Image.Image:
    """Simulated triple social-media repost matching SaySee Sec 5.4 spirit."""
    x = img.convert("RGB")
    w, h = x.size
    x = reencode(x, "jpeg", 85)
    x = resize_short_side(x, min(min(w, h), 720))
    x = reencode(x, "jpeg", 75)
    x = resize_short_side(x, min(min(x.size), 600))
    x = reencode(x, "webp", 75)
    return x


def apply_random_compound_propagation(img: Image.Image, seed: int) -> Image.Image:
    """
    Generic real-only 1-to-4 step random compound propagation simulator.
    Strictly distinct from the fixed 6-step evaluation chain and exact 0.5x bicubic CF:
    samples 1..4 generic benign web/camera post-processing operations in random order.
    """
    rng = np.random.default_rng(seed)
    x = img.convert("RGB")
    resamples = [Image.Resampling.BILINEAR, Image.Resampling.BICUBIC, Image.Resampling.LANCZOS]

    n_steps = int(rng.choice([1, 2, 3, 4], p=[0.20, 0.30, 0.30, 0.20]))
    ops = list(rng.choice(
        ["resize_down", "rescale_roundtrip", "jpeg", "webp", "blur_or_enhance"],
        size=n_steps,
        replace=True,
        p=[0.20, 0.22, 0.24, 0.20, 0.14],
    ))

    for op in ops:
        w, h = x.size
        if op == "resize_down":
            target = int(rng.integers(288, 1025))
            filt = resamples[int(rng.integers(0, len(resamples)))]
            x = resize_short_side(x, min(min(w, h), target), resample=filt)
        elif op == "rescale_roundtrip":
            frac = float(rng.uniform(0.35, 0.85))
            dw, dh = max(96, int(round(w * frac))), max(96, int(round(h * frac)))
            up_scale = float(rng.uniform(1.0, 1.0 / frac))
            uw, uh = max(dw, int(round(dw * up_scale))), max(dh, int(round(dh * up_scale)))
            f1 = resamples[int(rng.integers(0, len(resamples)))]
            f2 = resamples[int(rng.integers(0, len(resamples)))]
            x = x.resize((dw, dh), resample=f1).resize((uw, uh), resample=f2)
        elif op == "jpeg":
            q = int(rng.integers(38, 96))
            x = reencode(x, "jpeg", q)
        elif op == "webp":
            q = int(rng.integers(38, 96))
            x = reencode(x, "webp", q)
        elif op == "blur_or_enhance":
            r = float(rng.random())
            if r < 0.45:
                x = x.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.35, 1.35))))
            elif r < 0.75:
                x = ImageEnhance.Sharpness(x).enhance(float(rng.uniform(0.75, 1.35)))
            else:
                x = ImageEnhance.Contrast(x).enhance(float(rng.uniform(0.88, 1.15)))
    return x


def five_native_crops(img: Image.Image, crop_size: int) -> list[Image.Image]:
    """
    SaySee Sec 5.1 protocol: five crop_size x crop_size crops at native resolution
    (center + 4 corners). If an image side is smaller than crop_size, pad/resize minimally
    only along the short side so crop_size fits.
    """
    x = img.convert("RGB")
    w, h = x.size
    if min(w, h) < crop_size:
        x = resize_short_side(x, crop_size, resample=Image.Resampling.BICUBIC)
        w, h = x.size
    cx = (w - crop_size) // 2
    cy = (h - crop_size) // 2
    boxes = [
        (cx, cy, cx + crop_size, cy + crop_size),                  # center
        (0, 0, crop_size, crop_size),                              # top-left
        (w - crop_size, 0, w, crop_size),                          # top-right
        (0, h - crop_size, crop_size, h),                          # bottom-left
        (w - crop_size, h - crop_size, w, h),                      # bottom-right
    ]
    return [x.crop(b) for b in boxes]
