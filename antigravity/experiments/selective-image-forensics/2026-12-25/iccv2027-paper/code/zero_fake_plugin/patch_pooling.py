"""Sparse-Artifact Patch Pooling (PatchLSE, PatchTopK, 2ViewLSE) — Zero Extra Forward Cost."""

from __future__ import annotations

import numpy as np
from PIL import Image


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), eps, None)


def patch_lse(crop_scores: np.ndarray, beta: float = 50.0) -> np.ndarray:
    """
    Numerically stable LogSumExp aggregation over M spatial crops (Eq. 1):
        s_LSE(x; beta) = (1 / beta) * log( (1 / M) * sum_j exp(beta * s_j(x)) ).

    Args:
        crop_scores: Array of shape [N, M] (or [M] for a single image) on unit-norm cosine scale.
        beta: Inverse temperature (default 50.0 for unit-norm VFM cosine directions).
    """
    s = np.asarray(crop_scores, dtype=np.float64)
    squeeze = s.ndim == 1
    if squeeze:
        s = s[None, :]
    m = np.max(s, axis=1, keepdims=True)
    out = m[:, 0] + np.log(np.mean(np.exp(beta * (s - m)), axis=1)) / beta
    return float(out[0]) if squeeze else out


def patch_lse_scale_invariant(crop_scores: np.ndarray, k_scale: float = 2.0) -> np.ndarray:
    """Scale-invariant PatchLSE for arbitrary black-box detector logits (beta = k_scale / std)."""
    s = np.asarray(crop_scores, dtype=np.float64)
    beta = k_scale / max(float(np.std(s)), 1e-4)
    return patch_lse(s, beta=beta)


def patch_top_k(crop_scores: np.ndarray, k: int = 2) -> np.ndarray:
    """Parameter-free top-k crop score average (e.g., k=2 on 5-crop inputs)."""
    s = np.asarray(crop_scores, dtype=np.float64)
    squeeze = s.ndim == 1
    if squeeze:
        s = s[None, :]
    k_eff = max(1, min(k, s.shape[1]))
    part = np.sort(s, axis=1)[:, -k_eff:]
    out = np.mean(part, axis=1)
    return float(out[0]) if squeeze else out


def two_view_lse(s_global: np.ndarray, s_center: np.ndarray, beta: float = 50.0) -> np.ndarray:
    """Two-view LogSumExp combining pooled multi-crop and center-crop scores."""
    pair = np.column_stack([np.asarray(s_global, dtype=np.float64), np.asarray(s_center, dtype=np.float64)])
    return patch_lse(pair, beta=beta)


def extract_5crops_pil(im: Image.Image, crop_size: int) -> list[Image.Image]:
    """Deterministic 5-crop extraction (center + 4 corners) with zero-padding if smaller than crop_size."""
    im = im.convert("RGB")
    w, h = im.size
    if w < crop_size or h < crop_size:
        nw, nh = max(w, crop_size), max(h, crop_size)
        canvas = Image.new("RGB", (nw, nh), (0, 0, 0))
        canvas.paste(im, ((nw - w) // 2, (nh - h) // 2))
        im = canvas
        w, h = nw, nh
    cx, cy = (w - crop_size) // 2, (h - crop_size) // 2
    return [
        im.crop((cx, cy, cx + crop_size, cy + crop_size)),
        im.crop((0, 0, crop_size, crop_size)),
        im.crop((w - crop_size, 0, w, crop_size)),
        im.crop((0, h - crop_size, crop_size, h)),
        im.crop((w - crop_size, h - crop_size, w, h)),
    ]
