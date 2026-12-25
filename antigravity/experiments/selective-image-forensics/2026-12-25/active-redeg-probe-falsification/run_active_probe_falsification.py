"""
Active Re-Degradation Probe & Per-Patch Consistency Minimum Falsification Audit
(`antigravity/experiments/selective-image-forensics/2026-12-25/active-redeg-probe-falsification`)

Strictly read-only access to D:/research/vfm-risk-forensics (zero baseline mutations).
Heavy intermediate feature caches are saved under D:/research/cache/antigravity_scratch_20261225/
(never pushed to Git); clean auditable JSON/CSV/Markdown outputs are written in this isolated directory.

Pre-registered falsification tests:
  1. Exact standard Split Conformal quantile: k = ceil((n+1)*(1-alpha)), +inf if k > n.
  2. Exact combinatorial subset averaging on WeChat (n_real=99, n_cal=40, k=39 -> exact mean FPR=4.88%).
  3. Zero format & zero resolution shortcuts on ALL test suites:
     - wx_post (n=199: 99 real [50 DOCCI + 49 Reddit] vs 100 2026 MLLM fakes, ALL genuine mobile WeChat 4:2:0 JPEG, 1024px)
     - wx_pre  (n=199: exact same 199 images pre-upload, ALL identical JPEG Q=98 4:4:4, 1024px)
     - mllm_tex_q75 (n=360: 180 Real/Texture vs 180 Fake/Texture [45/generator], 0% overlap with WeChat, ALL normalized to 768px + JPEG Q=75)
     - real_ref_q75 (n=180 Fold-A authentic photos [60 COCO + 60 LAION + 60 AIvsReal], normalized to 1024px + JPEG Q=75, ZERO fake labels)
  4. Backbones:
     - PE-Core-L-14-336 (FP16): ALL 4 datasets x 5 views (orig [all 5 crops], jpeg50, webp50, rescale50, blur08)
     - PE-Core-bigG-14-448 (FP16 vision-only, RoPE init + >0.9995 cosine verification): wx_post (199) + real_ref_q75 (90) x 3 views (orig [all 5 crops], jpeg50, rescale50)
"""

from __future__ import annotations

import csv
import gc
import io
import json
import math
import os
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("HF_HOME", r"D:\research\cache\hf")
os.environ.setdefault("TORCH_HOME", r"D:\research\cache\torch")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

VFM_ROOT = Path(r"D:\research\vfm-risk-forensics")
sys.path.insert(0, str(VFM_ROOT / "pydeps"))
sys.path.insert(0, str(VFM_ROOT / "src"))
sys.path.append(r"D:\source-event-study\venv\Lib\site-packages")

import numpy as np
import pyarrow.parquet as pq
import torch
import open_clip
from PIL import Image, ImageFilter
from sklearn.metrics import roc_auc_score, roc_curve

from degradations import (
    apply_non_edited_rescale,
    five_native_crops,
    reencode,
    resize_short_side,
)
from eval_external_screenshots import load_pebigg_vision_only

OUT_DIR = Path(__file__).resolve().parent
SCRATCH_DIR = Path(r"D:\research\cache\antigravity_scratch_20261225")
SCRATCH_DIR.mkdir(parents=True, exist_ok=True)

PRE_DIR = VFM_ROOT / "export_real_platform_200" / "images"
WX_DIR = VFM_ROOT / "data" / "real_wechat_200" / "images"
WX_MANIFEST = VFM_ROOT / "data" / "real_wechat_200" / "matched_manifest.json"
WX_CACHE_REF = VFM_ROOT / "features" / "real_wechat_200_all_models.npz"
FEAT_DIR = VFM_ROOT / "features"
DATA_DIR = VFM_ROOT / "data"


def l2_norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.clip(n, 1e-12, None)


def std_conformal_quantile(scores: np.ndarray, alpha: float = 0.05) -> float:
    """Exact finite-sample split conformal quantile: kth smallest with k = ceil((n+1)(1-alpha))."""
    s = np.sort(np.asarray(scores, dtype=np.float64))
    n = len(s)
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return float("inf")
    if k <= 1:
        return float(s[0])
    return float(s[k - 1])


def strict_tpr_at_cap_fpr(y: np.ndarray, s: np.ndarray, alpha: float = 0.05) -> float:
    """Strict integer-capped oracle TPR: at most floor(alpha * n_real) false positives."""
    y = np.asarray(y, dtype=np.int64)
    s = np.asarray(s, dtype=np.float64)
    sr = np.sort(s[y == 0])
    sf = s[y == 1]
    n_r = len(sr)
    max_fp = int(math.floor(alpha * n_r))
    if max_fp >= n_r:
        return 1.0
    tau = sr[n_r - 1 - max_fp]
    return float(np.mean(sf > tau))


def pauc_1to5(y: np.ndarray, s: np.ndarray) -> float:
    """Mean TPR over FPR in [0.01, 0.05] preserving vertical ROC jumps (matches Codex revision_common)."""
    y = np.asarray(y, dtype=np.int64)
    s = np.asarray(s, dtype=np.float64)
    if len(np.unique(y)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y, s, drop_intermediate=False)
    dx = np.diff(fpr)
    left = np.maximum(fpr[:-1], 0.01)
    right = np.minimum(fpr[1:], 0.05)
    keep = (dx > 0) & (right > left)
    if not np.any(keep):
        return 0.0
    slope = np.diff(tpr)[keep] / dx[keep]
    tl = tpr[:-1][keep] + slope * (left[keep] - fpr[:-1][keep])
    tr = tpr[:-1][keep] + slope * (right[keep] - fpr[:-1][keep])
    return float(np.sum((right[keep] - left[keep]) * (tl + tr) / 2.0) / 0.04)


def exact_subset_avg_conformal(
    real_scores: np.ndarray, fake_scores: np.ndarray, n_cal: int = 40, alpha: float = 0.05
) -> dict[str, float]:
    """
    Exact expectation over ALL C(n_real, n_cal) equally likely calibration subsets without replacement,
    using standard kth order statistic k = ceil((n_cal + 1) * (1 - alpha)) and decision S > tau.
    Handles potential ties cleanly via sorted-index combinatorics.
    """
    sr = np.sort(np.asarray(real_scores, dtype=np.float64))
    sf = np.asarray(fake_scores, dtype=np.float64)
    n_r = len(sr)
    n_te = n_r - n_cal
    k = int(math.ceil((n_cal + 1) * (1.0 - alpha)))
    if k > n_cal:
        return {"mean_fpr": 0.0, "mean_tpr": 0.0, "k": k, "n_cal": n_cal}

    total_ways = math.comb(n_r, n_cal)
    # Probability that the k-th smallest element of the subset is at sorted index r (0-based)
    exp_fpr = 0.0
    exp_tpr = 0.0
    for r in range(k - 1, n_r - (n_cal - k)):
        ways = math.comb(r, k - 1) * math.comb(n_r - 1 - r, n_cal - k)
        w = ways / total_ways
        tau = sr[r]
        # Count held-out reals with strictly greater score than tau
        # Among indices > r (count = n_r - 1 - r), exactly (n_cal - k) are in cal; the rest are in test.
        # Because sr is sorted, indices <= r have score <= tau (never > tau).
        # Indices with sr[idx] > tau are a subset of indices > r of size n_gt.
        n_gt = int(np.sum(sr > tau))
        # By linearity of expectation, conditioned on r being the kth order stat, the (n_cal - k)
        # upper calibration elements are chosen uniformly from the (n_r - 1 - r) elements after r,
        # so the expected number of strictly-greater elements left in the test set is:
        #   n_gt * (1 - (n_cal - k) / (n_r - 1 - r))  if (n_r - 1 - r) > 0 else 0.
        upper_pool = n_r - 1 - r
        if upper_pool > 0 and n_gt > 0:
            exp_gt_test = n_gt * (upper_pool - (n_cal - k)) / upper_pool
        else:
            exp_gt_test = 0.0
        exp_fpr += w * (exp_gt_test / n_te)
        exp_tpr += w * float(np.mean(sf > tau))
    return {"mean_fpr": float(exp_fpr), "mean_tpr": float(exp_tpr), "k": k, "n_cal": n_cal}


def paired_bootstrap_delta(
    y: np.ndarray, s_new: np.ndarray, s_base: np.ndarray, metric_fn, n_boot: int = 1000, seed: int = 2026
) -> dict[str, float]:
    """Stratified paired bootstrap (preserving real/fake counts) for metric(s_new) - metric(s_base)."""
    y = np.asarray(y, dtype=np.int64)
    s_new = np.asarray(s_new, dtype=np.float64)
    s_base = np.asarray(s_base, dtype=np.float64)
    base_val = float(metric_fn(y, s_base))
    new_val = float(metric_fn(y, s_new))
    point = new_val - base_val
    rng = np.random.default_rng(seed)
    idx_r = np.where(y == 0)[0]
    idx_f = np.where(y == 1)[0]
    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        br = rng.choice(idx_r, size=len(idx_r), replace=True)
        bf = rng.choice(idx_f, size=len(idx_f), replace=True)
        bi = np.concatenate([br, bf])
        yb = y[bi]
        deltas[b] = float(metric_fn(yb, s_new[bi])) - float(metric_fn(yb, s_base[bi]))
    lo, hi = np.quantile(deltas, [0.025, 0.975])
    return {
        "base": base_val,
        "new": new_val,
        "delta": point,
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
    }


def apply_probe_pil(im: Image.Image, probe: str) -> Image.Image:
    if probe == "orig":
        return im
    if probe == "jpeg50":
        return reencode(im, "jpeg", 50)
    if probe == "webp50":
        return reencode(im, "webp", 50)
    if probe == "rescale50":
        return apply_non_edited_rescale(im)
    if probe == "blur08":
        return im.filter(ImageFilter.GaussianBlur(radius=0.8))
    raise ValueError(f"Unknown probe: {probe}")


def normalize_jpeg(im: Image.Image, short_side: int | None, quality: int) -> Image.Image:
    out = resize_short_side(im.convert("RGB"), short_side) if short_side is not None else im.convert("RGB")
    return reencode(out, "jpeg", quality)


def load_datasets_pil() -> dict[str, dict]:
    """Load strictly disjoint, confound-free PIL images into memory (~600-900 images total)."""
    wx_manifest = json.loads(WX_MANIFEST.read_text(encoding="utf-8"))
    wx_sids = set(r["sample_id"] for r in wx_manifest)

    wx_post_imgs, wx_pre_imgs = [], []
    wx_y = np.array([int(r["label"]) for r in wx_manifest], dtype=np.int64)
    wx_srcs = np.array([str(r["source"]) for r in wx_manifest])
    wx_ids = np.array([str(r["sample_id"]) for r in wx_manifest])
    for r in wx_manifest:
        wx_post_imgs.append(Image.open(WX_DIR / r["wx_saved_filename"]).convert("RGB"))
        wx_pre_imgs.append(Image.open(PRE_DIR / r["filename"]).convert("RGB"))

    # Disjoint MLLMGenSet-Large Texture subset (0% overlap with WeChat), ALL normalized to 768px + JPEG Q=75
    tbl = pq.read_table(DATA_DIR / "mllmgenset_large.parquet")
    sids = tbl["sample_id"].to_pylist()
    labs = tbl["label"].to_numpy().astype(np.int64)
    srcs = tbl["source"].to_pylist()
    raws = tbl["raw_bytes"].to_pylist()

    rng = np.random.default_rng(20261225)
    real_tex_idx = [i for i in range(len(sids)) if labs[i] == 0 and srcs[i] == "Real/Texture Images" and sids[i] not in wx_sids]
    fake_gens = [
        "FLUX.2/Texture Images",
        "Qwen Image 2.1/Texture Images",
        "GPT Image 2/Texture Images",
        "Nano Banana 2/Texture Images",
    ]
    sel_real = sorted(rng.choice(real_tex_idx, size=min(180, len(real_tex_idx)), replace=False).tolist())
    sel_fake = []
    for g in fake_gens:
        g_idx = [i for i in range(len(sids)) if labs[i] == 1 and srcs[i] == g and sids[i] not in wx_sids]
        sel_fake.extend(sorted(rng.choice(g_idx, size=min(45, len(g_idx)), replace=False).tolist()))
    sel_all = sel_real + sel_fake
    mllm_imgs = [normalize_jpeg(Image.open(io.BytesIO(raws[i])), 768, 75) for i in sel_all]
    mllm_y = np.array([labs[i] for i in sel_all], dtype=np.int64)
    mllm_srcs = np.array([srcs[i] for i in sel_all])
    mllm_ids = np.array([sids[i] for i in sel_all])
    assert len(set(mllm_ids.tolist()) & wx_sids) == 0, "Leakage between MLLM-Tex and WeChat!"

    # Zero-fake authentic reference pool (180 Fold-A-style authentic photos: 60 COCO + 60 LAION + 60 AIvsReal-Real)
    # Normalized to 1024px short-side + JPEG Q=75 (generic web-compressed authentic reference)
    ref_imgs, ref_srcs, ref_ids = [], [], []
    tbl_c = pq.read_table(DATA_DIR / "cal_real.parquet")
    c_sids = tbl_c["sample_id"].to_pylist()
    c_raws = tbl_c["raw_bytes"].to_pylist()
    c_sel = sorted(rng.choice(len(c_sids), size=60, replace=False).tolist())
    for i in c_sel:
        ref_imgs.append(normalize_jpeg(Image.open(io.BytesIO(c_raws[i])), 1024, 75))
        ref_srcs.append("coco")
        ref_ids.append(c_sids[i])

    tbl_e = pq.read_table(DATA_DIR / "cal_extra_reals.parquet")
    e_sids = tbl_e["sample_id"].to_pylist()
    e_srcs = tbl_e["source"].to_pylist()
    e_raws = tbl_e["raw_bytes"].to_pylist()
    for src_name in ["laion5b", "aivr20k_real"]:
        idxs = [i for i, s in enumerate(e_srcs) if s == src_name]
        e_sel = sorted(rng.choice(idxs, size=60, replace=False).tolist())
        for i in e_sel:
            ref_imgs.append(normalize_jpeg(Image.open(io.BytesIO(e_raws[i])), 1024, 75))
            ref_srcs.append(src_name)
            ref_ids.append(e_sids[i])

    return {
        "wx_post": {"imgs": wx_post_imgs, "y": wx_y, "srcs": wx_srcs, "ids": wx_ids},
        "wx_pre": {"imgs": wx_pre_imgs, "y": wx_y, "srcs": wx_srcs, "ids": wx_ids},
        "mllm_tex_q75": {"imgs": mllm_imgs, "y": mllm_y, "srcs": mllm_srcs, "ids": mllm_ids},
        "real_ref_q75": {
            "imgs": ref_imgs,
            "y": np.zeros(len(ref_imgs), dtype=np.int64),
            "srcs": np.array(ref_srcs),
            "ids": np.array(ref_ids),
        },
    }


@torch.no_grad()
def extract_views_for_images(
    enc_fn,
    imgs: list[Image.Image],
    probes: list[str],
    crop_size: int,
    batch_imgs: int,
    save_per_crop_orig: bool = True,
) -> dict[str, np.ndarray]:
    mean_t = torch.tensor((0.5, 0.5, 0.5), device="cuda", dtype=torch.float16).view(1, 3, 1, 1)
    std_t = torch.tensor((0.5, 0.5, 0.5), device="cuda", dtype=torch.float16).view(1, 3, 1, 1)
    out: dict[str, np.ndarray] = {}
    for probe in probes:
        t0 = time.perf_counter()
        z5_list = []
        per_crop_list = []
        for s in range(0, len(imgs), batch_imgs):
            sub = imgs[s : s + batch_imgs]
            arrs = []
            for im in sub:
                im_p = apply_probe_pil(im, probe)
                crops = five_native_crops(im_p, crop_size)
                arrs.append(np.stack([np.asarray(c, dtype=np.uint8) for c in crops], axis=0))
            arr = np.concatenate(arrs, axis=0)
            x = torch.from_numpy(arr).to("cuda", non_blocking=True).permute(0, 3, 1, 2).to(torch.float16).div_(255.0)
            x.sub_(mean_t).div_(std_t)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                f = enc_fn(x).float()
            assert torch.isfinite(f).all(), f"Non-finite embedding on probe={probe}"
            f = torch.nn.functional.normalize(f, dim=-1).cpu().numpy().reshape(len(sub), 5, -1)
            z5_list.append(l2_norm(f.mean(axis=1)))
            if probe == "orig" and save_per_crop_orig:
                per_crop_list.append(f)
            if batch_imgs == 1 and ((s + 1) % 50 == 0):
                print(f"      [{probe}] {s+1}/{len(imgs)} ({time.perf_counter()-t0:.1f}s)", flush=True)
        out[f"z_{probe}"] = np.vstack(z5_list).astype(np.float32)
        if probe == "orig" and save_per_crop_orig:
            out["z_orig_5crops"] = np.concatenate(per_crop_list, axis=0).astype(np.float32)
        dt = time.perf_counter() - t0
        print(f"    probe={probe:10s} | n={len(imgs):3d} | {dt:5.1f}s ({dt*1000/len(imgs):6.1f} ms/img)", flush=True)
    return out


def extract_or_load_all(datasets: dict[str, dict]) -> tuple[dict, dict]:
    pe_cache = SCRATCH_DIR / "pe_l_active_probes_v1.npz"
    bigg_cache = SCRATCH_DIR / "pe_bigg_active_probes_v1.npz"
    wx_ref = dict(np.load(WX_CACHE_REF, allow_pickle=True))

    # 1. PE-Core-L-14-336 (ALL 4 datasets x 5 views)
    pe_probes = ["orig", "jpeg50", "webp50", "rescale50", "blur08"]
    if pe_cache.exists():
        print(f"[CACHE] Loading {pe_cache}", flush=True)
        pe_data = dict(np.load(pe_cache, allow_pickle=True))
    else:
        print("\n=== [1/2] Extracting PE-Core-L-14-336 (4 datasets x 5 views) on RTX 5060 ===", flush=True)
        m, _, _ = open_clip.create_model_and_transforms("hf-hub:timm/PE-Core-L-14-336")
        m = m.to("cuda", dtype=torch.float16).eval()
        enc_fn = lambda x: m.encode_image(x, normalize=True)
        pe_data = {}
        for ds_name in ["wx_post", "wx_pre", "mllm_tex_q75", "real_ref_q75"]:
            print(f"  Dataset: {ds_name} (n={len(datasets[ds_name]['imgs'])})", flush=True)
            res = extract_views_for_images(enc_fn, datasets[ds_name]["imgs"], pe_probes, 336, batch_imgs=8)
            for k, v in res.items():
                pe_data[f"{ds_name}__{k}"] = v
        del m
        gc.collect()
        torch.cuda.empty_cache()
        np.savez(pe_cache, **pe_data)
        print(f"  Saved PE-Core-L probe cache -> {pe_cache}", flush=True)

    # Verify cosine alignment vs historical cached wx_post embeddings
    cos_pe = np.sum(l2_norm(pe_data["wx_post__z_orig"]) * l2_norm(wx_ref["pe_wx"]), axis=1)
    print(f"[CHECK] PE-Core-L orig vs cached pe_wx cosine: min={cos_pe.min():.6f}, mean={cos_pe.mean():.6f}", flush=True)
    assert cos_pe.min() > 0.9995, f"PE-Core-L alignment failed: min_cos={cos_pe.min()}"

    # 2. PE-Core-bigG-14-448 (wx_post [199] + real_ref_q75 [90, 30 per source] x 3 views: orig, jpeg50, rescale50)
    bigg_probes = ["orig", "jpeg50", "rescale50"]
    if bigg_cache.exists():
        print(f"[CACHE] Loading {bigg_cache}", flush=True)
        bigg_data = dict(np.load(bigg_cache, allow_pickle=True))
    else:
        print("\n=== [2/2] Extracting PE-Core-bigG-14-448 (wx_post 199 + real_ref 90 x 3 views) on RTX 5060 ===", flush=True)
        vis = load_pebigg_vision_only()
        rope = getattr(getattr(vis, "trunk", None), "rope", None)
        if rope is not None and not hasattr(rope, "init_non_persistent_buffers") and getattr(rope, "pos_embed", None) is not None:
            rope.pos_embed = rope._get_pos_embed_values(rope.feat_shape, device="cuda", dtype=rope.pos_embed.dtype)
        enc_fn = lambda x: vis(x)
        bigg_data = {}
        print(f"  Dataset: wx_post (n={len(datasets['wx_post']['imgs'])})", flush=True)
        res_wx = extract_views_for_images(enc_fn, datasets["wx_post"]["imgs"], bigg_probes, 448, batch_imgs=1)
        for k, v in res_wx.items():
            bigg_data[f"wx_post__{k}"] = v

        # Balanced 90 authentic reference photos (30 COCO + 30 LAION + 30 AIvsReal)
        ref_sub_idx = list(range(0, 30)) + list(range(60, 90)) + list(range(120, 150))
        ref_sub_imgs = [datasets["real_ref_q75"]["imgs"][i] for i in ref_sub_idx]
        print(f"  Dataset: real_ref_q75_90 (n={len(ref_sub_imgs)})", flush=True)
        res_ref = extract_views_for_images(enc_fn, ref_sub_imgs, bigg_probes, 448, batch_imgs=1)
        for k, v in res_ref.items():
            bigg_data[f"real_ref_q75__{k}"] = v

        del vis
        gc.collect()
        torch.cuda.empty_cache()
        np.savez(bigg_cache, **bigg_data)
        print(f"  Saved PE-Core-bigG probe cache -> {bigg_cache}", flush=True)

    cos_g = np.sum(l2_norm(bigg_data["wx_post__z_orig"]) * l2_norm(wx_ref["pebigg_wx"]), axis=1)
    print(f"[CHECK] PE-Core-bigG orig vs cached pebigg_wx cosine: min={cos_g.min():.6f}, mean={cos_g.mean():.6f}", flush=True)
    assert cos_g.min() > 0.9995, f"PE-Core-bigG alignment failed: min_cos={cos_g.min()}"

    return pe_data, bigg_data


def compute_probe_features(data: dict, ds_name: str, probes: list[str], w: np.ndarray) -> dict[str, np.ndarray]:
    z0 = l2_norm(data[f"{ds_name}__z_orig"].astype(np.float64))
    z_crops = l2_norm(data[f"{ds_name}__z_orig_5crops"].astype(np.float64))  # [N, 5, D]
    s0 = z0 @ w
    crop_scores = np.einsum("ncd,d->nc", z_crops, w)  # [N, 5]

    feats: dict[str, np.ndarray] = {
        "s0_raw": s0,
        "crop_std": np.std(crop_scores, axis=1),
        "crop_range": np.max(crop_scores, axis=1) - np.min(crop_scores, axis=1),
        "crop_max_minus_med": np.max(crop_scores, axis=1) - np.median(crop_scores, axis=1),
        "crop_top2_mean": np.mean(np.sort(crop_scores, axis=1)[:, -2:], axis=1),
        "crop_embed_disp": np.mean(1.0 - np.einsum("ncd,nd->nc", z_crops, z0), axis=1),
    }

    s_all = [s0]
    for p in probes:
        if p == "orig":
            continue
        zp = l2_norm(data[f"{ds_name}__z_{p}"].astype(np.float64))
        sp = zp @ w
        dz = zp - z0
        ds = sp - s0
        dz_perp = dz - np.outer(ds, w)
        feats[f"s_{p}"] = sp
        feats[f"ds_{p}"] = ds
        feats[f"abs_ds_{p}"] = np.abs(ds)
        feats[f"l2_dz_{p}"] = np.linalg.norm(dz, axis=1)
        feats[f"l2_dz_perp_{p}"] = np.linalg.norm(dz_perp, axis=1)
        s_all.append(sp)

    s_mat = np.vstack(s_all)  # [M+1, N]
    feats["tta_mean"] = np.mean(s_mat, axis=0)
    feats["tta_min"] = np.min(s_mat, axis=0)
    feats["tta_max"] = np.max(s_mat, axis=0)
    feats["tta_std"] = np.std(s_mat, axis=0)
    return feats


def fit_zero_fake_mahal(ref_feats: dict[str, np.ndarray], probes: list[str]):
    keys = []
    for p in probes:
        if p != "orig":
            keys.extend([f"ds_{p}", f"l2_dz_{p}"])
    X_ref = np.column_stack([ref_feats[k] for k in keys])
    mu = X_ref.mean(axis=0)
    cov = np.cov(X_ref, rowvar=False) + 1e-4 * np.eye(X_ref.shape[1])
    prec = np.linalg.pinv(cov)
    # Also standardize s0 and mahal on authentic reference photos ONLY (zero fake labels!)
    diff_ref = X_ref - mu
    md_ref = np.sqrt(np.maximum(0.0, np.sum((diff_ref @ prec) * diff_ref, axis=1)))
    s0_mu, s0_sd = float(ref_feats["s0_raw"].mean()), max(float(ref_feats["s0_raw"].std()), 1e-6)
    md_mu, md_sd = float(md_ref.mean()), max(float(md_ref.std()), 1e-6)

    def score_md(f: dict[str, np.ndarray]) -> np.ndarray:
        X = np.column_stack([f[k] for k in keys])
        d = X - mu
        return np.sqrt(np.maximum(0.0, np.sum((d @ prec) * d, axis=1)))

    return keys, mu, prec, (s0_mu, s0_sd, md_mu, md_sd), score_md


def evaluate_backbone(
    name: str,
    data: dict,
    datasets: dict[str, dict],
    eval_ds_names: list[str],
    probes: list[str],
    w_file: Path,
) -> dict:
    w = np.load(w_file)["w_say"].astype(np.float64)
    w = w / np.linalg.norm(w)

    ref_feats = compute_probe_features(data, "real_ref_q75", probes, w)
    md_keys, _, _, (s0_mu, s0_sd, md_mu, md_sd), score_md = fit_zero_fake_mahal(ref_feats, probes)
    tau_ref5 = std_conformal_quantile(ref_feats["s0_raw"], alpha=0.05)

    # Also fit simple real-only mean shift per probe for zero-fake response adjustment
    ref_ds_means = {p: float(ref_feats[f"ds_{p}"].mean()) for p in probes if p != "orig"}
    ref_crop_std_mu = float(ref_feats["crop_std"].mean())
    ref_crop_std_sd = max(float(ref_feats["crop_std"].std()), 1e-6)
    ref_hot_mu = float(ref_feats["crop_max_minus_med"].mean())
    ref_hot_sd = max(float(ref_feats["crop_max_minus_med"].std()), 1e-6)

    summary = {"backbone": name, "probes": probes, "tau_ref5": tau_ref5, "datasets": {}}

    for ds_name in eval_ds_names:
        y = datasets[ds_name]["y"]
        srcs = datasets[ds_name]["srcs"]
        f = compute_probe_features(data, ds_name, probes, w)
        s0 = f["s0_raw"]
        md = score_md(f)
        f["probe_mahal_real_only"] = md

        # Stage-1 Gray Zone (label-free: 30% of samples closest to the real-only 5% threshold)
        # On WeChat, also inspect around the empirical median-of-reals/upper-tail boundary (80th pct of all scores)
        gz_center = float(np.quantile(s0, 0.70))  # label-free boundary proxy in test stream
        dist_gz = np.abs(s0 - gz_center)
        gz_mask = dist_gz <= np.quantile(dist_gz, 0.30)

        # 1. Per-group physical response statistics (mean +/- std of ds_m and l2_dz_m)
        group_stats = {}
        unique_groups = sorted(set(srcs.tolist()))
        for g in unique_groups:
            m = srcs == g
            gs = {"n": int(m.sum()), "label": int(y[m][0]), "s0_mean": float(s0[m].mean()), "s0_std": float(s0[m].std())}
            for p in probes:
                if p == "orig":
                    continue
                gs[f"ds_{p}_mean"] = float(f[f"ds_{p}"][m].mean())
                gs[f"ds_{p}_std"] = float(f[f"ds_{p}"][m].std())
                gs[f"l2_dz_{p}_mean"] = float(f[f"l2_dz_{p}"][m].mean())
            gs["crop_std_mean"] = float(f["crop_std"][m].mean())
            gs["crop_max_minus_med_mean"] = float(f["crop_max_minus_med"][m].mean())
            group_stats[g] = gs

        # 2. Standalone signal diagnostics (AUROC + pAUC 1-5% on full set, gray zone, and source subsets)
        standalone_keys = [
            "s0_raw",
            "crop_std",
            "crop_range",
            "crop_max_minus_med",
            "crop_top2_mean",
            "crop_embed_disp",
            "probe_mahal_real_only",
            "tta_std",
        ]
        for p in probes:
            if p != "orig":
                standalone_keys.extend([f"ds_{p}", f"abs_ds_{p}", f"l2_dz_{p}", f"l2_dz_perp_{p}"])

        standalone_res = {}
        for k in standalone_keys:
            v = f[k]
            auc_full = float(roc_auc_score(y, v))
            # Also report flipped AUROC if negative correlation (pure diagnostic!)
            auc_gz = float(roc_auc_score(y[gz_mask], v[gz_mask])) if len(np.unique(y[gz_mask])) == 2 else float("nan")
            entry = {
                "auc_full": auc_full,
                "auc_gz": auc_gz,
                "pauc_1to5_pos": pauc_1to5(y, v),
                "pauc_1to5_neg": pauc_1to5(y, -v),
            }
            if ds_name in ("wx_post", "wx_pre"):
                docci_m = (srcs == "docci") | (y == 1)
                reddit_m = (srcs == "reddit") | (y == 1)
                entry["auc_docci"] = float(roc_auc_score(y[docci_m], v[docci_m]))
                entry["auc_reddit"] = float(roc_auc_score(y[reddit_m], v[reddit_m]))
            standalone_res[k] = entry

        # 3. Pre-registered ZERO-FAKE candidate scores vs Raw (paired bootstrap 95% CI + exact WeChat 40/59)
        z_s0 = (s0 - s0_mu) / s0_sd
        z_md = (md - md_mu) / md_sd
        z_cstd = (f["crop_std"] - ref_crop_std_mu) / ref_crop_std_sd
        z_chot = (f["crop_max_minus_med"] - ref_hot_mu) / ref_hot_sd

        candidates: dict[str, np.ndarray] = {
            "Raw": s0,
            "TTA_Mean": f["tta_mean"],
            "TTA_Min": f["tta_min"],
            "TTA_Max": f["tta_max"],
            "Patch_Top2": f["crop_top2_mean"],
            "Z_Raw_plus_0.25_ProbeMahal": z_s0 + 0.25 * z_md,
            "Z_Raw_minus_0.25_ProbeMahal": z_s0 - 0.25 * z_md,
            "Z_Raw_plus_0.25_CropStd": z_s0 + 0.25 * z_cstd,
            "Z_Raw_plus_0.25_CropHot": z_s0 + 0.25 * z_chot,
        }
        # Explicit signed probe adjustments (zero fake labels; subtracting real mean shift)
        for p in probes:
            if p == "orig":
                continue
            ds_c = f[f"ds_{p}"] - ref_ds_means[p]
            candidates[f"Raw_plus_0.5_ds_{p}"] = s0 + 0.5 * ds_c
            candidates[f"Raw_minus_0.5_ds_{p}"] = s0 - 0.5 * ds_c
            candidates[f"Raw_plus_1.0_ds_{p}"] = s0 + 1.0 * ds_c
            candidates[f"Raw_minus_1.0_ds_{p}"] = s0 - 1.0 * ds_c

        cand_res = {}
        for cname, sc in candidates.items():
            boot_auc = paired_bootstrap_delta(y, sc, s0, roc_auc_score, n_boot=1000, seed=2026)
            boot_pauc = paired_bootstrap_delta(y, sc, s0, pauc_1to5, n_boot=1000, seed=2026)
            auc_gz = float(roc_auc_score(y[gz_mask], sc[gz_mask])) if len(np.unique(y[gz_mask])) == 2 else float("nan")
            item = {
                "auc": boot_auc["new"],
                "delta_auc": boot_auc["delta"],
                "delta_auc_ci95": [boot_auc["ci95_lo"], boot_auc["ci95_hi"]],
                "pauc_1to5": boot_pauc["new"],
                "delta_pauc": boot_pauc["delta"],
                "delta_pauc_ci95": [boot_pauc["ci95_lo"], boot_pauc["ci95_hi"]],
                "oracle_t5_cap": strict_tpr_at_cap_fpr(y, sc, 0.05),
                "auc_gz": auc_gz,
            }
            if ds_name in ("wx_post", "wx_pre"):
                ex = exact_subset_avg_conformal(sc[y == 0], sc[y == 1], n_cal=40, alpha=0.05)
                item["exact_wx40_mean_fpr"] = ex["mean_fpr"]
                item["exact_wx40_mean_tpr"] = ex["mean_tpr"]
                docci_m = (srcs == "docci") | (y == 1)
                reddit_m = (srcs == "reddit") | (y == 1)
                item["docci_pauc"] = pauc_1to5(y[docci_m], sc[docci_m])
                item["reddit_pauc"] = pauc_1to5(y[reddit_m], sc[reddit_m])
            elif ds_name == "mllm_tex_q75":
                # Exact combinatorial average with n_cal=60 out of 180 real (k = ceil(61*0.95)=58, exact FPR=4.92%)
                ex = exact_subset_avg_conformal(sc[y == 0], sc[y == 1], n_cal=60, alpha=0.05)
                item["exact_mllm60_mean_fpr"] = ex["mean_fpr"]
                item["exact_mllm60_mean_tpr"] = ex["mean_tpr"]
            cand_res[cname] = item

        # Compute exact delta_wx40_tpr vs Raw
        if ds_name in ("wx_post", "wx_pre"):
            raw_wx_tpr = cand_res["Raw"]["exact_wx40_mean_tpr"]
            for cname in cand_res:
                cand_res[cname]["delta_wx40_tpr"] = cand_res[cname]["exact_wx40_mean_tpr"] - raw_wx_tpr
        elif ds_name == "mllm_tex_q75":
            raw_mt_tpr = cand_res["Raw"]["exact_mllm60_mean_tpr"]
            for cname in cand_res:
                cand_res[cname]["delta_mllm60_tpr"] = cand_res[cname]["exact_mllm60_mean_tpr"] - raw_mt_tpr

        summary["datasets"][ds_name] = {
            "n_real": int((y == 0).sum()),
            "n_fake": int((y == 1).sum()),
            "gz_n": int(gz_mask.sum()),
            "gz_real": int((y[gz_mask] == 0).sum()),
            "gz_fake": int((y[gz_mask] == 1).sum()),
            "group_stats": group_stats,
            "standalone": standalone_res,
            "candidates": cand_res,
        }
    return summary


def sanity_test_conformal_math():
    """Unit check exact quantile and combinatorial expectation against Monte Carlo."""
    arr = np.arange(1.0, 41.0)
    assert std_conformal_quantile(arr, 0.05) == 39.0, "Off-by-one at n=40!"
    assert std_conformal_quantile(np.arange(1.0, 19.0), 0.05) == float("inf"), "Should be +inf at n=18!"
    rng = np.random.default_rng(123)
    r = rng.normal(0.0, 1.0, size=99)
    f = rng.normal(1.5, 1.0, size=100)
    ex = exact_subset_avg_conformal(r, f, n_cal=40, alpha=0.05)
    # Monte Carlo 4000 draws
    fprs, tprs = [], []
    for _ in range(4000):
        perm = rng.permutation(99)
        tau = std_conformal_quantile(r[perm[:40]], 0.05)
        fprs.append(float(np.mean(r[perm[40:]] > tau)))
        tprs.append(float(np.mean(f > tau)))
    assert abs(ex["mean_fpr"] - np.mean(fprs)) < 0.002, f"FPR mismatch: {ex['mean_fpr']} vs {np.mean(fprs)}"
    assert abs(ex["mean_tpr"] - np.mean(tprs)) < 0.003, f"TPR mismatch: {ex['mean_tpr']} vs {np.mean(tprs)}"
    print(
        f"[PASS] Conformal unit tests passed (n=40 k=39 exact mean FPR={ex['mean_fpr']*100:.2f}%, "
        f"MC={np.mean(fprs)*100:.2f}%; exact TPR={ex['mean_tpr']*100:.2f}%, MC={np.mean(tprs)*100:.2f}%)",
        flush=True,
    )


def print_concise_report(all_res: dict) -> str:
    lines = []
    lines.append("=" * 110)
    lines.append("ACTIVE RE-DEGRADATION PROBE & PER-PATCH CONSISTENCY FALSIFICATION AUDIT (2026-12-25)")
    lines.append("=" * 110)
    for bname, res in all_res.items():
        lines.append(f"\n### BACKBONE: {bname} (probes={res['probes']})")
        for ds_name, ds in res["datasets"].items():
            lines.append(
                f"\n--- Dataset: {ds_name} (R={ds['n_real']}, F={ds['n_fake']} | "
                f"GrayZone n={ds['gz_n']} [R={ds['gz_real']}, F={ds['gz_fake']}]) ---"
            )
            lines.append("  [A] Physical Response Mean +/- Std by Source (ds_m = s(T(x)) - s(x)):")
            for g, gs in ds["group_stats"].items():
                parts = [f"s0={gs['s0_mean']:+.4f}±{gs['s0_std']:.4f}"]
                for p in res["probes"]:
                    if p != "orig":
                        parts.append(f"ds_{p}={gs[f'ds_{p}_mean']:+.4f}±{gs[f'ds_{p}_std']:.4f}")
                parts.append(f"c_std={gs['crop_std_mean']:.4f}")
                lines.append(f"    [{gs['label']}] {g:32s} (n={gs['n']:3d}): " + " | ".join(parts))

            lines.append("\n  [B] Standalone Signal Separability (AUROC Full / GrayZone | DOCCI / Reddit if WeChat):")
            for k, st in ds["standalone"].items():
                extra = ""
                if "auc_docci" in st:
                    extra = f" | DOCCI={st['auc_docci']*100:5.1f}% Reddit={st['auc_reddit']*100:5.1f}%"
                lines.append(
                    f"    {k:24s}: AUC={st['auc_full']*100:5.1f}% | GZ-AUC={st['auc_gz']*100:5.1f}% "
                    f"| pAUC+={st['pauc_1to5_pos']*100:5.1f}% pAUC-={st['pauc_1to5_neg']*100:5.1f}%{extra}"
                )

            lines.append("\n  [C] Zero-Fake Candidate Scores vs Raw (Paired Bootstrap 95% CI & Exact Conformal TPR):")
            for cname, ci in ds["candidates"].items():
                lo_p, hi_p = ci["delta_pauc_ci95"]
                ex_str = ""
                if "exact_wx40_mean_tpr" in ci:
                    ex_str = (
                        f" | ExactWx40(F={ci['exact_wx40_mean_fpr']*100:.2f}%): "
                        f"T={ci['exact_wx40_mean_tpr']*100:5.2f}% ({ci['delta_wx40_tpr']*100:+5.2f}pp)"
                        f" | DOCCI/Red pAUC={ci['docci_pauc']*100:4.1f}/{ci['reddit_pauc']*100:4.1f}%"
                    )
                elif "exact_mllm60_mean_tpr" in ci:
                    ex_str = (
                        f" | ExactM60(F={ci['exact_mllm60_mean_fpr']*100:.2f}%): "
                        f"T={ci['exact_mllm60_mean_tpr']*100:5.2f}% ({ci['delta_mllm60_tpr']*100:+5.2f}pp)"
                    )
                lines.append(
                    f"    {cname:28s}: AUC={ci['auc']*100:5.2f}% ({ci['delta_auc']*100:+5.2f}pp) "
                    f"| pAUC1-5={ci['pauc_1to5']*100:5.2f}% ({ci['delta_pauc']*100:+5.2f}pp [{lo_p*100:+5.2f},{hi_p*100:+5.2f}]) "
                    f"| GZ={ci['auc_gz']*100:5.1f}%{ex_str}"
                )
    return "\n".join(lines) + "\n"


def save_csv_tables(all_res: dict):
    cand_rows = []
    stand_rows = []
    for bname, res in all_res.items():
        for ds_name, ds in res["datasets"].items():
            for cname, ci in ds["candidates"].items():
                cand_rows.append(
                    {
                        "backbone": bname,
                        "dataset": ds_name,
                        "method": cname,
                        "auc": round(ci["auc"], 6),
                        "delta_auc": round(ci["delta_auc"], 6),
                        "delta_auc_ci95_lo": round(ci["delta_auc_ci95"][0], 6),
                        "delta_auc_ci95_hi": round(ci["delta_auc_ci95"][1], 6),
                        "pauc_1to5": round(ci["pauc_1to5"], 6),
                        "delta_pauc": round(ci["delta_pauc"], 6),
                        "delta_pauc_ci95_lo": round(ci["delta_pauc_ci95"][0], 6),
                        "delta_pauc_ci95_hi": round(ci["delta_pauc_ci95"][1], 6),
                        "oracle_t5_cap": round(ci["oracle_t5_cap"], 6),
                        "auc_gz": round(ci["auc_gz"], 6),
                        "exact_conformal_fpr": round(
                            ci.get("exact_wx40_mean_fpr", ci.get("exact_mllm60_mean_fpr", float("nan"))), 6
                        ),
                        "exact_conformal_tpr": round(
                            ci.get("exact_wx40_mean_tpr", ci.get("exact_mllm60_mean_tpr", float("nan"))), 6
                        ),
                        "delta_exact_tpr": round(
                            ci.get("delta_wx40_tpr", ci.get("delta_mllm60_tpr", float("nan"))), 6
                        ),
                    }
                )
            for k, st in ds["standalone"].items():
                stand_rows.append(
                    {
                        "backbone": bname,
                        "dataset": ds_name,
                        "signal": k,
                        "auc_full": round(st["auc_full"], 6),
                        "auc_gz": round(st["auc_gz"], 6),
                        "pauc_1to5_pos": round(st["pauc_1to5_pos"], 6),
                        "pauc_1to5_neg": round(st["pauc_1to5_neg"], 6),
                        "auc_docci": round(st.get("auc_docci", float("nan")), 6),
                        "auc_reddit": round(st.get("auc_reddit", float("nan")), 6),
                    }
                )
    with (OUT_DIR / "candidate_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(cand_rows[0].keys()))
        w.writeheader()
        w.writerows(cand_rows)
    with (OUT_DIR / "standalone_signals.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(stand_rows[0].keys()))
        w.writeheader()
        w.writerows(stand_rows)


def main():
    t_start = time.perf_counter()
    sanity_test_conformal_math()
    print("Loading confound-free PIL datasets...", flush=True)
    datasets = load_datasets_pil()
    for k, d in datasets.items():
        print(f"  {k:14s}: n={len(d['imgs']):3d} | labels={dict(Counter(d['y'].tolist()))}", flush=True)

    pe_data, bigg_data = extract_or_load_all(datasets)

    print("\nRunning exact conformal & paired-bootstrap statistical audit...", flush=True)
    all_res = {
        "PE-Core-L-14-336": evaluate_backbone(
            "PE-Core-L-14-336",
            pe_data,
            datasets,
            ["wx_post", "wx_pre", "mllm_tex_q75"],
            ["orig", "jpeg50", "webp50", "rescale50", "blur08"],
            FEAT_DIR / "pe_say_directions.npz",
        ),
        "PE-Core-bigG-14-448": evaluate_backbone(
            "PE-Core-bigG-14-448",
            bigg_data,
            datasets,
            ["wx_post"],
            ["orig", "jpeg50", "rescale50"],
            FEAT_DIR / "pebigg_say_directions.npz",
        ),
    }

    report = print_concise_report(all_res)
    (OUT_DIR / "falsification_report.txt").write_text(report, encoding="utf-8", newline="\n")
    (OUT_DIR / "falsification_summary.json").write_text(
        json.dumps(all_res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    save_csv_tables(all_res)
    print(f"\nCompleted full falsification audit in {time.perf_counter()-t_start:.1f}s", flush=True)
    print(f"Saved outputs in {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
