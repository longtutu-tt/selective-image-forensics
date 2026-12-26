"""
Complete 12-Detector + SaySee + Mode A / Mode B Real Xiaohongshu Platform Benchmark (n=200 paired images)
(`antigravity/experiments/selective-image-forensics/2026-12-25/real-xiaohongshu-platform`)

Evaluates ALL 12 detectors (3 zero-shot VLMs + 3 supervised VFM probes + 6 published 2024-2025 SOTAs)
on genuine real-world Xiaohongshu platform downloads (n=200: 50 DOCCI + 50 Reddit + 100 2026 MLLM fakes;
100% SHA-256 re-encoded, JPEG 4:2:0 Q_DC=3, ICC-tagged, 2.69x median reduction, bottom-right corner watermark)
AND on a lossless watermark-cropped control (XHS-NoWM, bottom 8% height cropped off, zero re-encoding)
AND paired directly against Pre-Platform and Real Mobile WeChat-199 on the exact same 199 matched photos!

Zero target retuning: uses 100% frozen photo-disjoint Fold-A/Fold-B calibrators & thresholds, plus Exact-40
combinatorial target conformal (alpha in {5%, 10%, 15%}).
"""

from __future__ import annotations

import gc
import io
import json
import os
import pickle
import sys
import time
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("HF_HOME", r"D:\research\cache\hf")
os.environ.setdefault("TORCH_HOME", r"D:\research\cache\torch")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

VFM_ROOT = Path(r"D:\research\vfm-risk-forensics")
REV_DIR = VFM_ROOT / "revisions" / "2026-12-22"
sys.path.insert(0, str(VFM_ROOT / "pydeps"))
sys.path.insert(0, str(VFM_ROOT / "src"))
sys.path.insert(0, str(REV_DIR / "src"))
sys.path.append(r"D:\source-event-study\venv\Lib\site-packages")

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "full-benchmark-and-2026-baselines"))
sys.path.insert(0, str(EXP_ROOT / "sota-6detectors-plugin-benchmark"))

import numpy as np
import open_clip
import timm
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

from degradations import five_native_crops
from eval_external_screenshots import load_pebigg_vision_only
from eval_sota_bfree_dda import (
    build_exact_fold_b_specs,
    load_bfree_model,
    load_dda_model,
    score_list_bfree,
    score_list_dda,
)
from extract_features_fast import _l2_norm_np
from run_full_11suite_2026_benchmark import (
    FEAT_DIR,
    SCRATCH_DIR,
    attach_z_center_for_fold_b,
    compute_clean_fold_a_b_quantiles,
    exact_subset_avg_conformal,
    l2_norm,
    load_fold_b_z,
    pauc_1to5,
    score_method_from_z,
    std_conformal_quantile,
    std_group_conformal_quantile,
)
from run_kill_tests import SeeCalibrator, ppv_at_pi
from run_sota_4detectors_plugin import forward_logits, get_5crops_pil, load_detector

OUT_DIR = Path(__file__).resolve().parent
XHS_DIR = VFM_ROOT / "export_real_platform_200" / "xiaohongshu"
PRE_DIR = VFM_ROOT / "export_real_platform_200" / "images"
WX_MANIFEST = VFM_ROOT / "data" / "real_wechat_200" / "matched_manifest.json"
XHS_MANIFEST = OUT_DIR / "xhs_matched_manifest.json"
CACHE_P = SCRATCH_DIR / "real_xhs_200_all_models_v1.npz"
PARTS_DIR = SCRATCH_DIR / "real_xhs_200_parts"
PARTS_DIR.mkdir(parents=True, exist_ok=True)


def f1_50(tpr: float, fpr: float) -> float:
    d = 2.0 * tpr + fpr + (1.0 - tpr)
    return float((2.0 * tpr) / d) if d > 1e-12 else 0.0


def lse_mat(arr: np.ndarray, beta: float = 50.0) -> np.ndarray:
    m = arr.max(axis=1, keepdims=True)
    return m[:, 0] + np.log(np.mean(np.exp(beta * (arr - m)), axis=1)) / beta


def lse2(a: np.ndarray, b: np.ndarray, beta: float = 50.0) -> np.ndarray:
    return lse_mat(np.column_stack([a, b]), beta=beta)


def lse5_scaled(c5: np.ndarray) -> np.ndarray:
    beta = 2.0 / max(float(np.std(c5)), 1e-4)
    return lse_mat(c5, beta=beta)


def crop_bottom_wm(im: Image.Image, frac: float = 0.08) -> Image.Image:
    w, h = im.size
    nh = max(448, int(round(h * (1.0 - frac))))
    return im.crop((0, 0, w, min(h, nh)))


def pil_to_png_bytes(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


@torch.no_grad()
def extract_5crop_indiv_and_mean(
    enc_fn,
    imgs: list[Image.Image],
    crop_size: int,
    mean,
    std,
    dtype,
    batch_imgs: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    mean_t = torch.tensor(mean, device="cuda", dtype=dtype).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device="cuda", dtype=dtype).view(1, 3, 1, 1)
    z5_list = []
    zm_list = []
    for s in range(0, len(imgs), batch_imgs):
        sub = imgs[s : s + batch_imgs]
        arrs = []
        for im in sub:
            crops = five_native_crops(im, crop_size)
            arrs.append(np.stack([np.asarray(c, dtype=np.uint8) for c in crops], axis=0))
        arr = np.concatenate(arrs, axis=0)
        x = torch.from_numpy(arr).to("cuda", non_blocking=True).permute(0, 3, 1, 2).to(dtype).div_(255.0)
        x.sub_(mean_t).div_(std_t)
        with torch.amp.autocast("cuda", dtype=dtype):
            f = enc_fn(x).float()
        assert torch.isfinite(f).all(), "Non-finite embedding detected!"
        f = torch.nn.functional.normalize(f, dim=-1).cpu().numpy().reshape(len(sub), 5, -1)
        z5_list.append(f.astype(np.float32))
        zm_list.append(_l2_norm_np(f.mean(axis=1)).astype(np.float32))
    return np.concatenate(z5_list, axis=0), np.vstack(zm_list)


@torch.inference_mode()
def score_4sota_5crop_imgs(model, tf_tensor, out_kind: str, imgs: list[Image.Image], batch_size: int = 64) -> np.ndarray:
    all_crops = []
    for im in imgs:
        crops = get_5crops_pil(im.convert("RGB"), 224)
        all_crops.extend([tf_tensor(c) for c in crops])
    out = np.empty(len(all_crops), dtype=np.float32)
    for b0 in range(0, len(all_crops), batch_size):
        b1 = min(len(all_crops), b0 + batch_size)
        xb = torch.stack(all_crops[b0:b1], dim=0).cuda(non_blocking=True)
        out[b0:b1] = forward_logits(model, xb, out_kind)
    torch.cuda.synchronize()
    assert np.isfinite(out).all(), "Non-finite SOTA score!"
    return out.reshape(len(imgs), 5)


def extract_or_load_xhs_features(
    pre_paths: list[Path],
    xhs_paths: list[Path],
    only_models: set[str] | None = None,
) -> dict[str, np.ndarray]:
    if only_models is None and CACHE_P.exists():
        print(f"[CACHE] Loading {CACHE_P}", flush=True)
        d = dict(np.load(CACHE_P, allow_pickle=True))
        return {k: d[k] for k in d}

    n = len(xhs_paths)
    all_keys = ["pe", "pebigg", "siglip2", "dino", "bfree", "dda", "drct_convb", "drct_clip", "rine", "fatformer"]
    wanted = [k for k in all_keys if (only_models is None or k in only_models)]
    need_extract = [k for k in wanted if not (PARTS_DIR / f"{k}.npz").exists()]

    imgs_pre = imgs_xhs = imgs_nowm = all_imgs = all3_imgs = None
    if need_extract:
        print(f"Loading {n} Pre + {n} XHS + {n} lossless watermark-cropped controls into RAM (extracting {need_extract})...", flush=True)
        imgs_pre = [Image.open(p).convert("RGB") for p in pre_paths]
        imgs_xhs = [Image.open(p).convert("RGB") for p in xhs_paths]
        imgs_nowm = [crop_bottom_wm(im, 0.08) for im in imgs_xhs]
        all_imgs = imgs_xhs + imgs_nowm
        all3_imgs = imgs_pre + imgs_xhs + imgs_nowm

    def save_part(name: str, data: dict[str, np.ndarray]):
        np.savez(PARTS_DIR / f"{name}.npz", **data)
        print(f"  [SAVED] {PARTS_DIR / f'{name}.npz'}", flush=True)

    # 1. PE-Core-L-14-336 (FP16)
    if "pe" in need_extract:
        t0 = time.perf_counter()
        print("\n[1/10] Extracting PE-Core-L-14-336 (400 imgs, 5-crop)...", flush=True)
        m, _, _ = open_clip.create_model_and_transforms("hf-hub:timm/PE-Core-L-14-336")
        m = m.to("cuda", dtype=torch.float16).eval()
        z5, zm = extract_5crop_indiv_and_mean(lambda x: m.encode_image(x, normalize=True), all_imgs, 336, (0.5,) * 3, (0.5,) * 3, torch.float16, batch_imgs=2)
        save_part("pe", {"pe_xhs_5c": z5[:n], "pe_nowm_5c": z5[n:], "pe_xhs": zm[:n], "pe_nowm": zm[n:]})
        del m; gc.collect(); torch.cuda.empty_cache()
        print(f"  Done PE-Core-L in {time.perf_counter()-t0:.1f}s", flush=True)

    # 2. PE-Core-bigG-14-448 (vision-only FP16, batch_imgs=1 for 8 GB RTX 5060!)
    if "pebigg" in need_extract:
        t0 = time.perf_counter()
        print("[2/10] Extracting PE-Core-bigG-14-448 (600 imgs: Pre+XHS+NoWM, 5-crop, batch_imgs=1)...", flush=True)
        vis = load_pebigg_vision_only()
        z5, zm = extract_5crop_indiv_and_mean(lambda x: vis(x), all3_imgs, 448, (0.5,) * 3, (0.5,) * 3, torch.float16, batch_imgs=1)
        save_part(
            "pebigg",
            {
                "pebigg_pre_5c": z5[:n], "pebigg_xhs_5c": z5[n : 2 * n], "pebigg_nowm_5c": z5[2 * n :],
                "pebigg_pre": zm[:n], "pebigg_xhs": zm[n : 2 * n], "pebigg_nowm": zm[2 * n :],
            },
        )
        del vis; gc.collect(); torch.cuda.empty_cache()
        print(f"  Done PE-Core-bigG in {time.perf_counter()-t0:.1f}s", flush=True)

    # 3. SigLIP2-L-384 (BF16)
    if "siglip2" in need_extract:
        t0 = time.perf_counter()
        print("[3/10] Extracting SigLIP2-L-384 (400 imgs, 5-crop, BF16)...", flush=True)
        local_sig = Path(r"D:\research\cache\siglip2_l_384")
        sig_id = f"local-dir:{local_sig}" if (local_sig / "open_clip_model.safetensors").exists() else "hf-hub:timm/ViT-L-16-SigLIP2-384"
        m, _, _ = open_clip.create_model_and_transforms(sig_id)
        m = m.to("cuda", dtype=torch.bfloat16).eval()
        z5, zm = extract_5crop_indiv_and_mean(lambda x: m.encode_image(x, normalize=True), all_imgs, 384, (0.5,) * 3, (0.5,) * 3, torch.bfloat16, batch_imgs=2)
        save_part("siglip2", {"siglip2_xhs_5c": z5[:n], "siglip2_nowm_5c": z5[n:], "siglip2_xhs": zm[:n], "siglip2_nowm": zm[n:]})
        del m; gc.collect(); torch.cuda.empty_cache()
        print(f"  Done SigLIP2-L in {time.perf_counter()-t0:.1f}s", flush=True)

    # 4. DINOv3-L-Full (BF16 — NEVER FP16!)
    if "dino" in need_extract:
        t0 = time.perf_counter()
        print("[4/10] Extracting DINOv3-L-Full (400 imgs, 5-crop, BF16)...", flush=True)
        dino = timm.create_model("hf-hub:timm/vit_large_patch16_dinov3.lvd1689m", pretrained=True, num_classes=0)
        dino = dino.to("cuda", dtype=torch.bfloat16).eval()
        z5, zm = extract_5crop_indiv_and_mean(
            lambda x: dino(x), all_imgs, 256, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), torch.bfloat16, batch_imgs=4
        )
        save_part("dino", {"dino_xhs_5c": z5[:n], "dino_nowm_5c": z5[n:], "dino_xhs": zm[:n], "dino_nowm": zm[n:]})
        del dino; gc.collect(); torch.cuda.empty_cache()
        print(f"  Done DINOv3-L in {time.perf_counter()-t0:.1f}s", flush=True)

    # 5 & 6. B-Free (CVPR'25) & DDA (NeurIPS'25)
    if ("bfree" in need_extract) or ("dda" in need_extract):
        raw_items = [(p.read_bytes(), "clean", i) for i, p in enumerate(xhs_paths)] + [
            (pil_to_png_bytes(im), "clean", n + i) for i, im in enumerate(imgs_nowm)
        ]
        with ThreadPoolExecutor(max_workers=8) as ex:
            if "bfree" in need_extract:
                t0 = time.perf_counter()
                print("[5/10] Extracting B-Free CVPR'25 (400 imgs)...", flush=True)
                bf_m, bf_tf = load_bfree_model()
                sc_bf, ms_bf = score_list_bfree(bf_m, bf_tf, raw_items, ex)
                save_part("bfree", {"bfree_xhs": sc_bf[:n], "bfree_nowm": sc_bf[n:]})
                del bf_m; gc.collect(); torch.cuda.empty_cache()
                print(f"  Done B-Free in {time.perf_counter()-t0:.1f}s ({ms_bf:.1f} ms/img)", flush=True)

            if "dda" in need_extract:
                t0 = time.perf_counter()
                print("[6/10] Extracting DDA NeurIPS'25 (400 imgs)...", flush=True)
                dda_m, dda_tf = load_dda_model()
                sc_dda, ms_dda = score_list_dda(dda_m, dda_tf, raw_items, ex)
                save_part("dda", {"dda_xhs": sc_dda[:n], "dda_nowm": sc_dda[n:]})
                del dda_m; gc.collect(); torch.cuda.empty_cache()
                print(f"  Done DDA in {time.perf_counter()-t0:.1f}s ({ms_dda:.1f} ms/img)", flush=True)

    # 7-10. DRCT-ConvNeXt-B, DRCT-CLIP-ViT-L, RINE, FatFormer (5-crop on Pre+XHS+NoWM!)
    for idx_m, dk in enumerate(["drct_convb", "drct_clip", "rine", "fatformer"], start=7):
        if dk not in need_extract:
            continue
        t0 = time.perf_counter()
        print(f"[{idx_m}/10] Extracting {dk.upper()} (600 imgs: Pre+XHS+NoWM, 5-crop)...", flush=True)
        model, _, tf_tensor, out_kind = load_detector(dk)
        bs = 16
        sc5 = score_4sota_5crop_imgs(model, tf_tensor, out_kind, all3_imgs, batch_size=bs)
        save_part(
            dk,
            {
                f"{dk}_pre_5c": sc5[:n], f"{dk}_xhs_5c": sc5[n : 2 * n], f"{dk}_nowm_5c": sc5[2 * n :],
                f"{dk}_pre": sc5[:n, 0], f"{dk}_xhs": sc5[n : 2 * n, 0], f"{dk}_nowm": sc5[2 * n :, 0],
            },
        )
        del model; gc.collect(); torch.cuda.empty_cache()
        print(f"  Done {dk} in {time.perf_counter()-t0:.1f}s", flush=True)

    out: dict[str, np.ndarray] = {}
    for k in wanted:
        d = dict(np.load(PARTS_DIR / f"{k}.npz", allow_pickle=True))
        out.update(d)

    if only_models is None and all((PARTS_DIR / f"{k}.npz").exists() for k in all_keys):
        np.savez(CACHE_P, **out)
        print(f"Merged all 10 model caches into {CACHE_P}", flush=True)
    return out


def eval_scores_full(y: np.ndarray, srcs: np.ndarray, sc: np.ndarray, tau: float, alpha: float = 0.05) -> dict:
    auc = float(roc_auc_score(y, sc))
    pa = float(pauc_1to5(y, sc))
    fpr = float(np.mean(sc[y == 0] > tau))
    tpr = float(np.mean(sc[y == 1] > tau))
    docci_f = float(np.mean(sc[srcs == "docci"] > tau))
    reddit_f = float(np.mean(sc[srcs == "reddit"] > tau))
    ppv5 = float(ppv_at_pi(tpr, fpr, 0.05))
    f1 = f1_50(tpr, fpr)
    ef, et = exact_subset_avg_conformal(sc[y == 0], sc[y == 1], 40, alpha)
    per_gen = {}
    for g in ["FLUX.2/Texture Images", "Qwen Image 2.1/Texture Images", "GPT Image 2/Texture Images", "Nano Banana 2/Texture Images"]:
        m = srcs == g
        per_gen[g.split("/")[0]] = float(np.mean(sc[m] > tau))
    return {
        "auc": auc,
        "pauc": pa,
        "fpr": fpr,
        "tpr": tpr,
        "docci_fpr": docci_f,
        "reddit_fpr": reddit_f,
        "ppv5": ppv5,
        "f1_50": f1,
        "ex40_fpr": float(ef),
        "ex40_tpr": float(et),
        "per_gen_tpr": per_gen,
    }


def score_vfm_variant(cal, see, z_mean, z_5c, w_u, variant: str, d_q75: float) -> np.ndarray:
    zm = l2_norm(z_mean.astype(np.float64))
    sc_cal = cal.score_all(zm)
    raw = sc_cal["raw"]
    b = sc_cal["offset_b"]
    if variant in ("Raw_Pool", "Raw_Grp"):
        return raw
    if variant in ("SaySee_Pool", "SaySee_Grp"):
        return see.score_all(zm)["see"]
    if variant == "ZSaySee_Grp":
        return see.score_all(zm)["zsee"]
    if variant == "SaySee_2ViewLSE_Grp":
        zc = l2_norm(z_5c[:, 0, :].astype(np.float64))
        return lse2(see.score_all(zm)["see"], see.score_all(zc)["see"], 50.0)
    if variant == "PosTail_q75_Grp":
        return raw - np.maximum(0.0, b - d_q75)
    if variant == "PosTail_q75_2ViewLSE_Grp":
        zc = l2_norm(z_5c[:, 0, :].astype(np.float64))
        return lse2(raw, zc @ w_u, 50.0) - np.maximum(0.0, b - d_q75)
    if variant == "PosTail_q75_5cPatchLSE50_Grp":
        # 5-crop individual raw scores pooled with LSE50, minus PosTail offset
        sc5 = np.einsum("ncd,d->nc", l2_norm(z_5c.astype(np.float64).reshape(-1, z_5c.shape[-1])).reshape(z_5c.shape), w_u)
        return lse_mat(sc5, 50.0) - np.maximum(0.0, b - d_q75)
    if variant == "PosTail_q75_4cNoBR_LSE50_Grp":
        # 4-crop excluding bottom-right watermark crop (#4)
        sc4 = np.einsum("ncd,d->nc", l2_norm(z_5c[:, :4, :].astype(np.float64).reshape(-1, z_5c.shape[-1])).reshape(z_5c.shape[0], 4, -1), w_u)
        return lse_mat(sc4, 50.0) - np.maximum(0.0, b - d_q75)
    raise ValueError(variant)


def main():
    t0 = time.perf_counter()
    only_arg = None
    if len(sys.argv) > 1 and sys.argv[1].startswith("--extract-only="):
        only_arg = set(sys.argv[1].split("=", 1)[1].split(","))
    xhs_man = json.loads(XHS_MANIFEST.read_text(encoding="utf-8"))
    wx_man = json.loads(WX_MANIFEST.read_text(encoding="utf-8"))

    pre_paths = [PRE_DIR / r["filename"] for r in xhs_man]
    xhs_paths = [XHS_DIR / r["xhs_filename"] for r in xhs_man]
    y = np.array([int(r["label"]) for r in xhs_man], dtype=np.int64)
    srcs = np.array([str(r["source"]) for r in xhs_man])
    xhs_fnames = [r["filename"] for r in xhs_man]

    # Exact 199-photo paired alignment index between XHS-200 and WeChat-199
    xhs_by_fn = {fn: i for i, fn in enumerate(xhs_fnames)}
    wx_fnames = [r["filename"] for r in wx_man]
    pair_xhs_idx = np.array([xhs_by_fn[fn] for fn in wx_fnames], dtype=np.int64)
    y199 = np.array([int(r["label"]) for r in wx_man], dtype=np.int64)
    srcs199 = np.array([str(r["source"]) for r in wx_man])
    assert np.array_equal(y[pair_xhs_idx], y199), "Paired label mismatch!"

    feats = extract_or_load_xhs_features(pre_paths, xhs_paths, only_models=only_arg)
    if only_arg is not None:
        print(f"Finished --extract-only={sorted(only_arg)} in {time.perf_counter()-t0:.1f}s", flush=True)
        return

    # Load frozen Fold-A/Fold-B calibrators & WeChat/Pre caches for paired comparison
    with (REV_DIR / "private" / "models.pkl").open("rb") as f:
        models_all = pickle.load(f)
    with (SCRATCH_DIR / "multihost_calibrators_v1.pkl").open("rb") as f:
        cc = pickle.load(f)

    wx_all = dict(np.load(FEAT_DIR / "real_wechat_200_all_models.npz", allow_pickle=True))
    pe_r4 = dict(np.load(SCRATCH_DIR / "pe_l_active_probes_v1.npz", allow_pickle=True))
    bg_r4 = dict(np.load(SCRATCH_DIR / "pe_bigg_active_probes_v1.npz", allow_pickle=True))

    def get_say_w(pfx: str):
        w = np.load(FEAT_DIR / f"{pfx}_say_directions.npz")["w_say"].astype(np.float64)
        return w / np.linalg.norm(w)

    def make_see(pfx: str, w_u: np.ndarray):
        g = np.load(FEAT_DIR / f"{pfx}_proto_fmt.npz")
        return SeeCalibrator(g["z_grid"].astype(np.float64), list(g["cond_names"]), w_u)

    loso_sig_say, w_sig_say = cc["sig_say"]
    loso_dino_p, w_dino_p, _, _ = cc["dino_p"]
    loso_pe_p, w_pe_p, _, _ = cc["pe_p"]
    loso_sig_p, w_sig_p, _, _ = cc["sig_p"]

    vfm_hosts = [
        ("1. PE-Core-bigG (Say Zero-Shot)", "pebigg", models_all[("photo_grouped", "pebigg")][None], get_say_w("pebigg"), "pebigg", True),
        ("2. PE-Core-L (Say Zero-Shot)", "pe", models_all[("photo_grouped", "pe")][None], get_say_w("pe"), "pe", True),
        ("3. SigLIP2-L (Say Zero-Shot)", "siglip2", loso_sig_say[None], w_sig_say, "siglip2", True),
        ("4. DINOv3-L (Sup. OpenFake)", "dino", loso_dino_p[None], w_dino_p, "dino", False),
        ("5. PE-Core-L (Sup. OpenFake)", "pe", loso_pe_p[None], w_pe_p, "pe", False),
        ("6. SigLIP2-L (Sup. OpenFake)", "siglip2", loso_sig_p[None], w_sig_p, "siglip2", False),
    ]

    lines = []
    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    summary = {
        "n_xhs": int(len(y)),
        "n_paired_wx": int(len(y199)),
        "part1_vfm_6hosts": {},
        "part2_sota_6detectors": {},
        "part3_alpha_sweep_bigG": {},
        "part4_mode_b_cascades": {},
        "part5_paired_pre_wx_xhs_nowm": {},
        "part6_watermark_corner_diagnostic": {},
        "part7_prevalence_and_burst": {},
    }

    log("=" * 138)
    log("REAL XIAOHONGSHU PLATFORM 12-DETECTOR + SAYSEE + MODE A/B BENCHMARK (n=200: 50 DOCCI + 50 Reddit + 100 2026 MLLM Fakes)")
    log("=" * 138)

    # --- PART 1: 6 VFM HOSTS (Frozen Fold-A/B + Exact-40 + Watermark Ablation) ---
    log("\n### PART 1: 6 VFM HOSTS ON REAL XIAOHONGSHU (n=200, alpha=5%, 100% Frozen Fold-A/B vs Exact-40)")
    vfm_variants = [
        "Raw_Pool",
        "Raw_Grp",
        "SaySee_Pool",
        "SaySee_Grp",
        "ZSaySee_Grp",
        "SaySee_2ViewLSE_Grp",
        "PosTail_q75_Grp",
        "PosTail_q75_2ViewLSE_Grp",
        "PosTail_q75_5cPatchLSE50_Grp",
        "PosTail_q75_4cNoBR_LSE50_Grp",
    ]
    vfm_cached_fb = {}
    vfm_cached_xhs = {}

    for hname, pfx, mp, w_u, fkey, is_zs in vfm_hosts:
        see = make_see(pfx, w_u)
        d_q75 = compute_clean_fold_a_b_quantiles(pfx, mp)["q75"]
        z5_fb, _, tags_fb = load_fold_b_z(pfx, mp)
        zc_fb = attach_z_center_for_fold_b(pfx, mp, z5_fb)
        # Note: Fold-B does not have individual 5-crop embeddings stored for all 6 hosts, so for 5cPatchLSE / 4cNoBR
        # we report AUC, pAUC, Exact-40 TPR, and also compute frozen tau from 2ViewLSE as conservative proxy + note clearly.
        zm_xhs = feats[f"{fkey}_xhs"]
        z5c_xhs = feats[f"{fkey}_xhs_5c"]
        zm_nowm = feats[f"{fkey}_nowm"]
        z5c_nowm = feats[f"{fkey}_nowm_5c"]

        log(f"\n  [{hname}]")
        log(
            f"    {'Variant':28s} | {'AUC':5s} | {'pAUC':6s} | {'Frz F/T':11s} | {'DOCCI/Red':9s} | "
            f"{'PPV5':5s} | {'F1@50':5s} | {'Ex40-T':6s} | {'NoWM Ex40-T':11s}"
        )
        h_out = {}
        for v in vfm_variants:
            sc_x = score_vfm_variant(mp["calibrator"], see, zm_xhs, z5c_xhs, w_u, v, d_q75)
            sc_n = score_vfm_variant(mp["calibrator"], see, zm_nowm, z5c_nowm, w_u, v, d_q75)
            if v in ("PosTail_q75_5cPatchLSE50_Grp", "PosTail_q75_4cNoBR_LSE50_Grp"):
                # Frozen Fold-B threshold uses 2ViewLSE distribution if 5c individual Fold-B absent; primary metric is Exact-40 + AUC + pAUC
                sc_fb = score_vfm_variant(mp["calibrator"], see, z5_fb, np.expand_dims(zc_fb, 1), w_u, "PosTail_q75_2ViewLSE_Grp", d_q75)
            else:
                z5_fb_wrap = np.expand_dims(zc_fb, 1)
                sc_fb = score_vfm_variant(mp["calibrator"], see, z5_fb, z5_fb_wrap, w_u, v, d_q75)
            tau = std_conformal_quantile(sc_fb, 0.05) if "Pool" in v else std_group_conformal_quantile(sc_fb, tags_fb, 0.05)
            rx = eval_scores_full(y, srcs, sc_x, tau, 0.05)
            rn = eval_scores_full(y, srcs, sc_n, tau, 0.05)
            rx["nowm_auc"] = rn["auc"]
            rx["nowm_fpr"] = rn["fpr"]
            rx["nowm_tpr"] = rn["tpr"]
            rx["nowm_docci_fpr"] = rn["docci_fpr"]
            rx["nowm_ex40_tpr"] = rn["ex40_tpr"]
            rx["tau5"] = float(tau)
            h_out[v] = rx
            log(
                f"    {v:28s} | {rx['auc']*100:5.2f} | {rx['pauc']*100:6.2f} | "
                f"{rx['fpr']*100:4.1f}/{rx['tpr']*100:5.1f}% | {rx['docci_fpr']*100:4.1f}/{rx['reddit_fpr']*100:4.1f} | "
                f"{rx['ppv5']*100:5.1f} | {rx['f1_50']*100:5.1f} | {rx['ex40_tpr']*100:5.2f}% | {rn['ex40_tpr']*100:10.2f}%"
            )
            if v in ("Raw_Grp", "SaySee_Grp", "PosTail_q75_Grp", "PosTail_q75_2ViewLSE_Grp"):
                vfm_cached_fb[(hname, v)] = (sc_fb, tags_fb, tau)
                vfm_cached_xhs[(hname, v)] = (sc_x, sc_n)
        summary["part1_vfm_6hosts"][hname] = h_out

    # --- PART 2: 6 PUBLISHED 2024-2025 END-TO-END SOTA DETECTORS ---
    log("\n### PART 2: 6 PUBLISHED END-TO-END SOTA DETECTORS ON REAL XIAOHONGSHU (n=200, Native t=0 vs +Grp-CP@5% vs +5cPatchLSE)")
    _, loso_plan_sota = build_exact_fold_b_specs()
    kl_sota, tags_sota = loso_plan_sota[None]

    sota_specs = [
        ("drct_convb", "DRCT-ConvNeXt-B (ICML'24)", SCRATCH_DIR / "sota_drct_convb_scores_v1.npz", True),
        ("drct_clip", "DRCT-CLIP-ViT-L (ICML'24)", SCRATCH_DIR / "sota_drct_clip_scores_v1.npz", True),
        ("rine", "RINE (ECCV'24)", SCRATCH_DIR / "sota_rine_scores_v1.npz", True),
        ("fatformer", "FatFormer (CVPR'24)", SCRATCH_DIR / "sota_fatformer_scores_v1.npz", True),
        ("bfree", "B-Free (CVPR'25)", FEAT_DIR / "sota_bfree_scores.npz", False),
        ("dda", "DDA (NeurIPS'25)", FEAT_DIR / "sota_dda_scores.npz", False),
    ]
    log(
        f"  {'Detector':26s} | {'Variant':13s} | {'AUC':5s} | {'pAUC':6s} | {'Frz F/T':11s} | {'DOCCI/Red':9s} | "
        f"{'PPV5':5s} | {'F1@50':5s} | {'Ex40-T':6s} | {'5cLSE Ex40':10s} | {'NoWM Ex40':9s}"
    )
    sota_fb_cache = {}
    for dk, dname, fb_path, has_5c in sota_specs:
        sd = dict(np.load(fb_path, allow_pickle=True))
        km = {str(k): float(v) for k, v in zip(sd["fold_b_unique_keys"], sd["fold_b_unique_scores"])}
        sc_fb = np.array([km["|".join(map(str, k))] for k in kl_sota], dtype=np.float64)
        tau_grp = std_group_conformal_quantile(sc_fb, tags_sota, 0.05)
        sota_fb_cache[dk] = (sc_fb, tags_sota, tau_grp)

        sc_x = feats[f"{dk}_xhs"].astype(np.float64)
        sc_n = feats[f"{dk}_nowm"].astype(np.float64)
        if has_5c:
            sc5_lse = lse5_scaled(feats[f"{dk}_xhs_5c"].astype(np.float64))
            sc4_lse = lse5_scaled(feats[f"{dk}_xhs_5c"][:, :4].astype(np.float64))
            _, et5 = exact_subset_avg_conformal(sc5_lse[y == 0], sc5_lse[y == 1], 40, 0.05)
            _, et4 = exact_subset_avg_conformal(sc4_lse[y == 0], sc4_lse[y == 1], 40, 0.05)
            s5_str = f"{et5*100:9.2f}%"
        else:
            et5, et4, s5_str = None, None, "     (n/a)"

        d_out = {}
        for vname, tv in [("Native (t=0)", 0.0), ("+Grp-CP@5%", tau_grp)]:
            rx = eval_scores_full(y, srcs, sc_x, tv, 0.05)
            rn = eval_scores_full(y, srcs, sc_n, tv, 0.05)
            rx["nowm_auc"] = rn["auc"]
            rx["nowm_fpr"] = rn["fpr"]
            rx["nowm_tpr"] = rn["tpr"]
            rx["nowm_ex40_tpr"] = rn["ex40_tpr"]
            rx["5c_lse_ex40_tpr"] = float(et5) if et5 is not None else None
            rx["4c_nobr_lse_ex40_tpr"] = float(et4) if et4 is not None else None
            rx["tau"] = float(tv)
            d_out[vname] = rx
            log(
                f"  {dname:26s} | {vname:13s} | {rx['auc']*100:5.2f} | {rx['pauc']*100:6.2f} | "
                f"{rx['fpr']*100:4.1f}/{rx['tpr']*100:5.1f}% | {rx['docci_fpr']*100:4.1f}/{rx['reddit_fpr']*100:4.1f} | "
                f"{rx['ppv5']*100:5.1f} | {rx['f1_50']*100:5.1f} | {rx['ex40_tpr']*100:5.2f}% | {s5_str:10s} | {rn['ex40_tpr']*100:8.2f}%"
            )
        summary["part2_sota_6detectors"][dname] = d_out

    # --- PART 3: HIGH-RECALL ALPHA SWEEP ON PE-Core-bigG (alpha in {5%, 10%, 15%}) ---
    log("\n### PART 3: HIGH-RECALL ALPHA SWEEP (alpha in {5%, 10%, 15%}) ON PE-Core-bigG — XIAOHONGSHU (n=200)")
    mp_g = models_all[("photo_grouped", "pebigg")][None]
    w_g = get_say_w("pebigg")
    see_g = make_see("pebigg", w_g)
    dg_q75 = compute_clean_fold_a_b_quantiles("pebigg", mp_g)["q75"]
    z5_fb_g, _, tags_fb_g = load_fold_b_z("pebigg", mp_g)
    zc_fb_g = attach_z_center_for_fold_b("pebigg", mp_g, z5_fb_g)
    for alpha in [0.05, 0.10, 0.15]:
        ak = f"alpha_{int(alpha*100)}"
        summary["part3_alpha_sweep_bigG"][ak] = {}
        log(f"\n  [alpha = {int(alpha*100)}%] {'Variant':28s} | {'Frz F/T':11s} | {'DOCCI/Red':9s} | {'Ex40-T':7s} | {'NoWM Ex40-T':11s}")
        for v in ["SaySee_Grp", "SaySee_2ViewLSE_Grp", "PosTail_q75_Grp", "PosTail_q75_2ViewLSE_Grp", "PosTail_q75_5cPatchLSE50_Grp"]:
            sc_x = score_vfm_variant(mp_g["calibrator"], see_g, feats["pebigg_xhs"], feats["pebigg_xhs_5c"], w_g, v, dg_q75)
            sc_n = score_vfm_variant(mp_g["calibrator"], see_g, feats["pebigg_nowm"], feats["pebigg_nowm_5c"], w_g, v, dg_q75)
            vf = "PosTail_q75_2ViewLSE_Grp" if "5cPatch" in v else v
            sc_fb = score_vfm_variant(mp_g["calibrator"], see_g, z5_fb_g, np.expand_dims(zc_fb_g, 1), w_g, vf, dg_q75)
            tau_a = std_group_conformal_quantile(sc_fb, tags_fb_g, alpha)
            rx = eval_scores_full(y, srcs, sc_x, tau_a, alpha)
            rn = eval_scores_full(y, srcs, sc_n, tau_a, alpha)
            summary["part3_alpha_sweep_bigG"][ak][v] = {"xhs": rx, "nowm_ex40_tpr": rn["ex40_tpr"]}
            log(
                f"  {'':12s} {v:28s} | {rx['fpr']*100:4.1f}/{rx['tpr']*100:5.1f}% | "
                f"{rx['docci_fpr']*100:4.1f}/{rx['reddit_fpr']*100:4.1f} | {rx['ex40_tpr']*100:6.2f}% | {rn['ex40_tpr']*100:10.2f}%"
            )

    # --- PART 4: MODE B 20%-BUDGET ONLINE GRAY-ZONE CASCADE ON REAL XIAOHONGSHU ---
    log("\n### PART 4: MODE B — 20%-BUDGET ONLINE GRAY-ZONE CASCADE ON REAL XIAOHONGSHU (All 11 Stage-1 Hosts -> PE-bigG + PosTail_2ViewLSE)")
    s2_fb_raw, tags_g, _ = vfm_cached_fb[("1. PE-Core-bigG (Say Zero-Shot)", "PosTail_q75_2ViewLSE_Grp")]
    m2, s2_std = float(s2_fb_raw.mean()), max(float(s2_fb_raw.std()), 1e-6)
    s2_fb_n = (s2_fb_raw - m2) / s2_std
    tau2_n = std_group_conformal_quantile(s2_fb_n, tags_g, 0.05)
    s2_xhs_raw, s2_nowm_raw = vfm_cached_xhs[("1. PE-Core-bigG (Say Zero-Shot)", "PosTail_q75_2ViewLSE_Grp")]
    s2_xhs_n = (s2_xhs_raw - m2) / s2_std

    # 4A. Paired PE-L -> PE-bigG SaySee vs PosTail cascades (matching SaySee head-to-head Part 3)
    log("\n  [4A. Paired VFM Cascade: PE-Core-L -> PE-Core-bigG (SaySee vs PosTail_q75, Target B=20%, alpha=5%)]")
    log(f"    {'Cascade Config':32s} | {'Call':5s} | {'Frz F/T':11s} | {'DOCCI/Red':9s} | {'F1@50':6s} | {'PPV5':5s}")
    mp_l = models_all[("photo_grouped", "pe")][None]
    w_l = get_say_w("pe")
    see_l = make_see("pe", w_l)
    dl_q75 = compute_clean_fold_a_b_quantiles("pe", mp_l)["q75"]
    z5_fb_l, _, _ = load_fold_b_z("pe", mp_l)
    zc_fb_l = attach_z_center_for_fold_b("pe", mp_l, z5_fb_l)
    id_to_l = {str(sid): i for i, sid in enumerate(mp_l["cal_photo_ids"])}
    idx_l = [id_to_l[str(sid)] for sid in mp_g["cal_photo_ids"]]

    paired_casc = {}
    for cname, v, is_on in [
        ("SaySee-Static-M20", "SaySee_Grp", False),
        ("SaySee-OnlineB20", "SaySee_Grp", True),
        ("SaySee_2ViewLSE-OnlineB20", "SaySee_2ViewLSE_Grp", True),
        ("PosTail_q75-OnlineB20", "PosTail_q75_Grp", True),
        ("PosTail_q75_2ViewLSE-OnlineB20", "PosTail_q75_2ViewLSE_Grp", True),
    ]:
        s1_fb = score_vfm_variant(mp_l["calibrator"], see_l, z5_fb_l[idx_l], np.expand_dims(zc_fb_l[idx_l], 1), w_l, v, dl_q75)
        s2_fb_v = score_vfm_variant(mp_g["calibrator"], see_g, z5_fb_g, np.expand_dims(zc_fb_g, 1), w_g, v, dg_q75)
        ml, sl = float(s1_fb.mean()), max(float(s1_fb.std()), 1e-6)
        mg, sg = float(s2_fb_v.mean()), max(float(s2_fb_v.std()), 1e-6)
        s1n_fb, s2n_fb = (s1_fb - ml) / sl, (s2_fb_v - mg) / sg
        c1 = std_group_conformal_quantile(s1n_fb, tags_g, 0.05)
        w0 = float(np.quantile(np.abs(s1n_fb - c1), 0.20))
        tj = std_group_conformal_quantile(np.where(np.abs(s1n_fb - c1) <= w0, s2n_fb, s1n_fb), tags_g, 0.05)

        s1_x = (score_vfm_variant(mp_l["calibrator"], see_l, feats["pe_xhs"], feats["pe_xhs_5c"], w_l, v, dl_q75) - ml) / sl
        s2_x = (score_vfm_variant(mp_g["calibrator"], see_g, feats["pebigg_xhs"], feats["pebigg_xhs_5c"], w_g, v, dg_q75) - mg) / sg

        # Average over 50 stream permutations for rock-solid variance reporting + seed=2026 canonical
        calls_50, fprs_50, tprs_50, docci_50, red_50 = [], [], [], [], []
        for seed in range(2026, 2076):
            rng = np.random.default_rng(seed)
            perm = rng.permutation(len(y)); inv = np.argsort(perm)
            w_t = w0; cc_b = np.zeros(len(y), dtype=bool); sc_o = np.empty(len(y), dtype=np.float64)
            for pos, i in enumerate(perm):
                ct = abs(float(s1_x[i]) - c1) <= w_t
                cc_b[pos] = ct; sc_o[pos] = s2_x[i] if ct else s1_x[i]
                if is_on:
                    w_t = max(0.0, w_t + 0.25 * (0.20 - (1.0 if ct else 0.0)))
            sc_o = sc_o[inv]; cc_b = cc_b[inv]
            calls_50.append(float(np.mean(cc_b)))
            fprs_50.append(float(np.mean(sc_o[y == 0] > tj)))
            tprs_50.append(float(np.mean(sc_o[y == 1] > tj)))
            docci_50.append(float(np.mean(sc_o[srcs == "docci"] > tj)))
            red_50.append(float(np.mean(sc_o[srcs == "reddit"] > tj)))
        rec_c = {
            "call_mean50": float(np.mean(calls_50)), "call_std50": float(np.std(calls_50)),
            "fpr_mean50": float(np.mean(fprs_50)), "tpr_mean50": float(np.mean(tprs_50)), "tpr_std50": float(np.std(tprs_50)),
            "docci_fpr_mean50": float(np.mean(docci_50)), "reddit_fpr_mean50": float(np.mean(red_50)),
            "f1_50": f1_50(float(np.mean(tprs_50)), float(np.mean(fprs_50))),
            "ppv5": float(ppv_at_pi(float(np.mean(tprs_50)), float(np.mean(fprs_50)), 0.05)),
            "seed2026_call": calls_50[0], "seed2026_fpr": fprs_50[0], "seed2026_tpr": tprs_50[0],
        }
        paired_casc[cname] = rec_c
        log(
            f"    {cname:32s} | {rec_c['call_mean50']*100:4.1f}% | "
            f"{rec_c['fpr_mean50']*100:4.1f}/{rec_c['tpr_mean50']*100:5.1f}% | "
            f"{rec_c['docci_fpr_mean50']*100:4.1f}/{rec_c['reddit_fpr_mean50']*100:4.1f} | "
            f"{rec_c['f1_50']*100:5.1f}% | {rec_c['ppv5']*100:5.1f}%"
        )
    summary["part4_mode_b_cascades"]["paired_pel_to_pebigg"] = paired_casc

    # 4B. Modular Unpaired Mode B Cascade across ALL 11 Stage-1 Hosts -> PE-bigG + PosTail_2ViewLSE
    log("\n  [4B. Modular Unpaired Mode B OnlineB20 Cascade (50-seed mean) across ALL 11 Stage-1 Hosts -> PE-bigG]")
    log(f"    {'Stage-1 Host Detector':28s} | {'Alone F/T (DOCCI)':18s} | {'+OnlineB20 F/T (DOCCI)':22s} | {'dTPR':6s} | {'Call':5s}")
    modular_hosts = []
    for hname in [
        "2. PE-Core-L (Say Zero-Shot)",
        "3. SigLIP2-L (Say Zero-Shot)",
        "4. DINOv3-L (Sup. OpenFake)",
        "5. PE-Core-L (Sup. OpenFake)",
        "6. SigLIP2-L (Sup. OpenFake)",
    ]:
        v_use = "PosTail_q75_2ViewLSE_Grp" if "PE-Core-L (Say" in hname else "Raw_Grp"
        sfb, tfb, t_al = vfm_cached_fb[(hname, v_use)]
        sx, _ = vfm_cached_xhs[(hname, v_use)]
        modular_hosts.append((hname, sfb, tfb, t_al, sx))
    for dk, dname, _, _ in sota_specs:
        sfb, tfb, t_al = sota_fb_cache[dk]
        modular_hosts.append((dname, sfb, tfb, t_al, feats[f"{dk}_xhs"].astype(np.float64)))

    mod_out = {}
    for hname, sfb, tfb, t_al, sx in modular_hosts:
        m1, sd1 = float(sfb.mean()), max(float(sfb.std()), 1e-6)
        s1n_fb = (sfb - m1) / sd1
        c1 = std_group_conformal_quantile(s1n_fb, tfb, 0.05)
        w0 = float(np.quantile(np.abs(s1n_fb - c1), 0.20))
        s1n = (sx - m1) / sd1

        f_al = float(np.mean(sx[y == 0] > t_al))
        t_al_v = float(np.mean(sx[y == 1] > t_al))
        df_al = float(np.mean(sx[srcs == "docci"] > t_al))

        calls_50, fprs_50, tprs_50, docci_50 = [], [], [], []
        for seed in range(2026, 2076):
            rng = np.random.default_rng(seed)
            perm = rng.permutation(len(y)); inv = np.argsort(perm)
            w_t = w0; cc_b = np.zeros(len(y), dtype=bool); pr = np.zeros(len(y), dtype=bool)
            for pos, i in enumerate(perm):
                ct = abs(float(s1n[i]) - c1) <= w_t
                cc_b[pos] = ct
                pr[pos] = (s2_xhs_n[i] > tau2_n) if ct else (s1n[i] > c1)
                w_t = max(0.0, w_t + 0.25 * (0.20 - (1.0 if ct else 0.0)))
            pr = pr[inv]; cc_b = cc_b[inv]
            calls_50.append(float(np.mean(cc_b)))
            fprs_50.append(float(np.mean(pr[y == 0])))
            tprs_50.append(float(np.mean(pr[y == 1])))
            docci_50.append(float(np.mean(pr[srcs == "docci"])))
        rec_m = {
            "alone_fpr": f_al, "alone_tpr": t_al_v, "alone_docci_fpr": df_al,
            "plug_fpr": float(np.mean(fprs_50)), "plug_tpr": float(np.mean(tprs_50)),
            "plug_docci_fpr": float(np.mean(docci_50)),
            "dtpr": float(np.mean(tprs_50) - t_al_v),
            "call_mean50": float(np.mean(calls_50)),
        }
        mod_out[hname] = rec_m
        log(
            f"    {hname:28s} | {f_al*100:4.1f}/{t_al_v*100:5.1f}% ({df_al*100:4.1f}%) | "
            f"{rec_m['plug_fpr']*100:4.1f}/{rec_m['plug_tpr']*100:5.1f}% ({rec_m['plug_docci_fpr']*100:4.1f}%)   | "
            f"{rec_m['dtpr']*100:+5.1f} | {rec_m['call_mean50']*100:4.1f}%"
        )
    summary["part4_mode_b_cascades"]["modular_11hosts"] = mod_out

    # --- PART 5: STRICTLY PAIRED 199-PHOTO COMPARISON: PRE-PLATFORM vs WECHAT-199 vs XIAOHONGSHU-199 vs XHS-NoWM-199 ---
    log("\n### PART 5: STRICTLY PAIRED 199-PHOTO COMPARISON (Pre-Platform -> Real Mobile WeChat -> Real Xiaohongshu -> XHS-NoWM)")
    log(
        f"  {'Model & Method':34s} | {'Pre AUC/Ex40':12s} | {'WeChat AUC/Ex40':15s} | {'XHS AUC/Ex40':13s} | {'NoWM AUC/Ex40':13s} | {'Frz DOCCI (Pre/Wx/XHS)':22s}"
    )

    # Compute exact paired scores on the 199 matched photos
    def pair_row(label: str, s_pre: np.ndarray, s_wx: np.ndarray, s_xhs199: np.ndarray, s_nowm199: np.ndarray, tau: float):
        res_p = {}
        for k, sc in [("pre", s_pre), ("wx", s_wx), ("xhs", s_xhs199), ("nowm", s_nowm199)]:
            auc = float(roc_auc_score(y199, sc))
            _, et = exact_subset_avg_conformal(sc[y199 == 0], sc[y199 == 1], 40, 0.05)
            fpr = float(np.mean(sc[y199 == 0] > tau))
            tpr = float(np.mean(sc[y199 == 1] > tau))
            df = float(np.mean(sc[srcs199 == "docci"] > tau))
            rf = float(np.mean(sc[srcs199 == "reddit"] > tau))
            res_p[k] = {"auc": auc, "ex40_tpr": float(et), "fpr": fpr, "tpr": tpr, "docci_fpr": df, "reddit_fpr": rf}
        summary["part5_paired_pre_wx_xhs_nowm"][label] = res_p
        log(
            f"  {label:34s} | {res_p['pre']['auc']*100:5.1f}/{res_p['pre']['ex40_tpr']*100:5.1f}% | "
            f"{res_p['wx']['auc']*100:5.1f}/{res_p['wx']['ex40_tpr']*100:5.1f}%    | "
            f"{res_p['xhs']['auc']*100:5.1f}/{res_p['xhs']['ex40_tpr']*100:5.1f}%  | "
            f"{res_p['nowm']['auc']*100:5.1f}/{res_p['nowm']['ex40_tpr']*100:5.1f}%  | "
            f"{res_p['pre']['docci_fpr']*100:4.1f} / {res_p['wx']['docci_fpr']*100:4.1f} / {res_p['xhs']['docci_fpr']*100:4.1f}%"
        )

    # PE-Core-bigG variants
    for v_lbl, v_key in [
        ("PE-bigG Raw (Pool@5%)", "Raw_Pool"),
        ("PE-bigG SaySee (Grp@5%)", "SaySee_Grp"),
        ("PE-bigG PosTail_q75 (Grp@5%)", "PosTail_q75_Grp"),
        ("PE-bigG PosTail+2ViewLSE (Grp@5%)", "PosTail_q75_2ViewLSE_Grp"),
        ("PE-bigG PosTail+5cPatchLSE50", "PosTail_q75_5cPatchLSE50_Grp"),
    ]:
        tau_v = summary["part1_vfm_6hosts"]["1. PE-Core-bigG (Say Zero-Shot)"][v_key]["tau5"]
        s_pre = score_vfm_variant(mp_g["calibrator"], see_g, feats["pebigg_pre"][pair_xhs_idx], feats["pebigg_pre_5c"][pair_xhs_idx], w_g, v_key, dg_q75)
        s_wx = score_vfm_variant(mp_g["calibrator"], see_g, wx_all["pebigg_wx"], bg_r4["wx_post__z_orig_5crops"], w_g, v_key, dg_q75)
        s_x = score_vfm_variant(mp_g["calibrator"], see_g, feats["pebigg_xhs"][pair_xhs_idx], feats["pebigg_xhs_5c"][pair_xhs_idx], w_g, v_key, dg_q75)
        s_n = score_vfm_variant(mp_g["calibrator"], see_g, feats["pebigg_nowm"][pair_xhs_idx], feats["pebigg_nowm_5c"][pair_xhs_idx], w_g, v_key, dg_q75)
        pair_row(v_lbl, s_pre, s_wx, s_x, s_n, tau_v)

    # PE-Core-L PosTail+2ViewLSE
    tau_l = summary["part1_vfm_6hosts"]["2. PE-Core-L (Say Zero-Shot)"]["PosTail_q75_2ViewLSE_Grp"]["tau5"]
    pair_row(
        "PE-Core-L PosTail+2ViewLSE",
        score_vfm_variant(mp_l["calibrator"], see_l, wx_all["pe_pre"], pe_r4["wx_pre__z_orig_5crops"], w_l, "PosTail_q75_2ViewLSE_Grp", dl_q75),
        score_vfm_variant(mp_l["calibrator"], see_l, wx_all["pe_wx"], pe_r4["wx_post__z_orig_5crops"], w_l, "PosTail_q75_2ViewLSE_Grp", dl_q75),
        score_vfm_variant(mp_l["calibrator"], see_l, feats["pe_xhs"][pair_xhs_idx], feats["pe_xhs_5c"][pair_xhs_idx], w_l, "PosTail_q75_2ViewLSE_Grp", dl_q75),
        score_vfm_variant(mp_l["calibrator"], see_l, feats["pe_nowm"][pair_xhs_idx], feats["pe_nowm_5c"][pair_xhs_idx], w_l, "PosTail_q75_2ViewLSE_Grp", dl_q75),
        tau_l,
    )

    # SigLIP2-ZS, DINOv3-L, B-Free, DDA
    for hname, pfx, mp, w_u, fkey, wkey in [
        ("SigLIP2-L (Say ZS) Raw+Grp", "siglip2", loso_sig_say[None], w_sig_say, "siglip2", "siglip2"),
        ("DINOv3-L (Sup Probe) Raw+Grp", "dino", loso_dino_p[None], w_dino_p, "dino", "dino"),
        ("PE-Core-L (Sup Probe) Raw+Grp", "pe", loso_pe_p[None], w_pe_p, "pe", "pe"),
        ("SigLIP2-L (Sup Probe) Raw+Grp", "siglip2", loso_sig_p[None], w_sig_p, "siglip2", "siglip2"),
    ]:
        h_key = [k for k in summary["part1_vfm_6hosts"] if k.split(". ", 1)[1].startswith(hname.split(" Raw")[0].split(" (")[0]) and (("Sup" in hname) == ("Sup" in k))][0]
        tau_h = summary["part1_vfm_6hosts"][h_key]["Raw_Grp"]["tau5"]
        see_h = make_see(pfx, w_u)
        pair_row(
            hname,
            mp["calibrator"].score_all(l2_norm(wx_all[f"{wkey}_pre"].astype(np.float64)))["raw"],
            mp["calibrator"].score_all(l2_norm(wx_all[f"{wkey}_wx"].astype(np.float64)))["raw"],
            mp["calibrator"].score_all(l2_norm(feats[f"{fkey}_xhs"][pair_xhs_idx].astype(np.float64)))["raw"],
            mp["calibrator"].score_all(l2_norm(feats[f"{fkey}_nowm"][pair_xhs_idx].astype(np.float64)))["raw"],
            tau_h,
        )

    for dk, dname in [("bfree", "B-Free (CVPR'25) +Grp@5%"), ("dda", "DDA (NeurIPS'25) +Grp@5%")]:
        tau_s = sota_fb_cache[dk][2]
        pair_row(
            dname,
            wx_all[f"{dk}_pre"].astype(np.float64),
            wx_all[f"{dk}_wx"].astype(np.float64),
            feats[f"{dk}_xhs"][pair_xhs_idx].astype(np.float64),
            feats[f"{dk}_nowm"][pair_xhs_idx].astype(np.float64),
            tau_s,
        )
    for dk, dname in [
        ("drct_convb", "DRCT-ConvNeXt-B +Grp@5%"),
        ("drct_clip", "DRCT-CLIP-ViT-L +Grp@5%"),
        ("rine", "RINE (ECCV'24) +Grp@5%"),
        ("fatformer", "FatFormer (CVPR'24) +Grp@5%"),
    ]:
        tau_s = sota_fb_cache[dk][2]
        sd_wx = np.load(SCRATCH_DIR / f"sota_{dk}_scores_v1.npz", allow_pickle=True)
        pair_row(
            dname,
            feats[f"{dk}_pre"][pair_xhs_idx].astype(np.float64),
            sd_wx["wx_center"].astype(np.float64),
            feats[f"{dk}_xhs"][pair_xhs_idx].astype(np.float64),
            feats[f"{dk}_nowm"][pair_xhs_idx].astype(np.float64),
            tau_s,
        )

    # --- PART 6: CROP-WISE WATERMARK DIAGNOSTIC (Crop 0=Center, 1=TL, 2=TR, 3=BL, 4=BR Watermark Corner!) ---
    log("\n### PART 6: WATERMARK CORNER DIAGNOSTIC — MEAN SCORE SHIFT ON CROP 4 (BOTTOM-RIGHT WATERMARK) vs CORNERS 1-3")
    wm_diag = {}
    for lbl, sc5_x, sc5_n in [
        ("PE-Core-bigG (Say ZS)", np.einsum("ncd,d->nc", feats["pebigg_xhs_5c"].astype(np.float64), w_g), np.einsum("ncd,d->nc", feats["pebigg_nowm_5c"].astype(np.float64), w_g)),
        ("PE-Core-L (Say ZS)", np.einsum("ncd,d->nc", feats["pe_xhs_5c"].astype(np.float64), w_l), np.einsum("ncd,d->nc", feats["pe_nowm_5c"].astype(np.float64), w_l)),
        ("DINOv3-L (Sup Probe)", np.einsum("ncd,d->nc", feats["dino_xhs_5c"].astype(np.float64), w_dino_p), np.einsum("ncd,d->nc", feats["dino_nowm_5c"].astype(np.float64), w_dino_p)),
        ("DRCT-ConvNeXt-B", feats["drct_convb_xhs_5c"].astype(np.float64), feats["drct_convb_nowm_5c"].astype(np.float64)),
        ("DRCT-CLIP-ViT-L", feats["drct_clip_xhs_5c"].astype(np.float64), feats["drct_clip_nowm_5c"].astype(np.float64)),
        ("RINE", feats["rine_xhs_5c"].astype(np.float64), feats["rine_nowm_5c"].astype(np.float64)),
        ("FatFormer", feats["fatformer_xhs_5c"].astype(np.float64), feats["fatformer_nowm_5c"].astype(np.float64)),
    ]:
        # Compare Crop 4 (BR watermark) minus mean(Crops 1,2,3) separately on Real and Fake, and vs NoWM
        d_real_x = float(np.mean(sc5_x[y == 0, 4] - sc5_x[y == 0, 1:4].mean(axis=1)))
        d_fake_x = float(np.mean(sc5_x[y == 1, 4] - sc5_x[y == 1, 1:4].mean(axis=1)))
        d_real_n = float(np.mean(sc5_n[y == 0, 4] - sc5_n[y == 0, 1:4].mean(axis=1)))
        std_r = max(float(np.std(sc5_x[y == 0, 0])), 1e-6)
        wm_diag[lbl] = {
            "real_br_minus_other3_xhs": d_real_x,
            "fake_br_minus_other3_xhs": d_fake_x,
            "real_br_minus_other3_nowm": d_real_n,
            "real_br_shift_in_sigma": float((d_real_x - d_real_n) / std_r),
            "crop_aucs_xhs": [round(float(roc_auc_score(y, sc5_x[:, c])) * 100, 2) for c in range(5)],
        }
        log(
            f"  {lbl:24s} | Real BR-Other3: XHS={d_real_x:+.4f}, NoWM={d_real_n:+.4f} (net={((d_real_x-d_real_n)/std_r):+.2f} sigma) | "
            f"Crop AUCs (C,TL,TR,BL,BR)={wm_diag[lbl]['crop_aucs_xhs']}"
        )
    summary["part6_watermark_corner_diagnostic"] = wm_diag

    # --- PART 7: PREVALENCE SWEEP & NON-STATIONARY 4-PHASE BURST ON XIAOHONGSHU ---
    log("\n### PART 7: NON-STATIONARY 4-PHASE BURST (pi: 5%->50%->30%->5%, N=400 stream sampled from XHS-200) & PREVALENCE PPV")
    v = "PosTail_q75_2ViewLSE_Grp"
    s1_fb = score_vfm_variant(mp_l["calibrator"], see_l, z5_fb_l[idx_l], np.expand_dims(zc_fb_l[idx_l], 1), w_l, v, dl_q75)
    s2_fb_v = score_vfm_variant(mp_g["calibrator"], see_g, z5_fb_g, np.expand_dims(zc_fb_g, 1), w_g, v, dg_q75)
    ml, sl = float(s1_fb.mean()), max(float(s1_fb.std()), 1e-6)
    mg, sg = float(s2_fb_v.mean()), max(float(s2_fb_v.std()), 1e-6)
    s1n_fb, s2n_fb = (s1_fb - ml) / sl, (s2_fb_v - mg) / sg
    c1 = std_group_conformal_quantile(s1n_fb, tags_g, 0.05)
    w0 = float(np.quantile(np.abs(s1n_fb - c1), 0.20))
    tj = std_group_conformal_quantile(np.where(np.abs(s1n_fb - c1) <= w0, s2n_fb, s1n_fb), tags_g, 0.05)
    s1_x = (score_vfm_variant(mp_l["calibrator"], see_l, feats["pe_xhs"], feats["pe_xhs_5c"], w_l, v, dl_q75) - ml) / sl
    s2_x = (score_vfm_variant(mp_g["calibrator"], see_g, feats["pebigg_xhs"], feats["pebigg_xhs_5c"], w_g, v, dg_q75) - mg) / sg

    idx_r = np.where(y == 0)[0]
    idx_f = np.where(y == 1)[0]
    phases = [0.05, 0.50, 0.30, 0.05]
    rng = np.random.default_rng(2026)
    stream_idx = []
    for p_pi in phases:
        n_f = int(round(100 * p_pi))
        n_r = 100 - n_f
        ph = np.concatenate([rng.choice(idx_f, n_f, replace=True), rng.choice(idx_r, n_r, replace=True)])
        rng.shuffle(ph)
        stream_idx.append(ph)
    stream_idx = np.concatenate(stream_idx)
    y_str = y[stream_idx]
    for is_on, lbl in [(False, "Static-M20"), (True, "OnlineB20")]:
        w_t = w0
        cc_b = np.zeros(len(stream_idx), dtype=bool)
        sc_o = np.empty(len(stream_idx), dtype=np.float64)
        for pos, i in enumerate(stream_idx):
            ct = abs(float(s1_x[i]) - c1) <= w_t
            cc_b[pos] = ct; sc_o[pos] = s2_x[i] if ct else s1_x[i]
            if is_on:
                w_t = max(0.0, w_t + 0.25 * (0.20 - (1.0 if ct else 0.0)))
        ph_calls = [round(float(np.mean(cc_b[k * 100 : (k + 1) * 100])) * 100, 1) for k in range(4)]
        tot_call = float(np.mean(cc_b))
        fpr_s = float(np.mean(sc_o[y_str == 0] > tj))
        tpr_s = float(np.mean(sc_o[y_str == 1] > tj))
        summary["part7_prevalence_and_burst"][lbl] = {
            "total_call": tot_call, "phase_calls_pct": ph_calls, "fpr": fpr_s, "tpr": tpr_s
        }
        log(f"  {lbl:12s} | Total Call={tot_call*100:5.2f}% | Phase Calls={ph_calls} | F/T={fpr_s*100:4.1f}/{tpr_s*100:5.1f}%")

    report = "\n".join(line.rstrip() for line in lines) + "\n"
    (OUT_DIR / "xhs_12detectors_report.txt").write_bytes(report.encode("utf-8"))
    (OUT_DIR / "xhs_12detectors_summary.json").write_bytes(
        (json.dumps(summary, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    )
    log(f"\nCompleted Real Xiaohongshu 12-Detector Benchmark in {time.perf_counter()-t0:.1f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
