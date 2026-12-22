r"""
Real-World Social-Media Platform Propagation Audit (Real WeChat Mobile Compression, n=199 paired images):
Evaluates the EXACT same 199 matched images BEFORE upload (Pre-WeChat: matched 1024px long side, JPEG Q=98 4:4:4)
and AFTER genuine mobile WeChat compression (Post-WeChat: sent from phone album -> File Transfer Assistant with
"Original Image" unchecked; 100% re-encoded, 5.54x median size reduction, 86.6 KiB median).

Composition (100% zero overlap with DiffCal Fold-A/Fold-B):
  - 99 unseen authentic natural photographs: 50 DOCCI + 49 Reddit (native >= 1024 px)
  - 100 unseen 2026 frontier MLLM synthetic natural photographs (Texture subset, native >= 1024 px):
      25 FLUX.2, 25 Qwen Image 2.1, 25 GPT Image 2, 25 Nano Banana 2

Models evaluated on RTX 5060 GPU with 100% FROZEN Fold-A calibrators & single-view Fold-B thresholds (zero retuning):
  1. PE-Core-bigG-14-448 (Zero-Shot): Raw, SaySee-1F, SaySee-Grp, DiffCal, DiffCal-Grp
  2. PE-Core-L-14-336 (Zero-Shot): Raw, SaySee, DiffCal, DiffCal-Grp
  3. SigLIP2-L-384 (Zero-Shot, Fold-A R^2<0.55 auto-gated) & SigLIP2-L-384 (Linear Probe)
  4. DINOv3-L-Full (Linear Probe)
  5. Zero-Fake Fast-to-Flagship Cascade (PE-Core-L -> PE-Core-bigG, Casc~10% & Casc~20% vs 50-draw Random)
  6. External End-to-End SOTA Supervised Detectors: B-Free (CVPR'25) & DDA (NeurIPS'25)
     at BOTH official native threshold (t=0) and our single-view Fold-B Group-Conditional alpha=5% threshold.
"""

from __future__ import annotations
import gc
import json
import os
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
sys.path.insert(0, r"D:\research\vfm-risk-forensics\pydeps")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
sys.path.append(r"D:\source-event-study\venv\Lib\site-packages")

import numpy as np
import torch
import timm
import open_clip
from PIL import Image
from sklearn.metrics import roc_auc_score

from degradations import five_native_crops
from extract_features_fast import _l2_norm_np
from run_kill_tests import conformal_quantile, ppv_at_pi, eval_binary_at_tau as _eb, FEAT_DIR, RES_DIR
from run_full_benchmark import load_backbone_bundle
from eval_step1_continuous_cal import (
    fit_loso_calibrators,
    load_source_views,
    build_unit_see,
    group_conformal_quantile,
    tpr_at_exact_fpr,
)
from eval_step2_pebigg_and_mllm import load_pebigg_bundle
from eval_pebigg_cascade_and_boot import _build_pebigg_exact_split_ids
from audit_pebigg_reddit_mechanism import fit_35grid_variant
from eval_external_screenshots import load_pebigg_vision_only
from eval_sota_bfree_dda import (
    build_exact_fold_b_specs,
    load_bfree_model,
    load_dda_model,
    score_list_bfree,
    score_list_dda,
)

PRE_DIR = Path(r"D:\research\vfm-risk-forensics\export_real_platform_200\images")
WX_ROOT = Path(r"D:\research\vfm-risk-forensics\data\real_wechat_200")
WX_DIR = WX_ROOT / "images"
MANIFEST_P = WX_ROOT / "matched_manifest.json"
CACHE_P = FEAT_DIR / "real_wechat_200_all_models.npz"


def ft(y, s, tau):
    d = _eb(y, s, tau)
    return float(d["fpr"]), float(d["tpr"])


def inspect_jpeg_forensics(paths: list[Path]) -> dict:
    subs, q_luma0, sizes_kb = Counter(), [], []
    for p in paths:
        sizes_kb.append(p.stat().st_size / 1024.0)
        im = Image.open(p)
        if hasattr(im, "quantization") and im.quantization:
            q0 = im.quantization.get(0, None)
            if q0:
                q_luma0.append(int(q0[0]))
        # Detect chroma subsampling from JPEG SOF0 component sampling factors via Pillow JpegImageFile
        layers = getattr(im, "layer", None)
        if layers:
            # [(id, h, v, qtable), ...]
            hs = tuple((c[1], c[2]) for c in layers)
            subs[str(hs)] += 1
    return {
        "n": len(paths),
        "med_kb": round(float(np.median(sizes_kb)), 2),
        "min_kb": round(float(np.min(sizes_kb)), 2),
        "max_kb": round(float(np.max(sizes_kb)), 2),
        "qtable_dc_luma_counts": dict(Counter(q_luma0).most_common(6)),
        "chroma_sampling_counts": dict(subs.most_common(4)),
    }


@torch.no_grad()
def extract_5crop_paths(enc_fn, paths: list[Path], crop_size: int, mean, std, dtype, batch_imgs: int = 8) -> np.ndarray:
    mean_t = torch.tensor(mean, device="cuda", dtype=dtype).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device="cuda", dtype=dtype).view(1, 3, 1, 1)
    z_list = []
    for s in range(0, len(paths), batch_imgs):
        sub = paths[s : s + batch_imgs]
        arrs = []
        for p in sub:
            im = Image.open(p).convert("RGB")
            crops = five_native_crops(im, crop_size)
            arrs.append(np.stack([np.asarray(c, dtype=np.uint8) for c in crops], axis=0))
        arr = np.concatenate(arrs, axis=0)
        x = torch.from_numpy(arr).to("cuda", non_blocking=True).permute(0, 3, 1, 2).to(dtype).div_(255.0)
        x.sub_(mean_t).div_(std_t)
        with torch.amp.autocast("cuda", dtype=dtype):
            f = enc_fn(x).float()
        assert torch.isfinite(f).all(), "Non-finite embedding!"
        f = torch.nn.functional.normalize(f, dim=-1).cpu().numpy().reshape(len(sub), 5, -1)
        z_list.append(_l2_norm_np(f.mean(axis=1)))
    return np.vstack(z_list).astype(np.float32)


def extract_all_models(pre_paths: list[Path], wx_paths: list[Path]) -> dict[str, np.ndarray]:
    if CACHE_P.exists():
        print(f"[CACHE] Loading {CACHE_P}", flush=True)
        d = dict(np.load(CACHE_P, allow_pickle=True))
        return {k: d[k] for k in d}

    all_paths = pre_paths + wx_paths
    n = len(pre_paths)
    out = {}

    # 1. PE-Core-L-14-336 (FP16)
    t0 = time.perf_counter()
    print("\n[1/6] Extracting PE-Core-L-14-336 (398 imgs)...", flush=True)
    m, _, _ = open_clip.create_model_and_transforms("hf-hub:timm/PE-Core-L-14-336")
    m = m.to("cuda", dtype=torch.float16).eval()
    z = extract_5crop_paths(lambda x: m.encode_image(x, normalize=True), all_paths, 336, (0.5,)*3, (0.5,)*3, torch.float16, batch_imgs=8)
    out["pe_pre"], out["pe_wx"] = z[:n], z[n:]
    del m; gc.collect(); torch.cuda.empty_cache()
    print(f"  Done PE-Core-L in {time.perf_counter()-t0:.1f}s", flush=True)

    # 2. PE-Core-bigG-14-448 (vision-only FP16)
    t0 = time.perf_counter()
    print("[2/6] Extracting PE-Core-bigG-14-448 (398 imgs)...", flush=True)
    vis = load_pebigg_vision_only()
    z = extract_5crop_paths(lambda x: vis(x), all_paths, 448, (0.5,)*3, (0.5,)*3, torch.float16, batch_imgs=2)
    out["pebigg_pre"], out["pebigg_wx"] = z[:n], z[n:]
    del vis; gc.collect(); torch.cuda.empty_cache()
    print(f"  Done PE-Core-bigG in {time.perf_counter()-t0:.1f}s", flush=True)

    # 3. SigLIP2-L-384 (bf16)
    t0 = time.perf_counter()
    print("[3/6] Extracting SigLIP2-L-384 (398 imgs)...", flush=True)
    local_sig = Path(r"D:\research\cache\siglip2_l_384")
    sig_id = f"local-dir:{local_sig}" if (local_sig / "open_clip_model.safetensors").exists() else "hf-hub:timm/ViT-L-16-SigLIP2-384"
    m, _, _ = open_clip.create_model_and_transforms(sig_id)
    m = m.to("cuda", dtype=torch.bfloat16).eval()
    z = extract_5crop_paths(lambda x: m.encode_image(x, normalize=True), all_paths, 384, (0.5,)*3, (0.5,)*3, torch.bfloat16, batch_imgs=8)
    out["siglip2_pre"], out["siglip2_wx"] = z[:n], z[n:]
    del m; gc.collect(); torch.cuda.empty_cache()
    print(f"  Done SigLIP2-L in {time.perf_counter()-t0:.1f}s", flush=True)

    # 4. DINOv3-L-Full (bf16)
    t0 = time.perf_counter()
    print("[4/6] Extracting DINOv3-L-Full (398 imgs)...", flush=True)
    dino = timm.create_model("hf-hub:timm/vit_large_patch16_dinov3.lvd1689m", pretrained=True, num_classes=0)
    dino = dino.to("cuda", dtype=torch.bfloat16).eval()
    z = extract_5crop_paths(lambda x: dino(x), all_paths, 256, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), torch.bfloat16, batch_imgs=12)
    out["dino_pre"], out["dino_wx"] = z[:n], z[n:]
    del dino; gc.collect(); torch.cuda.empty_cache()
    print(f"  Done DINOv3-L in {time.perf_counter()-t0:.1f}s", flush=True)

    # 5 & 6. B-Free (CVPR'25) & DDA (NeurIPS'25)
    raw_items = [(p.read_bytes(), "clean", i) for i, p in enumerate(all_paths)]
    with ThreadPoolExecutor(max_workers=8) as ex:
        t0 = time.perf_counter()
        print("[5/6] Extracting B-Free CVPR'25 (398 imgs)...", flush=True)
        bf_m, bf_tf = load_bfree_model()
        sc_bf, ms_bf = score_list_bfree(bf_m, bf_tf, raw_items, ex)
        out["bfree_pre"], out["bfree_wx"] = sc_bf[:n], sc_bf[n:]
        del bf_m; gc.collect(); torch.cuda.empty_cache()
        print(f"  Done B-Free in {time.perf_counter()-t0:.1f}s ({ms_bf:.1f} ms/img)", flush=True)

        t0 = time.perf_counter()
        print("[6/6] Extracting DDA NeurIPS'25 (398 imgs)...", flush=True)
        dda_m, dda_tf = load_dda_model()
        sc_dda, ms_dda = score_list_dda(dda_m, dda_tf, raw_items, ex)
        out["dda_pre"], out["dda_wx"] = sc_dda[:n], sc_dda[n:]
        del dda_m; gc.collect(); torch.cuda.empty_cache()
        print(f"  Done DDA in {time.perf_counter()-t0:.1f}s ({ms_dda:.1f} ms/img)", flush=True)

    np.savez(CACHE_P, **out)
    print(f"Saved cached features/logits to {CACHE_P}", flush=True)
    return out


def eval_score_pair(y: np.ndarray, srcs: np.ndarray, s_pre: np.ndarray, s_wx: np.ndarray, tau5: float, tau1: float | None = None) -> dict:
    def one(s):
        auc = float(roc_auc_score(y, s))
        fpr5, tpr5 = ft(y, s, tau5)
        t5_ex = float(tpr_at_exact_fpr(y, s, 0.05))
        ppv5 = float(ppv_at_pi(tpr5, fpr5, 0.05))
        per_src = {}
        for src in sorted(set(srcs.tolist())):
            m = (srcs == src)
            if y[m][0] == 0:
                per_src[src] = {"n": int(m.sum()), "fpr5": float(np.mean(s[m] > tau5))}
            else:
                per_src[src] = {"n": int(m.sum()), "tpr5": float(np.mean(s[m] > tau5))}
        res = {"auc": auc, "fpr5": fpr5, "tpr5": tpr5, "t5_exact": t5_ex, "ppv5": ppv5, "per_src": per_src}
        if tau1 is not None:
            fpr1, tpr1 = ft(y, s, tau1)
            res["fpr1"] = fpr1
            res["tpr1"] = tpr1
        return res

    return {"pre": one(s_pre), "wx": one(s_wx)}


def main():
    records = json.loads(MANIFEST_P.read_text(encoding="utf-8"))
    pre_paths = [PRE_DIR / r["filename"] for r in records]
    wx_paths = [WX_DIR / r["wx_saved_filename"] for r in records]
    y = np.array([int(r["label"]) for r in records], dtype=np.int64)
    srcs = np.array([r["source"] for r in records])

    forensics_pre = inspect_jpeg_forensics(pre_paths)
    forensics_wx = inspect_jpeg_forensics(wx_paths)
    feats = extract_all_models(pre_paths, wx_paths)

    lines = []
    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    log("=" * 124)
    log("REAL-WORLD SOCIAL-MEDIA PROPAGATION AUDIT: REAL WECHAT MOBILE COMPRESSION (n=199 PAIRED: 99 REAL + 100 2026 MLLM FAKES)")
    log("=" * 124)
    log(f"Pre-WeChat  (Q=98 4:4:4): med={forensics_pre['med_kb']:.1f} KiB [{forensics_pre['min_kb']:.1f}..{forensics_pre['max_kb']:.1f}], chroma={forensics_pre['chroma_sampling_counts']}, Q_DC={forensics_pre['qtable_dc_luma_counts']}")
    log(f"Post-WeChat (Mobile Non-Orig): med={forensics_wx['med_kb']:.1f} KiB [{forensics_wx['min_kb']:.1f}..{forensics_wx['max_kb']:.1f}], chroma={forensics_wx['chroma_sampling_counts']}, Q_DC={forensics_wx['qtable_dc_luma_counts']}")

    summary = {
        "n_total": int(len(y)),
        "n_real": int(np.sum(y == 0)),
        "n_fake": int(np.sum(y == 1)),
        "source_counts": dict(Counter(srcs.tolist())),
        "forensics_pre": forensics_pre,
        "forensics_wx": forensics_wx,
        "models": {},
        "cascade": {},
    }

    # --- Load exact frozen Fold-A calibrators & Fold-B thresholds (excl=None; zero overlap with DOCCI/Reddit/MLLM) ---
    see_g, loso_g = load_pebigg_bundle()
    mp_g = loso_g[None]
    tags_g = mp_g["cal_src_tags"]

    exact_split = _build_pebigg_exact_split_ids()
    _, see_l, _, _, _ = load_backbone_bundle("pe", mode="say")
    loso_l = fit_loso_calibrators("pe", see_l, seed=2026)
    mp_l = loso_l[None]
    loso_l_casc = fit_loso_calibrators("pe", see_l, subset_ids_by_src=exact_split, seed=2026)

    _, see_sz, _, _, _ = load_backbone_bundle("siglip2", mode="say")
    loso_sz = fit_loso_calibrators("siglip2", see_sz, seed=2026)
    zg_sz = np.load(FEAT_DIR / "siglip2_proto_fmt.npz")["z_grid"].astype(np.float64)
    see_sz_u = build_unit_see("siglip2", see_sz)
    sv_sz = load_source_views("siglip2", with_ids=True)
    z_fa_sz = np.vstack([sv_sz[k]["clean"][: len(sv_sz[k]["clean"]) // 2] for k in sv_sz])
    fn_sz_gated = fit_35grid_variant(zg_sz, see_sz_u.w_unit, orth=True, z_sem_extra=z_fa_sz, orig_idx=see_sz_u.ref_idx)
    sc_sz_g_cal, _ = fn_sz_gated(loso_sz[None]["Z_cal"])

    _, see_sp, _, _, _ = load_backbone_bundle("siglip2", mode="openfake_clean")
    loso_sp = fit_loso_calibrators("siglip2", see_sp, seed=2026)

    _, see_d, _, _, _ = load_backbone_bundle("dino", mode="openfake_full")
    loso_d = fit_loso_calibrators("dino", see_d, seed=2026)

    # Load exact Fold-B scores for B-Free and DDA (exact parity with eval_sota_bfree_dda.py)
    sota_bf = dict(np.load(FEAT_DIR / "sota_bfree_scores.npz", allow_pickle=True))
    sota_dda = dict(np.load(FEAT_DIR / "sota_dda_scores.npz", allow_pickle=True))
    _, loso_plan_sota = build_exact_fold_b_specs()
    k_list_sota, tags_sota = loso_plan_sota[None]
    bf_km = {str(k): float(v) for k, v in zip(sota_bf["fold_b_unique_keys"], sota_bf["fold_b_unique_scores"])}
    dda_km = {str(k): float(v) for k, v in zip(sota_dda["fold_b_unique_keys"], sota_dda["fold_b_unique_scores"])}
    sc_bf_cal = np.array([bf_km[f"{a}|{b}|{c}"] for a, b, c in k_list_sota], dtype=np.float64)
    sc_dda_cal = np.array([dda_km[f"{a}|{b}|{c}"] for a, b, c in k_list_sota], dtype=np.float64)

    # Evaluate each method
    def add_entry(key: str, s_pre: np.ndarray, s_wx: np.ndarray, t5: float, t1: float | None = None):
        res = eval_score_pair(y, srcs, s_pre, s_wx, t5, t1)
        res["tau5"] = float(t5)
        if t1 is not None:
            res["tau1"] = float(t1)
        summary["models"][key] = res
        p, w = res["pre"], res["wx"]
        log(
            f"  {key:34s} | Pre: AUC={p['auc']*100:5.1f} F/T={p['fpr5']*100:4.1f}/{p['tpr5']*100:5.1f} T@5={p['t5_exact']*100:5.1f} PPV5={p['ppv5']*100:5.1f} "
            f"| WeChat: AUC={w['auc']*100:5.1f} F/T={w['fpr5']*100:4.1f}/{w['tpr5']*100:5.1f} T@5={w['t5_exact']*100:5.1f} PPV5={w['ppv5']*100:5.1f}"
        )

    log("\n--- 1. FLAGSHIP PE-Core-bigG-14-448 (Zero-Shot, 100% Frozen Fold-A/B) ---")
    zg_pre = feats["pebigg_pre"].astype(np.float64)
    zg_wx = feats["pebigg_wx"].astype(np.float64)
    sg_see_pre, sg_see_wx = mp_g["see_unit"].score_all(zg_pre), mp_g["see_unit"].score_all(zg_wx)
    sg_dc_pre, sg_dc_wx = mp_g["calibrator"].score_all(zg_pre)["diff_cal"], mp_g["calibrator"].score_all(zg_wx)["diff_cal"]
    add_entry("PE-bigG Raw (Pool@5%)", sg_see_pre["raw"], sg_see_wx["raw"], conformal_quantile(mp_g["sc_see_cal"]["raw"], 0.05), conformal_quantile(mp_g["sc_see_cal"]["raw"], 0.01))
    add_entry("PE-bigG SaySee-1F (Pool@5%)", sg_see_pre["see"], sg_see_wx["see"], conformal_quantile(mp_g["sc_see_cal"]["see"], 0.05), conformal_quantile(mp_g["sc_see_cal"]["see"], 0.01))
    add_entry("PE-bigG SaySee-Grp (Grp@5%)", sg_see_pre["see"], sg_see_wx["see"], group_conformal_quantile(mp_g["sc_see_cal"]["see"], tags_g, 0.05), group_conformal_quantile(mp_g["sc_see_cal"]["see"], tags_g, 0.01))
    add_entry("PE-bigG DiffCal (Pool@5%)", sg_dc_pre, sg_dc_wx, conformal_quantile(mp_g["sc_diff_cal"]["diff_cal"], 0.05), conformal_quantile(mp_g["sc_diff_cal"]["diff_cal"], 0.01))
    add_entry("PE-bigG DiffCal-Grp (Grp@5%)", sg_dc_pre, sg_dc_wx, group_conformal_quantile(mp_g["sc_diff_cal"]["diff_cal"], tags_g, 0.05), group_conformal_quantile(mp_g["sc_diff_cal"]["diff_cal"], tags_g, 0.01))

    log("\n--- 2. OTHER FROZEN VFMs (100% Frozen Fold-A/B DiffCal-Grp @ alpha=5%) ---")
    zl_pre, zl_wx = feats["pe_pre"].astype(np.float64), feats["pe_wx"].astype(np.float64)
    sl_see_pre, sl_see_wx = mp_l["see_unit"].score_all(zl_pre), mp_l["see_unit"].score_all(zl_wx)
    sl_dc_pre, sl_dc_wx = mp_l["calibrator"].score_all(zl_pre)["diff_cal"], mp_l["calibrator"].score_all(zl_wx)["diff_cal"]
    add_entry("PE-Core-L Raw (Pool@5%)", sl_see_pre["raw"], sl_see_wx["raw"], conformal_quantile(mp_l["sc_see_cal"]["raw"], 0.05))
    add_entry("PE-Core-L SaySee-Grp (Grp@5%)", sl_see_pre["see"], sl_see_wx["see"], group_conformal_quantile(mp_l["sc_see_cal"]["see"], mp_l["cal_src_tags"], 0.05))
    add_entry("PE-Core-L DiffCal-Grp (Grp@5%)", sl_dc_pre, sl_dc_wx, group_conformal_quantile(mp_l["sc_diff_cal"]["diff_cal"], mp_l["cal_src_tags"], 0.05))

    zs_pre, zs_wx = feats["siglip2_pre"].astype(np.float64), feats["siglip2_wx"].astype(np.float64)
    ssz_pre, _ = fn_sz_gated(zs_pre); ssz_wx, _ = fn_sz_gated(zs_wx)
    add_entry("SigLIP2-ZS R2-Gated DiffCal-Grp", ssz_pre, ssz_wx, group_conformal_quantile(sc_sz_g_cal, loso_sz[None]["cal_src_tags"], 0.05))
    ssp_pre = loso_sp[None]["calibrator"].score_all(zs_pre)["diff_cal"]
    ssp_wx = loso_sp[None]["calibrator"].score_all(zs_wx)["diff_cal"]
    add_entry("SigLIP2-Probe DiffCal-Grp", ssp_pre, ssp_wx, group_conformal_quantile(loso_sp[None]["sc_diff_cal"]["diff_cal"], loso_sp[None]["cal_src_tags"], 0.05))

    zd_pre, zd_wx = feats["dino_pre"].astype(np.float64), feats["dino_wx"].astype(np.float64)
    sd_pre = loso_d[None]["calibrator"].score_all(zd_pre)["diff_cal"]
    sd_wx = loso_d[None]["calibrator"].score_all(zd_wx)["diff_cal"]
    add_entry("DINOv3-L-Probe DiffCal-Grp", sd_pre, sd_wx, group_conformal_quantile(loso_d[None]["sc_diff_cal"]["diff_cal"], loso_d[None]["cal_src_tags"], 0.05))

    log("\n--- 3. END-TO-END SUPERVISED SOTA BASELINES (B-Free CVPR'25 & DDA NeurIPS'25) ---")
    # Exact Fold-B Group-Conditional alpha=5% thresholds from sota_bfree_dda_summary.json / cached Fold-B
    tau_bf_grp = float(group_conformal_quantile(sc_bf_cal, tags_sota, 0.05))
    tau_dda_grp = float(group_conformal_quantile(sc_dda_cal, tags_sota, 0.05))
    tau_bf_pool = float(conformal_quantile(sc_bf_cal, 0.05))
    tau_dda_pool = float(conformal_quantile(sc_dda_cal, 0.05))
    add_entry("B-Free (CVPR'25) Native t=0", feats["bfree_pre"].astype(np.float64), feats["bfree_wx"].astype(np.float64), 0.0)
    add_entry("B-Free (CVPR'25) + Fold-B Pool@5%", feats["bfree_pre"].astype(np.float64), feats["bfree_wx"].astype(np.float64), tau_bf_pool)
    add_entry("B-Free (CVPR'25) + Fold-B Grp@5%", feats["bfree_pre"].astype(np.float64), feats["bfree_wx"].astype(np.float64), tau_bf_grp)
    add_entry("DDA (NeurIPS'25) Native t=0", feats["dda_pre"].astype(np.float64), feats["dda_wx"].astype(np.float64), 0.0)
    add_entry("DDA (NeurIPS'25) + Fold-B Pool@5%", feats["dda_pre"].astype(np.float64), feats["dda_wx"].astype(np.float64), tau_dda_pool)
    add_entry("DDA (NeurIPS'25) + Fold-B Grp@5%", feats["dda_pre"].astype(np.float64), feats["dda_wx"].astype(np.float64), tau_dda_grp)

    log("\n--- 4. ZERO-FAKE FAST-TO-FLAGSHIP CASCADE (PE-Core-L 101.8ms -> PE-Core-bigG 1,001.4ms) ON REAL WECHAT ---")
    def casc_fn(z1, z2, lo, hi):
        return np.where(z1 > hi, 100.0 + z1, np.where(z1 < lo, -100.0 + z1, z2))

    sl_cal_c = loso_l_casc[None]["sc_diff_cal"]["diff_cal"]
    sg_cal_c = loso_g[None]["sc_diff_cal"]["diff_cal"]
    tags_c = loso_g[None]["cal_src_tags"]
    sl_wx_c = loso_l_casc[None]["calibrator"].score_all(zl_wx)["diff_cal"]
    sl_pre_c = loso_l_casc[None]["calibrator"].score_all(zl_pre)["diff_cal"]

    for cond_name, z1_ev, z2_ev in [("Pre-WeChat", sl_pre_c, sg_dc_pre), ("Post-WeChat", sl_wx_c, sg_dc_wx)]:
        c_out = {}
        for tag_c, lo, hi in [("Casc~10%", 1.25, 2.40), ("Casc~20%", 0.85, 2.55)]:
            t_c = group_conformal_quantile(casc_fn(sl_cal_c, sg_cal_c, lo, hi), tags_c, 0.05)
            sc_c = casc_fn(z1_ev, z2_ev, lo, hi)
            fpr_c, tpr_c = ft(y, sc_c, t_c)
            call_rate = float(np.mean((z1_ev >= lo) & (z1_ev <= hi)))
            ms = 101.83 + call_rate * 1001.4
            # Exact-budget 50-draw random escalation baseline using same joint conformal quantile structure
            rng = np.random.default_rng(2026)
            rtprs, rfprs = [], []
            for _ in range(50):
                # Random escalation at exact matched Fold-B call rate p_cal & test call_rate
                p_cal = float(np.mean((sl_cal_c >= lo) & (sl_cal_c <= hi)))
                m_cal = rng.random(len(sl_cal_c)) < p_cal
                m_te = rng.random(len(z1_ev)) < call_rate
                sc_cal_r = np.where(m_cal, sg_cal_c, sl_cal_c)
                tr = group_conformal_quantile(sc_cal_r, tags_c, 0.05)
                sc_te_r = np.where(m_te, z2_ev, z1_ev)
                rf, rt = ft(y, sc_te_r, tr)
                rfprs.append(rf); rtprs.append(rt)
            c_out[tag_c] = {
                "fpr5": fpr_c, "tpr5": tpr_c, "ppv5": float(ppv_at_pi(tpr_c, fpr_c, 0.05)),
                "call_rate": call_rate, "ms": ms, "speedup": 1001.4 / ms,
                "rand_fpr5": float(np.mean(rfprs)), "rand_tpr5": float(np.mean(rtprs)),
                "gain_over_rand_pp": (tpr_c - float(np.mean(rtprs))) * 100.0,
            }
            log(
                f"  {cond_name:11s} {tag_c:9s} | F/T={fpr_c*100:4.1f}/{tpr_c*100:5.1f} | Call={call_rate*100:4.1f}% ({ms:5.1f}ms, {1001.4/ms:.1f}x) "
                f"| Rand F/T={np.mean(rfprs)*100:4.1f}/{np.mean(rtprs)*100:5.1f} | Gain vs Rand={(tpr_c-np.mean(rtprs))*100:+5.1f} pp"
            )
        summary["cascade"][cond_name] = c_out

    log("\n--- 5. PER-SOURCE & PER-2026-MLLM BREAKDOWN ON POST-WECHAT (PE-bigG DiffCal-Grp vs DDA Grp vs B-Free Grp) ---")
    for mkey in ["PE-bigG DiffCal-Grp (Grp@5%)", "PE-Core-L DiffCal-Grp (Grp@5%)", "DDA (NeurIPS'25) + Fold-B Grp@5%", "B-Free (CVPR'25) + Fold-B Grp@5%"]:
        ps = summary["models"][mkey]["wx"]["per_src"]
        parts = []
        for sname in ["docci", "reddit", "FLUX.2/Texture Images", "Qwen Image 2.1/Texture Images", "GPT Image 2/Texture Images", "Nano Banana 2/Texture Images"]:
            d = ps[sname]
            short = sname.split("/")[0]
            if "fpr5" in d:
                parts.append(f"{short} F={d['fpr5']*100:4.1f}%")
            else:
                parts.append(f"{short} T={d['tpr5']*100:4.1f}%")
        log(f"  {mkey:34s} | " + " | ".join(parts))

    (RES_DIR / "real_wechat_platform_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (RES_DIR / "real_wechat_platform_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"\nSaved JSON -> {RES_DIR / 'real_wechat_platform_audit.json'}")
    log(f"Saved Report -> {RES_DIR / 'real_wechat_platform_report.txt'}")


if __name__ == "__main__":
    main()
