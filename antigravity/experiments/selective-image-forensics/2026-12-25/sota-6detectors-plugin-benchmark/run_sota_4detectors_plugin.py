"""
6-SOTA Published End-to-End Forensic Detectors Plugin Benchmark (2024-2025)
(`antigravity/experiments/selective-image-forensics/2026-12-25/sota-6detectors-plugin-benchmark`)

Extracts & caches exact pixel-for-pixel scores on RTX 5060 GPU for FOUR additional advanced
published 2024 SOTA detectors (matching `eval_sota_bfree_dda.py` 100% identically):
  1. DRCT-ConvNeXt-B (ICML'24, ConvNeXt-Base reconstruction-contrastive)
  2. DRCT-CLIP-ViT-L (ICML'24, CLIP ViT-L/14 reconstruction-contrastive, GenImage SDv1.4)
  3. RINE            (ECCV'24, Multi-layer CLIP intermediate forensics)
  4. FatFormer       (CVPR'24, Frequency-Aware Forgery Transformer)
and combines them with our already-cached 2025 SOTAs:
  5. B-Free          (CVPR'25, DINOv2-reg4 5-crop)
  6. DDA             (NeurIPS'25, DINOv2-ViT-L LoRA)

Evaluates Before Plugin vs After Plugin across ALL 11 binary suites + 4 counterfactuals
+ Real Mobile WeChat 199 (100% photo-disjoint Fold-B, exact standard k-th Split Conformal alpha=5%):
  - Native official threshold (logit > 0)
  - Mode A Risk Control (+ Grp-CP@5%) + Inference-Time 5-Crop Patch_LSE50 on Real WeChat 199
  - Mode B Selective Gray-Zone Cascade Plugin (`SOTA -> PE-bigG + PosTail_2ViewLSE`, OnlineB20 20% budget!)
"""

from __future__ import annotations

import ast
import gc
import json
import os
import pickle
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

VFM_ROOT = Path(r"D:\research\vfm-risk-forensics")
REV_DIR = VFM_ROOT / "revisions" / "2026-12-22"
sys.path.insert(0, str(VFM_ROOT / "pydeps"))
sys.path.insert(0, str(VFM_ROOT / "src"))
sys.path.insert(0, str(REV_DIR / "src"))
sys.path.append(r"D:\source-event-study\venv\Lib\site-packages")

R7_DIR = Path(__file__).resolve().parent.parent / "full-benchmark-and-2026-baselines"
sys.path.insert(0, str(R7_DIR))

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torchvision import transforms

from eval_sota_bfree_dda import build_exact_fold_b_specs, transform_pil_exact
from extract_features_fast import _load_parquet_meta_and_bytes
from run_full_11suite_2026_benchmark import (
    ALL_11,
    CF_4,
    FEAT_DIR,
    SCRATCH_DIR,
    SUITE_EXCLUDE,
    attach_z_center_for_fold_b,
    compute_clean_fold_a_b_quantiles,
    exact_subset_avg_conformal,
    load_fold_b_z,
    load_suite_clean,
    pauc_1to5,
    score_method_from_z,
    std_conformal_quantile,
    std_group_conformal_quantile,
)
from run_kill_tests import SeeCalibrator

OUT_DIR = Path(__file__).resolve().parent
R_HARN = Path(r"E:\ai科研帮\.botharness\fm-r2ba-reuse")
B_HARN = Path(r"E:\ai科研帮\.botharness\blackbox-detectors")
CLIP_CKPT = R_HARN / "weights" / "ViT-L-14.pt"

SUITES_SPEC = [
    ("wildfake_clean", "wildfake", "clean"),
    ("wildfake_chain", "wildfake", "chain100"),
    ("ai_vs_real", "ai_vs_real", "clean"),
    ("openfake_core", "openfake_core", "clean"),
    ("openfake_reddit", "openfake_reddit", "clean"),
    ("mllmgenset_clean", "mllmgenset", "clean"),
    ("mllmgenset_chain", "mllmgenset", "chain100"),
    ("openfake_reddit_cap1024", "openfake_reddit", "cap1024"),
    ("mllml_clean", "mllmgenset_large", "clean"),
    ("mllml_matched768", "mllmgenset_large", "matched768"),
    ("mllml_chain", "mllmgenset_large", "chain99"),
    ("cf_orig", "cf_reals", "clean"),
    ("cf_rescale_bicubic", "cf_reals", "rescale"),
    ("cf_triple_repost", "cf_reals", "triple"),
    ("cf_webp50", "cf_reals", "webp50"),
]


def pad_if_needed(im: Image.Image, size: int = 224) -> Image.Image:
    w, h = im.size
    if w >= size and h >= size:
        return im
    nw, nh = max(w, size), max(h, size)
    canvas = Image.new("RGB", (nw, nh), (0, 0, 0))
    canvas.paste(im, ((nw - w) // 2, (nh - h) // 2))
    return canvas


def get_5crops_pil(im: Image.Image, size: int = 224) -> list[Image.Image]:
    im = pad_if_needed(im, size)
    w, h = im.size
    cx, cy = (w - size) // 2, (h - size) // 2
    return [
        im.crop((cx, cy, cx + size, cy + size)),          # center
        im.crop((0, 0, size, size)),                      # top-left
        im.crop((w - size, 0, w, size)),                  # top-right
        im.crop((0, h - size, size, h)),                  # bottom-left
        im.crop((w - size, h - size, w, h)),              # bottom-right
    ]


def load_detector(det_key: str):
    norm_in = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    norm_clip = transforms.Normalize([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711])

    if det_key == "drct_convb":
        import timm
        src = B_HARN / "drct-official/network/models.py"
        sel = {"ContrastiveModels", "get_convnext", "get_models"}
        defn = ast.parse(src.read_text(encoding="utf-8"))
        ns = dict(torch=torch, nn=torch.nn, timm=timm)
        exec(compile(ast.Module(body=[n for n in defn.body if getattr(n, "name", "") in sel], type_ignores=[]), str(src), "exec"), ns)
        model = ns["get_models"](model_name="convnext_base_in22k", pretrained=False, num_classes=2, embedding_size=1024)
        st = torch.load(B_HARN / "weights/drct-sdv14/14_acc0.9996.pth", map_location="cpu", weights_only=True)
        model.load_state_dict(st, strict=True)
        del st
        tf_center = transforms.Compose([transforms.CenterCrop(224), transforms.ToTensor(), norm_in])
        tf_tensor = transforms.Compose([transforms.ToTensor(), norm_in])
        return model.eval().requires_grad_(False).cuda(), tf_center, tf_tensor, "two_class"

    if det_key == "drct_clip":
        import timm
        if str(R_HARN / "third_party/openai-clip") not in sys.path:
            sys.path.insert(0, str(R_HARN / "third_party/openai-clip"))
        import clip as oclip
        orig_load = oclip.load
        oclip.load = lambda _n, device="cpu", **kw: orig_load(str(CLIP_CKPT), device=device, **kw)
        src = B_HARN / "drct-official/network/models.py"
        sel = {"CLIPModelV2", "ContrastiveModels", "get_clip_visual_model", "get_models"}
        defn = ast.parse(src.read_text(encoding="utf-8"))
        ns = dict(torch=torch, nn=torch.nn, timm=timm, clip=oclip)
        exec(compile(ast.Module(body=[n for n in defn.body if getattr(n, "name", "") in sel], type_ignores=[]), str(src), "exec"), ns)
        model = ns["get_models"](model_name="clip-ViT-L-14", pretrained=False, num_classes=2, embedding_size=1024)
        oclip.load = orig_load
        st = torch.load(B_HARN / "weights/drct-genimage-sdv14/2_acc0.9558.pth", map_location="cpu", weights_only=True)
        model.load_state_dict(st, strict=True)
        del st
        tf_center = transforms.Compose([transforms.CenterCrop(224), transforms.ToTensor(), norm_in])
        tf_tensor = transforms.Compose([transforms.ToTensor(), norm_in])
        return model.eval().requires_grad_(False).cuda(), tf_center, tf_tensor, "two_class"

    if det_key == "rine":
        for p in [str(R_HARN / "third_party/openai-clip"), str(R_HARN / "third_party/rine")]:
            if p not in sys.path:
                sys.path.insert(0, p)
        import clip as oclip
        orig_load = oclip.load
        oclip.load = lambda _n, device="cpu", **kw: orig_load(str(CLIP_CKPT), device=device, **kw)
        from src.models import Model as RineModel
        prev = Path.cwd()
        os.chdir(R_HARN / "third_party/rine")
        try:
            model = RineModel(backbone=("ViT-L/14", 1024), nproj=2, proj_dim=1024, device="cpu")
            st = torch.load(R_HARN / "third_party/rine/ckpt/model_4class_trainable.pth", map_location="cpu", weights_only=True)
            inc = model.load_state_dict(st, strict=False)
            assert not inc.unexpected_keys and not [k for k in inc.missing_keys if not k.startswith("clip.")]
            del st
        finally:
            os.chdir(prev)
            oclip.load = orig_load
        tf_center = transforms.Compose([transforms.CenterCrop(224), transforms.ToTensor(), norm_clip])
        tf_tensor = transforms.Compose([transforms.ToTensor(), norm_clip])
        return model.eval().requires_grad_(False).cuda(), tf_center, tf_tensor, "rine_tuple"

    if det_key == "fatformer":
        for k in list(sys.modules.keys()):
            if k == "models" or k.startswith("models."):
                del sys.modules[k]
        fp = str(R_HARN.parent / "fm-r2ba-audit/FatFormer")
        if fp not in sys.path:
            sys.path.insert(0, fp)
        from main import get_args_parser
        from models import build_model
        from models.clip import clip as fclip
        orig_f = fclip.load
        fclip.load = lambda _n, **kw: orig_f(str(CLIP_CKPT), **kw)
        model = build_model(get_args_parser().parse_args([
            "--test_selected_subsets", "pilot", "--num_vit_adapter", "3", "--num_context_embedding", "8"
        ]))
        fclip.load = orig_f
        cp = torch.load(R_HARN / "weights/fatformer_4class_ckpt.pth.part", map_location="cpu", weights_only=True)
        model.load_state_dict(cp["model"], strict=True)
        del cp
        tf_center = transforms.Compose([transforms.CenterCrop(224), transforms.ToTensor(), norm_clip])
        tf_tensor = transforms.Compose([transforms.ToTensor(), norm_clip])
        return model.eval().requires_grad_(False).cuda(), tf_center, tf_tensor, "two_class"

    raise ValueError(det_key)


@torch.inference_mode()
def forward_logits(model, x: torch.Tensor, out_kind: str) -> np.ndarray:
    with torch.amp.autocast("cuda", dtype=torch.float16):
        out = model(x)
    if out_kind == "rine_tuple":
        logits = out[0].float().reshape(-1)
    elif out_kind == "two_class":
        logits = (out[:, 1] - out[:, 0]).float()
    else:
        logits = out.float().reshape(-1)
    return logits.cpu().numpy()


@torch.inference_mode()
def score_items_gpu(model, tf_center, out_kind: str, items: list[tuple[bytes, str, int]], executor, batch_size: int = 64):
    def prep(arg):
        raw, mode, idx = arg
        im = transform_pil_exact(raw, mode, idx)
        im = pad_if_needed(im, 224)
        return tf_center(im)

    t0 = time.perf_counter()
    scores = np.empty(len(items), dtype=np.float32)
    chunk = 512
    for s in range(0, len(items), chunk):
        e = min(len(items), s + chunk)
        tens = list(executor.map(prep, items[s:e]))
        for b0 in range(0, len(tens), batch_size):
            b1 = min(len(tens), b0 + batch_size)
            xb = torch.stack(tens[b0:b1], dim=0).cuda(non_blocking=True)
            scores[s + b0 : s + b1] = forward_logits(model, xb, out_kind)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(items))
    assert np.isfinite(scores).all(), "Non-finite score!"
    return scores, ms


@torch.inference_mode()
def score_wechat_5crop_gpu(model, tf_tensor, out_kind: str, wx_paths: list[Path], batch_size: int = 64):
    all_crops = []
    for p in wx_paths:
        with Image.open(p) as im:
            crops = get_5crops_pil(im.convert("RGB"), 224)
            all_crops.extend([tf_tensor(c) for c in crops])
    out = np.empty(len(all_crops), dtype=np.float32)
    for b0 in range(0, len(all_crops), batch_size):
        b1 = min(len(all_crops), b0 + batch_size)
        xb = torch.stack(all_crops[b0:b1], dim=0).cuda(non_blocking=True)
        out[b0:b1] = forward_logits(model, xb, out_kind)
    torch.cuda.synchronize()
    return out.reshape(len(wx_paths), 5)


def extract_or_load_detector(det_key: str, unique_fb_jobs, fb_keys, wx_paths, executor) -> dict:
    cache_p = SCRATCH_DIR / f"sota_{det_key}_scores_v1.npz"
    if cache_p.exists():
        print(f"[CACHE] Loading {det_key} from {cache_p}", flush=True)
        return dict(np.load(cache_p, allow_pickle=True))

    print(f"\n=== Extracting {det_key.upper()} on RTX 5060 GPU ===", flush=True)
    t_load = time.perf_counter()
    model, tf_center, tf_tensor, out_kind = load_detector(det_key)
    print(f"  Loaded {det_key} in {time.perf_counter()-t_load:.1f}s", flush=True)

    bs = 64 if det_key != "fatformer" else 32
    save_dict = {}

    fb_items = [unique_fb_jobs[k] for k in fb_keys]
    s_fb, ms_fb = score_items_gpu(model, tf_center, out_kind, fb_items, executor, batch_size=bs)
    save_dict["fold_b_unique_scores"] = s_fb
    save_dict["fold_b_unique_keys"] = np.array([f"{a}|{b}|{c}" for a, b, c in fb_keys])
    print(f"  [DONE] fold_b_unique n={len(fb_items)} ({ms_fb:.2f} ms/img)", flush=True)

    lat_list = []
    for sname, ds_name, mode in SUITES_SPEC:
        _, labels, _, raws = _load_parquet_meta_and_bytes(ds_name)
        if sname == "ai_vs_real":
            labels = (1 - labels).astype(np.int8)
        items = [(raws[i], mode, i) for i in range(len(raws))]
        sc, ms = score_items_gpu(model, tf_center, out_kind, items, executor, batch_size=bs)
        save_dict[f"score_{sname}"] = sc
        save_dict[f"label_{sname}"] = labels
        lat_list.append(ms)
        print(f"  [DONE] {sname:25s} n={len(items):4d} ({ms:5.2f} ms/img)", flush=True)

    # Real WeChat 199 (5-crop -> crop 0 is exact CenterCrop, plus all 5 crops for Patch_LSE50!)
    wx_5c = score_wechat_5crop_gpu(model, tf_tensor, out_kind, wx_paths, batch_size=bs)
    save_dict["wx_center"] = wx_5c[:, 0]
    save_dict["wx_5crops"] = wx_5c
    save_dict["mean_ms_per_img"] = np.array([float(np.mean(lat_list))], dtype=np.float32)

    np.savez(cache_p, **save_dict)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return save_dict


def f1_50(tpr: float, fpr: float) -> float:
    d = 2.0 * tpr + fpr + (1.0 - tpr)
    return float((2.0 * tpr) / d) if d > 1e-12 else 0.0


def lse5_scaled(c5: np.ndarray, tau_scale: float = 1.0) -> np.ndarray:
    # Scale-invariant beta = 2.0 / std(c5) so LSE works across arbitrary detector logit scales!
    beta = 2.0 / max(float(np.std(c5)), 1e-4)
    m = c5.max(axis=1, keepdims=True)
    return m[:, 0] + np.log(np.mean(np.exp(beta * (c5 - m)), axis=1)) / beta


def main():
    t0 = time.perf_counter()
    unique_fb_jobs, loso_plan = build_exact_fold_b_specs()
    fb_keys = list(unique_fb_jobs.keys())

    wx_man = json.loads((VFM_ROOT / "data/real_wechat_200/matched_manifest.json").read_text(encoding="utf-8"))
    wx_y = np.array([int(r["label"]) for r in wx_man], dtype=np.int64)
    wx_srcs = np.array([str(r["source"]) for r in wx_man])
    wx_paths = [VFM_ROOT / "data/real_wechat_200/images" / r["filename"] for r in wx_man]
    wx_all = dict(np.load(FEAT_DIR / "real_wechat_200_all_models.npz", allow_pickle=True))
    bg_r4 = dict(np.load(SCRATCH_DIR / "pe_bigg_active_probes_v1.npz", allow_pickle=True))

    det_data = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for dk in ["drct_convb", "drct_clip", "rine", "fatformer"]:
            det_data[dk] = extract_or_load_detector(dk, unique_fb_jobs, fb_keys, wx_paths, ex)

    # Also load B-Free & DDA for unified 6-SOTA comparison
    det_data["bfree"] = dict(np.load(FEAT_DIR / "sota_bfree_scores.npz", allow_pickle=True))
    det_data["bfree"]["wx_center"] = wx_all["bfree_wx"].astype(np.float64)
    det_data["dda"] = dict(np.load(FEAT_DIR / "sota_dda_scores.npz", allow_pickle=True))
    det_data["dda"]["wx_center"] = wx_all["dda_wx"].astype(np.float64)

    # Load Stage-2 PE-Core-bigG + PosTail_q75_2ViewLSE_Grp for Mode B 20%-budget cascade plugin
    with (REV_DIR / "private" / "models.pkl").open("rb") as f:
        models_all = pickle.load(f)
    loso_g = models_all[("photo_grouped", "pebigg")]
    w_g = np.load(FEAT_DIR / "pebigg_say_directions.npz")["w_say"].astype(np.float64)
    w_g /= np.linalg.norm(w_g)
    d_proto_g = np.load(FEAT_DIR / "pebigg_proto_fmt.npz")
    see_g = SeeCalibrator(d_proto_g["z_grid"].astype(np.float64), list(d_proto_g["cond_names"]), w_g)
    deltas_g = {ex: compute_clean_fold_a_b_quantiles("pebigg", mp) for ex, mp in loso_g.items()}

    s2_fb = {}
    for ex, mp in loso_g.items():
        z5g, _, tagsg = load_fold_b_z("pebigg", mp)
        zcg = attach_z_center_for_fold_b("pebigg", mp, z5g)
        s2_raw = score_method_from_z(mp["calibrator"], see_g, z5g, zcg, w_g, "PosTail_q75_2ViewLSE_Grp", deltas_g[ex])
        mg, sg = float(s2_raw.mean()), max(float(s2_raw.std()), 1e-6)
        s2_n = (s2_raw - mg) / sg
        s2_fb[ex] = {"m": mg, "s": sg, "tau2_n": std_group_conformal_quantile(s2_n, tagsg, 0.05)}

    s2_cf = {}
    for cf in CF_4:
        dg = load_suite_clean("pebigg", cf)
        s2_cf[cf] = score_method_from_z(loso_g[None]["calibrator"], see_g, dg["z_5crop"], dg["z_center"], w_g, "PosTail_q75_2ViewLSE_Grp", deltas_g[None])

    s2_st = {}
    suite_keep_masks = {}
    for st in ALL_11:
        ex = SUITE_EXCLUDE.get(st, None)
        forb = set(str(x) for x in loso_g[ex]["cal_photo_ids"]) | set(str(x) for x in loso_g[ex]["fold_a_photo_ids"])
        dp_raw = np.load(FEAT_DIR / f"pebigg_{st}.npz", allow_pickle=True)
        keep = ~np.isin(dp_raw["sample_id"].astype(str), list(forb))
        if "reddit" in st:
            _, ix = np.unique(dp_raw["z_5crop"], axis=0, return_index=True)
            dm = np.zeros(len(keep), dtype=bool); dm[ix] = True
            keep &= dm
        suite_keep_masks[st] = keep
        dg = load_suite_clean("pebigg", st, forbidden=forb)
        s2_st[st] = (
            score_method_from_z(loso_g[ex]["calibrator"], see_g, dg["z_5crop"], dg["z_center"], w_g, "PosTail_q75_2ViewLSE_Grp", deltas_g[ex]),
            dg["label"],
        )

    s2_wx = score_method_from_z(
        loso_g[None]["calibrator"], see_g, wx_all["pebigg_wx"], bg_r4["wx_post__z_orig_5crops"][:, 0, :], w_g, "PosTail_q75_2ViewLSE_Grp", deltas_g[None]
    )

    det_list = [
        ("drct_convb", "DRCT-ConvNeXt-B (ICML'24)"),
        ("drct_clip", "DRCT-CLIP-ViT-L (ICML'24)"),
        ("rine", "RINE (ECCV'24)"),
        ("fatformer", "FatFormer (CVPR'24)"),
        ("bfree", "B-Free (CVPR'25)"),
        ("dda", "DDA (NeurIPS'25)"),
    ]

    lines = []
    lines.append("=" * 140)
    lines.append("6 PUBLISHED END-TO-END SOTA FORENSIC DETECTORS (2024-2025): BEFORE PLUGIN vs AFTER PLUGIN (100% PHOTO-DISJOINT, alpha=5%)")
    lines.append("=" * 140)

    summary = {"mode_a_risk_and_patch": {}, "mode_b_online_b20": {}}

    lines.append("\n### PART 1: BEFORE PLUGIN (NATIVE t=0) vs +GRP-CP@5% RISK CONTROL + WECHAT 5-CROP PATCH_LSE")
    lines.append(
        f"  {'Detector':27s} | {'Variant':14s} | {'CF-W50':6s} | {'CF-Max':6s} | {'11-AUC':6s} | {'11-pAUC':7s} | "
        f"{'11-F / 11-T':11s} | {'F1@50%':6s} | {'Wx-AUC':6s} | {'WxEx40-T':8s} | {'Wx-5cLSE':8s}"
    )

    mode_b_lines = []
    mode_b_lines.append("\n### PART 2: MODE B — 20%-BUDGET ONLINE GRAY-ZONE CASCADE PLUGIN (`Published SOTA -> PE-bigG + PosTail_2ViewLSE`, Call ~20%)")
    mode_b_lines.append(
        f"  {'Stage-1 SOTA Detector':27s} | {'Host+GrpCP 11-F/T (F1)':22s} | {'+OnlineB20 11-F/T (F1)':22s} | "
        f"{'dTPR / dF1':15s} | {'CF-Max':6s} | {'Call':5s} | {'Wx-T: Host->Plug':17s}"
    )

    for dk, dname in det_list:
        sd = det_data[dk]
        km = {str(k): float(v) for k, v in zip(sd["fold_b_unique_keys"], sd["fold_b_unique_scores"])}
        fb_by_ex = {}
        for ex in [None, "laion5b", "aivr20k_real"]:
            kl, ts = loso_plan[ex]
            fb_by_ex[ex] = (np.array([km["|".join(map(str, k))] for k in kl], dtype=np.float64), ts)

        wx_c = sd["wx_center"].astype(np.float64)
        _, et_wx_c = exact_subset_avg_conformal(wx_c[wx_y == 0], wx_c[wx_y == 1], 40, 0.05)
        if "wx_5crops" in sd:
            wx_5lse = lse5_scaled(sd["wx_5crops"].astype(np.float64))
            _, et_wx_5 = exact_subset_avg_conformal(wx_5lse[wx_y == 0], wx_5lse[wx_y == 1], 40, 0.05)
            wx5_str = f"{et_wx_5*100:7.2f}%"
        else:
            et_wx_5 = None
            wx5_str = "   (n/a)"

        d_res = {}
        for v in ["Native (t=0)", "+Grp-CP@5%"]:
            taus = {}
            for ex in [None, "laion5b", "aivr20k_real"]:
                sfb, ts = fb_by_ex[ex]
                taus[ex] = 0.0 if v == "Native (t=0)" else std_group_conformal_quantile(sfb, ts, 0.05)
            cf_f = {cf: float(np.mean(sd[f"score_{cf}"].astype(np.float64) > taus[None])) for cf in CF_4}
            aucs, paucs, fprs, tprs, f1s = [], [], [], [], []
            for st in ALL_11:
                ex = SUITE_EXCLUDE.get(st, None)
                keep = suite_keep_masks[st]
                sc = sd[f"score_{st}"].astype(np.float64)[keep]
                y = sd[f"label_{st}"].astype(np.int64)[keep]
                assert np.array_equal(y, s2_st[st][1])
                fv = float(np.mean(sc[y == 0] > taus[ex]))
                tv = float(np.mean(sc[y == 1] > taus[ex]))
                aucs.append(float(roc_auc_score(y, sc)))
                paucs.append(pauc_1to5(y, sc))
                fprs.append(fv); tprs.append(tv); f1s.append(f1_50(tv, fv))
            d_res[v] = {
                "cf_webp50": cf_f["cf_webp50"], "cf_max": max(cf_f.values()),
                "auc11": float(np.mean(aucs)), "pauc11": float(np.mean(paucs)),
                "fpr11": float(np.mean(fprs)), "tpr11": float(np.mean(tprs)),
                "f1_50_11": float(np.mean(f1s)),
                "wx_auc": float(roc_auc_score(wx_y, wx_c)),
                "wx_exact40_tpr": et_wx_c,
                "wx_5c_lse_exact40_tpr": et_wx_5,
            }
            lines.append(
                f"  {dname:27s} | {v:14s} | {cf_f['cf_webp50']*100:5.2f}% | {max(cf_f.values())*100:5.2f}% | "
                f"{np.mean(aucs)*100:5.2f}% | {np.mean(paucs)*100:6.2f}% | "
                f"{np.mean(fprs)*100:4.1f}/{np.mean(tprs)*100:5.1f}% | {np.mean(f1s)*100:5.1f}% | "
                f"{roc_auc_score(wx_y, wx_c)*100:5.2f}% | {et_wx_c*100:7.2f}% | {wx5_str:8s}"
            )
        summary["mode_a_risk_and_patch"][dname] = d_res

        # Mode B: OnlineB20 Cascade (Modular unpaired Fold-B Stage-1 Grp-CP@5% + Stage-2 PE-bigG Grp-CP@5%)
        cfg = {}
        for ex in [None, "laion5b", "aivr20k_real"]:
            sfb, ts = fb_by_ex[ex]
            m1, sd1 = float(sfb.mean()), max(float(sfb.std()), 1e-6)
            s1n = (sfb - m1) / sd1
            c1 = std_group_conformal_quantile(s1n, ts, 0.05)
            w0 = float(np.quantile(np.abs(s1n - c1), 0.20))
            cfg[ex] = {"m1": m1, "sd1": sd1, "c1": c1, "w0": w0, "tau1_n": c1, "tau2_n": s2_fb[ex]["tau2_n"], "tau_alone": std_group_conformal_quantile(sfb, ts, 0.05)}

        def sim_b(s1r, s2r, ex, seed=2026):
            c = cfg[ex]
            s1 = (s1r - c["m1"]) / c["sd1"]
            s2 = (s2r - s2_fb[ex]["m"]) / s2_fb[ex]["s"]
            rng = np.random.default_rng(seed)
            perm = rng.permutation(len(s1)); inv = np.argsort(perm)
            w_t = c["w0"]
            calls = np.zeros(len(s1), dtype=bool); preds = np.zeros(len(s1), dtype=bool)
            for pos, i in enumerate(perm):
                ct = abs(float(s1[i]) - c["c1"]) <= w_t
                calls[pos] = ct
                preds[pos] = (s2[i] > c["tau2_n"]) if ct else (s1[i] > c["tau1_n"])
                w_t = max(0.0, w_t + 0.25 * (0.20 - (1.0 if ct else 0.0)))
            return preds[inv], calls[inv]

        cf_b = [float(np.mean(sim_b(sd[f"score_{cf}"].astype(np.float64), s2_cf[cf], None)[0])) for cf in CF_4]
        bf, bt, bf1, bcalls = [], [], [], []
        for st in ALL_11:
            ex = SUITE_EXCLUDE.get(st, None)
            keep = suite_keep_masks[st]
            s1r = sd[f"score_{st}"].astype(np.float64)[keep]
            s2r, y = s2_st[st]
            pr, cc = sim_b(s1r, s2r, ex)
            fv = float(np.mean(pr[y == 0])); tv = float(np.mean(pr[y == 1]))
            bf.append(fv); bt.append(tv); bf1.append(f1_50(tv, fv)); bcalls.append(float(np.mean(cc)))

        wx_t_alone = float(np.mean(wx_c[wx_y == 1] > cfg[None]["tau_alone"]))
        pr_wx, _ = sim_b(wx_c, s2_wx, None)
        wx_t_plug = float(np.mean(pr_wx[wx_y == 1]))

        ha = d_res["+Grp-CP@5%"]
        rec_b = {
            "host_fpr11": ha["fpr11"], "host_tpr11": ha["tpr11"], "host_f1_50": ha["f1_50_11"],
            "plug_fpr11": float(np.mean(bf)), "plug_tpr11": float(np.mean(bt)), "plug_f1_50": float(np.mean(bf1)),
            "dtpr11": float(np.mean(bt) - ha["tpr11"]), "df1_50": float(np.mean(bf1) - ha["f1_50_11"]),
            "cf_max": max(cf_b), "mean_call": float(np.mean(bcalls)),
            "wx_t_alone": wx_t_alone, "wx_t_plug": wx_t_plug,
        }
        summary["mode_b_online_b20"][dname] = rec_b
        mode_b_lines.append(
            f"  {dname:27s} | {ha['fpr11']*100:4.1f}/{ha['tpr11']*100:5.1f}% ({ha['f1_50_11']*100:5.1f}%) | "
            f"{rec_b['plug_fpr11']*100:4.1f}/{rec_b['plug_tpr11']*100:5.1f}% ({rec_b['plug_f1_50']*100:5.1f}%) | "
            f"{rec_b['dtpr11']*100:+5.1f} / {rec_b['df1_50']*100:+5.1f}pp | {rec_b['cf_max']*100:5.2f}% | "
            f"{rec_b['mean_call']*100:4.1f}% | {wx_t_alone*100:5.1f}% -> {wx_t_plug*100:5.1f}%"
        )

    lines.extend(mode_b_lines)
    report = "\n".join(line.rstrip() for line in lines) + "\n"
    print("\n" + report, flush=True)
    (OUT_DIR / "sota_6detectors_report.txt").write_bytes(report.encode("utf-8"))
    (OUT_DIR / "sota_6detectors_summary.json").write_bytes(
        (json.dumps(summary, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    )
    print(f"Completed 6-SOTA Published Forensic Detectors Plugin Benchmark in {time.perf_counter()-t0:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
