"""
Cross-Family High-Resolution Non-PE Zero-Shot VLM Benchmark (`[C005]`)
(`antigravity/experiments/selective-image-forensics/2026-12-25/iccv2027-gpt-audit-fixes`)

Tests whether One-Sided Positive-Tail Calibration (`PosTailCal`) + Sparse Patch Pooling
(`PatchLSE` / `2ViewLSE`) + Strictly Fold-A Codec-Diverse Leave-Compressed-Out Gate
generalize positively BEYOND the Meta PE family across independent VLM families:
  - `eva02_l_336`:      BAAI EVA02-L-14@336 (`timm/eva02_large_patch14_clip_336.merged2b_s6b_b61k`)
  - `siglip_so400m_384`: Google ViT-SO400M-14-SigLIP-384 (`timm/ViT-SO400M-14-SigLIP-384`)
  - `clip_l_336`:       OpenAI CLIP ViT-L/14@336 (`timm/vit_large_patch14_clip_336.openai`,
                        direct resolution contrast against OpenAI CLIP ViT-L/14@224!)

Protocol: 100% photo-disjoint 3-source Fold-A/B (`coco`, `laion5b`, `aivr20k_real`) with exact
LOSO exclusion, 50x35 COCO Format Prototype Grid, strictly held-out 75/25 GDA temperature CV,
codec-diverse leave-compressed-out Fold-A gate (max(FA_c2, FA_w50) > alpha), 4 counterfactuals
(1,600 imgs), 6 public suites, Real WeChat 199, and Real Xiaohongshu 200.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

warnings.filterwarnings("ignore")

os.environ.setdefault("HF_HOME", r"D:\research\cache\hf")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

VFM_ROOT = Path(r"D:\research\vfm-risk-forensics")
EXP_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent
CACHE_ROOT = Path(r"D:\research\cache\antigravity_scratch_20261225\crossfamily_vlm_cache")

for p in [
    VFM_ROOT / "pydeps",
    VFM_ROOT / "src",
    EXP_ROOT / "full-benchmark-and-2026-baselines",
    EXP_ROOT / "iccv2027-paper" / "code",
]:
    sys.path.insert(0, str(p))
sys.path.append(r"D:\source-event-study\venv\Lib\site-packages")

import numpy as np
import open_clip
import pyarrow.parquet as pq
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve

from degradations import (
    FORMAT_CONDITIONS,
    REF_CONDITION_NAME,
    apply_compound_chain,
    apply_format_condition,
    apply_non_edited_rescale,
    apply_random_compound_propagation,
    apply_triple_repost,
    five_native_crops,
    reencode,
)
from run_kill_tests import SeeCalibrator
from saysee_prompts import build_say_direction
from zero_fake_plugin import (
    PosTailCalibrator,
    exact_subset_avg_conformal,
    l2_normalize,
    patch_lse,
    std_group_conformal_quantile,
    two_view_lse,
)

MODEL_SPECS = {
    "eva02_l_336": {
        "display": "BAAI EVA02-L-14@336 (Non-PE, MIM+RoPE+SwiGLU)",
        "hf_id": "timm/eva02_large_patch14_clip_336.merged2b_s6b_b61k",
        "crop_sz": 336,
    },
    "siglip_so400m_384": {
        "display": "Google ViT-SO400M-14-SigLIP-384 (Non-PE, Sigmoid WebLI)",
        "hf_id": "timm/ViT-SO400M-14-SigLIP-384",
        "crop_sz": 384,
    },
    "clip_l_336": {
        "display": "OpenAI CLIP ViT-L/14@336 (Non-PE, High-Res Contrast vs 224px)",
        "hf_id": "timm/vit_large_patch14_clip_336.openai",
        "crop_sz": 336,
    },
}


def pauc_1_5(y: np.ndarray, s: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y, s)
    grid = np.linspace(0.01, 0.05, 401)
    return float(np.trapezoid(np.interp(grid, fpr, tpr), grid) / 0.04)


def load_parquet_cols(name: str):
    t = pq.read_table(VFM_ROOT / "data" / f"{name}.parquet")
    cols = t.column_names
    col_img = "raw_bytes" if "raw_bytes" in cols else "image"
    raws = [b["bytes"] if isinstance(b, dict) else b for b in t[col_img].to_pylist()]
    sids = [str(x) for x in t["sample_id"].to_pylist()] if "sample_id" in cols else [f"{name}_{i}" for i in range(len(raws))]
    srcs = [str(x) for x in t["source"].to_pylist()] if "source" in cols else [name] * len(raws)
    ys = np.array([int(x) for x in t["label"].to_pylist()], dtype=np.int64) if "label" in cols else np.zeros(len(raws), dtype=np.int64)
    return raws, sids, srcs, ys


@torch.inference_mode()
def encode_pil_5crops(
    visual, imgs: list[Image.Image], crop_sz: int, mean: tuple[float, ...], std: tuple[float, ...], batch_imgs: int = 4
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean_t = torch.tensor(mean, device="cuda", dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device="cuda", dtype=torch.float32).view(1, 3, 1, 1)
    z5_out, zc_out, zall_out = [], [], []
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(imgs), batch_imgs):
            chunk = imgs[start : start + batch_imgs]
            arr = np.concatenate(
                [np.stack([np.asarray(c, dtype=np.uint8) for c in five_native_crops(im, crop_sz)], axis=0) for im in chunk],
                axis=0,
            )
            x = torch.from_numpy(arr).to("cuda", non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)
            x.sub_(mean_t).div_(std_t)
            f = visual(x).float()
            f = torch.nn.functional.normalize(f, dim=-1).cpu().numpy().reshape(len(chunk), 5, -1)
            del x
            zall_out.append(f.astype(np.float32))
            zc_out.append(f[:, 0, :].astype(np.float32))
            zm = f.mean(axis=1)
            zm /= np.clip(np.linalg.norm(zm, axis=-1, keepdims=True), 1e-12, None)
            z5_out.append(zm.astype(np.float32))
    return (
        np.concatenate(z5_out, axis=0).astype(np.float64),
        np.concatenate(zc_out, axis=0).astype(np.float64),
        np.concatenate(zall_out, axis=0).astype(np.float64),
    )


def run_one_model(model_key: str):
    spec = MODEL_SPECS[model_key]
    hf_id, crop_sz, display = spec["hf_id"], spec["crop_sz"], spec["display"]
    t0 = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    cdir = CACHE_ROOT / model_key
    cdir.mkdir(parents=True, exist_ok=True)
    feat_bundle_path = cdir / "all_embeddings.npz"

    print(f"\n=== [1/5] Loading {display} ({hf_id}, {crop_sz}px) ===", flush=True)
    w_path = cdir / "w_say.npy"
    visual = None
    mean, std = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)

    if feat_bundle_path.exists() and w_path.exists():
        print(f"  Loaded cached full embedding bundle from {feat_bundle_path}", flush=True)
        w_say = np.load(w_path).astype(np.float64)
        bundle = dict(np.load(feat_bundle_path, allow_pickle=True))
    else:
        model, _, preproc = open_clip.create_model_and_transforms(f"hf-hub:{hf_id}")
        tokenizer = open_clip.get_tokenizer(f"hf-hub:{hf_id}")
        for trf in preproc.transforms:
            if hasattr(trf, "mean") and hasattr(trf, "std"):
                mean, std = tuple(trf.mean), tuple(trf.std)
        model = model.cuda().eval()

        @torch.inference_mode()
        def enc_txt(texts: list[str]) -> np.ndarray:
            outs = []
            for i in range(0, len(texts), 64):
                tok = tokenizer(texts[i : i + 64]).to("cuda")
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    z = model.encode_text(tok)
                outs.append(torch.nn.functional.normalize(z.float(), dim=-1).cpu().numpy())
            return np.concatenate(outs, axis=0)

        w_say = build_say_direction(enc_txt)["w_say"].astype(np.float64)
        w_say /= np.linalg.norm(w_say)
        np.save(w_path, w_say)

        visual = model.visual.to(device="cuda", dtype=torch.bfloat16).eval()
        for mod in visual.modules():
            if isinstance(mod, torch.nn.LayerNorm):
                mod.float()
        del model
        torch.cuda.empty_cache()
        print(f"  Loaded visual BF16 ({torch.cuda.memory_allocated()/1e6:.0f} MB VRAM, dim={len(w_say)}, norm={mean}/{std}) in {time.perf_counter()-t0:.1f}s", flush=True)

        ex_pool = ThreadPoolExecutor(max_workers=8)
        n_cond = len(FORMAT_CONDITIONS)
        bundle = {}

        # [2/5] 50x35 COCO Format Prototype Grid
        print("=== [2/5] Extracting 50x35 COCO Format Prototype Grid ===", flush=True)
        proto_cache = cdir / "proto50x35.npy"
        if proto_cache.exists():
            z_grid = np.load(proto_cache).astype(np.float64)
        else:
            proto_raws, _, _, _ = load_parquet_cols("real_proto")
            proto_pils = [Image.open(io.BytesIO(r)).convert("RGB") for r in proto_raws[:50]]
            z_grid = np.zeros((50, n_cond, len(w_say)), dtype=np.float64)
            for ci, (cname, sz, codec, q) in enumerate(FORMAT_CONDITIONS):
                proc_imgs = list(ex_pool.map(lambda im: apply_format_condition(im, sz, codec, q), proto_pils))
                z5, _, _ = encode_pil_5crops(visual, proc_imgs, crop_sz, mean, std, batch_imgs=4)
                z_grid[:, ci, :] = z5
                if (ci + 1) % 7 == 0 or ci == 0:
                    print(f"    proto cond {ci+1}/{n_cond} ({cname}) at {time.perf_counter()-t0:.1f}s", flush=True)
            np.save(proto_cache, z_grid.astype(np.float32))
        bundle["z_grid"] = z_grid.astype(np.float32)

        # [3/5] Strictly photo-disjoint 3-source Fold-A & Fold-B (with Fold-A WebP-50 codec-diverse view!)
        print("=== [3/5] Extracting Photo-Disjoint 3-Source Fold-A (5 views incl. WebP-50) & Fold-B ===", flush=True)
        coco_raws, coco_sids, _, _ = load_parquet_cols("cal_real")
        ext_raws, ext_sids, ext_srcs, _ = load_parquet_cols("cal_extra_reals")
        rng = np.random.default_rng(20261226)

        sel_pils, sel_sids, sel_tags, is_fa = [], [], [], []
        for j, i in enumerate(rng.permutation(len(coco_raws))[:300]):
            sel_pils.append(Image.open(io.BytesIO(coco_raws[i])).convert("RGB"))
            sel_sids.append(f"coco::{coco_sids[i]}")
            sel_tags.append("coco")
            is_fa.append(j < 150)

        ext_src_arr = np.array(ext_srcs)
        for sk in ["laion5b", "aivr20k_real"]:
            for j, i in enumerate(rng.permutation(np.where(ext_src_arr == sk)[0])[:250]):
                sel_pils.append(Image.open(io.BytesIO(ext_raws[i])).convert("RGB"))
                sel_sids.append(f"{sk}::{ext_sids[i]}")
                sel_tags.append(sk)
                is_fa.append(j < 125)

        fa_idx = [i for i, f in enumerate(is_fa) if f]
        fb_idx = [i for i, f in enumerate(is_fa) if not f]
        assert len(set(sel_sids[i] for i in fa_idx) & set(sel_sids[i] for i in fb_idx)) == 0

        fa_pils = [sel_pils[i] for i in fa_idx]
        fa_pids = np.array([sel_sids[i] for i in fa_idx])
        fa_tags = np.array([sel_tags[i] for i in fa_idx])
        fa_pr = list(ex_pool.map(
            lambda args: apply_format_condition(args[0], *FORMAT_CONDITIONS[args[1]][1:]),
            [(im, int(np.random.default_rng(1000 + j).integers(0, n_cond))) for j, im in enumerate(fa_pils)],
        ))
        fa_c1 = list(ex_pool.map(lambda args: apply_random_compound_propagation(args[1], 11000 + args[0]), list(enumerate(fa_pils))))
        fa_c2 = list(ex_pool.map(lambda args: apply_random_compound_propagation(args[1], 21000 + args[0]), list(enumerate(fa_pils))))
        fa_w5 = list(ex_pool.map(lambda im: reencode(im, "webp", 50), fa_pils))

        bundle["fa_pids"] = fa_pids
        bundle["fa_tags"] = fa_tags
        bundle["z_fa_cl"] = encode_pil_5crops(visual, fa_pils, crop_sz, mean, std)[0].astype(np.float32)
        bundle["z_fa_pr"] = encode_pil_5crops(visual, fa_pr, crop_sz, mean, std)[0].astype(np.float32)
        bundle["z_fa_c1"] = encode_pil_5crops(visual, fa_c1, crop_sz, mean, std)[0].astype(np.float32)
        bundle["z_fa_c2"] = encode_pil_5crops(visual, fa_c2, crop_sz, mean, std)[0].astype(np.float32)
        bundle["z_fa_w5"] = encode_pil_5crops(visual, fa_w5, crop_sz, mean, std)[0].astype(np.float32)

        fb_pils = [sel_pils[i] for i in fb_idx]
        fb_tags = np.array([sel_tags[i] for i in fb_idx])
        fb_views_imgs = []
        for j, im in enumerate(fb_pils):
            vtype = j % 4
            if vtype == 0:
                fb_views_imgs.append(im)
            elif vtype == 1:
                ci = int(np.random.default_rng(50000 + j).integers(0, n_cond))
                fb_views_imgs.append(apply_format_condition(im, *FORMAT_CONDITIONS[ci][1:]))
            elif vtype == 2:
                fb_views_imgs.append(apply_random_compound_propagation(im, 60000 + j))
            else:
                fb_views_imgs.append(apply_random_compound_propagation(im, 70000 + j))
        z_fb, zc_fb, z5_fb = encode_pil_5crops(visual, fb_views_imgs, crop_sz, mean, std)
        bundle["fb_tags"] = fb_tags
        bundle["z_fb"] = z_fb.astype(np.float32)
        bundle["zc_fb"] = zc_fb.astype(np.float32)
        bundle["z5_fb"] = z5_fb.astype(np.float32)
        print(f"  Fold-A (400 x 5 views) & Fold-B (400 x 1 view) ready at {time.perf_counter()-t0:.1f}s", flush=True)

        # [4/5] 4 Counterfactuals + 6 Public Suites + Real WeChat 199 + Real Xiaohongshu 200
        print("=== [4/5] Extracting 4 Counterfactuals + 6 Public Suites + WeChat 199 + Xiaohongshu 200 ===", flush=True)
        cf_raws, _, _, _ = load_parquet_cols("cf_reals")
        cf_pils = [Image.open(io.BytesIO(r)).convert("RGB") for r in cf_raws]
        for ck, imgs_cf in [
            ("cf_orig", cf_pils),
            ("cf_rescale", list(ex_pool.map(apply_non_edited_rescale, cf_pils))),
            ("cf_triple", list(ex_pool.map(apply_triple_repost, cf_pils))),
            ("cf_webp50", list(ex_pool.map(lambda im: reencode(im, "webp", 50), cf_pils))),
        ]:
            z5, zc, za = encode_pil_5crops(visual, imgs_cf, crop_sz, mean, std)
            bundle[f"{ck}__z5"] = z5.astype(np.float32)
            bundle[f"{ck}__zc"] = zc.astype(np.float32)
            bundle[f"{ck}__za"] = za.astype(np.float32)
        print(f"    encoded 4 counterfactuals (1,600 imgs) at {time.perf_counter()-t0:.1f}s", flush=True)

        suite_specs = [
            ("wildfake_clean", "wildfake", False),
            ("wildfake_chain", "wildfake", True),
            ("ai_vs_real", "ai_vs_real", False),
            ("openfake_core", "openfake_core", False),
            ("mllmgenset_clean", "mllmgenset", False),
            ("mllmgenset_chain", "mllmgenset", True),
        ]
        for sname, pq_name, chain in suite_specs:
            raws, _, _, ys = load_parquet_cols(pq_name)
            pils = [Image.open(io.BytesIO(r)).convert("RGB") for r in raws]
            if chain:
                pils = list(ex_pool.map(lambda args: apply_compound_chain(args[1], 90000 + args[0]), list(enumerate(pils))))
            z5, zc, za = encode_pil_5crops(visual, pils, crop_sz, mean, std)
            bundle[f"{sname}__z5"] = z5.astype(np.float32)
            bundle[f"{sname}__zc"] = zc.astype(np.float32)
            bundle[f"{sname}__za"] = za.astype(np.float32)
            bundle[f"{sname}__y"] = ys
            print(f"    encoded {sname:18s} ({len(ys):4d} imgs) at {time.perf_counter()-t0:.1f}s", flush=True)

        wx_man = json.loads((VFM_ROOT / "data/real_wechat_200/matched_manifest.json").read_text(encoding="utf-8"))
        wx_imgs = [Image.open(VFM_ROOT / "data/real_wechat_200/images" / r["wx_saved_filename"]).convert("RGB") for r in wx_man]
        wx_y = np.array([int(r["label"]) for r in wx_man], dtype=np.int64)
        z5, zc, za = encode_pil_5crops(visual, wx_imgs, crop_sz, mean, std)
        bundle["real_wechat_199__z5"] = z5.astype(np.float32)
        bundle["real_wechat_199__zc"] = zc.astype(np.float32)
        bundle["real_wechat_199__za"] = za.astype(np.float32)
        bundle["real_wechat_199__y"] = wx_y

        xhs_man = json.loads((EXP_ROOT / "real-xiaohongshu-platform/xhs_matched_manifest.json").read_text(encoding="utf-8"))
        xhs_dir = Path(r"D:\research\vfm-risk-forensics\export_real_platform_200\xiaohongshu")
        sha_to_path = {hashlib.sha256(p.read_bytes()).hexdigest(): p for p in xhs_dir.iterdir() if p.is_file()}
        xhs_imgs = [Image.open(sha_to_path[r["xhs_sha256"]]).convert("RGB") for r in xhs_man]
        xhs_y = np.array([int(r["label"]) for r in xhs_man], dtype=np.int64)
        z5, zc, za = encode_pil_5crops(visual, xhs_imgs, crop_sz, mean, std)
        bundle["real_xiaohongshu_200__z5"] = z5.astype(np.float32)
        bundle["real_xiaohongshu_200__zc"] = zc.astype(np.float32)
        bundle["real_xiaohongshu_200__za"] = za.astype(np.float32)
        bundle["real_xiaohongshu_200__y"] = xhs_y

        del visual
        torch.cuda.empty_cache()
        ex_pool.shutdown(wait=False)
        np.savez(feat_bundle_path, **bundle)
        print(f"  Saved cached bundle to {feat_bundle_path} at {time.perf_counter()-t0:.1f}s", flush=True)

    # [5/5] Evaluate strictly photo-disjoint 3-LOSO Codec-Diverse Fold-A Gate + All 6 Methods!
    print(f"=== [5/5] Evaluating All Methods on {display} ===", flush=True)
    ref_idx = [c[0] for c in FORMAT_CONDITIONS].index(REF_CONDITION_NAME)
    z_grid = bundle["z_grid"].astype(np.float64)
    fa_pids = bundle["fa_pids"]
    fa_tags = bundle["fa_tags"]
    z_fa_cl = bundle["z_fa_cl"].astype(np.float64)
    z_fa_pr = bundle["z_fa_pr"].astype(np.float64)
    z_fa_c1 = bundle["z_fa_c1"].astype(np.float64)
    z_fa_c2 = bundle["z_fa_c2"].astype(np.float64)
    z_fa_w5 = bundle["z_fa_w5"].astype(np.float64)
    fb_tags = bundle["fb_tags"]
    z_fb = bundle["z_fb"].astype(np.float64)
    zc_fb = bundle["zc_fb"].astype(np.float64)
    z5_fb = bundle["z5_fb"].astype(np.float64)

    see_cal = SeeCalibrator(z_grid, [c[0] for c in FORMAT_CONDITIONS], w_say)

    # Fit BOTH Standard (3 views: pr, c1, c2) AND Codec-Diverse (4 views: pr, c1, c2, w50) PosTailCalibrators
    pt_loso = {}
    gate_info = {}
    for ex in [None, "laion5b", "aivr20k_real"]:
        m_fa = np.ones(len(fa_tags), dtype=bool) if ex is None else (fa_tags != ex)
        # Fit with Codec-Diverse Fold-A views (pr, c1, c2, w50) & leave-compressed-out gate excluding BOTH c2 and w50!
        cal_cd = PosTailCalibrator(q_clean=0.75, alpha=0.05).fit_from_paired_authentic(
            z_grid=z_grid,
            ref_idx=ref_idx,
            w_dir=w_say,
            z_fa_clean=z_fa_cl[m_fa],
            z_fa_views=[z_fa_pr[m_fa], z_fa_c1[m_fa], z_fa_c2[m_fa], z_fa_w5[m_fa]],
            photo_ids=fa_pids[m_fa],
            source_tags=fa_tags[m_fa],
            stress_view_indices=(2, 3),
        )
        c2_fpr = float(cal_cd.fa_stress_fprs[2])
        w5_fpr = float(cal_cd.fa_stress_fprs[3])
        gate_c2 = (cal_cd.val_r2 >= 0.45) and (c2_fpr > 0.05)
        gate_cd = bool(cal_cd.gate_active)
        pt_loso[ex] = cal_cd
        gate_info[str(ex)] = {
            "val_r2": round(cal_cd.val_r2, 4),
            "fa_c2_fpr": round(c2_fpr, 4),
            "fa_w50_fpr": round(w5_fpr, 4),
            "fa_max_fpr": round(max(c2_fpr, w5_fpr), 4),
            "gate_c2_only": bool(gate_c2),
            "gate_codec_diverse": bool(gate_cd),
        }
        print(
            f"  [FOLD-A GATE | excl={str(ex):12s}] Val-R2={cal_cd.val_r2:.3f} | "
            f"FA_c2={c2_fpr*100:5.2f}% | FA_w50={w5_fpr*100:5.2f}% | "
            f"Gate(c2)={'ON' if gate_c2 else 'OFF'} | Gate(CD)={'ON' if gate_cd else 'OFF'}",
            flush=True,
        )

    def score_method(mname: str, ex: str | None, z5: np.ndarray, zc: np.ndarray, zall: np.ndarray) -> np.ndarray:
        pt_cal = pt_loso[ex]
        raw = l2_normalize(z5) @ w_say
        if mname == "Raw + Grp-CP":
            return raw
        if mname == "SaySee + Grp-CP":
            return see_cal.score_all(l2_normalize(z5))["see"]
        if mname == "DiffCal + Grp-CP":
            return raw - pt_cal.estimate_drift(z5)
        if mname == "PosTail_q75 + Grp-CP":
            return pt_cal.score(z5, s_base=raw, respect_gate=True)
        if mname == "PosTail_q75 + 2ViewLSE":
            s2v = two_view_lse(raw, l2_normalize(zc) @ w_say, beta=50.0)
            return pt_cal.score(z5, s_base=s2v, respect_gate=True)
        if mname == "PosTail_q75 + 5c-PatchLSE":
            cs = np.einsum("ncd,d->nc", l2_normalize(zall), w_say)
            s5c = patch_lse(cs, beta=50.0)
            return pt_cal.score(z5, s_base=s5c, respect_gate=True)
        raise ValueError(mname)

    pub_keys = ["wildfake_clean", "wildfake_chain", "ai_vs_real", "openfake_core", "mllmgenset_clean", "mllmgenset_chain"]
    suite_excl = {
        "wildfake_clean": "laion5b",
        "wildfake_chain": "laion5b",
        "ai_vs_real": "aivr20k_real",
        "openfake_core": None,
        "mllmgenset_clean": None,
        "mllmgenset_chain": None,
        "real_wechat_199": None,
        "real_xiaohongshu_200": None,
    }
    methods = [
        "Raw + Grp-CP",
        "SaySee + Grp-CP",
        "DiffCal + Grp-CP",
        "PosTail_q75 + Grp-CP",
        "PosTail_q75 + 2ViewLSE",
        "PosTail_q75 + 5c-PatchLSE",
    ]
    gate_str = ", ".join(
        f"{ex or 'full'}: R2={gate_info[str(ex)]['val_r2']:.3f}/c2={gate_info[str(ex)]['fa_c2_fpr']*100:.1f}%/w50={gate_info[str(ex)]['fa_w50_fpr']*100:.1f}%({'ON' if gate_info[str(ex)]['gate_codec_diverse'] else 'OFF'})"
        for ex in [None, "laion5b", "aivr20k_real"]
    )
    lines = [
        "=" * 128,
        f"CROSS-FAMILY HIGH-RES VLM VALIDATION: {display}",
        f"Codec-Diverse Fold-A Gate (3/3 LOSO): {gate_str}",
        "=" * 128,
        f"  {'Method':27s} | {'CF-W50':6s} | {'CF-Max':6s} | {'6-Pub AUC':9s} | {'6-Pub pA':8s} | {'6-Pub F/T':11s} | {'6-Ex40':6s} | {'Wx Ex40':7s} | {'XHS Ex40':8s}",
    ]
    summary = {"model_key": model_key, "display": display, "hf_id": hf_id, "crop_sz": crop_sz, "loso_gates": gate_info, "methods": {}}

    for mn in methods:
        taus = {}
        for ex in [None, "laion5b", "aivr20k_real"]:
            m_fb = np.ones(len(fb_tags), dtype=bool) if ex is None else (fb_tags != ex)
            s_fb = score_method(mn, ex, z_fb[m_fb], zc_fb[m_fb], z5_fb[m_fb])
            taus[ex] = std_group_conformal_quantile(s_fb, fb_tags[m_fb], 0.05)

        cf_fprs_none = {
            ck: float(np.mean(score_method(mn, None, bundle[f"{ck}__z5"], bundle[f"{ck}__zc"], bundle[f"{ck}__za"]) > taus[None]))
            for ck in ["cf_orig", "cf_rescale", "cf_triple", "cf_webp50"]
        }
        cf_fprs_l = {
            ck: float(np.mean(score_method(mn, "laion5b", bundle[f"{ck}__z5"], bundle[f"{ck}__zc"], bundle[f"{ck}__za"]) > taus["laion5b"]))
            for ck in ["cf_orig", "cf_rescale", "cf_triple", "cf_webp50"]
        }
        aucs, paucs, fprs, tprs, ex40s = [], [], [], [], []
        per_suite = {}
        for sk in pub_keys + ["real_wechat_199", "real_xiaohongshu_200"]:
            ex = suite_excl[sk]
            sc = score_method(mn, ex, bundle[f"{sk}__z5"], bundle[f"{sk}__zc"], bundle[f"{sk}__za"])
            y = bundle[f"{sk}__y"].astype(int)
            auc = float(roc_auc_score(y, sc))
            pa = pauc_1_5(y, sc)
            fv = float(np.mean(sc[y == 0] > taus[ex]))
            tv = float(np.mean(sc[y == 1] > taus[ex]))
            _, et = exact_subset_avg_conformal(sc[y == 0], sc[y == 1], 40, 0.05)
            per_suite[sk] = {"auc": round(auc, 4), "pauc": round(pa, 4), "fpr": round(fv, 4), "tpr": round(tv, 4), "ex40": round(et, 4)}
            if sk in pub_keys:
                aucs.append(auc); paucs.append(pa); fprs.append(fv); tprs.append(tv); ex40s.append(et)
        rec = {
            "cf_webp50_full": round(cf_fprs_none["cf_webp50"], 4),
            "cf_max_full": round(max(cf_fprs_none.values()), 4),
            "cf_all_full": {k: round(v, 4) for k, v in cf_fprs_none.items()},
            "cf_webp50_laion": round(cf_fprs_l["cf_webp50"], 4),
            "cf_max_laion": round(max(cf_fprs_l.values()), 4),
            "pub6_auc": round(float(np.mean(aucs)), 4),
            "pub6_pauc": round(float(np.mean(paucs)), 4),
            "pub6_fpr": round(float(np.mean(fprs)), 4),
            "pub6_tpr": round(float(np.mean(tprs)), 4),
            "pub6_ex40": round(float(np.mean(ex40s)), 4),
            "wx_ex40": per_suite["real_wechat_199"]["ex40"],
            "xhs_ex40": per_suite["real_xiaohongshu_200"]["ex40"],
            "per_suite": per_suite,
        }
        summary["methods"][mn] = rec
        lines.append(
            f"  {mn:27s} | {rec['cf_webp50_full']*100:5.2f}% | {rec['cf_max_full']*100:5.2f}% | {rec['pub6_auc']*100:8.2f}% | "
            f"{rec['pub6_pauc']*100:7.2f}% | {rec['pub6_fpr']*100:4.1f}/{rec['pub6_tpr']*100:4.1f}% | "
            f"{rec['pub6_ex40']*100:5.2f}% | {rec['wx_ex40']*100:6.2f}% | {rec['xhs_ex40']*100:7.2f}%"
        )

    rep = "\n".join(lines) + "\n"
    print("\n" + rep, flush=True)
    (OUT_DIR / f"crossfamily_{model_key}_report.txt").write_bytes(rep.encode("utf-8"))
    (OUT_DIR / f"crossfamily_{model_key}_summary.json").write_bytes((json.dumps(summary, indent=2) + "\n").encode("utf-8"))
    print(f"Completed {model_key} in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["siglip_so400m_384", "eva02_l_336", "clip_l_336"])
    args = ap.parse_args()
    for mk in args.models:
        run_one_model(mk)
