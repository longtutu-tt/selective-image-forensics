"""
Evaluate External End-to-End SOTA Supervised Detectors on the EXACT Same 100% Photo-Disjoint Protocol:
  1. B-Free (CVPR 2025, BFREE_dino2reg4, 5-crop 504x504 native Wrapper5crops)
  2. DDA (NeurIPS 2025, DINOv2-ViT-L/14 LoRA, official CenterCrop 336)

Both detectors are evaluated on the EXACT SAME pixel-for-pixel views across:
  - Single-view Fold-B calibration pool (n_B=1,300 unique photos, matching eval_step1_continuous_cal.py)
  - 4 non-edited counterfactual real stress tests (cf_orig, cf_rescale_bicubic, cf_triple_repost, cf_webp50)
  - 7 core binary suites + 4 expanded suites (openfake_reddit_cap1024, mllml_clean, mllml_matched768, mllml_chain)

Reports:
  - Official Native Threshold (logit > 0 / prob > 0.5)
  - Strict Single-View Fold-B Split Conformal (Pooled & Group-Conditional Worst-Source, alpha=5% and 1%)
  - Strictly Matched-5% FPR TPR (T@5) on MLLMGenSet-Large subsets + WebP50 Low-Prevalence PPV(pi=5%).
"""

from __future__ import annotations
import io
import json
import os
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

warnings.filterwarnings("ignore")
os.environ.setdefault("HF_HOME", r"D:\research\cache\hf")
os.environ.setdefault("TORCH_HOME", r"D:\research\cache\torch")
sys.path.insert(0, r"D:\research\vfm-risk-forensics\pydeps")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
sys.path.append(r"D:\source-event-study\venv\Lib\site-packages")

import numpy as np
import torch
import yaml
from PIL import Image
from torchvision import transforms
from sklearn.metrics import roc_auc_score

from degradations import (
    FORMAT_CONDITIONS,
    apply_format_condition,
    apply_compound_chain,
    apply_non_edited_rescale,
    apply_triple_repost,
    apply_random_compound_propagation,
    reencode,
    resize_short_side,
)
from extract_features_fast import _load_parquet_meta_and_bytes
from run_kill_tests import conformal_quantile, ppv_at_pi, eval_binary_at_tau as _eb, FEAT_DIR, RES_DIR
from run_full_benchmark import BINARY_SUITES, CF_SUITES, SUITE_EXCLUDE
from eval_step1_continuous_cal import group_conformal_quantile, tpr_at_exact_fpr

BFREE_ROOT = Path(r"E:\ai科研帮\.botharness\blackbox-detectors")
DDA_ROOT = Path(r"D:\.botharness\bfree-existing-cohorts-detectors-20261209")


def ft(y, s, tau):
    d = _eb(y, s, tau)
    return float(d["fpr"]), float(d["tpr"])


def transform_pil_exact(raw: bytes, mode: str, idx: int) -> Image.Image:
    """Exact byte-identical transform pipeline matching extract_features_fast.py, extract_compound_real_bank.py, and extract_step2_mllm_large.py."""
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    if mode == "clean":
        return im
    if mode == "rand_fmt":
        rng = np.random.default_rng(777000 + idx)
        _, sz, codec, q = FORMAT_CONDITIONS[int(rng.integers(0, len(FORMAT_CONDITIONS)))]
        return apply_format_condition(im, sz, codec, q)
    if mode == "comp1_coco":
        return apply_random_compound_propagation(im, seed=710000 + idx)
    if mode == "comp2_coco":
        return apply_random_compound_propagation(im, seed=720000 + idx)
    if mode == "comp1_extra":
        return apply_random_compound_propagation(im, seed=730000 + idx)
    if mode == "comp2_extra":
        return apply_random_compound_propagation(im, seed=740000 + idx)
    if mode == "chain100":
        return apply_compound_chain(im, seed=100000 + idx)
    if mode == "chain99":
        return apply_compound_chain(im, seed=99000 + idx)
    if mode == "rescale":
        return apply_non_edited_rescale(im)
    if mode == "triple":
        return apply_triple_repost(im)
    if mode == "webp50":
        return reencode(im, "webp", 50)
    if mode == "matched768":
        return resize_short_side(im, 768, resample=Image.Resampling.BICUBIC)
    if mode == "cap1024":
        if min(im.size) > 1024:
            return resize_short_side(im, 1024, resample=Image.Resampling.BICUBIC)
        return im
    raise ValueError(f"Unknown mode: {mode}")


def load_bfree_model():
    base = BFREE_ROOT / "weights/bfree-unpacked/BFREE_dino2reg4"
    cfg = yaml.safe_load((base / "config.yaml").read_text(encoding="utf-8"))
    ck = base / cfg["weights_file"]
    bfree_code = str(BFREE_ROOT / "bfree-minimal")
    if bfree_code not in sys.path:
        sys.path.insert(0, bfree_code)
    from networks import get_network, load_weights
    from utils.normalization import get_list_norm
    model = load_weights(get_network(cfg["arch"]), str(ck))
    model = model.to("cuda").eval().requires_grad_(False)
    tf = transforms.Compose(get_list_norm(cfg["norm_type"]))
    return model, tf


def load_dda_model():
    dda_code = str(DDA_ROOT / "dda" / "Inference")
    if dda_code not in sys.path:
        sys.path.insert(0, dda_code)
    from models.dinov2_models_lora import DINOv2ModelWithLoRA
    hub_load = torch.hub.load

    def use_local_backbone(repo, model, *, pretrained):
        return hub_load(str(DDA_ROOT / "dinov2"), model, source="local", pretrained=False)

    with patch.object(torch.hub, "load", use_local_backbone):
        model = DINOv2ModelWithLoRA(name="dinov2_vitl14", lora_rank=8, lora_alpha=1, lora_targets=None)
    ckpt = torch.load(DDA_ROOT / "DDA_ckpt.pth", map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(ckpt["model"], strict=True)
    model = model.to("cuda").eval().requires_grad_(False)
    tf = transforms.Compose([
        transforms.CenterCrop(336),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073], std=[0.26862954, 0.26130258, 0.27577711]),
    ])
    return model, tf


def build_exact_fold_b_specs():
    """
    Build the exact 1,300 unique Fold-B single-view (raw_bytes, mode, orig_idx, src_tag, sample_id) specs
    matching sample_1view_fold_b_from_indices(..., seed=2026) in eval_step1_continuous_cal.py!
    """
    sids_c, _, _, raws_c = _load_parquet_meta_and_bytes("cal_real")
    sids_e, _, srcs_e, raws_e = _load_parquet_meta_and_bytes("cal_extra_reals")

    # Reconstruct exact per-source Fold-B integer positions & view assignments for each LOSO exclusion
    # Note: sample_1view_fold_b_from_indices draws sequentially across ks in ["coco", "laion5b", "aivr20k_real"]
    # So we collect ALL unique (src, pos, view_name) pairs needed across the 3 LOSO exclusions (None, laion5b, aivr20k_real)
    src_meta = {
        "coco": (np.arange(len(raws_c)), sids_c, raws_c, "coco"),
        "laion5b": (np.where(srcs_e == "laion5b")[0], sids_e[srcs_e == "laion5b"], raws_e, "extra"),
        "aivr20k_real": (np.where(srcs_e == "aivr20k_real")[0], sids_e[srcs_e == "aivr20k_real"], raws_e, "extra"),
    }
    vnames = ["clean", "proc", "comp1", "comp2"]
    vmode_map = {
        ("coco", "clean"): "clean", ("coco", "proc"): "rand_fmt",
        ("coco", "comp1"): "comp1_coco", ("coco", "comp2"): "comp2_coco",
        ("extra", "clean"): "clean", ("extra", "proc"): "rand_fmt",
        ("extra", "comp1"): "comp1_extra", ("extra", "comp2"): "comp2_extra",
    }

    loso_plan = {}
    unique_jobs: dict[tuple[str, int, str], tuple[bytes, str, int]] = {}
    for excl in [None, "laion5b", "aivr20k_real"]:
        ks = [k for k in ["coco", "laion5b", "aivr20k_real"] if k != excl]
        rng = np.random.default_rng(2026)
        keys_list, tags_list = [], []
        for k in ks:
            orig_positions, _, raws_arr, kind = src_meta[k]
            h = len(orig_positions) // 2
            fb_orig = orig_positions[h:]
            n_b = len(fb_orig)
            v_assign = np.tile(np.arange(4), (n_b + 3) // 4)[:n_b]
            rng.shuffle(v_assign)
            for i, orig_pos in enumerate(fb_orig):
                vn = vnames[v_assign[i]]
                mode = vmode_map[(kind, vn)]
                jk = (kind, int(orig_pos), mode)
                if jk not in unique_jobs:
                    unique_jobs[jk] = (raws_arr[int(orig_pos)], mode, int(orig_pos))
                keys_list.append(jk)
                tags_list.append(k)
        loso_plan[excl] = (keys_list, np.array(tags_list))

    return unique_jobs, loso_plan


@torch.inference_mode()
def score_list_bfree(model, tf, items: list[tuple[bytes, str, int]], executor) -> tuple[np.ndarray, float]:
    """items: list of (raw_bytes, mode, idx). Official B-Free batch_size=1 with FP16 autocast."""
    def prep(arg):
        raw, mode, idx = arg
        im = transform_pil_exact(raw, mode, idx)
        # Safety cap only on ultra-huge images > 2400px to avoid OOM in 8GB VRAM (keeps aspect ratio & native detail)
        if max(im.size) > 2400:
            s = 2400.0 / max(im.size)
            im = im.resize((max(16, int(round(im.size[0] * s))), max(16, int(round(im.size[1] * s)))), Image.Resampling.BICUBIC)
        return tf(im)

    t0 = time.perf_counter()
    scores = np.empty(len(items), dtype=np.float32)
    # Chunked prefetch so RAM stays tiny
    chunk = 128
    for s in range(0, len(items), chunk):
        e = min(len(items), s + chunk)
        tensors = list(executor.map(prep, items[s:e]))
        for j, ten in enumerate(tensors):
            x = ten.unsqueeze(0).to("cuda", non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(x)
            if out.ndim == 2 and out.shape[1] == 2:
                val = float((out[0, 1] - out[0, 0]).float().item())
            else:
                val = float(out.reshape(-1)[0].float().item())
            scores[s + j] = val
    torch.cuda.synchronize()
    ms_per_img = (time.perf_counter() - t0) * 1000.0 / max(1, len(items))
    assert np.isfinite(scores).all(), "Non-finite B-Free score!"
    return scores, ms_per_img


@torch.inference_mode()
def score_list_dda(model, tf, items: list[tuple[bytes, str, int]], executor, batch_size: int = 32) -> tuple[np.ndarray, float]:
    def prep(arg):
        raw, mode, idx = arg
        im = transform_pil_exact(raw, mode, idx)
        return tf(im)

    t0 = time.perf_counter()
    scores = np.empty(len(items), dtype=np.float32)
    for s in range(0, len(items), batch_size):
        e = min(len(items), s + batch_size)
        x = torch.stack(list(executor.map(prep, items[s:e])), dim=0).to("cuda", non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(x)
        if out.ndim == 2 and out.shape[1] == 2:
            vals = (out[:, 1] - out[:, 0]).float().cpu().numpy()
        else:
            vals = out.reshape(-1).float().cpu().numpy()
        scores[s:e] = vals
    torch.cuda.synchronize()
    ms_per_img = (time.perf_counter() - t0) * 1000.0 / max(1, len(items))
    assert np.isfinite(scores).all(), "Non-finite DDA score!"
    return scores, ms_per_img


def run_and_cache_detector(name: str, load_fn, score_fn, unique_fb_jobs, suites_spec, executor) -> dict:
    cache_p = FEAT_DIR / f"sota_{name}_scores.npz"
    fb_keys = list(unique_fb_jobs.keys())
    if cache_p.exists():
        print(f"[CACHE] Loading {cache_p}", flush=True)
        d = dict(np.load(cache_p, allow_pickle=True))
        return {k: d[k] for k in d}

    print(f"\n=== Extracting {name.upper()} on RTX 5060 GPU ===", flush=True)
    model, tf = load_fn()
    save_dict = {}

    fb_items = [unique_fb_jobs[k] for k in fb_keys]
    s_fb, ms_fb = score_fn(model, tf, fb_items, executor)
    save_dict["fold_b_unique_scores"] = s_fb
    save_dict["fold_b_unique_keys"] = np.array([f"{a}|{b}|{c}" for a, b, c in fb_keys])
    print(f"  [DONE] fold_b_unique n={len(fb_items)} ({ms_fb:.1f} ms/img)", flush=True)

    lat_list = []
    for sname, ds_name, mode in suites_spec:
        _, labels, _, raws = _load_parquet_meta_and_bytes(ds_name)
        if sname == "ai_vs_real":
            labels = (1 - labels).astype(np.int8)
        items = [(raws[i], mode, i) for i in range(len(raws))]
        sc, ms = score_fn(model, tf, items, executor)
        save_dict[f"score_{sname}"] = sc
        save_dict[f"label_{sname}"] = labels
        lat_list.append(ms)
        print(f"  [DONE] {sname:25s} n={len(items):4d} ({ms:5.1f} ms/img)", flush=True)

    save_dict["mean_ms_per_img"] = np.array([float(np.mean(lat_list))], dtype=np.float32)
    np.savez(cache_p, **save_dict)
    del model; torch.cuda.empty_cache()
    return save_dict


def main():
    t0 = time.time()
    unique_fb_jobs, loso_plan = build_exact_fold_b_specs()
    suites_spec = [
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

    with ThreadPoolExecutor(max_workers=8) as ex:
        sc_dda = run_and_cache_detector("dda", load_dda_model, score_list_dda, unique_fb_jobs, suites_spec, ex)
        sc_bfree = run_and_cache_detector("bfree", load_bfree_model, score_list_bfree, unique_fb_jobs, suites_spec, ex)

    meta = dict(np.load(FEAT_DIR / "mllml_meta.npz", allow_pickle=True))
    y_ml = meta["label"].astype(np.int64)
    src_ml = meta["source"]
    cod_ml = meta["codec"]
    hyb_mask = ((y_ml == 0) & (cod_ml == "PNG") & (src_ml == "Real/Hybrid Images")) | (
        (y_ml == 1) & np.array([str(s).endswith("Hybrid Images") for s in src_ml])
    )
    tex_mask = np.array([str(s).endswith("Texture Images") for s in src_ml])
    str_mask = np.array([str(s).endswith("Structure Images") for s in src_ml])

    summary = {}
    for det_name, d in [("B-Free (CVPR'25)", sc_bfree), ("DDA (NeurIPS'25)", sc_dda)]:
        key_map = {str(k): float(v) for k, v in zip(d["fold_b_unique_keys"], d["fold_b_unique_scores"])}
        ms_img = float(d["mean_ms_per_img"][0])
        summary[det_name] = {"ms_per_img": ms_img, "suites": {}, "mllml_matched768_subsets": {}}

        print("\n" + "=" * 135)
        print(f"EXTERNAL SOTA END-TO-END DETECTOR: {det_name} | Latency={ms_img:.1f} ms/img | Exact Single-View Fold-B Split Conformal (n_B=1,300)")
        print("=" * 135)
        print(
            f"  {'Suite':24s} | {'AUROC':6s} | {'Native(t=0) F/T':16s} | {'Pool@5% F/T':13s} | {'Grp@5% F/T':13s} | "
            f"{'Pool@1% F/T':13s} | {'Exact T@5':9s} | {'Grp PPV5':8s}"
        )
        print("  " + "-" * 124)

        for sname, _, _ in suites_spec:
            excl = SUITE_EXCLUDE.get(sname, None)
            k_list, tags = loso_plan[excl]
            s_cal = np.array([key_map[f"{a}|{b}|{c}"] for a, b, c in k_list], dtype=np.float64)
            t_p5 = conformal_quantile(s_cal, 0.05)
            t_g5 = group_conformal_quantile(s_cal, tags, 0.05)
            t_p1 = conformal_quantile(s_cal, 0.01)

            s_test = d[f"score_{sname}"].astype(np.float64)
            if sname not in CF_SUITES:
                y = d[f"label_{sname}"].astype(np.int64)
                auc = float(roc_auc_score(y, s_test))
                fn, tn = ft(y, s_test, 0.0)
                fp5, tp5 = ft(y, s_test, t_p5)
                fg5, tg5 = ft(y, s_test, t_g5)
                fp1, tp1 = ft(y, s_test, t_p1)
                t5 = tpr_at_exact_fpr(y, s_test, 0.05)
                p5 = ppv_at_pi(tg5, fg5, 0.05)
                print(
                    f"  {sname:24s} | {auc*100:5.1f}% | {fn*100:5.1f}/{tn*100:5.1f}%    | "
                    f"{fp5*100:5.1f}/{tp5*100:5.1f}% | {fg5*100:5.1f}/{tg5*100:5.1f}% | "
                    f"{fp1*100:5.1f}/{tp1*100:5.1f}% | {t5*100:7.1f}%  | {p5*100:6.1f}%"
                )
                summary[det_name]["suites"][sname] = {
                    "auc": auc, "native": [fn, tn], "pool5": [fp5, tp5], "grp5": [fg5, tg5],
                    "pool1": [fp1, tp1], "t5": t5, "grp_ppv5": p5,
                }
            else:
                fn = float(np.mean(s_test > 0.0))
                fp5 = float(np.mean(s_test > t_p5))
                fg5 = float(np.mean(s_test > t_g5))
                fp1 = float(np.mean(s_test > t_p1))
                print(
                    f"  {sname:24s} |   CF   | FPR={fn*100:5.1f}%       | "
                    f"FPR={fp5*100:5.1f}%    | FPR={fg5*100:5.1f}%    | "
                    f"FPR={fp1*100:5.1f}%    |    ---    |   ---"
                )
                summary[det_name]["suites"][sname] = {"native_fpr": fn, "pool5_fpr": fp5, "grp5_fpr": fg5, "pool1_fpr": fp1}

        # Detailed MLLMGenSet-Large Matched-768 subsets
        s768 = d["score_mllml_matched768"].astype(np.float64)
        print(f"\n  [{det_name} | MLLMGenSet-Large Matched-768 Subsets (AUROC / Exact T@5)]")
        for sub_name, mask in [
            ("ALL (1000R/1000F)", np.ones(len(y_ml), dtype=bool)),
            ("Hybrid PNG-ONLY (449R/345F)", hyb_mask),
            ("Texture (181R/349F)", tex_mask),
            ("Structure (217R/306F)", str_mask),
        ]:
            a = float(roc_auc_score(y_ml[mask], s768[mask]))
            t5 = tpr_at_exact_fpr(y_ml[mask], s768[mask], 0.05)
            print(f"    {sub_name:28s}: AUC={a*100:5.1f}% | T@5={t5*100:5.1f}%")
            summary[det_name]["mllml_matched768_subsets"][sub_name] = {"auc": a, "t5": t5}

    out_p = RES_DIR / "sota_bfree_dda_summary.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDone in {time.time()-t0:.1f}s. Saved {out_p}")


if __name__ == "__main__":
    main()
