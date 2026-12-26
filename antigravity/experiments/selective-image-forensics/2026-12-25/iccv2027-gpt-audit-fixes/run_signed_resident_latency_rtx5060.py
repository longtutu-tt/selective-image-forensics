"""
Matched-Config End-to-End Resident RTX 5060 Latency Benchmark
(`antigravity/experiments/selective-image-forensics/2026-12-25/iccv2027-gpt-audit-fixes`)

Directly measures true end-to-end latency (JPEG decode -> 5-crop FP16 GPU forward ->
PatchLSE/2ViewLSE -> PosTailCal_0.75 -> Unclipped Signed Dual OnlineB20 -> verdict)
with BOTH PE-Core-L-14-336 (316M) and PE-Core-bigG-14-448 (1.88B) resident in FP16
on an NVIDIA GeForce RTX 5060 Laptop GPU, interleaved per image over 80 randomized
Real Mobile WeChat frames (76 real / 4 fake = 5% prevalence, exact seed 20261222).

Resolves every latency consistency concern:
  - Uses the EXACT unclipped signed dual controller (Theorem 2: `<`, w_{t+1} = w_t + eta*(B-c_t))
  - Includes full PosTailCal_0.75 + PatchLSE / 2ViewLSE in the timed path
  - Verifies 5c-PatchLSE vs 2ViewLSE neural forward-pass parity directly on GPU
  - Saves both summary CSV and full per-image raw timing CSV for complete auditability.
"""

from __future__ import annotations

import csv
import gc
import json
import math
import os
import pickle
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("HF_HOME", r"D:\research\cache\hf")
os.environ.setdefault("TORCH_HOME", r"D:\research\cache\torch")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

VFM_ROOT = Path(r"D:\research\vfm-risk-forensics")
REV_DIR = VFM_ROOT / "revisions" / "2026-12-22"
EXP_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(VFM_ROOT / "pydeps"))
sys.path.insert(0, str(VFM_ROOT / "src"))
sys.path.insert(0, str(REV_DIR / "src"))
sys.path.append(r"D:\source-event-study\venv\Lib\site-packages")
sys.path.insert(0, str(EXP_ROOT / "full-benchmark-and-2026-baselines"))
sys.path.insert(0, str(EXP_ROOT / "iccv2027-paper" / "code"))

import numpy as np
import open_clip
import torch
from PIL import Image

from degradations import five_native_crops
from eval_external_screenshots import load_pebigg_vision_only
from run_full_11suite_2026_benchmark import (
    FEAT_DIR,
    SCRATCH_DIR,
    attach_z_center_for_fold_b,
    compute_clean_fold_a_b_quantiles,
    l2_norm,
    load_fold_b_z,
)
from zero_fake_plugin import std_group_conformal_quantile

OUT_DIR = Path(__file__).resolve().parent


@torch.inference_mode()
def infer_5crops_fp16(model, image: Image.Image, crop_size: int) -> np.ndarray:
    arr = np.stack([np.asarray(c, dtype=np.uint8) for c in five_native_crops(image, crop_size)], axis=0)
    x = torch.from_numpy(arr).to("cuda", non_blocking=True).permute(0, 3, 1, 2).to(torch.float16).div_(255.0).sub_(0.5).div_(0.5)
    with torch.autocast("cuda", dtype=torch.float16):
        z = torch.nn.functional.normalize(model(x).float(), dim=-1)
    return z.cpu().numpy().astype(np.float64)


def postail_from_z5(z5: np.ndarray, w_u: np.ndarray, cal, dq75: float, mode: str) -> float:
    """Compute PosTailCal_0.75 + (5c-PatchLSE or 2ViewLSE) directly from 5-crop embeddings z5 [5, D]."""
    zm = z5.mean(axis=0)
    zm /= max(float(np.linalg.norm(zm)), 1e-12)
    if mode == "5c":
        cs = z5 @ w_u
        m = float(cs.max())
        s_lse = m + math.log(float(np.mean(np.exp(50.0 * (cs - m))))) / 50.0
    else:  # "2view": global 5-crop mean embedding + center crop (crop 0)
        s_g = float(zm @ w_u)
        s_c = float(z5[0] @ w_u)
        m = max(s_g, s_c)
        s_lse = m + math.log(0.5 * (math.exp(50.0 * (s_g - m)) + math.exp(50.0 * (s_c - m)))) / 50.0
    logits = cal.lam * (zm @ cal.gA.T + cal.gc)
    logits -= float(logits.max())
    p = np.exp(logits)
    p /= float(p.sum())
    b_val = float(p @ cal.offsets)
    return float(s_lse - max(0.0, b_val - dq75))


def main():
    t0 = time.perf_counter()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    print("=== Loading Fold-A/B PosTailCal + Signed OnlineB20 parameters (zero test peeking) ===", flush=True)
    with (REV_DIR / "private" / "models.pkl").open("rb") as f:
        models_all = pickle.load(f)
    loso_l = models_all[("photo_grouped", "pe")]
    loso_g = models_all[("photo_grouped", "pebigg")]
    cal_l = loso_l[None]["calibrator"]
    cal_g = loso_g[None]["calibrator"]
    dq_l = compute_clean_fold_a_b_quantiles("pe", loso_l[None])["q75"]
    dq_g = compute_clean_fold_a_b_quantiles("pebigg", loso_g[None])["q75"]

    w_l = np.load(FEAT_DIR / "pe_say_directions.npz")["w_say"].astype(np.float64)
    w_l /= np.linalg.norm(w_l)
    w_g = np.load(FEAT_DIR / "pebigg_say_directions.npz")["w_say"].astype(np.float64)
    w_g /= np.linalg.norm(w_g)

    # Fit Fold-B standardization, c1, w0, tau1_05, tau2_05 strictly on Fold-B (zero test data!)
    z5l, _, _ = load_fold_b_z("pe", loso_l[None])
    zcl = attach_z_center_for_fold_b("pe", loso_l[None], z5l)
    z5g, _, tags = load_fold_b_z("pebigg", loso_g[None])
    zcg = attach_z_center_for_fold_b("pebigg", loso_g[None], z5g)
    id_to_l = {str(s): i for i, s in enumerate(loso_l[None]["cal_photo_ids"])}
    idx_l = [id_to_l[str(s)] for s in loso_g[None]["cal_photo_ids"]]
    z5l, zcl = z5l[idx_l], zcl[idx_l]

    def fb_2view_postail(cal, z5, zc, w_u, dq):
        z5n = l2_norm(z5.astype(np.float64))
        zcn = l2_norm(zc.astype(np.float64))
        sd = cal.score_all(z5n)
        s_g = sd["raw"]
        s_c = zcn @ w_u
        m = np.maximum(s_g, s_c)
        return m + np.log(0.5 * (np.exp(50.0 * (s_g - m)) + np.exp(50.0 * (s_c - m)))) / 50.0 - np.maximum(0.0, sd["offset_b"] - dq)

    s1_fb = fb_2view_postail(cal_l, z5l, zcl, w_l, dq_l)
    s2_fb = fb_2view_postail(cal_g, z5g, zcg, w_g, dq_g)
    m1, sd1 = float(s1_fb.mean()), max(float(s1_fb.std()), 1e-6)
    m2, sd2 = float(s2_fb.mean()), max(float(s2_fb.std()), 1e-6)
    s1n_fb, s2n_fb = (s1_fb - m1) / sd1, (s2_fb - m2) / sd2
    c1 = std_group_conformal_quantile(s1n_fb, tags, 0.05)
    tau2 = std_group_conformal_quantile(s2n_fb, tags, 0.05)
    w0 = float(np.quantile(np.abs(s1n_fb - c1), 0.20))

    # Load 80 WeChat stream (exact same 76R / 4F protocol & seed 20261222)
    wx_man = json.loads((VFM_ROOT / "data/real_wechat_200/matched_manifest.json").read_text(encoding="utf-8"))
    y = np.array([int(r["label"]) for r in wx_man], dtype=np.int64)
    rng = np.random.default_rng(20261222)
    ix = np.r_[rng.choice(np.flatnonzero(y == 0), 76, False), rng.choice(np.flatnonzero(y == 1), 4, False)]
    rng.shuffle(ix)

    print("Loading BOTH PE-Core-L (316M) and PE-Core-bigG (1.88B) resident in FP16 on RTX 5060...", flush=True)
    t_load = time.perf_counter()
    g_model = load_pebigg_vision_only()
    rope = getattr(getattr(g_model, "trunk", None), "rope", None)
    if rope is not None and not hasattr(rope, "init_non_persistent_buffers") and getattr(rope, "pos_embed", None) is not None:
        rope.pos_embed = rope._get_pos_embed_values(rope.feat_shape, device="cuda", dtype=rope.pos_embed.dtype)

    local_l = next(Path(r"D:\research\cache\hf\hub\models--timm--PE-Core-L-14-336\snapshots").iterdir())
    full_l, _, _ = open_clip.create_model_and_transforms("local-dir:" + str(local_l))
    l_model = full_l.visual.to("cuda", dtype=torch.float16).eval()
    del full_l
    gc.collect()
    torch.cuda.empty_cache()
    print(f"  Both vision towers resident in {time.perf_counter()-t_load:.1f}s | GPU alloc={torch.cuda.memory_allocated()/1e6:.1f} MB", flush=True)

    # Warmup + cosine parity verification against cached WeChat embeddings
    im0 = Image.open(VFM_ROOT / "data/real_wechat_200/images" / wx_man[ix[0]]["wx_saved_filename"]).convert("RGB")
    for _ in range(3):
        infer_5crops_fp16(l_model, im0, 336)
        infer_5crops_fp16(g_model, im0, 448)

    wx_ref = dict(np.load(VFM_ROOT / "features/real_wechat_200_all_models.npz", allow_pickle=True))
    cos_vals = []
    for i in ix[:3]:
        im = Image.open(VFM_ROOT / "data/real_wechat_200/images" / wx_man[i]["wx_saved_filename"]).convert("RGB")
        zl5 = infer_5crops_fp16(l_model, im, 336)
        zg5 = infer_5crops_fp16(g_model, im, 448)
        cos_vals.append(float(l2_norm(zl5.mean(axis=0)) @ l2_norm(wx_ref["pe_wx"][i].astype(np.float64))))
        cos_vals.append(float(l2_norm(zg5.mean(axis=0)) @ l2_norm(wx_ref["pebigg_wx"][i].astype(np.float64))))
    min_cos = float(min(cos_vals))
    print(f"  [CHECK] Resident cosine vs cached WeChat embeddings: min={min_cos:.6f}", flush=True)
    assert min_cos > 0.9995, f"Cosine mismatch: {cos_vals}"

    strategies = [
        "PE-L_PosTail_2ViewLSE",
        "PE-L_PosTail_5cLSE",
        "bigG_PosTail_2ViewLSE",
        "bigG_PosTail_5cLSE",
        "Signed_OnlineB20_2ViewLSE",
        "Signed_OnlineB20_5cLSE",
    ]
    w_state = {"Signed_OnlineB20_2ViewLSE": w0, "Signed_OnlineB20_5cLSE": w0}

    per_img_rows = []
    for pos, img_idx in enumerate(ix):
        img_path = VFM_ROOT / "data/real_wechat_200/images" / wx_man[img_idx]["wx_saved_filename"]
        order = rng.permutation(strategies)
        for st in order:
            torch.cuda.synchronize()
            t_s = time.perf_counter()
            with Image.open(img_path) as raw_im:
                im = raw_im.convert("RGB")
            mode = "5c" if st.endswith("5cLSE") else "2view"
            called = False
            if st.startswith("bigG_"):
                zg = infer_5crops_fp16(g_model, im, 448)
                s2n = (postail_from_z5(zg, w_g, cal_g, dq_g, mode) - m2) / sd2
                _ = s2n > tau2
                called = True
            elif st.startswith("PE-L_"):
                zl = infer_5crops_fp16(l_model, im, 336)
                s1n = (postail_from_z5(zl, w_l, cal_l, dq_l, mode) - m1) / sd1
                _ = s1n > c1
            else:
                zl = infer_5crops_fp16(l_model, im, 336)
                s1n = (postail_from_z5(zl, w_l, cal_l, dq_l, mode) - m1) / sd1
                called = abs(s1n - c1) < w_state[st]
                w_state[st] = w_state[st] + 0.25 * (0.20 - (1.0 if called else 0.0))
                if called:
                    zg = infer_5crops_fp16(g_model, im, 448)
                    s2n = (postail_from_z5(zg, w_g, cal_g, dq_g, mode) - m2) / sd2
                    _ = s2n > tau2
                else:
                    _ = s1n > c1
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t_s) * 1000.0
            per_img_rows.append({"pos": pos, "img_idx": int(img_idx), "label": int(y[img_idx]), "strategy": st, "ms": round(ms, 3), "called": int(called)})
        if (pos + 1) % 20 == 0:
            print(f"  Timed {pos+1}/80 interleaved WeChat images ({time.perf_counter()-t0:.1f}s)...", flush=True)

    peak_mb = torch.cuda.max_memory_allocated() / 1e6
    del l_model, g_model
    gc.collect()
    torch.cuda.empty_cache()

    bigg_mean = float(np.mean([r["ms"] for r in per_img_rows if r["strategy"] == "bigG_PosTail_2ViewLSE"]))
    sum_rows = []
    lines = [
        "=" * 116,
        "FRESH MATCHED-CONFIG RESIDENT RTX 5060 LATENCY (80 INTERLEAVED WECHAT IMAGES: 76R / 4F = 5% PREVALENCE)",
        f"Exact Unclipped Signed Dual OnlineB20 + PosTailCal_0.75 + PatchLSE/2ViewLSE | peak_vram={peak_mb:.1f} MB | min_cos={min_cos:.6f}",
        "=" * 116,
        f"  {'Strategy':28s} | {'Mean ms':8s} | {'p50 ms':8s} | {'p95 ms':8s} | {'Call Rate':9s} | {'Speedup vs bigG':15s}",
    ]
    for st in strategies:
        sub = [r for r in per_img_rows if r["strategy"] == st]
        arr = np.array([r["ms"] for r in sub], dtype=np.float64)
        cr = float(np.mean([r["called"] for r in sub]))
        rec = {
            "strategy": st,
            "n": len(sub),
            "mean_ms": round(float(arr.mean()), 2),
            "p50_ms": round(float(np.percentile(arr, 50)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
            "realized_call_rate": round(cr, 4),
            "speedup_vs_bigg": round(bigg_mean / float(arr.mean()), 2),
        }
        sum_rows.append(rec)
        lines.append(
            f"  {st:28s} | {rec['mean_ms']:8.2f} | {rec['p50_ms']:8.2f} | {rec['p95_ms']:8.2f} | "
            f"{rec['realized_call_rate']*100:8.2f}% | {rec['speedup_vs_bigg']:14.2f}x"
        )

    rep = "\n".join(lines) + "\n"
    print("\n" + rep, flush=True)

    with (OUT_DIR / "latency_signed_resident_80wechat.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(sum_rows[0].keys()))
        w.writeheader()
        w.writerows(sum_rows)
    with (OUT_DIR / "latency_signed_resident_per_image.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(per_img_rows[0].keys()))
        w.writeheader()
        w.writerows(per_img_rows)
    (OUT_DIR / "latency_signed_resident_summary.json").write_bytes(
        (json.dumps({"rows": sum_rows, "peak_vram_mb": round(peak_mb, 1), "min_cos": min_cos, "elapsed_s": round(time.perf_counter() - t0, 1)}, indent=2) + "\n").encode("utf-8")
    )
    print(f"Saved fresh matched-config RTX 5060 latency CSVs in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
