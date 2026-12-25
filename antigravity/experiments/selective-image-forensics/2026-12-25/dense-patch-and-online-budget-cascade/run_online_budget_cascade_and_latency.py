"""
End-to-End Zero-Fake Patch-LSE + Label-Free Online Budget-Locked Cascade & Real RTX 5060 Latency Benchmark
(`antigravity/experiments/selective-image-forensics/2026-12-25/dense-patch-and-online-budget-cascade`)

Part A (Multi-Suite Zero-Leakage Online Cascade Audit, 50 random calibration/stream splits per suite):
  Compares at exact target alpha=5% Split Conformal (k = ceil((n_cal+1)(1-alpha))) and nominal B=20% call budget:
    1. Raw-Static-Margin20       (5c_RawMean, static Fold-A margin width -> reveals OOD budget drift)
    2. Raw-OnlineBudget20        (5c_RawMean + label-free online budget tracker w_{t+1}=max(0, w_t+eta*(B-c_t)))
    3. PatchLSE-Static-Margin20  (5c_LSE50, static Fold-A margin width)
    4. PatchLSE-OnlineBudget20   (5c_LSE50 + label-free online budget tracker — OUR UNIFIED ZERO-FAKE SYSTEM)
    5. PatchTop2-OnlineBudget20  (5c_Top2  + label-free online budget tracker)
    6. PatchLSE-Random20         (exact 20% random escalation baseline)
  Plus standalone PE-Core-L and PE-Core-bigG baselines.
  Evaluated across ALL 4 zero-confound suites:
    - wx_post_real_mobile (199 genuine mobile WeChat pairs)
    - of_reddit_sq768_jpeg (200 exact 768x768 native JPEG pairs)
    - aivr_sq768_png (142 exact 768x768 native PNG pairs)
    - wildfake_sq768_jpeg (200 exact 768x768 native JPEG pairs)

Part B (True Resident RTX 5060 End-to-End Latency Measurement):
  Exact realistic 5%-fake WeChat stream (80 images: 76 real + 4 fake, matching Codex's latency_resident protocol).
  Both PE-Core-L-14-336 and PE-Core-bigG-14-448 vision towers resident in FP16 on RTX 5060;
  timed from JPEG disk decode through 5-crop, pooling, online routing, conditional bigG call, and decision.
  Also verifies min cosine similarity > 0.9995 against cached embeddings.
"""

from __future__ import annotations

import csv
import gc
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("HF_HOME", r"D:\research\cache\hf")
os.environ.setdefault("TORCH_HOME", r"D:\research\cache\torch")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

VFM_ROOT = Path(r"D:\research\vfm-risk-forensics")
sys.path.insert(0, str(VFM_ROOT / "pydeps"))
sys.path.insert(0, str(VFM_ROOT / "src"))
sys.path.append(r"D:\source-event-study\venv\Lib\site-packages")

import numpy as np
import torch
import open_clip
from PIL import Image

from degradations import five_native_crops
from eval_external_screenshots import load_pebigg_vision_only

OUT_DIR = Path(__file__).resolve().parent
SCRATCH_DIR = Path(r"D:\research\cache\antigravity_scratch_20261225")
FEAT_DIR = VFM_ROOT / "features"


def l2_norm(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12, None)


def std_conformal_quantile(scores: np.ndarray, alpha: float = 0.05) -> float:
    s = np.sort(np.asarray(scores, dtype=np.float64))
    n = len(s)
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return float("inf")
    return float(s[max(0, k - 1)])


def ppv_at_pi(tpr: float, fpr: float, pi: float = 0.05) -> float:
    denom = pi * tpr + (1.0 - pi) * fpr
    return float((pi * tpr) / denom) if denom > 1e-12 else 0.0


def lse(cs: np.ndarray, tau: float = 50.0) -> np.ndarray:
    m = cs.max(axis=1, keepdims=True)
    return m[:, 0] + np.log(np.mean(np.exp(tau * (cs - m)), axis=1)) / tau


def extract_mode_score(z5: np.ndarray, w: np.ndarray, mode: str) -> np.ndarray:
    z5 = l2_norm(z5.astype(np.float64))
    if mode == "raw":
        return l2_norm(z5.mean(axis=1)) @ w
    cs = np.einsum("ncd,d->nc", z5, w)
    if mode == "lse50":
        return lse(cs, 50.0)
    if mode == "top2":
        return np.mean(np.sort(cs, axis=1)[:, -2:], axis=1)
    raise ValueError(mode)


def run_online_budget_stream(
    s1_stream: np.ndarray,
    s2_stream: np.ndarray,
    center: float,
    w_init: float,
    target_budget: float = 0.20,
    eta: float = 0.25,
    online: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Label-free online dual budget tracker:
      c_t = I(|s1_t - center| <= w_t)
      w_{t+1} = max(0, w_t + eta * (B - c_t))   (uses ZERO test labels!)
    When called, returns Stage-2 score s2_t; otherwise retains Stage-1 score s1_t.
    """
    T = len(s1_stream)
    w_t = float(w_init)
    calls = np.zeros(T, dtype=bool)
    out_scores = np.empty(T, dtype=np.float64)
    for t in range(T):
        dist = abs(float(s1_stream[t]) - center)
        c_t = dist <= w_t
        calls[t] = c_t
        out_scores[t] = s2_stream[t] if c_t else s1_stream[t]
        if online:
            w_t = max(0.0, w_t + eta * (target_budget - (1.0 if c_t else 0.0)))
    return out_scores, calls


def eval_part_a_cascades():
    sq = dict(np.load(SCRATCH_DIR / "sq768_stage2_pe_and_bigg_v1.npz", allow_pickle=True))
    pe_r4 = dict(np.load(SCRATCH_DIR / "pe_l_active_probes_v1.npz", allow_pickle=True))
    bg_r4 = dict(np.load(SCRATCH_DIR / "pe_bigg_active_probes_v1.npz", allow_pickle=True))
    w_l = np.load(FEAT_DIR / "pe_say_directions.npz")["w_say"].astype(np.float64)
    w_l /= np.linalg.norm(w_l)
    w_g = np.load(FEAT_DIR / "pebigg_say_directions.npz")["w_say"].astype(np.float64)
    w_g /= np.linalg.norm(w_g)

    wx_man = json.loads((VFM_ROOT / "data/real_wechat_200/matched_manifest.json").read_text(encoding="utf-8"))
    wx_y = np.array([int(r["label"]) for r in wx_man], dtype=np.int64)

    # Fold-A authentic reference scores (`real_ref_q75_90`, strictly ZERO fake labels & ZERO test overlap)
    # Used ONLY to set static Fold-A margin width w0 (for Static vs Online comparison) & ref scaling!
    ref_l_z5 = pe_r4["real_ref_q75__z_orig_5crops"][list(range(0, 30)) + list(range(60, 90)) + list(range(120, 150))]
    ref_g_z5 = bg_r4["real_ref_q75__z_orig_5crops"]

    suites = {
        "wx_post_real_mobile": (pe_r4["wx_post__z_orig_5crops"], bg_r4["wx_post__z_orig_5crops"], wx_y, 40),
        "of_reddit_sq768_jpeg": (
            sq["pe__of_reddit_sq768_jpeg"],
            sq["pebigg__of_reddit_sq768_jpeg"],
            np.array([0] * 100 + [1] * 100, dtype=np.int64),
            40,
        ),
        "aivr_sq768_png": (
            sq["pe__aivr_sq768_png"],
            sq["pebigg__aivr_sq768_png"],
            np.array([0] * 71 + [1] * 71, dtype=np.int64),
            30,
        ),
        "wildfake_sq768_jpeg": (
            sq["pe__wildfake_sq768_jpeg"],
            sq["pebigg__wildfake_sq768_jpeg"],
            np.array([0] * 100 + [1] * 100, dtype=np.int64),
            40,
        ),
    }

    # Precompute Fold-A reference standardization & static margin width w0 for each score mode
    ref_params = {}
    for mode in ["raw", "lse50", "top2"]:
        rl = extract_mode_score(ref_l_z5, w_l, mode)
        rg = extract_mode_score(ref_g_z5, w_g, mode)
        ml, sl = float(rl.mean()), max(float(rl.std()), 1e-6)
        mg, sg = float(rg.mean()), max(float(rg.std()), 1e-6)
        zl = (rl - ml) / sl
        tau_ref_l = std_conformal_quantile(zl, 0.05)
        w0 = float(np.quantile(np.abs(zl - tau_ref_l), 0.20))
        ref_params[mode] = {"ml": ml, "sl": sl, "mg": mg, "sg": sg, "tau_ref_l": tau_ref_l, "w0": w0}

    strategies = [
        ("PE-L_Raw", "raw", "stage1_only"),
        ("PE-L_LSE50", "lse50", "stage1_only"),
        ("Raw-Static-M20", "raw", "static"),
        ("Raw-OnlineB20", "raw", "online"),
        ("PatchLSE-Static-M20", "lse50", "static"),
        ("PatchLSE-OnlineB20", "lse50", "online"),
        ("PatchTop2-OnlineB20", "top2", "online"),
        ("PatchLSE-Random20", "lse50", "random"),
        ("bigG_Raw", "raw", "stage2_only"),
        ("bigG_LSE50", "lse50", "stage2_only"),
    ]

    summary = {}
    rows = []
    lines = []
    lines.append("=" * 124)
    lines.append("PART A: ZERO-FAKE PATCH-LSE + LABEL-FREE ONLINE BUDGET-LOCKED CASCADE (50 RANDOM CALIBRATION/STREAM SPLITS)")
    lines.append("Target alpha=5% exact Split Conformal (k=ceil((n_cal+1)*0.95)), Target Stage-2 Call Budget B=20.0%")
    lines.append("=" * 124)

    for sname, (zl5, zg5, y, n_cal) in suites.items():
        idx_r = np.where(y == 0)[0]
        idx_f = np.where(y == 1)[0]
        scores_by_mode = {}
        for mode in ["raw", "lse50", "top2"]:
            rp = ref_params[mode]
            s1 = (extract_mode_score(zl5, w_l, mode) - rp["ml"]) / rp["sl"]
            s2 = (extract_mode_score(zg5, w_g, mode) - rp["mg"]) / rp["sg"]
            scores_by_mode[mode] = (s1, s2)

        lines.append(f"\n--- Suite: {sname} (n_real={len(idx_r)}, n_fake={len(idx_f)}, n_cal={n_cal}) ---")
        lines.append(
            f"  {'Strategy':22s} | {'Call Rate (%)':15s} | {'Real-Only Call':14s} | "
            f"{'Held-Out FPR':14s} | {'Held-Out TPR':14s} | {'PPV(pi=5%)':10s}"
        )
        summary[sname] = {}
        for st_name, mode, kind in strategies:
            s1_all, s2_all = scores_by_mode[mode]
            rp = ref_params[mode]
            rng = np.random.default_rng(20261225)
            fprs, tprs, calls_all, calls_real, ppvs = [], [], [], [], []
            for _ in range(50):
                perm_r = rng.permutation(idx_r)
                cal_r, te_r = perm_r[:n_cal], perm_r[n_cal:]
                # Joint realistic test stream: shuffled held-out reals + fakes
                te_idx = np.concatenate([te_r, idx_f])
                rng.shuffle(te_idx)
                te_y = y[te_idx]

                # Center of Stage-1 boundary set strictly on calibration reals (ZERO test labels!)
                tau1_cal = std_conformal_quantile(s1_all[cal_r], 0.05)

                if kind == "stage1_only":
                    tau = tau1_cal
                    sc_te = s1_all[te_idx]
                    c_te = np.zeros(len(te_idx), dtype=bool)
                elif kind == "stage2_only":
                    tau = std_conformal_quantile(s2_all[cal_r], 0.05)
                    sc_te = s2_all[te_idx]
                    c_te = np.ones(len(te_idx), dtype=bool)
                elif kind == "static":
                    # Calibrate joint cascade score strictly on cal_r using Fold-A static width w0
                    c_cal = np.abs(s1_all[cal_r] - tau1_cal) <= rp["w0"]
                    sc_cal = np.where(c_cal, s2_all[cal_r], s1_all[cal_r])
                    tau = std_conformal_quantile(sc_cal, 0.05)
                    sc_te, c_te = run_online_budget_stream(
                        s1_all[te_idx], s2_all[te_idx], tau1_cal, rp["w0"], 0.20, 0.25, online=False
                    )
                elif kind == "online":
                    # Calibrate joint cascade score strictly on cal_r at target 20% empirical cal width
                    # (so cal distribution matches target 20% Stage-2 rate without touching test labels!)
                    w_cal = float(np.quantile(np.abs(s1_all[cal_r] - tau1_cal), 0.20))
                    c_cal = np.abs(s1_all[cal_r] - tau1_cal) <= w_cal
                    sc_cal = np.where(c_cal, s2_all[cal_r], s1_all[cal_r])
                    tau = std_conformal_quantile(sc_cal, 0.05)
                    # Start online tracker from Fold-A w0 (to stress-test real OOD self-correction!)
                    sc_te, c_te = run_online_budget_stream(
                        s1_all[te_idx], s2_all[te_idx], tau1_cal, rp["w0"], 0.20, 0.25, online=True
                    )
                elif kind == "random":
                    # Exact 20% random escalation on both cal and test
                    c_cal = rng.random(len(cal_r)) < 0.20
                    sc_cal = np.where(c_cal, s2_all[cal_r], s1_all[cal_r])
                    tau = std_conformal_quantile(sc_cal, 0.05)
                    c_te = rng.random(len(te_idx)) < 0.20
                    sc_te = np.where(c_te, s2_all[te_idx], s1_all[te_idx])
                else:
                    raise ValueError(kind)

                fpr = float(np.mean(sc_te[te_y == 0] > tau))
                tpr = float(np.mean(sc_te[te_y == 1] > tau))
                fprs.append(fpr)
                tprs.append(tpr)
                calls_all.append(float(np.mean(c_te)))
                calls_real.append(float(np.mean(c_te[te_y == 0])))
                ppvs.append(ppv_at_pi(tpr, fpr, 0.05))

            rec = {
                "suite": sname,
                "strategy": st_name,
                "call_mean": round(float(np.mean(calls_all)), 6),
                "call_std": round(float(np.std(calls_all)), 6),
                "real_call_mean": round(float(np.mean(calls_real)), 6),
                "fpr_mean": round(float(np.mean(fprs)), 6),
                "fpr_std": round(float(np.std(fprs)), 6),
                "tpr_mean": round(float(np.mean(tprs)), 6),
                "tpr_std": round(float(np.std(tprs)), 6),
                "ppv5_mean": round(float(np.mean(ppvs)), 6),
            }
            rows.append(rec)
            summary[sname][st_name] = rec
            lines.append(
                f"  {st_name:22s} | {rec['call_mean']*100:5.2f} +/- {rec['call_std']*100:4.2f}% | "
                f"{rec['real_call_mean']*100:12.2f}% | "
                f"{rec['fpr_mean']*100:5.2f} +/- {rec['fpr_std']*100:4.2f}% | "
                f"{rec['tpr_mean']*100:5.2f} +/- {rec['tpr_std']*100:4.2f}% | "
                f"{rec['ppv5_mean']*100:9.2f}%"
            )

    return summary, rows, lines, ref_params


@torch.inference_mode()
def infer_5crops_tensor(model, image: Image.Image, crop_size: int) -> np.ndarray:
    arr = np.stack([np.asarray(c, dtype=np.uint8) for c in five_native_crops(image, crop_size)], axis=0)
    x = torch.from_numpy(arr).to("cuda").permute(0, 3, 1, 2).to(torch.float16).div_(255.0).sub_(0.5).div_(0.5)
    with torch.autocast("cuda", dtype=torch.float16):
        z = torch.nn.functional.normalize(model(x).float(), dim=-1)
    return z.cpu().numpy().astype(np.float64)


def run_part_b_resident_latency(ref_params: dict):
    """Real RTX 5060 end-to-end resident latency on 80 WeChat images (76 real + 4 fake = 5% fake prevalence)."""
    print("\n=== PART B: Measuring TRUE Resident RTX 5060 Latency on 80 Real WeChat Images (76R / 4F) ===", flush=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    wx_man = json.loads((VFM_ROOT / "data/real_wechat_200/matched_manifest.json").read_text(encoding="utf-8"))
    y = np.array([int(r["label"]) for r in wx_man], dtype=np.int64)
    rng = np.random.default_rng(20261222)  # exact same seed & 76R/4F protocol as Codex latency_resident!
    ix = np.r_[rng.choice(np.flatnonzero(y == 0), 76, False), rng.choice(np.flatnonzero(y == 1), 4, False)]
    rng.shuffle(ix)

    # Calibration thresholds fitted on the 23 remaining WeChat reals? Even cleaner: use exact Fold-A ref_params
    # + cal threshold from the 23 unused WeChat reals (0 overlap with the 80 timed images!)
    unused_r = np.setdiff1d(np.flatnonzero(y == 0), ix)
    pe_r4 = dict(np.load(SCRATCH_DIR / "pe_l_active_probes_v1.npz", allow_pickle=True))
    bg_r4 = dict(np.load(SCRATCH_DIR / "pe_bigg_active_probes_v1.npz", allow_pickle=True))
    w_l = np.load(FEAT_DIR / "pe_say_directions.npz")["w_say"].astype(np.float64); w_l /= np.linalg.norm(w_l)
    w_g = np.load(FEAT_DIR / "pebigg_say_directions.npz")["w_say"].astype(np.float64); w_g /= np.linalg.norm(w_g)

    # Pre-fit routing centers & decision thresholds strictly on unused WeChat reals (n=23, ZERO test overlap)
    cfg = {}
    for mode in ["raw", "lse50"]:
        rp = ref_params[mode]
        s1_cal = (extract_mode_score(pe_r4["wx_post__z_orig_5crops"][unused_r], w_l, mode) - rp["ml"]) / rp["sl"]
        s2_cal = (extract_mode_score(bg_r4["wx_post__z_orig_5crops"][unused_r], w_g, mode) - rp["mg"]) / rp["sg"]
        tau1 = std_conformal_quantile(s1_cal, 0.05)
        w_cal = float(np.quantile(np.abs(s1_cal - tau1), 0.20))
        sc_cal = np.where(np.abs(s1_cal - tau1) <= w_cal, s2_cal, s1_cal)
        tau_joint = std_conformal_quantile(sc_cal, 0.05)
        cfg[mode] = {
            "ml": rp["ml"], "sl": rp["sl"], "mg": rp["mg"], "sg": rp["sg"],
            "center": tau1, "w0": rp["w0"], "tau_joint": tau_joint,
        }

    # Load BOTH vision towers resident in FP16 on RTX 5060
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

    # Warmup + cosine verification against cached features
    im0 = Image.open(VFM_ROOT / "data/real_wechat_200/images" / wx_man[ix[0]]["wx_saved_filename"]).convert("RGB")
    for _ in range(3):
        infer_5crops_tensor(l_model, im0, 336)
        infer_5crops_tensor(g_model, im0, 448)

    wx_ref = dict(np.load(VFM_ROOT / "features/real_wechat_200_all_models.npz", allow_pickle=True))
    cos_vals = []
    for i in ix[:3]:
        im = Image.open(VFM_ROOT / "data/real_wechat_200/images" / wx_man[i]["wx_saved_filename"]).convert("RGB")
        zl5 = infer_5crops_tensor(l_model, im, 336)
        zg5 = infer_5crops_tensor(g_model, im, 448)
        cos_vals.append(float(l2_norm(zl5.mean(axis=0)) @ l2_norm(wx_ref["pe_wx"][i].astype(np.float64))))
        cos_vals.append(float(l2_norm(zg5.mean(axis=0)) @ l2_norm(wx_ref["pebigg_wx"][i].astype(np.float64))))
    min_cos = float(min(cos_vals))
    print(f"  [CHECK] Resident tower cosine vs cached WeChat embeddings: min={min_cos:.6f}", flush=True)
    assert min_cos > 0.9995, f"Cosine mismatch: {cos_vals}"

    lat_strategies = [
        "PE-L_LSE50",
        "bigG_LSE50",
        "Raw-Static-M20",
        "Raw-OnlineB20",
        "PatchLSE-OnlineB20",
        "PatchLSE-Random20",
    ]
    # Maintain persistent online width w_t per online strategy across the 80-image stream
    w_state = {
        "Raw-OnlineB20": cfg["raw"]["w0"],
        "PatchLSE-OnlineB20": cfg["lse50"]["w0"],
    }
    rng_rand = np.random.default_rng(20261225)
    rand_draws = rng_rand.random(len(ix)) < 0.20

    def score_one(z5: np.ndarray, w_vec: np.ndarray, mode: str, mu: float, sd: float) -> float:
        if mode == "raw":
            val = float(l2_norm(z5.mean(axis=0)) @ w_vec)
        else:
            cs = z5 @ w_vec
            m = float(cs.max())
            val = m + math.log(float(np.mean(np.exp(50.0 * (cs - m))))) / 50.0
        return (val - mu) / sd

    raw_rows = []
    for pos, img_idx in enumerate(ix):
        img_path = VFM_ROOT / "data/real_wechat_200/images" / wx_man[img_idx]["wx_saved_filename"]
        order = rng.permutation(lat_strategies)
        for st in order:
            torch.cuda.synchronize()
            t_s = time.perf_counter()
            with Image.open(img_path) as raw_im:
                im = raw_im.convert("RGB")
            called = False
            if st == "bigG_LSE50":
                zg = infer_5crops_tensor(g_model, im, 448)
                sg = score_one(zg, w_g, "lse50", cfg["lse50"]["mg"], cfg["lse50"]["sg"])
                _ = sg > cfg["lse50"]["tau_joint"]
                called = True
            elif st == "PE-L_LSE50":
                zl = infer_5crops_tensor(l_model, im, 336)
                sl = score_one(zl, w_l, "lse50", cfg["lse50"]["ml"], cfg["lse50"]["sl"])
                _ = sl > cfg["lse50"]["center"]
            else:
                mode = "raw" if st.startswith("Raw") else "lse50"
                c = cfg[mode]
                zl = infer_5crops_tensor(l_model, im, 336)
                sl = score_one(zl, w_l, mode, c["ml"], c["sl"])
                if st.endswith("Random20"):
                    called = bool(rand_draws[pos])
                elif st.endswith("Static-M20"):
                    called = abs(sl - c["center"]) <= c["w0"]
                else:
                    called = abs(sl - c["center"]) <= w_state[st]
                    w_state[st] = max(0.0, w_state[st] + 0.25 * (0.20 - (1.0 if called else 0.0)))
                if called:
                    zg = infer_5crops_tensor(g_model, im, 448)
                    sf = score_one(zg, w_g, mode, c["mg"], c["sg"])
                else:
                    sf = sl
                _ = sf > c["tau_joint"]
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t_s) * 1000.0
            raw_rows.append({"strategy": st, "pos": pos, "label": int(y[img_idx]), "ms": ms, "called": bool(called)})
        if (pos + 1) % 20 == 0:
            print(f"  Timed {pos+1}/80 WeChat stream images...", flush=True)

    peak_mb = torch.cuda.max_memory_allocated() / 1e6
    del l_model, g_model
    gc.collect()
    torch.cuda.empty_cache()

    lat_summary = []
    bigg_mean = float(np.mean([r["ms"] for r in raw_rows if r["strategy"] == "bigG_LSE50"]))
    lines = []
    lines.append("\n" + "=" * 124)
    lines.append("PART B: TRUE END-TO-END RESIDENT RTX 5060 LATENCY (80 REAL WECHAT IMAGES: 76 REAL / 4 FAKE = 5% PREVALENCE)")
    lines.append(f"Both towers resident in FP16 | min_cos={min_cos:.6f} | peak_vram={peak_mb:.1f} MB | JPEG decode -> final verdict")
    lines.append("=" * 124)
    lines.append(f"  {'Strategy':22s} | {'Mean ms':9s} | {'p50 ms':9s} | {'p95 ms':9s} | {'Call Rate':10s} | {'Speedup vs bigG':15s}")
    for st in lat_strategies:
        sub = [r for r in raw_rows if r["strategy"] == st]
        ms_arr = np.array([r["ms"] for r in sub], dtype=np.float64)
        cr = float(np.mean([r["called"] for r in sub]))
        sp = bigg_mean / float(ms_arr.mean())
        rec = {
            "strategy": st,
            "n": len(sub),
            "mean_ms": round(float(ms_arr.mean()), 2),
            "p50_ms": round(float(np.percentile(ms_arr, 50)), 2),
            "p95_ms": round(float(np.percentile(ms_arr, 95)), 2),
            "realized_call_rate": round(cr, 4),
            "speedup_vs_bigg": round(sp, 2),
        }
        lat_summary.append(rec)
        lines.append(
            f"  {st:22s} | {rec['mean_ms']:9.1f} | {rec['p50_ms']:9.1f} | {rec['p95_ms']:9.1f} | "
            f"{rec['realized_call_rate']*100:9.2f}% | {rec['speedup_vs_bigg']:14.2f}x"
        )
    return lat_summary, lines, {"min_cos": min_cos, "peak_vram_mb": round(peak_mb, 1)}


def main():
    t0 = time.perf_counter()
    part_a_sum, part_a_rows, part_a_lines, ref_params = eval_part_a_cascades()
    lat_sum, lat_lines, env_info = run_part_b_resident_latency(ref_params)

    full_report = "\n".join(part_a_lines + lat_lines) + "\n"
    print("\n" + full_report, flush=True)

    (OUT_DIR / "online_cascade_and_latency_report.txt").write_bytes(full_report.encode("utf-8"))
    (OUT_DIR / "online_cascade_and_latency_summary.json").write_bytes(
        (json.dumps({"part_a": part_a_sum, "part_b_latency": lat_sum, "env": env_info}, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    )
    with (OUT_DIR / "online_cascade_50splits.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(part_a_rows[0].keys()))
        w.writeheader()
        w.writerows(part_a_rows)
    with (OUT_DIR / "latency_resident_80wechat.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(lat_sum[0].keys()))
        w.writeheader()
        w.writerows(lat_sum)
    print(f"Completed Part A + Part B in {time.perf_counter()-t0:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
