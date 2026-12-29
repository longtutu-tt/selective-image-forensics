"""
P0 + P1 Closure Audit for ICCV 2027 Submission
(`antigravity/experiments/selective-image-forensics/2026-12-25/iccv2027-gpt-audit-fixes`)

Executes 4 rigorous, zero-leakage empirical closures strictly following COMPUTE_ENVIRONMENT_POLICY.md
(local RTX 5060 low-VRAM <= 1.1 GB visual-only / block-streamed FP16; zero remote server interference):

  PART 1: True Two-Sided Unseen Modern Codecs (AVIF-50, AVIF-35, HEIC-40) on BOTH Authentic (400 CF-Orig)
          AND Synthetic images (all 500 WildFake fakes + all 139 MLLMGenSet 2026 fakes), plus completing
          all missing Table 12 cells (PE-L & SigLIP2-L Stress F1@50 and SigLIP2->bigG Mode B Asym 2/3% CF-W50).
  PART 2: Causal Authentic-Only Prototype-Expansion Ablation on Non-PE Google SigLIP2-L (adding ONLY 2
          authentic modern-codec conditions [AVIF-50, HEIC-40] on existing COCO prototypes + Fold-A authentic
          photos; ZERO Fold-B, ZERO test data, ZERO fakes; AVIF-35 remains strictly unseen quality).
  PART 3: Budget-Preserving Randomized Cooldown Audit (p_audit in {0%, 2%, 5%}) on 11 suites, 4-phase
          WeChat/XHS bursts, and an explicit adversarial cooldown-evasion attack stream.
  PART 4: Exact parity check for SigLIP2-L (ZS) Xiaohongshu frozen F/T (DOCCI) & Raw 11-T rounding.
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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("HF_HOME", r"D:\research\cache\hf")
os.environ.setdefault("TORCH_HOME", r"D:\research\cache\torch")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

VFM_ROOT = Path(r"D:\research\vfm-risk-forensics")
REV_DIR = VFM_ROOT / "revisions" / "2026-12-22"
EXP_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent
SCRATCH_DIR = Path(r"D:\research\cache\antigravity_scratch_20261225")

for p in [
    Path(r"D:\research\cache\pydeps_codecs"),
    VFM_ROOT / "pydeps",
    VFM_ROOT / "src",
    REV_DIR / "src",
    EXP_ROOT / "full-benchmark-and-2026-baselines",
    EXP_ROOT / "real-xiaohongshu-platform",
    EXP_ROOT / "iccv2027-paper" / "code",
]:
    sys.path.insert(0, str(p))
sys.path.append(r"D:\source-event-study\venv\Lib\site-packages")

import numpy as np
import open_clip
import pillow_avif  # noqa: F401
import pillow_heif
import pyarrow.parquet as pq
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

pillow_heif.register_heif_opener()

from degradations import five_native_crops
from eval_step1_continuous_cal import load_source_views
from extract_features_fast import _l2_norm_np
from extract_pebigg_streamed import load_pebigg_vision_cpu_fp16, run_streamed_5crop
from run_full_11suite_2026_benchmark import (
    ALL_11,
    CF_4,
    FEAT_DIR,
    SUITE_EXCLUDE,
    attach_z_center_for_fold_b,
    compute_clean_fold_a_b_quantiles,
    l2_norm,
    load_fold_b_z,
    load_suite_clean,
    pauc_1to5,
    score_method_from_z,
)
from run_kill_tests import SeeCalibrator
from zero_fake_plugin import (
    PosTailCalibrator,
    exact_subset_avg_conformal,
    std_conformal_quantile,
    std_group_conformal_quantile,
)

CODEC_SPECS = [
    ("cf_avif50", "AVIF", 50, {"speed": 6}),
    ("cf_avif35", "AVIF", 35, {"speed": 6}),
    ("cf_heic40", "HEIF", 40, {}),
]


def lse_beta(arr_2d: np.ndarray, beta: float = 50.0) -> np.ndarray:
    m = np.max(arr_2d, axis=1, keepdims=True)
    return m[:, 0] + np.log(np.mean(np.exp(beta * (arr_2d - m)), axis=1)) / beta


def f1_at_pi(tpr: float, fpr: float, pi: float = 0.50) -> float:
    tp = pi * tpr
    fp = (1.0 - pi) * fpr
    fn = pi * (1.0 - tpr)
    return float(2.0 * tp / (2.0 * tp + fp + fn)) if (2.0 * tp + fp + fn) > 0 else 0.0


def get_clean_fa_b(prefix: str, mp: dict) -> np.ndarray:
    cal = mp["calibrator"]
    fa_ids = set(str(x) for x in mp["fold_a_photo_ids"])
    zs = []
    for fn in [f"{prefix}_cal_real.npz", f"{prefix}_cal_extra_clean.npz"]:
        d = np.load(FEAT_DIR / fn, allow_pickle=True)
        m = np.isin(d["sample_id"].astype(str), list(fa_ids))
        if np.any(m):
            zs.append(d["z_5crop"][m].astype(np.float64))
    return cal.score_all(l2_norm(np.vstack(zs)))["offset_b"]


def transcode_one(args):
    raw, fmt, q, kw = args
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    buf = io.BytesIO()
    im.save(buf, format=fmt, quality=q, **kw)
    enc_bytes = buf.getvalue()
    im2 = Image.open(io.BytesIO(enc_bytes)).convert("RGB")
    im2.load()
    return im2, len(raw), len(enc_bytes)


@torch.no_grad()
def extract_visual_batches(
    model_id: str,
    dtype: torch.dtype,
    crop_size: int,
    img_groups: dict[str, list[Image.Image]],
    parity_imgs: list[Image.Image],
    parity_ref: np.ndarray,
    batch_imgs: int = 4,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Visual-only low-VRAM extractor (<1.1 GB VRAM) with exact parity check."""
    model, _, _ = open_clip.create_model_and_transforms(model_id)
    visual = model.visual
    del model
    gc.collect()
    visual = visual.to("cuda", dtype=dtype).eval()
    mean_t = torch.tensor((0.5, 0.5, 0.5), device="cuda", dtype=dtype).view(1, 3, 1, 1)
    std_t = torch.tensor((0.5, 0.5, 0.5), device="cuda", dtype=dtype).view(1, 3, 1, 1)

    def encode_list(imgs: list[Image.Image]) -> tuple[np.ndarray, np.ndarray]:
        z5_all, zm_all = [], []
        for s in range(0, len(imgs), batch_imgs):
            sub = imgs[s : s + batch_imgs]
            arrs = [np.stack([np.asarray(c, dtype=np.uint8) for c in five_native_crops(im, crop_size)], axis=0) for im in sub]
            arr = np.concatenate(arrs, axis=0)
            x = torch.from_numpy(arr).to("cuda", non_blocking=True).permute(0, 3, 1, 2).to(dtype).div_(255.0)
            x.sub_(mean_t).div_(std_t)
            z = visual(x)
            if isinstance(z, (tuple, list)):
                z = z[0]
            z = torch.nn.functional.normalize(z.float(), dim=-1).cpu().numpy().reshape(len(sub), 5, -1)
            assert np.isfinite(z).all()
            z5_all.append(z.astype(np.float32))
            zm_all.append(_l2_norm_np(z.mean(axis=1)).astype(np.float32))
        return np.concatenate(z5_all, axis=0), np.vstack(zm_all)

    _, zm_par = encode_list(parity_imgs)
    cos = np.sum(l2_norm(zm_par) * l2_norm(parity_ref[: len(parity_imgs)].astype(np.float64)), axis=1)
    print(
        f"  [PARITY {model_id}] n={len(parity_imgs)}, min_cos={cos.min():.6f}, mean_cos={cos.mean():.6f}, "
        f"peak_vram={torch.cuda.max_memory_allocated()//(1024**2)} MiB",
        flush=True,
    )
    assert float(cos.min()) > 0.9990, f"Parity failed: min_cos={cos.min():.6f}"

    out = {}
    for gname, imgs in img_groups.items():
        t1 = time.perf_counter()
        imgs = imgs() if callable(imgs) else imgs  # lazy decode: only one cohort resident in RAM
        out[gname] = encode_list(imgs)
        n_imgs = len(imgs)
        del imgs
        gc.collect()
        print(
            f"  [{model_id}] {gname} ({n_imgs} imgs) done in {time.perf_counter()-t1:.1f}s "
            f"(peak_vram={torch.cuda.max_memory_allocated()//(1024**2)} MiB)",
            flush=True,
        )

    del visual
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return out


def run_signed_pair_stream(
    s1n_r: np.ndarray,
    s2n_r: np.ndarray,
    s1n_f: np.ndarray,
    s2n_f: np.ndarray,
    c1: float,
    w0: float,
    tau1: float,
    tau2: float,
    B: float = 0.20,
    eta: float = 0.25,
    n_seeds: int = 25,
) -> dict:
    """Two-sided online signed cascade evaluation on mixed authentic + synthetic stream."""
    s1n = np.concatenate([s1n_r, s1n_f])
    s2n = np.concatenate([s2n_r, s2n_f])
    y = np.concatenate([np.zeros(len(s1n_r), dtype=int), np.ones(len(s1n_f), dtype=int)])
    fprs, tprs, f1s, calls = [], [], [], []
    for sd in range(n_seeds):
        perm = np.random.default_rng(202800 + sd).permutation(len(y))
        w = float(w0)
        fp = tp = n0 = n1 = cl = 0
        for idx in perm:
            call = 1 if (abs(float(s1n[idx]) - c1) < w) else 0
            cl += call
            pred = (1 if float(s2n[idx]) > tau2 else 0) if call else (1 if float(s1n[idx]) > tau1 else 0)
            if y[idx] == 0:
                n0 += 1
                fp += pred
            else:
                n1 += 1
                tp += pred
            w = w + eta * (B - call)
        fpr = fp / n0
        tpr = tp / n1
        fprs.append(fpr)
        tprs.append(tpr)
        f1s.append(f1_at_pi(tpr, fpr, 0.50))
        calls.append(cl / len(y))
    return {
        "fpr": float(np.mean(fprs)),
        "tpr": float(np.mean(tprs)),
        "f1_50": float(np.mean(f1s)),
        "call": float(np.mean(calls)),
    }


def run_signed_cf_only(s1n, s2n, c1, w0, tau1, tau2, B=0.20, eta=0.25, n_seeds=25) -> tuple[float, float]:
    fps, cls = [], []
    for sd in range(n_seeds):
        perm = np.random.default_rng(202600 + sd).permutation(len(s1n))
        w = float(w0)
        fp_c = cl_c = 0
        for idx in perm:
            call = 1 if (abs(float(s1n[idx]) - c1) < w) else 0
            cl_c += call
            pred = (1 if float(s2n[idx]) > tau2 else 0) if call else (1 if float(s1n[idx]) > tau1 else 0)
            fp_c += pred
            w = w + eta * (B - call)
        fps.append(fp_c / len(s1n))
        cls.append(cl_c / len(s1n))
    return float(np.mean(fps)), float(np.mean(cls))


def tpr_at_fpr(r_scores: np.ndarray, f_scores: np.ndarray, target_fpr: float = 0.05) -> float:
    sr = np.sort(np.asarray(r_scores, dtype=np.float64))
    n = len(sr)
    k = int(np.ceil((n + 1) * (1.0 - target_fpr)))
    tau = sr[min(n - 1, max(0, k - 1))]
    return float(np.mean(f_scores > tau))


def run_online_with_audit(
    s1n: np.ndarray,
    s2n: np.ndarray,
    y: np.ndarray,
    c1: float,
    w0: float,
    tau1: float,
    tau2: float,
    B: float = 0.20,
    eta: float = 0.25,
    audit_prob: float = 0.0,
    n_seeds: int = 25,
) -> dict:
    """
    Budget-preserving randomized audit:
      B_gray = (B - p_audit) / (1 - p_audit)
      g_t = I(|s1n_t - c1| < w_t),  w_{t+1} = w_t + eta * (B_gray - g_t)
      c_t = 1 if g_t == 1 or (Bernoulli(p_audit) == 1)
    Guarantees E[c_t | F_{t-1}] >= p_audit > 0 even during cooldown (w_t <= 0) while preserving
    overall expected call rate <= B + O(1/T).
    """
    b_gray = (B - audit_prob) / (1.0 - audit_prob) if audit_prob > 0.0 else B
    fprs, tprs, f1s, calls, eq5s = [], [], [], [], []
    for sd in range(n_seeds):
        rng = np.random.default_rng(202900 + sd)
        perm = rng.permutation(len(y))
        w = float(w0)
        fp = tp = n0 = n1 = cl = 0
        m_scores = np.empty(len(y), dtype=np.float64)
        for pos, idx in enumerate(perm):
            g_t = 1 if (abs(float(s1n[idx]) - c1) < w) else 0
            a_t = 1 if (audit_prob > 0.0 and g_t == 0 and rng.random() < audit_prob) else 0
            call = 1 if (g_t or a_t) else 0
            cl += call
            if call:
                pred = 1 if float(s2n[idx]) > tau2 else 0
                m_scores[pos] = float(s2n[idx]) - tau2
            else:
                pred = 1 if float(s1n[idx]) > tau1 else 0
                m_scores[pos] = float(s1n[idx]) - tau1
            if y[idx] == 0:
                n0 += 1
                fp += pred
            else:
                n1 += 1
                tp += pred
            w = w + eta * (b_gray - g_t)
        fpr = fp / n0
        tpr = tp / n1
        y_perm = y[perm]
        fprs.append(fpr)
        tprs.append(tpr)
        f1s.append(f1_at_pi(tpr, fpr, 0.50))
        calls.append(cl / len(y))
        eq5s.append(tpr_at_fpr(m_scores[y_perm == 0], m_scores[y_perm == 1], 0.05))
    return {
        "call": float(np.mean(calls)),
        "fpr": float(np.mean(fprs)),
        "tpr": float(np.mean(tprs)),
        "f1_50": float(np.mean(f1s)),
        "eq5": float(np.mean(eq5s)),
    }


def main():
    t0 = time.perf_counter()
    reals_cache = dict(np.load(SCRATCH_DIR / "unseen_modern_codecs_v1.npz", allow_pickle=True))
    fakes_cache_path = SCRATCH_DIR / "unseen_codecs_fakes_and_proto_v1.npz"

    # Load WildFake (500 fakes) and MLLMGenSet (139 fakes)
    tw = pq.read_table(VFM_ROOT / "data" / "wildfake.parquet")
    wf_lbl = np.array(tw["label"].to_pylist(), dtype=int)
    wf_f_mask = wf_lbl == 1
    wf_f_sids = np.array(tw["sample_id"].to_pylist())[wf_f_mask]
    wf_f_raws = [r for r, m in zip(tw["raw_bytes"].to_pylist(), wf_f_mask) if m]

    tm = pq.read_table(VFM_ROOT / "data" / "mllmgenset.parquet")
    ml_lbl = np.array(tm["label"].to_pylist(), dtype=int)
    ml_f_mask = ml_lbl == 1
    ml_f_sids = np.array(tm["sample_id"].to_pylist())[ml_f_mask]
    ml_f_raws = [r for r, m in zip(tm["raw_bytes"].to_pylist(), ml_f_mask) if m]

    assert len(wf_f_raws) == 500 and len(ml_f_raws) == 139

    # Verify exact alignment of clean WildFake & MLLMGenSet fakes vs cached features
    dwf_ref_bg = np.load(FEAT_DIR / "pebigg_wildfake_clean.npz", allow_pickle=True)
    dwf_ref_pl = np.load(FEAT_DIR / "pe_wildfake_clean.npz", allow_pickle=True)
    dwf_ref_sg = np.load(FEAT_DIR / "siglip2_wildfake_clean.npz", allow_pickle=True)
    wf_ref_idx = np.where(dwf_ref_bg["label"] == 1)[0]
    assert np.array_equal(wf_f_sids, dwf_ref_bg["sample_id"].astype(str)[wf_ref_idx])

    if not fakes_cache_path.exists():
        # Staged, memory-safe extraction: one cache file per model, lazily decoded cohorts (only one cohort
        # resident in host RAM at a time), and the 1.88B bigG trunk loaded BEFORE any image is decoded.
        print("=== EXTRACTING TWO-SIDED UNSEEN CODEC FAKES (500 WildFake + 139 MLLM) + SIGLIP2 PROTOS (STAGED) ===", flush=True)
        stage_path = {pfx: SCRATCH_DIR / f"unseen_twosided_stage_{pfx}_v1.npz" for pfx in ("pe", "siglip2", "pebigg")}
        fake_codec_stats: dict[str, dict] = {}

        def make_loader(key: str, raws_list: list[bytes], fmt: str | None, q: int | None, kw: dict | None):
            def _load() -> list[Image.Image]:
                t1 = time.perf_counter()
                if fmt is None:
                    return [Image.open(io.BytesIO(r)).convert("RGB") for r in raws_list]
                with ThreadPoolExecutor(max_workers=8) as ex:
                    res = list(ex.map(transcode_one, [(r, fmt, q, kw) for r in raws_list]))
                rb = np.array([x[1] for x in res], dtype=np.float64)
                eb = np.array([x[2] for x in res], dtype=np.float64)
                fake_codec_stats[key] = {
                    "median_orig_kib": float(np.median(rb) / 1024.0),
                    "median_enc_kib": float(np.median(eb) / 1024.0),
                    "median_ratio": float(np.median(rb / eb)),
                }
                print(
                    f"    transcoded {key} ({len(raws_list)} imgs): {fake_codec_stats[key]['median_orig_kib']:.1f} -> "
                    f"{fake_codec_stats[key]['median_enc_kib']:.1f} KiB ({fake_codec_stats[key]['median_ratio']:.2f}x) in {time.perf_counter()-t1:.1f}s",
                    flush=True,
                )
                return [x[0] for x in res]
            return _load

        fake_loaders = {}
        for dname, raws_list in [("wf", wf_f_raws), ("mllm", ml_f_raws)]:
            for cname, fmt, q, kw in CODEC_SPECS:
                key = f"{dname}_{cname}"
                fake_loaders[key] = make_loader(key, raws_list, fmt, q, kw)

        # Authentic-only COCO proto (150 rows -> matched to the 80 z_grid photos later) + 550 Fold-A photos (SigLIP2 only)
        tp = pq.read_table(VFM_ROOT / "data" / "real_proto.parquet")
        proto_raws_all = tp["raw_bytes"].to_pylist()
        proto_sids_all = np.array(tp["sample_id"].to_pylist())
        dw50_sig = np.load(SCRATCH_DIR / "siglip2_fa_webp50.npz", allow_pickle=True)
        fa_target_sids = list(dw50_sig["sample_id"].astype(str))
        fa_target_set = set(fa_target_sids)
        fa_raw_map = {}
        for fn in ["cal_real.parquet", "cal_extra_reals.parquet"]:
            tc = pq.read_table(VFM_ROOT / "data" / fn, columns=["sample_id", "raw_bytes"])
            for sid, rb in zip(tc["sample_id"].to_pylist(), tc["raw_bytes"].to_pylist()):
                if str(sid) in fa_target_set:
                    fa_raw_map[str(sid)] = rb
            del tc
        assert len(fa_raw_map) == len(fa_target_sids) == 550
        fa_raws_ordered = [fa_raw_map[s] for s in fa_target_sids]
        sig_extra_loaders = {"proto_clean": make_loader("proto_clean", proto_raws_all, None, None, None)}
        for cname, fmt, q, kw in [("avif50", "AVIF", 50, {"speed": 6}), ("heic40", "HEIF", 40, {})]:
            sig_extra_loaders[f"proto_{cname}"] = make_loader(f"proto_{cname}", proto_raws_all, fmt, q, kw)
            sig_extra_loaders[f"fa_{cname}"] = make_loader(f"fa_{cname}", fa_raws_ordered, fmt, q, kw)

        parity_imgs = [Image.open(io.BytesIO(r)).convert("RGB") for r in wf_f_raws[:20]]

        def save_stage(pfx: str, od: dict) -> None:
            sd = {"fake_codec_stats_json": json.dumps(fake_codec_stats)}
            for gname, (z5c, zm) in od.items():
                sd[f"{pfx}__{gname}__mean"] = zm.astype(np.float16)
                sd[f"{pfx}__{gname}__c0"] = z5c[:, 0, :].astype(np.float16)
            np.savez(stage_path[pfx], **sd)
            print(f"  [STAGE SAVED] {stage_path[pfx]} ({stage_path[pfx].stat().st_size/1e6:.1f} MB)", flush=True)

        # 1. PE-Core-L (FP16 visual-only)
        if not stage_path["pe"].exists():
            print("\n[1/3] Extracting PE-Core-L-14-336 (FP16) on 6 fake codec cohorts...", flush=True)
            out_pl = extract_visual_batches(
                "hf-hub:timm/PE-Core-L-14-336", torch.float16, 336, fake_loaders, parity_imgs,
                dwf_ref_pl["z_5crop"][wf_ref_idx[:20]], batch_imgs=4,
            )
            save_stage("pe", out_pl)
            del out_pl
            gc.collect()
        else:
            print(f"[1/3] [STAGE CACHE] {stage_path['pe']}", flush=True)

        # 2. Google SigLIP2-L-384 (BF16 visual-only) on 6 fake codec cohorts + authentic proto/FA expansion
        if not stage_path["siglip2"].exists():
            print("\n[2/3] Extracting Google SigLIP2-L-384 (BF16) on 6 fake cohorts + authentic proto/FA...", flush=True)
            sig_dir = Path(r"D:\research\cache\siglip2_l_384")
            sig_id = f"local-dir:{sig_dir}" if (sig_dir / "open_clip_model.safetensors").exists() else "hf-hub:timm/ViT-L-16-SigLIP2-384"
            out_sg = extract_visual_batches(
                sig_id, torch.bfloat16, 384, {**fake_loaders, **sig_extra_loaders}, parity_imgs,
                dwf_ref_sg["z_5crop"][wf_ref_idx[:20]], batch_imgs=4,
            )
            save_stage("siglip2", out_sg)
            del out_sg
            gc.collect()
        else:
            print(f"[2/3] [STAGE CACHE] {stage_path['siglip2']}", flush=True)

        # 3. PE-Core-bigG-14-448 (low-VRAM block-streamed FP16): load trunk FIRST, then decode one cohort at a time
        if not stage_path["pebigg"].exists():
            print("\n[3/3] Extracting PE-Core-bigG-14-448 (streamed FP16) on 6 fake codec cohorts...", flush=True)
            del fa_raws_ordered, fa_raw_map, sig_extra_loaders
            gc.collect()
            visual_bg = load_pebigg_vision_cpu_fp16()
            print("  bigG trunk loaded on CPU FP16.", flush=True)
            _, zm_par_bg = run_streamed_5crop(visual_bg, parity_imgs, img_chunk=20, blk_group=3, crop_bs=5)
            cos_bg = np.sum(l2_norm(zm_par_bg) * l2_norm(dwf_ref_bg["z_5crop"][wf_ref_idx[:20]].astype(np.float64)), axis=1)
            print(f"  [PARITY PE-Core-bigG] n=20, min_cos={cos_bg.min():.6f}, mean_cos={cos_bg.mean():.6f}", flush=True)
            assert float(cos_bg.min()) > 0.9990
            out_bg = {}
            for gname, loader in fake_loaders.items():
                t1 = time.perf_counter()
                imgs = loader()
                out_bg[gname] = run_streamed_5crop(visual_bg, imgs, img_chunk=50, blk_group=3, crop_bs=5)
                n_imgs = len(imgs)
                del imgs
                gc.collect()
                print(f"  [PE-Core-bigG] {gname} ({n_imgs} imgs) done in {time.perf_counter()-t1:.1f}s", flush=True)
            del visual_bg
            gc.collect()
            torch.cuda.empty_cache()
            save_stage("pebigg", out_bg)
            del out_bg
        else:
            print(f"[3/3] [STAGE CACHE] {stage_path['pebigg']}", flush=True)

        # Merge staged caches
        save_dict = {
            "wf_f_sids": wf_f_sids,
            "ml_f_sids": ml_f_sids,
            "proto_sids_all": proto_sids_all,
            "fa_sids": np.array(fa_target_sids),
        }
        merged_stats: dict[str, dict] = {}
        for pfx in ("pe", "siglip2", "pebigg"):
            st_d = dict(np.load(stage_path[pfx], allow_pickle=True))
            merged_stats.update(json.loads(str(st_d.pop("fake_codec_stats_json"))))
            save_dict.update(st_d)
        save_dict["fake_codec_stats_json"] = json.dumps(merged_stats)
        np.savez(fakes_cache_path, **save_dict)
        print(f"Saved merged cache to {fakes_cache_path} ({fakes_cache_path.stat().st_size/1e6:.1f} MB)", flush=True)
    else:
        print(f"[CACHE] Loading {fakes_cache_path}...", flush=True)

    fcache = dict(np.load(fakes_cache_path, allow_pickle=True))
    fake_codec_stats = json.loads(str(fcache["fake_codec_stats_json"]))

    # =========================================================================
    # LOAD LOCKED CALIBRATORS (100% IDENTICAL TO PAPER TABLES 1-3 & TABLE 12)
    # =========================================================================
    with (REV_DIR / "private" / "models.pkl").open("rb") as f:
        models_all = pickle.load(f)
    with (SCRATCH_DIR / "multihost_calibrators_v1.pkl").open("rb") as f:
        mc = pickle.load(f)

    # Canonical CD-PosTail calibrator for SigLIP2-L (ZS) across all 3 LOSO folds
    d_p_sig = np.load(FEAT_DIR / "siglip2_proto_fmt.npz", allow_pickle=True)
    w_sig = np.load(FEAT_DIR / "siglip2_say_directions.npz")["w_say"].astype(np.float64)
    w_sig /= np.linalg.norm(w_sig)
    sv_sig = load_source_views("siglip2", with_ids=True)
    dw50_sig = np.load(SCRATCH_DIR / "siglip2_fa_webp50.npz", allow_pickle=True)
    w50_sig_map = {str(p): z.astype(np.float64) for p, z in zip(dw50_sig["sample_id"], dw50_sig["z_5crop"])}

    class _CDWrapper:
        def __init__(self, cal_obj, w_vec):
            self.cal = cal_obj
            self.w_vec = w_vec

        def score_all(self, z_unit):
            raw = z_unit @ self.w_vec
            b = self.cal.estimate_drift(z_unit)
            return {"raw": raw, "offset_b": b}

    def build_sig_cd_loso(extra_proto_grid=None, extra_fa_maps=None, extra_stress_idxs=(2, 3)):
        ldict = {}
        z_grid_base = l2_norm(d_p_sig["z_grid"].astype(np.float64))
        z_grid_use = z_grid_base if extra_proto_grid is None else np.concatenate([z_grid_base, extra_proto_grid], axis=1)
        ref_idx = [str(x) for x in d_p_sig["cond_names"]].index("native_lossless")
        for ex in [None, "laion5b", "aivr20k_real"]:
            e_sig = mc["sig_say"][0][ex]
            epids = set(str(x) for x in e_sig["fold_a_photo_ids"])
            zc_l, vp_l, vc1_l, vc2_l, vw_l, pid_l, st_l = [], [], [], [], [], [], []
            extra_views_l = [[] for _ in (extra_fa_maps or [])]
            for sk in sorted(sv_sig.keys()):
                if ex is not None and sk == ex:
                    continue
                sids_s = sv_sig[sk]["sample_id"].astype(str)
                m = np.array([s in epids for s in sids_s], dtype=bool)
                if not np.any(m):
                    continue
                sids_m = sids_s[m]
                zc_l.append(l2_norm(sv_sig[sk]["clean"][m].astype(np.float64)))
                vp_l.append(l2_norm(sv_sig[sk]["proc"][m].astype(np.float64)))
                vc1_l.append(l2_norm(sv_sig[sk]["comp1"][m].astype(np.float64)))
                vc2_l.append(l2_norm(sv_sig[sk]["comp2"][m].astype(np.float64)))
                vw_l.append(np.stack([w50_sig_map[s] for s in sids_m], axis=0))
                if extra_fa_maps:
                    for j, emap in enumerate(extra_fa_maps):
                        extra_views_l[j].append(np.stack([emap[s] for s in sids_m], axis=0))
                pid_l.append(sids_m)
                st_l.append(np.array([sk] * len(sids_m)))
            views_list = [np.vstack(vp_l), np.vstack(vc1_l), np.vstack(vc2_l), np.vstack(vw_l)] + [
                np.vstack(ev) for ev in extra_views_l
            ]
            cal_obj = PosTailCalibrator(q_clean=0.75, n_nuis_dims=12, alpha=0.05).fit_from_paired_authentic(
                z_grid=z_grid_use,
                ref_idx=ref_idx,
                w_dir=w_sig,
                z_fa_clean=np.vstack(zc_l),
                z_fa_views=views_list,
                photo_ids=np.concatenate(pid_l),
                source_tags=np.concatenate(st_l),
                stress_view_indices=extra_stress_idxs,
            )
            ldict[ex] = dict(e_sig, calibrator=_CDWrapper(cal_obj, w_sig), cd_dq75=float(cal_obj.delta_q), cal_obj=cal_obj)
        return ldict

    sig_ldict_35 = build_sig_cd_loso()

    hosts = [
        ("PE-Core-bigG (ZS)", "pebigg", models_all[("photo_grouped", "pebigg")]),
        ("PE-Core-L (ZS)", "pe", models_all[("photo_grouped", "pe")]),
        ("SigLIP2-L (ZS, CD-Gate)", "siglip2", sig_ldict_35),
    ]

    lines = [
        "=" * 124,
        "PART 1: TRUE TWO-SIDED UNSEEN MODERN CODECS (AVIF-50, AVIF-35, HEIC-40) + COMPLETE TABLE 12 AUDIT",
        "Authentic: 400 CF-Orig | Synthetic: 500 WildFake fakes (WF) & 139 MLLMGenSet 2026 fakes (MLLM), ALL transcoded!",
        "=" * 124,
    ]
    summary = {"part1_twosided": {}, "part1_wfc_f1_allhosts": {}, "part1_modeB_complete": {}, "part2_siglip2_proto37": {}, "part3_cooldown_audit": {}, "part4_parity": {}}

    fb_store = {}
    for hname, pfx, ldict in hosts:
        w = np.load(FEAT_DIR / f"{pfx}_say_directions.npz")["w_say"].astype(np.float64)
        w /= np.linalg.norm(w)
        d_proto = np.load(FEAT_DIR / f"{pfx}_proto_fmt.npz")
        see = SeeCalibrator(d_proto["z_grid"].astype(np.float64), list(d_proto["cond_names"]), w)

        cal_none = ldict[None]["calibrator"]
        dq75_none = float(ldict[None]["cd_dq75"]) if "cd_dq75" in ldict[None] else float(np.quantile(get_clean_fa_b(pfx, ldict[None]), 0.75))
        z5_fb, _, tags_fb = load_fold_b_z(pfx, ldict[None])
        zc_fb = attach_z_center_for_fold_b(pfx, ldict[None], z5_fb)
        sc_fb = cal_none.score_all(l2_norm(z5_fb))
        see_fb = see.score_all(l2_norm(z5_fb))["see"]
        raw_fb = sc_fb["raw"]
        b_fb = sc_fb["offset_b"]
        sc_c_fb = l2_norm(zc_fb) @ w
        pt_fb = raw_fb - np.maximum(0.0, b_fb - dq75_none)
        pt2v_fb = lse_beta(np.column_stack([raw_fb, sc_c_fb]), 50.0) - np.maximum(0.0, b_fb - dq75_none)
        dc_fb = raw_fb - b_fb

        fb_store[pfx] = {
            "w": w, "cal": cal_none, "dq75": dq75_none, "tags": tags_fb,
            "ids": ldict[None]["cal_photo_ids"], "pt2v_fb": pt2v_fb, "see": see,
        }

        # Precompute excl=laion5b WildFake-Chain TPR for consistent Stress F1@50 across ALL 3 hosts
        cal_l = ldict["laion5b"]["calibrator"]
        dq75_l = float(ldict["laion5b"]["cd_dq75"]) if "cd_dq75" in ldict["laion5b"] else float(np.quantile(get_clean_fa_b(pfx, ldict["laion5b"]), 0.75))
        z5_fbl, _, tags_fbl = load_fold_b_z(pfx, ldict["laion5b"])
        zc_fbl = attach_z_center_for_fold_b(pfx, ldict["laion5b"], z5_fbl)
        sc_fbl = cal_l.score_all(l2_norm(z5_fbl))
        see_fbl = see.score_all(l2_norm(z5_fbl))["see"]
        forb_l = set(str(x) for x in ldict["laion5b"]["cal_photo_ids"]) | set(str(x) for x in ldict["laion5b"]["fold_a_photo_ids"])
        dwf_c = load_suite_clean(pfx, "wildfake_chain", forbidden=forb_l)
        ywf_c = dwf_c["label"]
        sc_wfc = cal_l.score_all(l2_norm(dwf_c["z_5crop"].astype(np.float64)))
        see_wfc = see.score_all(l2_norm(dwf_c["z_5crop"].astype(np.float64)))["see"]
        wfc_c = l2_norm(dwf_c["z_center"].astype(np.float64)) @ w

        methods = [
            ("Raw+Grp", raw_fb, sc_fbl["raw"]),
            ("SaySee+Grp", see_fb, see_fbl),
            ("DiffCal+Grp", dc_fb, sc_fbl["raw"] - sc_fbl["offset_b"]),
            ("PosTail_q75", pt_fb, sc_fbl["raw"] - np.maximum(0.0, sc_fbl["offset_b"] - dq75_l)),
            ("PosTail+2V", pt2v_fb, lse_beta(np.column_stack([sc_fbl["raw"], l2_norm(zc_fbl) @ w]), 50.0) - np.maximum(0.0, sc_fbl["offset_b"] - dq75_l)),
        ]

        def score_vec(mk, cal_u, dq_u, zm, zc):
            zm_n = l2_norm(zm.astype(np.float64))
            sc_x = cal_u.score_all(zm_n)
            if mk == "Raw+Grp":
                return sc_x["raw"]
            if mk == "SaySee+Grp":
                return see.score_all(zm_n)["see"]
            if mk == "DiffCal+Grp":
                return sc_x["raw"] - sc_x["offset_b"]
            pen = np.maximum(0.0, sc_x["offset_b"] - dq_u)
            if mk == "PosTail_q75":
                return sc_x["raw"] - pen
            zc_s = l2_norm(zc.astype(np.float64)) @ w
            return lse_beta(np.column_stack([sc_x["raw"], zc_s]), 50.0) - pen

        lines.append(f"\n### {hname} — Two-Sided Unseen Codecs (Frozen Fold-B, alpha=5%)")
        lines.append(
            f"  {'Method':12s} | {'WFC-F1 (A50/A35/H40)':21s} | {'2S-WF F/T (F1) A50':20s} | {'2S-WF F/T (F1) A35':20s} | {'2S-WF F/T (F1) H40':20s} | {'2S-MLLM F1 (A50/A35/H40)':24s}"
        )
        host_ts = {}
        host_wfc = {}
        for mk, sfb_n, sfb_l in methods:
            tau_n = std_group_conformal_quantile(sfb_n, tags_fb, 0.05)
            tau_l = std_group_conformal_quantile(sfb_l, tags_fbl, 0.05)
            swfc_m = score_vec(mk, cal_l, dq75_l, dwf_c["z_5crop"], dwf_c["z_center"])
            tpr_wfc = float(np.mean(swfc_m[ywf_c == 1] > tau_l))

            wfc_f1s = {}
            wf_2s = {}
            ml_2s = {}
            for cname, _, _, _ in CODEC_SPECS:
                # Real side (excl=laion5b for WildFake-Chain consistent F1, and None for canonical two-sided)
                sr_l = score_vec(mk, cal_l, dq75_l, reals_cache[f"{pfx}__{cname}__mean"], reals_cache[f"{pfx}__{cname}__5c"][:, 0, :])
                wfc_f1s[cname] = f1_at_pi(tpr_wfc, float(np.mean(sr_l > tau_l)), 0.50)

                sr_n = score_vec(mk, cal_none, dq75_none, reals_cache[f"{pfx}__{cname}__mean"], reals_cache[f"{pfx}__{cname}__5c"][:, 0, :])
                fpr_n = float(np.mean(sr_n > tau_n))

                # Two-sided WildFake (both reals AND WildFake fakes transcoded with exact same unseen codec)
                sf_wf = score_vec(mk, cal_none, dq75_none, fcache[f"{pfx}__wf_{cname}__mean"], fcache[f"{pfx}__wf_{cname}__c0"])
                tpr_wf = float(np.mean(sf_wf > tau_n))
                auc_wf = float(roc_auc_score(np.concatenate([np.zeros(len(sr_n)), np.ones(len(sf_wf))]), np.concatenate([sr_n, sf_wf])))
                ex_wf = exact_subset_avg_conformal(sr_n, sf_wf, 40, 0.05)[1]
                wf_2s[cname] = {"fpr": fpr_n, "tpr": tpr_wf, "f1_50": f1_at_pi(tpr_wf, fpr_n, 0.50), "auc": auc_wf, "ex40": ex_wf}

                # Two-sided MLLMGenSet 2026 (both reals AND MLLM fakes transcoded with exact same unseen codec)
                sf_ml = score_vec(mk, cal_none, dq75_none, fcache[f"{pfx}__mllm_{cname}__mean"], fcache[f"{pfx}__mllm_{cname}__c0"])
                tpr_ml = float(np.mean(sf_ml > tau_n))
                auc_ml = float(roc_auc_score(np.concatenate([np.zeros(len(sr_n)), np.ones(len(sf_ml))]), np.concatenate([sr_n, sf_ml])))
                ex_ml = exact_subset_avg_conformal(sr_n, sf_ml, 40, 0.05)[1]
                ml_2s[cname] = {"fpr": fpr_n, "tpr": tpr_ml, "f1_50": f1_at_pi(tpr_ml, fpr_n, 0.50), "auc": auc_ml, "ex40": ex_ml}

            host_wfc[mk] = wfc_f1s
            host_ts[mk] = {"wf_2s": wf_2s, "mllm_2s": ml_2s}
            lines.append(
                f"  {mk:12s} | {wfc_f1s['cf_avif50']*100:4.1f}/{wfc_f1s['cf_avif35']*100:4.1f}/{wfc_f1s['cf_heic40']*100:4.1f}%      | "
                f"{wf_2s['cf_avif50']['fpr']*100:4.1f}/{wf_2s['cf_avif50']['tpr']*100:4.1f} ({wf_2s['cf_avif50']['f1_50']*100:4.1f}%)   | "
                f"{wf_2s['cf_avif35']['fpr']*100:4.1f}/{wf_2s['cf_avif35']['tpr']*100:4.1f} ({wf_2s['cf_avif35']['f1_50']*100:4.1f}%)   | "
                f"{wf_2s['cf_heic40']['fpr']*100:4.1f}/{wf_2s['cf_heic40']['tpr']*100:4.1f} ({wf_2s['cf_heic40']['f1_50']*100:4.1f}%)   | "
                f"{ml_2s['cf_avif50']['f1_50']*100:4.1f}/{ml_2s['cf_avif35']['f1_50']*100:4.1f}/{ml_2s['cf_heic40']['f1_50']*100:4.1f}%"
            )
        summary["part1_wfc_f1_allhosts"][hname] = host_wfc
        summary["part1_twosided"][hname] = host_ts

    # Complete Mode B on CF-W50 (ref) + Two-Sided Unseen Codecs (PE-L->bigG & SigLIP2->bigG)
    lines.append("\n### Mode B Signed Online-B20 Complete (CF-W50 ref + Two-Sided WF & MLLM Unseen Codecs, 25 seeds)")
    bg_f = fb_store["pebigg"]
    mu2, sd2 = float(np.mean(bg_f["pt2v_fb"])), float(np.std(bg_f["pt2v_fb"]) + 1e-12)
    s2_fb = (bg_f["pt2v_fb"] - mu2) / sd2
    dw50_bg = load_suite_clean("pebigg", "cf_webp50")
    sc2_w50 = bg_f["cal"].score_all(l2_norm(dw50_bg["z_5crop"].astype(np.float64)))
    s2n_w50 = (lse_beta(np.column_stack([sc2_w50["raw"], l2_norm(dw50_bg["z_center"].astype(np.float64)) @ bg_f["w"]]), 50.0) - np.maximum(0.0, sc2_w50["offset_b"] - bg_f["dq75"]) - mu2) / sd2

    for s1_label, pfx1 in [("PE-L->bigG", "pe"), ("SigLIP2->bigG", "siglip2")]:
        f1 = fb_store[pfx1]
        id_map = {str(x): i for i, x in enumerate(f1["ids"])}
        idx1 = [id_map[str(x)] for x in bg_f["ids"]]
        raw1_fb = f1["pt2v_fb"][idx1]
        mu1, sd1 = float(np.mean(raw1_fb)), float(np.std(raw1_fb) + 1e-12)
        s1_fb = (raw1_fb - mu1) / sd1
        c1 = std_group_conformal_quantile(s1_fb, bg_f["tags"], 0.05)
        w0 = float(np.quantile(np.abs(s1_fb - c1), 0.20))

        dw50_1 = load_suite_clean(pfx1, "cf_webp50")
        sc1_w50 = f1["cal"].score_all(l2_norm(dw50_1["z_5crop"].astype(np.float64)))
        s1n_w50 = (lse_beta(np.column_stack([sc1_w50["raw"], l2_norm(dw50_1["z_center"].astype(np.float64)) @ f1["w"]]), 50.0) - np.maximum(0.0, sc1_w50["offset_b"] - f1["dq75"]) - mu1) / sd1

        mb_out = {}
        for reg_name, a1, a2 in [("Bonf(2.5/2.5%)", 0.025, 0.025), ("Asym(2/3%)", 0.02, 0.03), ("Sep-alpha(5/5%)", 0.05, 0.05)]:
            t1 = std_group_conformal_quantile(s1_fb, bg_f["tags"], a1)
            t2 = std_group_conformal_quantile(s2_fb, bg_f["tags"], a2)
            fp_w50, cl_w50 = run_signed_cf_only(s1n_w50, s2n_w50, c1, w0, t1, t2)
            reg_d = {"cf_w50_ref": {"fpr": fp_w50, "call": cl_w50}, "wf_2s": {}, "mllm_2s": {}}
            for cname, _, _, _ in CODEC_SPECS:
                sc1r = f1["cal"].score_all(l2_norm(reals_cache[f"{pfx1}__{cname}__mean"].astype(np.float64)))
                s1nr = (lse_beta(np.column_stack([sc1r["raw"], l2_norm(reals_cache[f"{pfx1}__{cname}__5c"][:, 0, :].astype(np.float64)) @ f1["w"]]), 50.0) - np.maximum(0.0, sc1r["offset_b"] - f1["dq75"]) - mu1) / sd1
                sc2r = bg_f["cal"].score_all(l2_norm(reals_cache[f"pebigg__{cname}__mean"].astype(np.float64)))
                s2nr = (lse_beta(np.column_stack([sc2r["raw"], l2_norm(reals_cache[f"pebigg__{cname}__5c"][:, 0, :].astype(np.float64)) @ bg_f["w"]]), 50.0) - np.maximum(0.0, sc2r["offset_b"] - bg_f["dq75"]) - mu2) / sd2

                for fk_tag, dest_key in [("wf", "wf_2s"), ("mllm", "mllm_2s")]:
                    sc1f = f1["cal"].score_all(l2_norm(fcache[f"{pfx1}__{fk_tag}_{cname}__mean"].astype(np.float64)))
                    s1nf = (lse_beta(np.column_stack([sc1f["raw"], l2_norm(fcache[f"{pfx1}__{fk_tag}_{cname}__c0"].astype(np.float64)) @ f1["w"]]), 50.0) - np.maximum(0.0, sc1f["offset_b"] - f1["dq75"]) - mu1) / sd1
                    sc2f = bg_f["cal"].score_all(l2_norm(fcache[f"pebigg__{fk_tag}_{cname}__mean"].astype(np.float64)))
                    s2nf = (lse_beta(np.column_stack([sc2f["raw"], l2_norm(fcache[f"pebigg__{fk_tag}_{cname}__c0"].astype(np.float64)) @ bg_f["w"]]), 50.0) - np.maximum(0.0, sc2f["offset_b"] - bg_f["dq75"]) - mu2) / sd2
                    reg_d[dest_key][cname] = run_signed_pair_stream(s1nr, s2nr, s1nf, s2nf, c1, w0, t1, t2)
            mb_out[reg_name] = reg_d
            lines.append(
                f"  {s1_label:13s} {reg_name:15s} | CF-W50={fp_w50*100:4.2f}% | "
                f"2S-WF F1(A50/A35/H40)={reg_d['wf_2s']['cf_avif50']['f1_50']*100:4.1f}/{reg_d['wf_2s']['cf_avif35']['f1_50']*100:4.1f}/{reg_d['wf_2s']['cf_heic40']['f1_50']*100:4.1f}% "
                f"(F={reg_d['wf_2s']['cf_avif50']['fpr']*100:3.1f}/{reg_d['wf_2s']['cf_avif35']['fpr']*100:3.1f}/{reg_d['wf_2s']['cf_heic40']['fpr']*100:3.1f}%) | "
                f"2S-MLLM F1={reg_d['mllm_2s']['cf_avif50']['f1_50']*100:4.1f}/{reg_d['mllm_2s']['cf_avif35']['f1_50']*100:4.1f}/{reg_d['mllm_2s']['cf_heic40']['f1_50']*100:4.1f}%"
            )
        summary["part1_modeB_complete"][s1_label] = mb_out

    # =========================================================================
    # PART 2: CAUSAL AUTHENTIC-ONLY PROTOTYPE EXPANSION ON NON-PE SIGLIP2-L
    # =========================================================================
    lines += [
        "",
        "=" * 124,
        "PART 2: CAUSAL PROTOTYPE-EXPANSION ABLATION ON GOOGLE SigLIP2-L (+2 AUTHENTIC CODECS: AVIF-50, HEIC-40; AVIF-35 UNSEEN)",
        "=" * 124,
    ]
    z_grid_35 = l2_norm(d_p_sig["z_grid"].astype(np.float64))  # [80, 35, 1024]
    ref_idx_sig = [str(x) for x in d_p_sig["cond_names"]].index("native_lossless")
    z_proto_clean_all = l2_norm(fcache["siglip2__proto_clean__mean"].astype(np.float64))  # [150, 1024]
    sim_mat = z_grid_35[:, ref_idx_sig, :] @ z_proto_clean_all.T  # [80, 150]
    matched_idx = np.argmax(sim_mat, axis=1)
    matched_cos = sim_mat[np.arange(len(matched_idx)), matched_idx]
    assert len(set(matched_idx.tolist())) == 80 and float(matched_cos.min()) > 0.995, (
        f"Prototype alignment failed: unique={len(set(matched_idx.tolist()))}, min_cos={matched_cos.min():.6f}"
    )
    z_p_a50 = l2_norm(fcache["siglip2__proto_avif50__mean"].astype(np.float64))[matched_idx]
    z_p_h40 = l2_norm(fcache["siglip2__proto_heic40__mean"].astype(np.float64))[matched_idx]
    extra_proto_grid = np.stack([z_p_a50, z_p_h40], axis=1)  # [80, 2, 1024]

    fa_sids_list = [str(x) for x in fcache["fa_sids"]]
    fa_a50_map = {s: l2_norm(z.astype(np.float64)) for s, z in zip(fa_sids_list, fcache["siglip2__fa_avif50__mean"])}
    fa_h40_map = {s: l2_norm(z.astype(np.float64)) for s, z in zip(fa_sids_list, fcache["siglip2__fa_heic40__mean"])}
    sig_ldict_37 = build_sig_cd_loso(
        extra_proto_grid=extra_proto_grid,
        extra_fa_maps=[fa_a50_map, fa_h40_map],
        extra_stress_idxs=(2, 3, 4, 5),
    )

    p2_res = {}
    for cfg_name, ldict_use in [("35-Fmt JPEG/WebP (Locked)", sig_ldict_35), ("37-Fmt +AVIF50/HEIC40 (Auth-Only)", sig_ldict_37)]:
        # Fold-B thresholds across 3 LOSO folds
        taus_m = {}
        for ex in [None, "laion5b", "aivr20k_real"]:
            z5_f, _, tags_f = load_fold_b_z("siglip2", ldict_use[ex])
            zc_f = attach_z_center_for_fold_b("siglip2", ldict_use[ex], z5_f)
            sc_f = ldict_use[ex]["calibrator"].score_all(l2_norm(z5_f))
            s_f = lse_beta(np.column_stack([sc_f["raw"], l2_norm(zc_f) @ w_sig]), 50.0) - np.maximum(0.0, sc_f["offset_b"] - ldict_use[ex]["cd_dq75"])
            taus_m[ex] = std_group_conformal_quantile(s_f, tags_f, 0.05)

        def eval_sig_cfg(ex, zm, zc):
            sc_x = ldict_use[ex]["calibrator"].score_all(l2_norm(zm.astype(np.float64)))
            return lse_beta(np.column_stack([sc_x["raw"], l2_norm(zc.astype(np.float64)) @ w_sig]), 50.0) - np.maximum(0.0, sc_x["offset_b"] - ldict_use[ex]["cd_dq75"])

        # CF-4 + 3 modern codecs
        cf_scores = {}
        for c in CF_4:
            dc_s = load_suite_clean("siglip2", c)
            cf_scores[c] = float(np.mean(eval_sig_cfg(None, dc_s["z_5crop"], dc_s["z_center"]) > taus_m[None]))
        for cname, _, _, _ in CODEC_SPECS:
            cf_scores[cname] = float(np.mean(eval_sig_cfg(None, reals_cache[f"siglip2__{cname}__mean"], reals_cache[f"siglip2__{cname}__5c"][:, 0, :]) > taus_m[None]))
        # 11 public suites
        aucs, pas, fs, ts, ex40s = [], [], [], [], []
        for st in ALL_11:
            ex = SUITE_EXCLUDE.get(st, None)
            forb = set(str(x) for x in ldict_use[ex]["cal_photo_ids"]) | set(str(x) for x in ldict_use[ex]["fold_a_photo_ids"])
            ds = load_suite_clean("siglip2", st, forbidden=forb)
            s_st = eval_sig_cfg(ex, ds["z_5crop"], ds["z_center"])
            y_st = ds["label"].astype(int)
            aucs.append(roc_auc_score(y_st, s_st))
            pas.append(pauc_1to5(y_st, s_st))
            fs.append(float(np.mean(s_st[y_st == 0] > taus_m[ex])))
            ts.append(float(np.mean(s_st[y_st == 1] > taus_m[ex])))
            ex40s.append(exact_subset_avg_conformal(s_st[y_st == 0], s_st[y_st == 1], 40, 0.05)[1])
        # Two-sided WildFake AVIF/HEIC F1@50
        wf_f1_p2 = {}
        for cname, _, _, _ in CODEC_SPECS:
            sf_wf = eval_sig_cfg(None, fcache[f"siglip2__wf_{cname}__mean"], fcache[f"siglip2__wf_{cname}__c0"])
            wf_f1_p2[cname] = f1_at_pi(float(np.mean(sf_wf > taus_m[None])), cf_scores[cname], 0.50)

        p2_res[cfg_name] = {
            "proto_match_min_cos": float(matched_cos.min()),
            "val_r2_none": float(ldict_use[None]["cal_obj"].val_r2),
            "cf_w50": cf_scores["cf_webp50"],
            "cf_avif50": cf_scores["cf_avif50"],
            "cf_avif35_unseenQ": cf_scores["cf_avif35"],
            "cf_heic40": cf_scores["cf_heic40"],
            "auc11": float(np.mean(aucs)),
            "pauc11": float(np.mean(pas)),
            "fpr11": float(np.mean(fs)),
            "tpr11": float(np.mean(ts)),
            "ex40_11": float(np.mean(ex40s)),
            "wf_2s_f1": wf_f1_p2,
        }
        r = p2_res[cfg_name]
        lines.append(
            f"  {cfg_name:34s} | R2={r['val_r2_none']:.3f} | W50={r['cf_w50']*100:4.2f}% A50={r['cf_avif50']*100:4.2f}% "
            f"A35(unseenQ)={r['cf_avif35_unseenQ']*100:4.2f}% H40={r['cf_heic40']*100:4.2f}% | "
            f"11-AUC={r['auc11']*100:5.2f}% 11-Ex40={r['ex40_11']*100:5.2f}% 11-F/T={r['fpr11']*100:4.1f}/{r['tpr11']*100:4.1f}% | "
            f"2S-WF F1={wf_f1_p2['cf_avif50']*100:4.1f}/{wf_f1_p2['cf_avif35']*100:4.1f}/{wf_f1_p2['cf_heic40']*100:4.1f}%"
        )
    summary["part2_siglip2_proto37"] = p2_res

    # =========================================================================
    # PART 3: RANDOMIZED COOLDOWN AUDIT (p_audit in {0%, 2%, 5%}) — PURE CPU
    # =========================================================================
    lines += [
        "",
        "=" * 124,
        "PART 3: BUDGET-PRESERVING RANDOMIZED COOLDOWN AUDIT (p_audit in {0%, 2%, 5%}) — PE-L -> PE-bigG (B=20%, Sep.-alpha)",
        "=" * 124,
    ]
    loso_g = models_all[("photo_grouped", "pebigg")]
    loso_l = models_all[("photo_grouped", "pe")]
    w_g = fb_store["pebigg"]["w"]
    w_l = fb_store["pe"]["w"]
    see_g = fb_store["pebigg"]["see"]
    see_l = fb_store["pe"]["see"]
    d_g = {ex: compute_clean_fold_a_b_quantiles("pebigg", mp) for ex, mp in loso_g.items()}
    d_l = {ex: compute_clean_fold_a_b_quantiles("pe", mp) for ex, mp in loso_l.items()}

    # Precompute standardized Fold-B & 11-suite scores for PE-L -> PE-bigG
    fb_p3 = {}
    for ex in [None, "laion5b", "aivr20k_real"]:
        z5g, _, tagsg = load_fold_b_z("pebigg", loso_g[ex])
        zcg = attach_z_center_for_fold_b("pebigg", loso_g[ex], z5g)
        z5l, _, _ = load_fold_b_z("pe", loso_l[ex])
        zcl = attach_z_center_for_fold_b("pe", loso_l[ex], z5l)
        id_to_l = {str(sid): i for i, sid in enumerate(loso_l[ex]["cal_photo_ids"])}
        idx_l = [id_to_l[str(sid)] for sid in loso_g[ex]["cal_photo_ids"]]
        s1_raw = score_method_from_z(loso_l[ex]["calibrator"], see_l, z5l[idx_l], zcl[idx_l], w_l, "PosTail_q75_2ViewLSE_Grp", d_l[ex])
        s2_raw = score_method_from_z(loso_g[ex]["calibrator"], see_g, z5g, zcg, w_g, "PosTail_q75_2ViewLSE_Grp", d_g[ex])
        m1, sd1 = float(np.mean(s1_raw)), float(np.std(s1_raw) + 1e-12)
        m2, sd2 = float(np.mean(s2_raw)), float(np.std(s2_raw) + 1e-12)
        s1n, s2n = (s1_raw - m1) / sd1, (s2_raw - m2) / sd2
        c1_e = std_group_conformal_quantile(s1n, tagsg, 0.05)
        w0_e = float(np.quantile(np.abs(s1n - c1_e), 0.20))
        t2_e = std_group_conformal_quantile(s2n, tagsg, 0.05)
        fb_p3[ex] = (m1, sd1, m2, sd2, c1_e, w0_e, c1_e, t2_e)

    suites_p3 = {}
    for st in ALL_11:
        ex = SUITE_EXCLUDE.get(st, None)
        m1, sd1, m2, sd2, c1_e, w0_e, t1_e, t2_e = fb_p3[ex]
        forb = set(str(x) for x in loso_g[ex]["cal_photo_ids"]) | set(str(x) for x in loso_g[ex]["fold_a_photo_ids"])
        dl = load_suite_clean("pe", st, forbidden=forb)
        dg = load_suite_clean("pebigg", st, forbidden=forb)
        s1n = (score_method_from_z(loso_l[ex]["calibrator"], see_l, dl["z_5crop"], dl["z_center"], w_l, "PosTail_q75_2ViewLSE_Grp", d_l[ex]) - m1) / sd1
        s2n = (score_method_from_z(loso_g[ex]["calibrator"], see_g, dg["z_5crop"], dg["z_center"], w_g, "PosTail_q75_2ViewLSE_Grp", d_g[ex]) - m2) / sd2
        suites_p3[st] = (s1n, s2n, dg["label"].astype(int), c1_e, w0_e, t1_e, t2_e)

    # Also WeChat 4-phase burst (5 -> 50 -> 30 -> 5%, 30 seeds)
    wx_all = dict(np.load(FEAT_DIR / "real_wechat_200_all_models.npz", allow_pickle=True))
    bg_r4 = dict(np.load(SCRATCH_DIR / "pe_bigg_active_probes_v1.npz", allow_pickle=True))
    pl_r4 = dict(np.load(SCRATCH_DIR / "pe_l_active_probes_v1.npz", allow_pickle=True))
    wx_man = json.loads((VFM_ROOT / "data" / "real_wechat_200" / "matched_manifest.json").read_text(encoding="utf-8"))
    wx_y = np.array([int(r["label"]) for r in wx_man], dtype=int)
    m1, sd1, m2, sd2, c1_0, w0_0, t1_0, t2_0 = fb_p3[None]
    wx_s1n = (score_method_from_z(loso_l[None]["calibrator"], see_l, wx_all["pe_wx"], pl_r4["wx_post__z_orig_5crops"][:, 0, :], w_l, "PosTail_q75_2ViewLSE_Grp", d_l[None]) - m1) / sd1
    wx_s2n = (score_method_from_z(loso_g[None]["calibrator"], see_g, wx_all["pebigg_wx"], bg_r4["wx_post__z_orig_5crops"][:, 0, :], w_g, "PosTail_q75_2ViewLSE_Grp", d_g[None]) - m2) / sd2

    p3_res = {}
    for pa in [0.0, 0.02, 0.05]:
        b_gray = (0.20 - pa) / (1.0 - pa) if pa > 0.0 else 0.20
        st_rows = [run_online_with_audit(*suites_p3[st], B=0.20, eta=0.25, audit_prob=pa, n_seeds=25) for st in ALL_11]
        # 4-phase WeChat burst
        ph_calls = [[] for _ in range(4)]
        r_idx = np.where(wx_y == 0)[0]
        f_idx = np.where(wx_y == 1)[0]
        for sd in range(30):
            rng = np.random.default_rng(203000 + sd)
            w = float(w0_0)
            for pi_i, pi in enumerate([0.05, 0.50, 0.30, 0.05]):
                cl_ph = 0
                for _ in range(100):
                    idx = int(rng.choice(f_idx if rng.random() < pi else r_idx))
                    g_t = 1 if (abs(float(wx_s1n[idx]) - c1_0) < w) else 0
                    a_t = 1 if (pa > 0.0 and g_t == 0 and rng.random() < pa) else 0
                    cl_ph += 1 if (g_t or a_t) else 0
                    w = w + 0.25 * (b_gray - g_t)
                ph_calls[pi_i].append(cl_ph / 100.0)
        wx_ph_mean = [float(np.mean(x)) for x in ph_calls]

        # Adversarial cooldown attack: whenever w_t <= 0, adversary injects Stage-1-evading fake (s1n = c1 - 2.0, s2n = t2 + 2.0)
        # On w_t > 0, adversary sends boundary samples (s1n = c1) to force rapid cooldown!
        adv_calls, adv_cool_steps, adv_cool_caught = [], [], []
        for sd in range(50):
            rng = np.random.default_rng(204000 + sd)
            w = float(w0_0)
            cl_tot = cool_n = cool_hit = 0
            for _ in range(2000):
                in_cool = w <= 0.0
                s1_adv = (c1_0 - 2.0) if in_cool else c1_0
                g_t = 1 if (abs(s1_adv - c1_0) < w) else 0
                a_t = 1 if (pa > 0.0 and g_t == 0 and rng.random() < pa) else 0
                call = 1 if (g_t or a_t) else 0
                cl_tot += call
                if in_cool:
                    cool_n += 1
                    cool_hit += call
                w = w + 0.25 * (b_gray - g_t)
            adv_calls.append(cl_tot / 2000.0)
            adv_cool_steps.append(cool_n)
            adv_cool_caught.append(cool_hit / max(1, cool_n))

        p_cool = float(np.mean(adv_cool_caught))
        p_detect50 = 1.0 - (1.0 - p_cool) ** 50
        rec = {
            "audit_prob": pa,
            "b_gray": round(b_gray, 5),
            "call11": float(np.mean([r["call"] for r in st_rows])),
            "fpr11": float(np.mean([r["fpr"] for r in st_rows])),
            "tpr11": float(np.mean([r["tpr"] for r in st_rows])),
            "f1_11": float(np.mean([r["f1_50"] for r in st_rows])),
            "eq5_11": float(np.mean([r["eq5"] for r in st_rows])),
            "wx_burst_mean": float(np.mean(wx_ph_mean)),
            "wx_burst_peak": float(max(wx_ph_mean)),
            "adv_total_call": float(np.mean(adv_calls)),
            "adv_cool_detect_rate": p_cool,
            "adv_block50_detect_prob": p_detect50,
        }
        p3_res[f"audit_{int(pa*100)}pct"] = rec
        lines.append(
            f"  p_audit={pa*100:4.1f}% (B_gray={b_gray*100:5.2f}%) | 11-Call={rec['call11']*100:5.2f}% | "
            f"11-F/T={rec['fpr11']*100:4.2f}/{rec['tpr11']*100:5.2f}% (F1={rec['f1_11']*100:5.2f}%, Eq5={rec['eq5_11']*100:5.2f}%) | "
            f"WxBurst={rec['wx_burst_mean']*100:4.1f}% (pk {rec['wx_burst_peak']*100:4.1f}%) | "
            f"AdvCall={rec['adv_total_call']*100:5.2f}%, CoolDetect={p_cool*100:4.2f}% (50f: {p_detect50*100:5.1f}%)"
        )
    summary["part3_cooldown_audit"] = p3_res

    # =========================================================================
    # PART 4: EXACT PARITY CHECK FOR SIGLIP2-L XHS FROZEN F/T & RAW 11-T
    # =========================================================================
    xhs_f = dict(np.load(SCRATCH_DIR / "real_xhs_200_all_models_v1.npz", allow_pickle=True))
    xhs_man = json.loads((EXP_ROOT / "real-xiaohongshu-platform" / "xhs_matched_manifest.json").read_text(encoding="utf-8"))
    xhs_y = np.array([int(r["label"]) for r in xhs_man], dtype=int)
    xhs_src = np.array([str(r["source"]).lower() for r in xhs_man])
    z5_xs = xhs_f["siglip2_xhs"]
    zc_xs = xhs_f["siglip2_xhs_5c"][:, 0, :] if "siglip2_xhs_5c" in xhs_f else z5_xs
    sc_xs = sig_ldict_35[None]["calibrator"].score_all(l2_norm(z5_xs.astype(np.float64)))
    s_xs = lse_beta(np.column_stack([sc_xs["raw"], l2_norm(zc_xs.astype(np.float64)) @ w_sig]), 50.0) - np.maximum(0.0, sc_xs["offset_b"] - sig_ldict_35[None]["cd_dq75"])
    tau_sig_0 = std_group_conformal_quantile(fb_store["siglip2"]["pt2v_fb"], fb_store["siglip2"]["tags"], 0.05)
    sig_xhs_fpr = float(np.mean(s_xs[xhs_y == 0] > tau_sig_0))
    sig_xhs_tpr = float(np.mean(s_xs[xhs_y == 1] > tau_sig_0))
    docci_m = (xhs_y == 0) & (xhs_src == "docci")
    sig_xhs_docci = float(np.mean(s_xs[docci_m] > tau_sig_0)) if np.any(docci_m) else -1.0
    sig_xhs_auc = float(roc_auc_score(xhs_y, s_xs))
    sig_xhs_pa = float(pauc_1to5(xhs_y, s_xs))

    # Exact Raw+Grp-CP 11-T on PE-Core-bigG
    raw_bg_tprs = []
    for st in ALL_11:
        ex = SUITE_EXCLUDE.get(st, None)
        z5_b, _, tags_b = load_fold_b_z("pebigg", loso_g[ex])
        tau_r = std_group_conformal_quantile(l2_norm(z5_b) @ w_g, tags_b, 0.05)
        forb = set(str(x) for x in loso_g[ex]["cal_photo_ids"]) | set(str(x) for x in loso_g[ex]["fold_a_photo_ids"])
        dg = load_suite_clean("pebigg", st, forbidden=forb)
        sr = l2_norm(dg["z_5crop"].astype(np.float64)) @ w_g
        raw_bg_tprs.append(float(np.mean(sr[dg["label"] == 1] > tau_r)))
    raw_bg_11t = float(np.mean(raw_bg_tprs))

    summary["part4_parity"] = {
        "siglip2_xhs_auc": sig_xhs_auc,
        "siglip2_xhs_pauc": sig_xhs_pa,
        "siglip2_xhs_frz_fpr": sig_xhs_fpr,
        "siglip2_xhs_frz_tpr": sig_xhs_tpr,
        "siglip2_xhs_docci_fpr": sig_xhs_docci,
        "pebigg_raw_grp_11t_exact": raw_bg_11t,
    }
    lines += [
        "",
        "=" * 124,
        "PART 4: EXACT PARITY CHECK (SigLIP2-L XHS & PE-bigG Raw 11-T)",
        "=" * 124,
        f"  SigLIP2-L (ZS) CD-PosTail+2V XHS: AUC={sig_xhs_auc*100:.2f}%, pAUC={sig_xhs_pa*100:.2f}%, Frz F/T={sig_xhs_fpr*100:.1f}/{sig_xhs_tpr*100:.1f}% (DOCCI={sig_xhs_docci*100:.1f}%)",
        f"  PE-Core-bigG Raw+Grp-CP 11-T exact = {raw_bg_11t*100:.4f}%",
        f"\nCompleted in {time.perf_counter()-t0:.1f}s.",
    ]

    rep = "\n".join(lines) + "\n"
    (OUT_DIR / "p0_p1_closure_audit_report.txt").write_text(rep, encoding="utf-8")
    (OUT_DIR / "p0_p1_closure_audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(rep)


if __name__ == "__main__":
    main()
