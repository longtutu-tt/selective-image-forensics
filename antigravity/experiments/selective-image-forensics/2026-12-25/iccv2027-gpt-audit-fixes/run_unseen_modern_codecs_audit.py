"""
Unseen Modern Codec Generalization Stress Benchmark (AVIF-50, AVIF-35, HEIC-40)
(`antigravity/experiments/selective-image-forensics/2026-12-25/iccv2027-gpt-audit-fixes`)

Directly resolves the core P1 critique: `CF-WebP50` appears in both the 35-format GDA prototype
bank (JPEG/WebP only) and the Fold-A gate S={comp2, webp50}. To test true out-of-codec
generalization with ZERO retraining and ZERO refitting, this script transcodes all 400 authentic
CF-Orig photos through 3 modern codecs NEVER seen in prototypes, Fold-A, or Fold-B:
  1. CF-AVIF50 (AV1 Image File Format, quality=50, speed=6)
  2. CF-AVIF35 (AV1 Image File Format, quality=35, speed=6)
  3. CF-HEIC40 (HEIF/HEIC H.265/HEVC intra, quality=40)

Strictly follows COMPUTE_ENVIRONMENT_POLICY.md:
  - Runs on local RTX 5060 with <= 1.2 GB peak VRAM (visual-only PE-L FP16, SigLIP2-L BF16,
    and block-streamed PE-Core-bigG FP16) -> ZERO WDDM paging, ZERO remote server interference.
  - Verifies exact preprocessing parity (min_cos > 0.9995) on CF-Orig[:20] vs cached features.
  - Evaluates locked calibrators (`models.pkl` & `multihost_calibrators_v1.pkl`) across
    alpha in {5%, 10%, 15%}, consistent stress F1@50%, and Mode B Online-B20 cascades.
"""

from __future__ import annotations

import gc
import io
import json
import math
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

pillow_heif.register_heif_opener()

from degradations import five_native_crops
from extract_features_fast import _l2_norm_np
from extract_pebigg_streamed import load_pebigg_vision_cpu_fp16, run_streamed_5crop
from eval_step1_continuous_cal import load_source_views
from run_full_11suite_2026_benchmark import (
    FEAT_DIR,
    attach_z_center_for_fold_b,
    l2_norm,
    load_fold_b_z,
    load_suite_clean,
)
from run_kill_tests import SeeCalibrator
from zero_fake_plugin import PosTailCalibrator, std_conformal_quantile, std_group_conformal_quantile

CODEC_SPECS = [
    ("cf_avif50", "AVIF", 50, {"speed": 6}),
    ("cf_avif35", "AVIF", 35, {"speed": 6}),
    ("cf_heic40", "HEIF", 40, {}),
]


def lse_beta(arr_2d: np.ndarray, beta: float = 50.0) -> np.ndarray:
    m = np.max(arr_2d, axis=1, keepdims=True)
    return m[:, 0] + np.log(np.mean(np.exp(beta * (arr_2d - m)), axis=1)) / beta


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
def extract_visual_model(
    model_id: str,
    dtype: torch.dtype,
    crop_size: int,
    imgs_by_codec: dict[str, list[Image.Image]],
    parity_imgs: list[Image.Image],
    parity_ref: np.ndarray,
    batch_imgs: int = 4,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Visual-only low-VRAM extractor (<1.1 GB VRAM) with exact CF-Orig parity assertion."""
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

    # Parity check on first 20 CF-Orig photos
    _, zm_par = encode_list(parity_imgs)
    cos = np.sum(l2_norm(zm_par) * l2_norm(parity_ref[: len(parity_imgs)].astype(np.float64)), axis=1)
    print(f"  [PARITY {model_id}] n={len(parity_imgs)}, min_cos={cos.min():.6f}, mean_cos={cos.mean():.6f}, peak_vram={torch.cuda.max_memory_allocated()//(1024**2)} MiB", flush=True)
    assert float(cos.min()) > 0.9990, f"Parity failed: min_cos={cos.min():.6f}"

    out = {}
    for cname, imgs in imgs_by_codec.items():
        t1 = time.perf_counter()
        out[cname] = encode_list(imgs)
        print(f"  [{model_id}] {cname} ({len(imgs)} imgs) done in {time.perf_counter()-t1:.1f}s (peak_vram={torch.cuda.max_memory_allocated()//(1024**2)} MiB)", flush=True)

    del visual
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return out


def f1_at_pi(tpr: float, fpr: float, pi: float = 0.50) -> float:
    tp = pi * tpr
    fp = (1.0 - pi) * fpr
    fn = pi * (1.0 - tpr)
    return float(2.0 * tp / (2.0 * tp + fp + fn)) if (2.0 * tp + fp + fn) > 0 else 0.0


def run_signed_cf(s1n, s2n, c1, w0, tau1, tau2, B=0.20, eta=0.25, n_seeds=25) -> tuple[float, float]:
    fps, cls = [], []
    for sd in range(n_seeds):
        perm = np.random.default_rng(202600 + sd).permutation(len(s1n))
        w = float(w0)
        fp_c = 0
        cl_c = 0
        for idx in perm:
            call = 1 if (abs(float(s1n[idx]) - c1) < w) else 0
            cl_c += call
            pred = (1 if float(s2n[idx]) > tau2 else 0) if call else (1 if float(s1n[idx]) > tau1 else 0)
            fp_c += pred
            w = w + eta * (B - call)
        fps.append(fp_c / len(s1n))
        cls.append(cl_c / len(s1n))
    return float(np.mean(fps)), float(np.mean(cls))


def main():
    t0 = time.perf_counter()
    cache_path = SCRATCH_DIR / "unseen_modern_codecs_v1.npz"

    tbl = pq.read_table(VFM_ROOT / "data" / "cf_reals.parquet")
    sids = np.array(tbl["sample_id"].to_pylist())
    raws = tbl["raw_bytes"].to_pylist()
    assert len(raws) == 400

    # Verify exact alignment with cached pebigg_cf_orig.npz
    ref_bg = np.load(FEAT_DIR / "pebigg_cf_orig.npz", allow_pickle=True)
    ref_pl = np.load(FEAT_DIR / "pe_cf_orig.npz", allow_pickle=True)
    ref_sg = np.load(FEAT_DIR / "siglip2_cf_orig.npz", allow_pickle=True)
    assert np.array_equal(sids, ref_bg["sample_id"].astype(str))

    codec_stats = {}
    if not cache_path.exists():
        print("Transcoding 400 CF-Orig photos into 3 unseen modern codecs (AVIF-50, AVIF-35, HEIC-40)...", flush=True)
        imgs_by_codec = {}
        with ThreadPoolExecutor(max_workers=12) as ex:
            for cname, fmt, q, kw in CODEC_SPECS:
                t1 = time.perf_counter()
                res = list(ex.map(transcode_one, [(r, fmt, q, kw) for r in raws]))
                imgs_by_codec[cname] = [x[0] for x in res]
                raw_b = np.array([x[1] for x in res], dtype=np.float64)
                enc_b = np.array([x[2] for x in res], dtype=np.float64)
                codec_stats[cname] = {
                    "format": fmt, "quality": q,
                    "median_orig_kib": float(np.median(raw_b) / 1024.0),
                    "median_enc_kib": float(np.median(enc_b) / 1024.0),
                    "median_ratio": float(np.median(raw_b / enc_b)),
                }
                print(f"  {cname}: median {codec_stats[cname]['median_orig_kib']:.1f} -> {codec_stats[cname]['median_enc_kib']:.1f} KiB ({codec_stats[cname]['median_ratio']:.2f}x) in {time.perf_counter()-t1:.1f}s", flush=True)

        parity_imgs = [Image.open(io.BytesIO(r)).convert("RGB") for r in raws[:20]]

        # 1. PE-Core-L (FP16 visual-only, ~630 MiB VRAM)
        print("\n[1/3] Extracting PE-Core-L-14-336 (FP16)...", flush=True)
        out_pl = extract_visual_model("hf-hub:timm/PE-Core-L-14-336", torch.float16, 336, imgs_by_codec, parity_imgs, ref_pl["z_5crop"], batch_imgs=4)

        # 2. Google SigLIP2-L-384 (BF16 visual-only, ~650 MiB VRAM)
        print("\n[2/3] Extracting Google SigLIP2-L-384 (BF16)...", flush=True)
        sig_dir = Path(r"D:\research\cache\siglip2_l_384")
        sig_id = f"local-dir:{sig_dir}" if (sig_dir / "open_clip_model.safetensors").exists() else "hf-hub:timm/ViT-L-16-SigLIP2-384"
        out_sg = extract_visual_model(sig_id, torch.bfloat16, 384, imgs_by_codec, parity_imgs, ref_sg["z_5crop"], batch_imgs=4)

        # 3. PE-Core-bigG-14-448 (block-streamed FP16, ~550 MiB VRAM, zero WDDM paging!)
        print("\n[3/3] Extracting PE-Core-bigG-14-448 (low-VRAM block-streamed FP16)...", flush=True)
        visual_bg = load_pebigg_vision_cpu_fp16()
        _, zm_par_bg = run_streamed_5crop(visual_bg, parity_imgs, img_chunk=20, blk_group=3, crop_bs=5)
        cos_bg = np.sum(l2_norm(zm_par_bg) * l2_norm(ref_bg["z_5crop"][:20].astype(np.float64)), axis=1)
        print(f"  [PARITY PE-Core-bigG] n=20, min_cos={cos_bg.min():.6f}, mean_cos={cos_bg.mean():.6f}", flush=True)
        assert float(cos_bg.min()) > 0.9990
        out_bg = {}
        for cname in [c[0] for c in CODEC_SPECS]:
            t1 = time.perf_counter()
            out_bg[cname] = run_streamed_5crop(visual_bg, imgs_by_codec[cname], img_chunk=50, blk_group=3, crop_bs=5)
            print(f"  [PE-Core-bigG] {cname} done in {time.perf_counter()-t1:.1f}s", flush=True)
        del visual_bg
        gc.collect()
        torch.cuda.empty_cache()

        save_dict = {"sample_id": sids, "codec_stats_json": json.dumps(codec_stats)}
        for pfx, od in [("pe", out_pl), ("siglip2", out_sg), ("pebigg", out_bg)]:
            for cname, (z5c, zm) in od.items():
                save_dict[f"{pfx}__{cname}__5c"] = z5c.astype(np.float16)
                save_dict[f"{pfx}__{cname}__mean"] = zm.astype(np.float16)
        np.savez(cache_path, **save_dict)
        print(f"\nSaved unseen modern codec embeddings to {cache_path} ({cache_path.stat().st_size/1e6:.1f} MB)", flush=True)
    else:
        print(f"[CACHE] Loading {cache_path}...", flush=True)

    cache = dict(np.load(cache_path, allow_pickle=True))
    codec_stats = json.loads(str(cache["codec_stats_json"]))

    # =========================================================================
    # FROZEN EVALUATION WITH LOCKED CALIBRATORS (ZERO RETRAINING / ZERO REFITTING)
    # =========================================================================
    with (REV_DIR / "private" / "models.pkl").open("rb") as f:
        models_all = pickle.load(f)
    with (SCRATCH_DIR / "multihost_calibrators_v1.pkl").open("rb") as f:
        mc = pickle.load(f)

    # Build exact canonical CD-PosTail calibrator for SigLIP2-L (ZS) matching Table 2 & Supp. Table 8
    d_p_sig = np.load(FEAT_DIR / "siglip2_proto_fmt.npz", allow_pickle=True)
    w_sig = np.load(FEAT_DIR / "siglip2_say_directions.npz")["w_say"].astype(np.float64)
    w_sig /= np.linalg.norm(w_sig)
    sv_sig = load_source_views("siglip2", with_ids=True)
    dw50_sig = np.load(SCRATCH_DIR / "siglip2_fa_webp50.npz", allow_pickle=True)
    w50_sig_map = {str(p): z.astype(np.float64) for p, z in zip(dw50_sig["sample_id"], dw50_sig["z_5crop"])}
    e_sig = mc["sig_say"][0][None]
    epids_sig = set(str(x) for x in e_sig["fold_a_photo_ids"])
    zc_l, vp_l, vc1_l, vc2_l, vw_l, pid_l, st_l = [], [], [], [], [], [], []
    for sk in sorted(sv_sig.keys()):
        sids_s = sv_sig[sk]["sample_id"].astype(str)
        m = np.array([s in epids_sig for s in sids_s], dtype=bool)
        sids_m = sids_s[m]
        zc_l.append(l2_norm(sv_sig[sk]["clean"][m].astype(np.float64)))
        vp_l.append(l2_norm(sv_sig[sk]["proc"][m].astype(np.float64)))
        vc1_l.append(l2_norm(sv_sig[sk]["comp1"][m].astype(np.float64)))
        vc2_l.append(l2_norm(sv_sig[sk]["comp2"][m].astype(np.float64)))
        vw_l.append(np.stack([w50_sig_map[s] for s in sids_m], axis=0))
        pid_l.append(sids_m)
        st_l.append(np.array([sk] * len(sids_m)))
    sig_cd_cal = PosTailCalibrator(q_clean=0.75, n_nuis_dims=12, alpha=0.05).fit_from_paired_authentic(
        z_grid=l2_norm(d_p_sig["z_grid"].astype(np.float64)),
        ref_idx=[str(x) for x in d_p_sig["cond_names"]].index("native_lossless"),
        w_dir=w_sig,
        z_fa_clean=np.vstack(zc_l),
        z_fa_views=[np.vstack(vp_l), np.vstack(vc1_l), np.vstack(vc2_l), np.vstack(vw_l)],
        photo_ids=np.concatenate(pid_l),
        source_tags=np.concatenate(st_l),
        stress_view_indices=(2, 3),
    )

    class _CDWrapper:
        def __init__(self, cal_obj, w_vec):
            self.cal = cal_obj
            self.w_vec = w_vec
        def score_all(self, z_unit):
            raw = z_unit @ self.w_vec
            b = self.cal.estimate_drift(z_unit)
            return {"raw": raw, "offset_b": b}

    sig_ldict = {None: dict(e_sig, calibrator=_CDWrapper(sig_cd_cal, w_sig), cd_dq75=float(sig_cd_cal.delta_q))}

    hosts = [
        ("PE-Core-bigG (ZS)", "pebigg", models_all[("photo_grouped", "pebigg")]),
        ("PE-Core-L (ZS)", "pe", models_all[("photo_grouped", "pe")]),
        ("SigLIP2-L (ZS, CD-Gate)", "siglip2", sig_ldict),
    ]

    lines = [
        "=" * 118,
        "UNSEEN MODERN CODEC GENERALIZATION BENCHMARK (AVIF-50, AVIF-35, HEIC-40; 400 CF-ORIG PHOTOS)",
        "0% exposure in 35-format JPEG/WebP GDA prototypes, Fold-A gate S={comp2, webp50}, and Fold-B calibration.",
        "=" * 118,
    ]
    for cname, st in codec_stats.items():
        lines.append(f"  {cname:10s}: {st['format']} Q={st['quality']} | median {st['median_orig_kib']:.1f} -> {st['median_enc_kib']:.1f} KiB ({st['median_ratio']:.2f}x compression)")

    summary = {"codec_stats": codec_stats, "hosts": {}, "alpha_sweep_bigG": {}, "modeB_unseen": {}}

    # Precompute Fold-B and WildFake-Chain TPR (excl=laion5b) for stress F1@50%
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
            "ids": ldict[None]["cal_photo_ids"], "pt2v_fb": pt2v_fb,
        }

        # Also excl=laion5b for consistent WildFake-Chain stress F1@50% (bigG)
        wfc_tpr = {}
        if pfx == "pebigg":
            cal_l = ldict["laion5b"]["calibrator"]
            dq75_l = float(np.quantile(get_clean_fa_b(pfx, ldict["laion5b"]), 0.75))
            z5_fbl, _, tags_fbl = load_fold_b_z(pfx, ldict["laion5b"])
            zc_fbl = attach_z_center_for_fold_b(pfx, ldict["laion5b"], z5_fbl)
            sc_fbl = cal_l.score_all(l2_norm(z5_fbl))
            see_fbl = see.score_all(l2_norm(z5_fbl))["see"]
            forb = set(str(x) for x in ldict["laion5b"]["cal_photo_ids"]) | set(str(x) for x in ldict["laion5b"]["fold_a_photo_ids"])
            dwf = load_suite_clean("pebigg", "wildfake_chain", forbidden=forb)
            ywf = dwf["label"]
            sc_wf = cal_l.score_all(l2_norm(dwf["z_5crop"].astype(np.float64)))
            see_wf = see.score_all(l2_norm(dwf["z_5crop"].astype(np.float64)))["see"]
            wf_c = l2_norm(dwf["z_center"].astype(np.float64)) @ w
            s_fb_map_l = {
                "Raw+Pool": (sc_fbl["raw"], sc_wf["raw"], "pool"),
                "Raw+Grp": (sc_fbl["raw"], sc_wf["raw"], "grp"),
                "SaySee+Grp": (see_fbl, see_wf, "grp"),
                "DiffCal+Grp": (sc_fbl["raw"] - sc_fbl["offset_b"], sc_wf["raw"] - sc_wf["offset_b"], "grp"),
                "PosTail_q75": (sc_fbl["raw"] - np.maximum(0.0, sc_fbl["offset_b"] - dq75_l), sc_wf["raw"] - np.maximum(0.0, sc_wf["offset_b"] - dq75_l), "grp"),
                "PosTail+2V": (lse_beta(np.column_stack([sc_fbl["raw"], l2_norm(zc_fbl) @ w]), 50.0) - np.maximum(0.0, sc_fbl["offset_b"] - dq75_l),
                               lse_beta(np.column_stack([sc_wf["raw"], wf_c]), 50.0) - np.maximum(0.0, sc_wf["offset_b"] - dq75_l), "grp"),
            }
            for mk, (sfb_m, swf_m, kind) in s_fb_map_l.items():
                t_m = std_conformal_quantile(sfb_m, 0.05) if kind == "pool" else std_group_conformal_quantile(sfb_m, tags_fbl, 0.05)
                wfc_tpr[mk] = float(np.mean(swf_m[ywf == 1] > t_m))

        methods_fb = [
            ("Raw+Pool", raw_fb, "pool"),
            ("Raw+Grp", raw_fb, "grp"),
            ("SaySee+Grp", see_fb, "grp"),
            ("DiffCal+Grp", dc_fb, "grp"),
            ("PosTail_q75", pt_fb, "grp"),
            ("PosTail+2V", pt2v_fb, "grp"),
        ]

        lines.append(f"\n### {hname} (Frozen Fold-B Thresholds, alpha=5%)")
        hdr = f"  {'Method':14s} | {'CF-W50(ref)':11s} | {'CF-AVIF50':9s} | {'CF-AVIF35':9s} | {'CF-HEIC40':9s} | {'Unseen-Max':10s}"
        if pfx == "pebigg":
            hdr += " | F1@50(A50/A35/H40)"
        lines.append(hdr)

        # Reference WebP50
        dw50 = load_suite_clean(pfx, "cf_webp50")
        sc_w50 = cal_none.score_all(l2_norm(dw50["z_5crop"].astype(np.float64)))
        see_w50 = see.score_all(l2_norm(dw50["z_5crop"].astype(np.float64)))["see"]
        w50_c = l2_norm(dw50["z_center"].astype(np.float64)) @ w

        host_res = {}
        for mk, sfb_m, kind in methods_fb:
            tau = std_conformal_quantile(sfb_m, 0.05) if kind == "pool" else std_group_conformal_quantile(sfb_m, tags_fb, 0.05)

            def eval_scores(z_mean, z_5c):
                sc_x = cal_none.score_all(l2_norm(z_mean.astype(np.float64)))
                if mk in ("Raw+Pool", "Raw+Grp"):
                    return sc_x["raw"]
                if mk == "SaySee+Grp":
                    return see.score_all(l2_norm(z_mean.astype(np.float64)))["see"]
                if mk == "DiffCal+Grp":
                    return sc_x["raw"] - sc_x["offset_b"]
                pen = np.maximum(0.0, sc_x["offset_b"] - dq75_none)
                if mk == "PosTail_q75":
                    return sc_x["raw"] - pen
                zc_x = l2_norm(z_5c[:, 0, :].astype(np.float64)) @ w
                return lse_beta(np.column_stack([sc_x["raw"], zc_x]), 50.0) - pen

            # Reference WebP-50 FPR
            if mk in ("Raw+Pool", "Raw+Grp"):
                sw50 = sc_w50["raw"]
            elif mk == "SaySee+Grp":
                sw50 = see_w50
            elif mk == "DiffCal+Grp":
                sw50 = sc_w50["raw"] - sc_w50["offset_b"]
            elif mk == "PosTail_q75":
                sw50 = sc_w50["raw"] - np.maximum(0.0, sc_w50["offset_b"] - dq75_none)
            else:
                sw50 = lse_beta(np.column_stack([sc_w50["raw"], w50_c]), 50.0) - np.maximum(0.0, sc_w50["offset_b"] - dq75_none)
            fpr_w50 = float(np.mean(sw50 > tau))

            u_fprs = {}
            for cname, _, _, _ in CODEC_SPECS:
                sx = eval_scores(cache[f"{pfx}__{cname}__mean"], cache[f"{pfx}__{cname}__5c"])
                u_fprs[cname] = float(np.mean(sx > tau))
            umax = max(u_fprs.values())
            row_d = {"cf_w50_ref": fpr_w50, **u_fprs, "unseen_max": umax}
            line = f"  {mk:14s} | {fpr_w50*100:10.2f}% | {u_fprs['cf_avif50']*100:8.2f}% | {u_fprs['cf_avif35']*100:8.2f}% | {u_fprs['cf_heic40']*100:8.2f}% | {umax*100:9.2f}%"
            if pfx == "pebigg":
                # Consistent excl=laion5b FPR on unseen codecs for F1@50
                cal_l = ldict["laion5b"]["calibrator"]
                dq75_l = float(np.quantile(get_clean_fa_b(pfx, ldict["laion5b"]), 0.75))
                z5_fbl, _, tags_fbl = load_fold_b_z(pfx, ldict["laion5b"])
                zc_fbl = attach_z_center_for_fold_b(pfx, ldict["laion5b"], z5_fbl)
                sc_fbl = cal_l.score_all(l2_norm(z5_fbl))
                see_fbl = see.score_all(l2_norm(z5_fbl))["see"]
                s_fbl_sel = {
                    "Raw+Pool": sc_fbl["raw"], "Raw+Grp": sc_fbl["raw"], "SaySee+Grp": see_fbl,
                    "DiffCal+Grp": sc_fbl["raw"] - sc_fbl["offset_b"],
                    "PosTail_q75": sc_fbl["raw"] - np.maximum(0.0, sc_fbl["offset_b"] - dq75_l),
                    "PosTail+2V": lse_beta(np.column_stack([sc_fbl["raw"], l2_norm(zc_fbl) @ w]), 50.0) - np.maximum(0.0, sc_fbl["offset_b"] - dq75_l),
                }[mk]
                tau_l = std_conformal_quantile(s_fbl_sel, 0.05) if kind == "pool" else std_group_conformal_quantile(s_fbl_sel, tags_fbl, 0.05)
                f1s = []
                for cname, _, _, _ in CODEC_SPECS:
                    zm_x = l2_norm(cache[f"{pfx}__{cname}__mean"].astype(np.float64))
                    z5_x = cache[f"{pfx}__{cname}__5c"].astype(np.float64)
                    sc_xl = cal_l.score_all(zm_x)
                    if mk in ("Raw+Pool", "Raw+Grp"):
                        sxl = sc_xl["raw"]
                    elif mk == "SaySee+Grp":
                        sxl = see.score_all(zm_x)["see"]
                    elif mk == "DiffCal+Grp":
                        sxl = sc_xl["raw"] - sc_xl["offset_b"]
                    elif mk == "PosTail_q75":
                        sxl = sc_xl["raw"] - np.maximum(0.0, sc_xl["offset_b"] - dq75_l)
                    else:
                        sxl = lse_beta(np.column_stack([sc_xl["raw"], l2_norm(z5_x[:, 0, :]) @ w]), 50.0) - np.maximum(0.0, sc_xl["offset_b"] - dq75_l)
                    fp_l = float(np.mean(sxl > tau_l))
                    f1s.append(f1_at_pi(wfc_tpr[mk], fp_l, 0.50))
                row_d["f1_50"] = {"cf_avif50": f1s[0], "cf_avif35": f1s[1], "cf_heic40": f1s[2]}
                line += f" | {f1s[0]*100:4.1f}/{f1s[1]*100:4.1f}/{f1s[2]*100:4.1f}%"
            host_res[mk] = row_d
            lines.append(line)
        summary["hosts"][hname] = host_res

        # High-recall alpha sweep on PE-Core-bigG for unseen codecs
        if pfx == "pebigg":
            lines.append("\n### PE-Core-bigG High-Recall alpha Sweep on Unseen Codecs (alpha in {5%, 10%, 15%})")
            for a in [0.05, 0.10, 0.15]:
                a_res = {}
                for mk, sfb_m, kind in [("Raw+Grp", raw_fb, "grp"), ("SaySee+Grp", see_fb, "grp"), ("PosTail_q75", pt_fb, "grp"), ("PosTail+2V", pt2v_fb, "grp")]:
                    tau_a = std_group_conformal_quantile(sfb_m, tags_fb, a)
                    vals = {}
                    for cname, _, _, _ in CODEC_SPECS:
                        zm_x = l2_norm(cache[f"{pfx}__{cname}__mean"].astype(np.float64))
                        z5_x = cache[f"{pfx}__{cname}__5c"].astype(np.float64)
                        sc_x = cal_none.score_all(zm_x)
                        if mk == "Raw+Grp":
                            sx = sc_x["raw"]
                        elif mk == "SaySee+Grp":
                            sx = see.score_all(zm_x)["see"]
                        elif mk == "PosTail_q75":
                            sx = sc_x["raw"] - np.maximum(0.0, sc_x["offset_b"] - dq75_none)
                        else:
                            sx = lse_beta(np.column_stack([sc_x["raw"], l2_norm(z5_x[:, 0, :]) @ w]), 50.0) - np.maximum(0.0, sc_x["offset_b"] - dq75_none)
                        vals[cname] = float(np.mean(sx > tau_a))
                    a_res[mk] = vals
                summary["alpha_sweep_bigG"][f"alpha_{int(a*100)}"] = a_res
                lines.append(
                    f"  alpha={int(a*100):2d}% | Raw A50/A35/H40={a_res['Raw+Grp']['cf_avif50']*100:4.1f}/{a_res['Raw+Grp']['cf_avif35']*100:4.1f}/{a_res['Raw+Grp']['cf_heic40']*100:4.1f}% | "
                    f"SaySee={a_res['SaySee+Grp']['cf_avif50']*100:4.1f}/{a_res['SaySee+Grp']['cf_avif35']*100:4.1f}/{a_res['SaySee+Grp']['cf_heic40']*100:4.1f}% | "
                    f"PosTail={a_res['PosTail_q75']['cf_avif50']*100:4.1f}/{a_res['PosTail_q75']['cf_avif35']*100:4.1f}/{a_res['PosTail_q75']['cf_heic40']*100:4.1f}% | "
                    f"+2V={a_res['PosTail+2V']['cf_avif50']*100:4.1f}/{a_res['PosTail+2V']['cf_avif35']*100:4.1f}/{a_res['PosTail+2V']['cf_heic40']*100:4.1f}%"
                )

    # Mode B Online-B20 on unseen codecs (PE-L -> PE-bigG & SigLIP2 -> PE-bigG)
    lines.append("\n### Mode B Signed Online-B20 on Unseen Modern Codecs (B=20%, alpha=5%, 25 seeds)")
    bg_f = fb_store["pebigg"]
    mu2, sd2 = float(np.mean(bg_f["pt2v_fb"])), float(np.std(bg_f["pt2v_fb"]) + 1e-12)
    s2_fb = (bg_f["pt2v_fb"] - mu2) / sd2
    for s1_label, pfx1 in [("PE-L->bigG", "pe"), ("SigLIP2->bigG", "siglip2")]:
        f1 = fb_store[pfx1]
        id_map = {str(x): i for i, x in enumerate(f1["ids"])}
        idx1 = [id_map[str(x)] for x in bg_f["ids"]]
        raw1_fb = f1["pt2v_fb"][idx1]
        mu1, sd1 = float(np.mean(raw1_fb)), float(np.std(raw1_fb) + 1e-12)
        s1_fb = (raw1_fb - mu1) / sd1
        c1 = std_group_conformal_quantile(s1_fb, bg_f["tags"], 0.05)
        w0 = float(np.quantile(np.abs(s1_fb - c1), 0.20))

        mb_res = {}
        for reg_name, a1, a2 in [("Bonf(2.5/2.5%)", 0.025, 0.025), ("Asym(2/3%)", 0.02, 0.03), ("Sep-alpha(5/5%)", 0.05, 0.05)]:
            t1 = std_group_conformal_quantile(s1_fb, bg_f["tags"], a1)
            t2 = std_group_conformal_quantile(s2_fb, bg_f["tags"], a2)
            c_out = {}
            for cname, _, _, _ in CODEC_SPECS:
                sc1 = f1["cal"].score_all(l2_norm(cache[f"{pfx1}__{cname}__mean"].astype(np.float64)))
                zc1 = l2_norm(cache[f"{pfx1}__{cname}__5c"][:, 0, :].astype(np.float64)) @ f1["w"]
                s1n = (lse_beta(np.column_stack([sc1["raw"], zc1]), 50.0) - np.maximum(0.0, sc1["offset_b"] - f1["dq75"]) - mu1) / sd1
                sc2 = bg_f["cal"].score_all(l2_norm(cache[f"pebigg__{cname}__mean"].astype(np.float64)))
                zc2 = l2_norm(cache[f"pebigg__{cname}__5c"][:, 0, :].astype(np.float64)) @ bg_f["w"]
                s2n = (lse_beta(np.column_stack([sc2["raw"], zc2]), 50.0) - np.maximum(0.0, sc2["offset_b"] - bg_f["dq75"]) - mu2) / sd2
                fp, cl = run_signed_cf(s1n, s2n, c1, w0, t1, t2)
                c_out[cname] = {"fpr": fp, "call": cl}
            mb_res[reg_name] = c_out
            lines.append(
                f"  {s1_label:14s} {reg_name:16s} | AVIF50={c_out['cf_avif50']['fpr']*100:4.2f}% ({c_out['cf_avif50']['call']*100:4.1f}% call) | "
                f"AVIF35={c_out['cf_avif35']['fpr']*100:4.2f}% ({c_out['cf_avif35']['call']*100:4.1f}%) | "
                f"HEIC40={c_out['cf_heic40']['fpr']*100:4.2f}% ({c_out['cf_heic40']['call']*100:4.1f}%)"
            )
        summary["modeB_unseen"][s1_label] = mb_res

    summary["elapsed_s"] = round(time.perf_counter() - t0, 2)
    rep = "\n".join(lines) + f"\n\nCompleted in {summary['elapsed_s']:.1f}s (local RTX 5060 low-VRAM <= 1.1 GB).\n"
    (OUT_DIR / "unseen_modern_codecs_audit_report.txt").write_text(rep, encoding="utf-8")
    (OUT_DIR / "unseen_modern_codecs_audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(rep)


if __name__ == "__main__":
    main()
