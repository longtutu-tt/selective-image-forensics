"""
Pre-History Format Confound Kill-Test (Stage 1: PE-Core-L, ~3.5 min on RTX 5060)
(`antigravity/experiments/selective-image-forensics/2026-12-25/prehistory-format-killtest`)

Causal test resolving whether the strong `-ds_jpeg50` signal found in Round 4
(PE-Core-L: 85.6% AUROC on Post-WeChat, 98.8% on MLLM-Tex-Q75) is:
  (H1) A genuine Real-vs-AI physical/statistical property under second compression, OR
  (H0) A pre-history source-format artifact (native JPEG reals vs native PNG fakes).

Cohorts (ALL resized to 768px short-side + JPEG Q=75 before probing with JPEG Q=50 & WebP Q=50):
  A. Native JPEG vs Native JPEG (ZERO format asymmetry):
     1. wildfake_jpeg    (150R / 150F, all native JPEG)
     2. of_core_jpeg     (150R / 150F, all native JPEG)
     3. of_reddit_jpeg   (150R / 150F, all native JPEG)
     4. aivr_jpeg        (150R / 150F, all native JPEG)
  B. Native PNG vs Native PNG (ZERO format asymmetry, ZERO prior JPEG on either side):
     5. aivr_png_1gen    (71R / 71F, all native PNG -> 768px JPEG Q75 -> probe Q50)
     6. mllml_hyb_png_1g (150R / 150F, all native PNG -> 768px JPEG Q75 -> probe Q50)
  C. Same-Image Causal Pre-History Counterfactual on Native PNGs (`aivr_png` & `mllml_hyb_png`):
     - 2gen:   BOTH Real & Fake undergo prior JPEG Q85 -> 768px JPEG Q75 -> probe Q50
     - Mimic:  Real undergoes prior JPEG Q85 -> 768px JPEG Q75, Fake stays PNG -> 768px JPEG Q75
               (recreating the exact WeChat/MLLM-Tex pre-history asymmetry on the SAME images!)
     - RevMim: Real stays PNG -> 768px JPEG Q75, Fake undergoes prior JPEG Q85 -> 768px JPEG Q75
               (REVERSING the pre-history asymmetry! If H0 is true, `-ds_jpeg50` AUROC will FLIP < 50%!)

Also evaluates zero-extra-cost 5-crop `Patch_Top2` and `CropHot` (`max_crop - med_crop`) across all cohorts.
Strictly read-only access to D:/research/vfm-risk-forensics.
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
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve

from degradations import five_native_crops, reencode, resize_short_side

OUT_DIR = Path(__file__).resolve().parent
SCRATCH_DIR = Path(r"D:\research\cache\antigravity_scratch_20261225")
SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR = VFM_ROOT / "data"
FEAT_DIR = VFM_ROOT / "features"


def l2_norm(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12, None)


def pauc_1to5(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.int64)
    s = np.asarray(s, dtype=np.float64)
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


def paired_boot_delta(y, s_new, s_base, fn, n_boot=1000, seed=2026):
    y = np.asarray(y, dtype=np.int64)
    s_new = np.asarray(s_new, dtype=np.float64)
    s_base = np.asarray(s_base, dtype=np.float64)
    b0, b1 = float(fn(y, s_base)), float(fn(y, s_new))
    rng = np.random.default_rng(seed)
    ir, ifk = np.where(y == 0)[0], np.where(y == 1)[0]
    ds = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(ir, len(ir), True), rng.choice(ifk, len(ifk), True)])
        ds[b] = float(fn(y[idx], s_new[idx])) - float(fn(y[idx], s_base[idx]))
    lo, hi = np.quantile(ds, [0.025, 0.975])
    return {"base": b0, "new": b1, "delta": b1 - b0, "ci95": [float(lo), float(hi)]}


def load_filtered(name: str, fmt_want: str, n_per_class: int, sub_filter: str | None = None, seed: int = 20261225):
    tbl = pq.read_table(DATA_DIR / f"{name}.parquet", columns=["sample_id", "label", "source", "raw_bytes"])
    labs = tbl["label"].to_numpy().astype(np.int64)
    if name == "ai_vs_real":
        labs = 1 - labs
    srcs = tbl["source"].to_pylist()
    raws = tbl["raw_bytes"].to_pylist()
    sids = tbl["sample_id"].to_pylist()

    r_idx, f_idx = [], []
    for i in range(len(labs)):
        if sub_filter is not None and not srcs[i].endswith(sub_filter):
            continue
        im = Image.open(io.BytesIO(raws[i]))
        if im.format != fmt_want:
            continue
        if labs[i] == 0:
            r_idx.append(i)
        else:
            f_idx.append(i)

    rng = np.random.default_rng(seed)
    nr = min(n_per_class, len(r_idx))
    nf = min(n_per_class, len(f_idx))
    sel_r = sorted(rng.choice(r_idx, size=nr, replace=False).tolist())
    sel_f = sorted(rng.choice(f_idx, size=nf, replace=False).tolist())
    sel = sel_r + sel_f
    imgs = [Image.open(io.BytesIO(raws[i])).convert("RGB") for i in sel]
    y = np.array([labs[i] for i in sel], dtype=np.int64)
    ids = np.array([sids[i] for i in sel])
    return imgs, y, ids


def prep_q75(im: Image.Image, prior_q85: bool = False) -> Image.Image:
    x = im.convert("RGB")
    if prior_q85:
        x = reencode(x, "jpeg", 85)
    x = resize_short_side(x, 768)
    return reencode(x, "jpeg", 75)


@torch.no_grad()
def extract_pe_l_orig_and_probes(enc_fn, imgs: list[Image.Image], batch_imgs: int = 8) -> dict[str, np.ndarray]:
    mean_t = torch.tensor((0.5, 0.5, 0.5), device="cuda", dtype=torch.float16).view(1, 3, 1, 1)
    std_t = torch.tensor((0.5, 0.5, 0.5), device="cuda", dtype=torch.float16).view(1, 3, 1, 1)
    out = {}
    for view in ["orig", "jpeg50", "webp50"]:
        z5_list, crop_list = [], []
        for s in range(0, len(imgs), batch_imgs):
            sub = imgs[s : s + batch_imgs]
            arrs = []
            for im in sub:
                im_v = im if view == "orig" else reencode(im, "jpeg" if view == "jpeg50" else "webp", 50)
                crops = five_native_crops(im_v, 336)
                arrs.append(np.stack([np.asarray(c, dtype=np.uint8) for c in crops], axis=0))
            arr = np.concatenate(arrs, axis=0)
            x = torch.from_numpy(arr).to("cuda", non_blocking=True).permute(0, 3, 1, 2).to(torch.float16).div_(255.0)
            x.sub_(mean_t).div_(std_t)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                f = enc_fn(x).float()
            f = torch.nn.functional.normalize(f, dim=-1).cpu().numpy().reshape(len(sub), 5, -1)
            z5_list.append(l2_norm(f.mean(axis=1)))
            if view == "orig":
                crop_list.append(f)
        out[f"z_{view}"] = np.vstack(z5_list).astype(np.float32)
        if view == "orig":
            out["z_orig_5crops"] = np.concatenate(crop_list, axis=0).astype(np.float32)
    return out


def main():
    t0 = time.perf_counter()
    print("Building matched-format cohorts & 2x2 causal pre-history factorial...", flush=True)
    cohorts: dict[str, tuple[list[Image.Image], np.ndarray]] = {}

    # A. Native JPEG vs Native JPEG (all passed through identical 768px JPEG Q75)
    for cname, ds_name in [
        ("wildfake_jpeg_q75", "wildfake"),
        ("of_core_jpeg_q75", "openfake_core"),
        ("of_reddit_jpeg_q75", "openfake_reddit"),
        ("aivr_jpeg_q75", "ai_vs_real"),
    ]:
        imgs_raw, y, _ = load_filtered(ds_name, "JPEG", 150)
        cohorts[cname] = ([prep_q75(im, prior_q85=False) for im in imgs_raw], y)

    # B. Native PNG vs Native PNG + Causal 2x2 pre-history branches
    for prefix, ds_name, n_cls, sub_f in [
        ("aivr_png", "ai_vs_real", 71, None),
        ("mllml_hyb_png", "mllmgenset_large", 150, "/Hybrid Images"),
    ]:
        imgs_raw, y, _ = load_filtered(ds_name, "PNG", n_cls, sub_filter=sub_f)
        # Branch 1: 1-gen (BOTH start PNG -> 768px Q75)
        cohorts[f"{prefix}_1gen_same"] = ([prep_q75(im, prior_q85=False) for im in imgs_raw], y)
        # Branch 2: 2-gen (BOTH undergo prior Q85 -> 768px Q75)
        cohorts[f"{prefix}_2gen_same"] = ([prep_q75(im, prior_q85=True) for im in imgs_raw], y)
        # Branch 3: Mimic WeChat/MLLM-Tex asymmetry (Real=Q85->Q75, Fake=PNG->Q75)
        cohorts[f"{prefix}_mimic_Rjpeg_Fpng"] = (
            [prep_q75(im, prior_q85=(int(lab) == 0)) for im, lab in zip(imgs_raw, y)],
            y,
        )
        # Branch 4: REVERSED asymmetry (Real=PNG->Q75, Fake=Q85->Q75)
        cohorts[f"{prefix}_rev_Rpng_Fjpeg"] = (
            [prep_q75(im, prior_q85=(int(lab) == 1)) for im, lab in zip(imgs_raw, y)],
            y,
        )

    for k, (imgs, y) in cohorts.items():
        print(f"  {k:28s}: n={len(imgs):3d} (R={(y==0).sum()}, F={(y==1).sum()})", flush=True)

    cache_p = SCRATCH_DIR / "pe_l_prehistory_killtest_v1.npz"
    if cache_p.exists():
        print(f"[CACHE] Loading {cache_p}", flush=True)
        feats_all = dict(np.load(cache_p, allow_pickle=True))
    else:
        print("\nExtracting PE-Core-L-14-336 (orig 5-crop + jpeg50 + webp50) on RTX 5060...", flush=True)
        m, _, _ = open_clip.create_model_and_transforms("hf-hub:timm/PE-Core-L-14-336")
        m = m.to("cuda", dtype=torch.float16).eval()
        enc_fn = lambda x: m.encode_image(x, normalize=True)
        feats_all = {}
        for cname, (imgs, _) in cohorts.items():
            tc = time.perf_counter()
            res = extract_pe_l_orig_and_probes(enc_fn, imgs, batch_imgs=8)
            for k, v in res.items():
                feats_all[f"{cname}__{k}"] = v
            print(f"  Done {cname:28s} (n={len(imgs):3d} x 3 views) in {time.perf_counter()-tc:.1f}s", flush=True)
        del m
        gc.collect()
        torch.cuda.empty_cache()
        np.savez(cache_p, **feats_all)

    w = np.load(FEAT_DIR / "pe_say_directions.npz")["w_say"].astype(np.float64)
    w /= np.linalg.norm(w)

    rows = []
    lines = []
    lines.append("=" * 124)
    lines.append("PRE-HISTORY FORMAT CONFOUND KILL-TEST (STAGE 1: PE-Core-L-14-336, 768px JPEG Q75 NORMALIZED)")
    lines.append("=" * 124)
    header = (
        f"{'Cohort':28s} | {'R/F':7s} | {'dsJ Real':9s} | {'dsJ Fake':9s} | "
        f"{'Raw AUC':7s} | {'-dsJ AUC':8s} | {'-dsW AUC':8s} | "
        f"{'R-dsJ dAUC':10s} | {'R-dsJ dpAUC [95% CI]':24s} | {'Top2 dpAUC':10s} | {'Hot dpAUC':10s}"
    )
    lines.append(header)
    lines.append("-" * 124)

    summary = {}
    for cname, (_, y) in cohorts.items():
        z0 = l2_norm(feats_all[f"{cname}__z_orig"].astype(np.float64))
        zj = l2_norm(feats_all[f"{cname}__z_jpeg50"].astype(np.float64))
        zw = l2_norm(feats_all[f"{cname}__z_webp50"].astype(np.float64))
        zc = l2_norm(feats_all[f"{cname}__z_orig_5crops"].astype(np.float64))

        s0 = z0 @ w
        ds_j = (zj @ w) - s0
        ds_w = (zw @ w) - s0
        cs = np.einsum("ncd,d->nc", zc, w)
        top2 = np.mean(np.sort(cs, axis=1)[:, -2:], axis=1)
        chot = np.max(cs, axis=1) - np.median(cs, axis=1)

        # Standardize s0 and chot on reals for zero-fake scale alignment (diagnostic)
        s0_z = (s0 - s0[y == 0].mean()) / max(s0[y == 0].std(), 1e-6)
        ch_z = (chot - chot[y == 0].mean()) / max(chot[y == 0].std(), 1e-6)
        s_hot = s0_z + 0.25 * ch_z
        s_mdj = s0 - 1.0 * ds_j

        auc_raw = float(roc_auc_score(y, s0))
        auc_ndsj = float(roc_auc_score(y, -ds_j))
        auc_ndsw = float(roc_auc_score(y, -ds_w))
        b_auc = paired_boot_delta(y, s_mdj, s0, roc_auc_score, n_boot=1000)
        b_pauc = paired_boot_delta(y, s_mdj, s0, pauc_1to5, n_boot=1000)
        b_top2 = paired_boot_delta(y, top2, s0, pauc_1to5, n_boot=1000)
        b_hot = paired_boot_delta(y, s_hot, s0, pauc_1to5, n_boot=1000)

        dsj_r = float(ds_j[y == 0].mean())
        dsj_f = float(ds_j[y == 1].mean())
        dsw_r = float(ds_w[y == 0].mean())
        dsw_f = float(ds_w[y == 1].mean())

        lo, hi = b_pauc["ci95"]
        lines.append(
            f"{cname:28s} | {(y==0).sum():3d}/{(y==1).sum():3d} | {dsj_r:+9.4f} | {dsj_f:+9.4f} | "
            f"{auc_raw*100:6.2f}% | {auc_ndsj*100:7.2f}% | {auc_ndsw*100:7.2f}% | "
            f"{b_auc['delta']*100:+9.2f}pp | {b_pauc['delta']*100:+6.2f}pp [{lo*100:+6.2f},{hi*100:+6.2f}] | "
            f"{b_top2['delta']*100:+9.2f}pp | {b_hot['delta']*100:+9.2f}pp"
        )
        rec = {
            "cohort": cname,
            "n_real": int((y == 0).sum()),
            "n_fake": int((y == 1).sum()),
            "ds_jpeg50_real_mean": round(dsj_r, 6),
            "ds_jpeg50_fake_mean": round(dsj_f, 6),
            "ds_webp50_real_mean": round(dsw_r, 6),
            "ds_webp50_fake_mean": round(dsw_f, 6),
            "raw_auc": round(auc_raw, 6),
            "neg_ds_jpeg50_auc": round(auc_ndsj, 6),
            "neg_ds_webp50_auc": round(auc_ndsw, 6),
            "raw_minus_dsj_delta_auc": round(b_auc["delta"], 6),
            "raw_minus_dsj_delta_pauc": round(b_pauc["delta"], 6),
            "raw_minus_dsj_delta_pauc_ci95_lo": round(lo, 6),
            "raw_minus_dsj_delta_pauc_ci95_hi": round(hi, 6),
            "patch_top2_delta_pauc": round(b_top2["delta"], 6),
            "crophot_delta_pauc": round(b_hot["delta"], 6),
        }
        rows.append(rec)
        summary[cname] = rec

    report = "\n".join(lines) + "\n"
    print("\n" + report, flush=True)
    (OUT_DIR / "stage1_killtest_report.txt").write_bytes(report.encode("utf-8"))
    (OUT_DIR / "stage1_killtest_summary.json").write_bytes(
        (json.dumps(summary, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    )
    with (OUT_DIR / "stage1_killtest_table.csv").open("w", newline="", encoding="utf-8") as f:
        wcsv = csv.DictWriter(f, list(rows[0].keys()))
        wcsv.writeheader()
        wcsv.writerows(rows)
    print(f"Completed Stage 1 Kill-Test in {time.perf_counter()-t0:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
