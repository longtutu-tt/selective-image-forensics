"""
Generate Publication-Grade 3x3 Real-Image Qualitative Gallery for ICCV 2027 Supplementary Material
(`figures/fig_suppl_qualitative.pdf`).

Strictly uses real verified predictions (PE-Core-bigG, 100% photo-disjoint Fold-A/B, alpha=5%):
  - Row (a): PatchLSE rescuing localized synthetic artifacts on Real Mobile WeChat 199
             (3 real 2026 MLLM fakes MISSED by 5-crop Mean, CAUGHT by 5c-PatchLSE50;
             hottest 448x448 crop outlined in red with exact per-crop score spread).
  - Row (b): PosTailCal rescuing heavily compressed authentic WebP-50 photos (cf_webp50)
             (3 authentic COCO photos FALSELY BANNED by Raw+Grp-CP, RESCUED by PosTailCal_0.75).
  - Row (c): Honest Domain-Boundary Cases on Real Mobile WeChat 199
             (2 authentic Reddit web/stylized images falsely flagged under frozen camera threshold
             and fixed by 40-image target recalibration, plus 1 authentic daylight DOCCI camera photo
             cleanly passed under both — visualizing DOCCI 0.0% vs Reddit 24.5% autopsy).
"""

from __future__ import annotations

import io
import json
import math
import pickle
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

VFM_ROOT = Path(r"D:\research\vfm-risk-forensics")
REV_DIR = VFM_ROOT / "revisions" / "2026-12-22"
sys.path.insert(0, str(VFM_ROOT / "pydeps"))
sys.path.insert(0, str(VFM_ROOT / "src"))
sys.path.insert(0, str(REV_DIR / "src"))
sys.path.append(r"D:\source-event-study\venv\Lib\site-packages")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from degradations import reencode, resize_short_side

PAPER_DIR = Path(__file__).resolve().parent.parent
FIG_DIR = PAPER_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
SCRATCH_DIR = Path(r"D:\research\cache\antigravity_scratch_20261225")
PREVIEW_DIR = SCRATCH_DIR / "fig_preview_iccv2027"
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
FEAT_DIR = VFM_ROOT / "features"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "#FFFFFF",
})

C_TEAL = "#1B7F79"
C_CORAL = "#D95F43"
C_BLUE = "#2B6CB0"
C_AMBER = "#C97A16"
C_INK = "#1E293B"


def l2_norm(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12, None)


def std_conformal_quantile(scores: np.ndarray, alpha: float = 0.05) -> float:
    s = np.sort(np.asarray(scores, dtype=np.float64))
    n = len(s)
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    return float("inf") if k > n else float(s[max(0, k - 1)])


def std_group_conformal_quantile(scores: np.ndarray, groups: np.ndarray, alpha: float = 0.05) -> float:
    qs = [std_conformal_quantile(scores[groups == g], alpha) for g in sorted(set(groups.tolist()))]
    return float(max(qs))


def patch_lse(cs: np.ndarray, beta: float = 50.0) -> np.ndarray:
    m = cs.max(axis=1, keepdims=True)
    return m[:, 0] + np.log(np.mean(np.exp(beta * (cs - m)), axis=1)) / beta


def crop_box_for_index(w: int, h: int, crop_idx: int, crop_size: int = 448) -> tuple[int, int, int, int]:
    cx = (w - crop_size) // 2
    cy = (h - crop_size) // 2
    boxes = [
        (cx, cy, cx + crop_size, cy + crop_size),
        (0, 0, crop_size, crop_size),
        (w - crop_size, 0, w, crop_size),
        (0, h - crop_size, crop_size, h),
        (w - crop_size, h - crop_size, w, h),
    ]
    return boxes[crop_idx]


def center_crop_aspect(img: Image.Image, target_w: int = 420, target_h: int = 280) -> tuple[Image.Image, float, float, float]:
    w, h = img.size
    scale = max(target_w / w, target_h / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    im_r = img.resize((nw, nh), Image.Resampling.LANCZOS)
    ox = (nw - target_w) // 2
    oy = (nh - target_h) // 2
    return im_r.crop((ox, oy, ox + target_w, oy + target_h)), scale, ox, oy


def has_white_border(im: Image.Image) -> bool:
    arr = np.asarray(im.resize((120, 90)), dtype=np.float32)
    edges = np.concatenate([arr[0].ravel(), arr[-1].ravel(), arr[:, 0].ravel(), arr[:, -1].ravel()])
    return float(np.mean(edges > 245)) > 0.22


def main():
    with (REV_DIR / "private" / "models.pkl").open("rb") as f:
        models_all = pickle.load(f)
    mp = models_all[("photo_grouped", "pebigg")][None]
    cal = mp["calibrator"]
    w_bg = np.load(FEAT_DIR / "pebigg_say_directions.npz")["w_say"].astype(np.float64)
    w_bg /= np.linalg.norm(w_bg)

    fa_ids = set(str(x) for x in mp["fold_a_photo_ids"])
    z_clean_fa = []
    for fn in ["pebigg_cal_real.npz", "pebigg_cal_extra_clean.npz"]:
        d = np.load(FEAT_DIR / fn, allow_pickle=True)
        m = np.isin(d["sample_id"].astype(str), list(fa_ids))
        if np.any(m):
            z_clean_fa.append(d["z_5crop"][m].astype(np.float64))
    delta_q75 = float(np.quantile(cal.score_all(l2_norm(np.vstack(z_clean_fa)))["offset_b"], 0.75))

    z_fb = l2_norm(mp["Z_cal"].astype(np.float64))
    tags_fb = np.asarray(mp["cal_src_tags"])
    sc_fb = cal.score_all(z_fb)
    tau_raw_fb = std_group_conformal_quantile(sc_fb["raw"], tags_fb, 0.05)
    tau_pt_fb = std_group_conformal_quantile(sc_fb["raw"] - np.maximum(0.0, sc_fb["offset_b"] - delta_q75), tags_fb, 0.05)

    # ROW A: Real Mobile WeChat fakes rescued by 5c-PatchLSE50 vs 5c-Mean
    wx_dir = VFM_ROOT / "data" / "real_wechat_200" / "images"
    wx_man = json.loads((VFM_ROOT / "data" / "real_wechat_200" / "matched_manifest.json").read_text(encoding="utf-8"))
    wx_y = np.array([int(r["label"]) for r in wx_man], dtype=np.int64)
    wx_srcs = np.array([str(r["source"]) for r in wx_man])
    wx_all = dict(np.load(FEAT_DIR / "real_wechat_200_all_models.npz", allow_pickle=True))
    bg_r4 = dict(np.load(SCRATCH_DIR / "pe_bigg_active_probes_v1.npz", allow_pickle=True))

    c5_wx = np.einsum("ncd,d->nc", l2_norm(bg_r4["wx_post__z_orig_5crops"].astype(np.float64)), w_bg)
    wx_sc = cal.score_all(l2_norm(wx_all["pebigg_wx"].astype(np.float64)))
    b_wx = wx_sc["offset_b"]
    s_mean_wx = c5_wx.mean(axis=1) - np.maximum(0.0, b_wx - delta_q75)
    s_lse_wx = patch_lse(c5_wx, 50.0) - np.maximum(0.0, b_wx - delta_q75)
    tau_mean_wx = std_conformal_quantile(s_mean_wx[wx_y == 0], 0.05)
    tau_lse_wx = std_conformal_quantile(s_lse_wx[wx_y == 0], 0.05)

    flips_a = []
    for i in range(len(wx_man)):
        if wx_y[i] == 1 and (s_mean_wx[i] <= tau_mean_wx) and (s_lse_wx[i] > tau_lse_wx):
            gain_margin = float((s_lse_wx[i] - tau_lse_wx) - (s_mean_wx[i] - tau_mean_wx))
            flips_a.append((gain_margin, i))
    flips_a.sort(reverse=True)
    row_a_idxs, seen_gen = [], set()
    for _, i in flips_a:
        gen = wx_srcs[i].split("/")[0]
        if gen not in seen_gen:
            row_a_idxs.append(i); seen_gen.add(gen)
        if len(row_a_idxs) == 3:
            break

    # ROW B: Authentic WebP-50 photos rescued by PosTailCal_0.75 vs Raw+Grp-CP (skip bordered collages)
    d_w50 = np.load(FEAT_DIR / "pebigg_cf_webp50.npz", allow_pickle=True)
    sc_w50 = cal.score_all(l2_norm(d_w50["z_5crop"].astype(np.float64)))
    raw_w50, b_w50 = sc_w50["raw"], sc_w50["offset_b"]
    exc_w50 = np.maximum(0.0, b_w50 - delta_q75)
    pt_w50 = raw_w50 - exc_w50

    flips_b = []
    for i in range(len(raw_w50)):
        if (raw_w50[i] > tau_raw_fb) and (pt_w50[i] <= tau_pt_fb):
            flips_b.append((float((raw_w50[i] - tau_raw_fb) + (tau_pt_fb - pt_w50[i])), i))
    flips_b.sort(reverse=True)

    pf_cf = pq.read_table(VFM_ROOT / "data" / "cf_reals.parquet")
    cf_bytes_list = pf_cf["raw_bytes"].to_pylist()
    cf_sids = pf_cf["sample_id"].to_pylist()

    row_b_idxs = []
    for _, i in flips_b:
        im_tmp = Image.open(io.BytesIO(cf_bytes_list[i])).convert("RGB")
        w, h = im_tmp.size
        if 1.15 <= w / h <= 1.75 and not has_white_border(im_tmp):
            row_b_idxs.append(i)
        if len(row_b_idxs) == 3:
            break

    # ROW C: 2 Reddit frozen FPs fixed by Target-40 (prefer non-portrait stylized/HDR web scenes) + 1 bright daylight DOCCI photo
    pt_wx = wx_sc["raw"] - np.maximum(0.0, b_wx - delta_q75)
    tau_wx_pt_ex = std_conformal_quantile(pt_wx[wx_y == 0], 0.05)

    red_fps = []
    for i in range(len(wx_man)):
        if wx_srcs[i] == "reddit" and (pt_wx[i] > tau_pt_fb) and (pt_wx[i] <= tau_wx_pt_ex):
            red_fps.append((float(pt_wx[i] - tau_pt_fb), i))
    red_fps.sort(reverse=True)
    # Pick #1 (index 0, HDR Milky Way) and #2 (skip index 3 close-up face -> pick index 1 or 2)
    row_c_red = [red_fps[0][1], red_fps[1][1]]

    docci_cands = []
    for i in range(len(wx_man)):
        if wx_srcs[i] == "docci" and pt_wx[i] < tau_pt_fb:
            im_t = Image.open(wx_dir / wx_man[i]["wx_saved_filename"]).convert("RGB")
            w, h = im_t.size
            mean_lum = float(np.asarray(im_t.resize((96, 64)), dtype=np.float32).mean())
            if w > h and 95.0 <= mean_lum <= 175.0:
                docci_cands.append((abs(pt_wx[i] - float(np.median(pt_wx[wx_srcs == "docci"]))), i))
    docci_cands.sort()
    row_c_idxs = [row_c_red[0], row_c_red[1], docci_cands[0][1]]
    print("Selected Row A:", row_a_idxs, "| Row B:", row_b_idxs, "| Row C:", row_c_idxs)

    # RENDER 3x3 PUBLICATION FIGURE WITH CLEAN 2-LINE CAPTIONS & DYNAMIC BANNERS
    fig, axes = plt.subplots(3, 3, figsize=(11.4, 10.1), gridspec_kw={"hspace": 0.56, "wspace": 0.14})
    fig.subplots_adjust(left=0.025, right=0.985, top=0.93, bottom=0.045)

    row_banners = [
        ("(a) Sparse-Artifact PatchLSE Rescues (Real Mobile WeChat Fakes: Missed by 5c-Mean -> Caught by 5c-PatchLSE)", C_TEAL),
        ("(b) One-Sided PosTailCal Rescues (Authentic WebP-50 Photos: Falsely Flagged by Raw -> Rescued by PosTailCal)", C_BLUE),
        ("(c) Honest Domain-Boundary Autopsy (Real WeChat: 2 Stylized Reddit Frozen FPs Fixed by Target-40 + 1 DOCCI Camera Pass)", C_AMBER),
    ]
    crop_names = ["Center", "Top-L", "Top-R", "Bot-L", "Bot-R"]

    # Draw Row A
    for col, idx in enumerate(row_a_idxs):
        ax = axes[0, col]
        im_orig = Image.open(wx_dir / wx_man[idx]["wx_saved_filename"]).convert("RGB")
        im_work = im_orig if min(im_orig.size) >= 448 else resize_short_side(im_orig, 448)
        w0, h0 = im_work.size
        im_disp, sc, ox, oy = center_crop_aspect(im_work, 420, 280)
        ax.imshow(im_disp)
        ax.set_xticks([]); ax.set_yticks([])

        hot_j = int(np.argmax(c5_wx[idx]))
        cold_j = int(np.argmin(c5_wx[idx]))
        for j, color, ls, lw in [(cold_j, "#E2E8F0", "--", 1.3), (hot_j, "#FF3B30", "-", 2.5)]:
            x1, y1, x2, y2 = crop_box_for_index(w0, h0, j, 448)
            rx1, ry1 = max(2, x1 * sc - ox), max(2, y1 * sc - oy)
            rx2, ry2 = min(418, x2 * sc - ox), min(278, y2 * sc - oy)
            ax.add_patch(patches.Rectangle((rx1, ry1), rx2 - rx1, ry2 - ry1, linewidth=lw, edgecolor=color, linestyle=ls, facecolor="none"))

        gen = wx_srcs[idx].split("/")[0]
        ax.text(7, 16, f"Hot {crop_names[hot_j]}: {c5_wx[idx, hot_j]:+.3f} (Med {np.median(c5_wx[idx]):+.3f})",
                fontsize=7.1, color="#FFFFFF", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#B91C1C", edgecolor="none", alpha=0.90))
        ax.set_title(f"WeChat Fake ({gen}) — #{wx_man[idx]['index']}", fontsize=8.5, fontweight="bold", color=C_INK, pad=4)
        ax.set_xlabel(
            f"5c-Mean: {s_mean_wx[idx]:+.3f} <= {tau_mean_wx:+.3f}  [MISS]\n"
            f"5c-PatchLSE: {s_lse_wx[idx]:+.3f} > {tau_lse_wx:+.3f}  [CAUGHT]",
            fontsize=7.3, color=C_TEAL, fontweight="bold", labelpad=4, linespacing=1.25,
        )
        for sp in ax.spines.values():
            sp.set_edgecolor(C_TEAL); sp.set_linewidth(1.2)

    # Draw Row B
    for col, idx in enumerate(row_b_idxs):
        ax = axes[1, col]
        im_w50 = reencode(Image.open(io.BytesIO(cf_bytes_list[idx])).convert("RGB"), "webp", 50)
        im_disp, _, _, _ = center_crop_aspect(im_w50, 420, 280)
        ax.imshow(im_disp)
        ax.set_xticks([]); ax.set_yticks([])

        ax.text(7, 16, f"Excess Drift [b(z)-d75]+ = {exc_w50[idx]:+.3f}",
                fontsize=7.1, color="#FFFFFF", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22", facecolor=C_BLUE, edgecolor="none", alpha=0.90))
        ax.set_title(f"Authentic WebP-50 Photo ({cf_sids[idx]})", fontsize=8.5, fontweight="bold", color=C_INK, pad=4)
        ax.set_xlabel(
            f"Raw+Grp: {raw_w50[idx]:+.3f} > {tau_raw_fb:+.3f}  [FALSE ALARM]\n"
            f"PosTailCal: {pt_w50[idx]:+.3f} <= {tau_pt_fb:+.3f}  [RESCUED]",
            fontsize=7.3, color=C_BLUE, fontweight="bold", labelpad=4, linespacing=1.25,
        )
        for sp in ax.spines.values():
            sp.set_edgecolor(C_BLUE); sp.set_linewidth(1.2)

    # Draw Row C
    for col, idx in enumerate(row_c_idxs):
        ax = axes[2, col]
        im_orig = Image.open(wx_dir / wx_man[idx]["wx_saved_filename"]).convert("RGB")
        im_disp, _, _, _ = center_crop_aspect(im_orig, 420, 280)
        ax.imshow(im_disp)
        ax.set_xticks([]); ax.set_yticks([])
        is_docci = (wx_srcs[idx] == "docci")

        if not is_docci:
            ax.text(7, 16, "Frozen Cam Tau: FP -> Target-40: PASS",
                    fontsize=7.1, color="#FFFFFF", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.22", facecolor=C_CORAL, edgecolor="none", alpha=0.90))
            ax.set_title(f"Authentic Reddit Web Shift (#{wx_man[idx]['index']})", fontsize=8.5, fontweight="bold", color=C_INK, pad=4)
            ax.set_xlabel(
                f"Frozen Cam: {pt_wx[idx]:+.3f} > {tau_pt_fb:+.3f}  [FP]\n"
                f"Target-40 Cal: {pt_wx[idx]:+.3f} <= {tau_wx_pt_ex:+.3f}  [FIXED]",
                fontsize=7.3, color=C_CORAL, fontweight="bold", labelpad=4, linespacing=1.25,
            )
            ec = C_CORAL
        else:
            ax.text(7, 16, "DOCCI Camera Control: 0.0% Frozen FPR",
                    fontsize=7.1, color="#FFFFFF", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.22", facecolor=C_TEAL, edgecolor="none", alpha=0.90))
            ax.set_title(f"Authentic DOCCI Camera Photo (#{wx_man[idx]['index']})", fontsize=8.5, fontweight="bold", color=C_INK, pad=4)
            ax.set_xlabel(
                f"Frozen Cam: {pt_wx[idx]:+.3f} <= {tau_pt_fb:+.3f}  [PASS]\n"
                f"Target-40 Cal: {pt_wx[idx]:+.3f} <= {tau_wx_pt_ex:+.3f}  [PASS]",
                fontsize=7.3, color=C_TEAL, fontweight="bold", labelpad=4, linespacing=1.25,
            )
            ec = C_TEAL
        for sp in ax.spines.values():
            sp.set_edgecolor(ec); sp.set_linewidth(1.2)

    # Compute exact dynamic banner heights cleanly above each row's titles
    fig.canvas.draw()
    for r_idx, (title_txt, col_b) in enumerate(row_banners):
        y_top = axes[r_idx, 0].get_position().y1 + 0.040
        fig.text(0.505, y_top, title_txt, ha="center", va="center", fontsize=9.2, fontweight="bold", color="#FFFFFF",
                 bbox=dict(boxstyle="round,pad=0.30", facecolor=col_b, edgecolor="none"))

    out_pdf = FIG_DIR / "fig_suppl_qualitative.pdf"
    out_png = PREVIEW_DIR / "fig_suppl_qualitative.png"
    fig.savefig(out_pdf, dpi=150, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_png, dpi=150, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {out_pdf} ({out_pdf.stat().st_size/1024:.1f} KiB) and preview {out_png}")


if __name__ == "__main__":
    main()
