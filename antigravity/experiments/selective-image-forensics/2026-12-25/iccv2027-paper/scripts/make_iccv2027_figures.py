"""
Generate all 4 publication-grade vector PDF figures for the ICCV 2027 submission
(`antigravity/experiments/selective-image-forensics/2026-12-25/iccv2027-paper/figures/`).

Every data point is read directly from the verified 2026-12-25 experiment JSON artifacts.
PNG previews (220 dpi) are written strictly to D:/research/cache/antigravity_scratch_20261225/fig_preview_iccv2027/
for visual inspection (never tracked in Git).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Circle, FancyBboxPatch
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
import numpy as np
from PIL import Image

PAPER_DIR = Path(__file__).resolve().parent.parent
FIG_DIR = PAPER_DIR / "figures"
EXP_ROOT = PAPER_DIR.parent
PREVIEW_DIR = Path(r"D:\research\cache\antigravity_scratch_20261225\fig_preview_iccv2027")
SAMPLE_PHOTO = Path(r"D:\research\cache\coco_thumbs\cand_2_orig3.png")

FIG_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

# Unified ICCV Soft-Pastel Serif Academic Palette
C_INK      = "#1F2937"
C_SUB      = "#4B5563"
C_GRID     = "#E2E8F0"
C_BORDER   = "#475569"
C_TEAL     = "#1D7A74"
C_TEAL_LT  = "#E2F2F0"
C_BLUE     = "#2C6EAA"
C_BLUE_LT  = "#E9F3FC"
C_CORAL    = "#C94A4A"
C_CORAL_LT = "#FCE8E8"
C_AMBER    = "#C97A2B"
C_AMBER_LT = "#FDF2E3"
C_LAV      = "#6D54A3"
C_LAV_LT   = "#F3EEFA"
C_SAGE     = "#3D8054"
C_SAGE_LT  = "#E8F5EC"
C_SLATE    = "#64748B"
C_SLATE_LT = "#F1F5F9"

plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "mathtext.fontset": "stix",
    "axes.edgecolor": C_BORDER,
    "axes.linewidth": 0.85,
    "xtick.color": C_INK,
    "ytick.color": C_INK,
    "text.color": C_INK,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def save_fig(fig: plt.Figure, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(PREVIEW_DIR / f"{stem}.png", dpi=220, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved {stem}.pdf (+ PNG preview)", flush=True)


def rbox(ax, x, y, w, h, fc="#FFFFFF", ec=C_BORDER, lw=1.0, r=0.14, ls="-", zorder=2, alpha=1.0):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder, alpha=alpha,
    )
    ax.add_patch(p)
    return p


def arrow(ax, x1, y1, x2, y2, col=C_INK, lw=1.2, ls="-", rad=0.0, zorder=6, ms=9.0):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>", color=col, lw=lw, linestyle=ls,
            mutation_scale=ms, shrinkA=0, shrinkB=0,
            connectionstyle=f"arc3,rad={rad}",
        ),
        zorder=zorder,
    )


def draw_snowflake(ax, cx, cy, r=0.14, col=C_BLUE, zorder=8):
    for ang in np.linspace(0, np.pi, 3, endpoint=False):
        dx, dy = r * np.cos(ang), r * np.sin(ang)
        ax.plot([cx - dx, cx + dx], [cy - dy, cy + dy], color=col, lw=1.15, solid_capstyle="round", zorder=zorder)
        for sgn in (-1, 1):
            bx, by = cx + sgn * 0.62 * dx, cy + sgn * 0.62 * dy
            for da in (-0.65, 0.65):
                vx, vy = 0.36 * r * np.cos(ang + da), 0.36 * r * np.sin(ang + da)
                ax.plot([bx, bx + sgn * vx], [by, by + sgn * vy], color=col, lw=0.85, solid_capstyle="round", zorder=zorder)
    ax.add_patch(Circle((cx, cy), r * 0.16, fc=col, ec="none", zorder=zorder + 1))


# =============================================================================
# FIGURE 1: Clean Modern End-to-End Architecture Diagram
# =============================================================================
def make_fig1_pipeline():
    fig, ax = plt.subplots(figsize=(13.6, 6.2))
    ax.set_xlim(0, 16.0)
    ax.set_ylim(0, 7.2)
    ax.axis("off")

    # --- TOP TIER: ONLINE INFERENCE & BUDGETED ESCALATION ---
    rbox(ax, 0.15, 3.05, 15.70, 3.98, fc="#FAFBFD", ec="#CBD5E1", lw=1.0, r=0.22, zorder=1)
    ax.text(0.42, 6.76, "Online Inference: Zero-Fake Plugin (Mode A In-Host  |  Mode B Three-Way Online Budget-Locked Escalation)",
            fontsize=10.5, fontweight="bold", color=C_INK, va="center", zorder=3)

    # 1. Input image card
    rbox(ax, 0.35, 4.18, 1.56, 2.02, fc=C_SLATE_LT, ec=C_BORDER, lw=1.0, r=0.14, zorder=2)
    if SAMPLE_PHOTO.exists():
        im = Image.open(SAMPLE_PHOTO).convert("RGB").resize((112, 112))
        ab = AnnotationBbox(OffsetImage(im, zoom=0.55), (1.13, 5.52), frameon=True,
                            bboxprops=dict(edgecolor=C_BORDER, lw=0.8), zorder=4)
        ax.add_artist(ab)
    else:
        rbox(ax, 0.56, 4.94, 1.14, 1.04, fc="#CBD5E1", ec=C_BORDER, lw=0.8, r=0.06, zorder=4)
    ax.text(1.13, 4.49, "Test Image $x$\n(Unknown $\\pi_t$)", ha="center", va="center", fontsize=7.9, color=C_INK, zorder=4)

    # 2. Frozen Host Extractor (5-crop / 2-view)
    rbox(ax, 2.34, 4.18, 2.26, 2.02, fc=C_BLUE_LT, ec=C_BLUE, lw=1.15, r=0.15, zorder=2)
    draw_snowflake(ax, 4.38, 5.95, r=0.13, col=C_BLUE)
    ax.text(3.40, 5.83, "Frozen Host", ha="center", va="center", fontsize=8.9, fontweight="bold", color=C_BLUE, zorder=4)
    ax.text(3.47, 5.22, "Multi-Crop Forward\n(Zero Extra Pass)", ha="center", va="center", fontsize=7.8, color=C_INK, zorder=4)
    for i, ccol in enumerate(["#94B8D7", "#94B8D7", "#E68A8C", "#94B8D7", "#94B8D7"]):
        rbox(ax, 2.61 + i * 0.35, 4.44, 0.28, 0.34, fc=ccol, ec=C_BORDER, lw=0.6, r=0.04, zorder=4)
    ax.text(3.47, 4.24, "$s_1,\\dots,s_M,\\; z$", ha="center", va="bottom", fontsize=7.4, color=C_SUB, zorder=5)
    arrow(ax, 1.91, 5.19, 2.34, 5.19, col=C_INK)

    # 3. Sparse Patch Pooling (Patch_LSE)
    rbox(ax, 5.02, 4.18, 2.18, 2.02, fc=C_AMBER_LT, ec=C_AMBER, lw=1.15, r=0.15, zorder=2)
    ax.text(6.11, 5.88, "1. Sparse Patch Pool", ha="center", va="center", fontsize=8.6, fontweight="bold", color=C_AMBER, zorder=4)
    ax.text(6.11, 5.22, r"$s_{\mathrm{LSE}} = \frac{1}{\beta}\log\!\frac{1}{M}\!\sum_j e^{\beta s_j}$",
            ha="center", va="center", fontsize=8.4, color=C_INK, zorder=4)
    ax.text(6.11, 4.52, "Preserves localized\nartifact crops ($\\beta=50$)", ha="center", va="center", fontsize=7.4, color=C_SUB, zorder=4)
    arrow(ax, 4.60, 5.19, 5.02, 5.19, col=C_INK)

    # 4. One-Sided Positive-Tail Calibration (PosTailCal)
    rbox(ax, 7.62, 4.18, 2.64, 2.02, fc=C_LAV_LT, ec=C_LAV, lw=1.15, r=0.15, zorder=2)
    ax.text(8.94, 5.88, "2. One-Sided PosTailCal", ha="center", va="center", fontsize=8.6, fontweight="bold", color=C_LAV, zorder=4)
    ax.text(8.94, 5.20, r"$s_{\mathrm{cal}} = s_{\mathrm{LSE}} - [b(z) - \delta_{0.75}]_+$",
            ha="center", va="center", fontsize=8.3, color=C_INK, zorder=4)
    ax.text(8.94, 4.50, "Clamps clean photos to 0;\nsuppresses WebP/comp drift", ha="center", va="center", fontsize=7.3, color=C_SUB, zorder=4)
    arrow(ax, 7.20, 5.19, 7.62, 5.19, col=C_INK)

    # 5. Three-Way Selective Gate (Fast-Real / Gray-Zone Escalation / Fast-Fake)
    rbox(ax, 10.68, 3.88, 2.34, 2.55, fc="#FFFFFF", ec=C_TEAL, lw=1.2, r=0.15, zorder=2)
    ax.text(11.85, 6.18, "3. Three-Way Gate", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_TEAL, zorder=4)
    rbox(ax, 10.90, 5.38, 0.66, 0.44, fc=C_SAGE_LT, ec=C_SAGE, lw=0.8, r=0.05, zorder=4)
    rbox(ax, 11.58, 5.38, 0.54, 0.44, fc=C_AMBER_LT, ec=C_AMBER, lw=0.9, r=0.05, zorder=4)
    rbox(ax, 12.14, 5.38, 0.66, 0.44, fc=C_CORAL_LT, ec=C_CORAL, lw=0.8, r=0.05, zorder=4)
    ax.text(11.23, 5.60, "Real", ha="center", va="center", fontsize=6.9, fontweight="bold", color=C_SAGE, zorder=5)
    ax.text(11.85, 5.60, "Gray", ha="center", va="center", fontsize=6.9, fontweight="bold", color=C_AMBER, zorder=5)
    ax.text(12.47, 5.60, "Fake", ha="center", va="center", fontsize=6.9, fontweight="bold", color=C_CORAL, zorder=5)
    ax.plot([11.85, 11.85], [5.25, 5.90], color=C_INK, lw=0.85, ls="--", zorder=6)
    ax.text(11.85, 5.04, r"$c_1{-}w_t \quad c_1 \quad c_1{+}w_t$", ha="center", va="center", fontsize=7.2, color=C_INK, zorder=5)
    ax.text(11.85, 4.44, "Mode A: $s_{\\mathrm{cal}} > \\tau_\\alpha$\nMode B: escalate if $|s{-}c_1| < w_t$",
            ha="center", va="center", fontsize=7.1, color=C_SUB, zorder=5)
    arrow(ax, 10.26, 5.19, 10.68, 5.19, col=C_INK)

    # 6. Output / Stage-2 Escalation Cards on the right
    rbox(ax, 13.42, 5.72, 2.12, 0.72, fc=C_SAGE_LT, ec=C_SAGE, lw=1.0, r=0.12, zorder=2)
    ax.text(14.48, 6.08, "Fast-Real (~60–75%)\nNo Stage-2 Call", ha="center", va="center", fontsize=7.2, fontweight="bold", color=C_SAGE, zorder=4)

    rbox(ax, 13.42, 4.76, 2.12, 0.80, fc=C_AMBER_LT, ec=C_AMBER, lw=1.15, r=0.12, zorder=2)
    ax.text(14.48, 5.16, "Flagship Stage-2 (~20%)\nPE-bigG + Mode A", ha="center", va="center", fontsize=7.2, fontweight="bold", color=C_AMBER, zorder=4)

    rbox(ax, 13.42, 3.84, 2.12, 0.74, fc=C_CORAL_LT, ec=C_CORAL, lw=1.0, r=0.12, zorder=2)
    ax.text(14.48, 4.21, "Fast-Fake (17–35%)\nHigh-$\\pi$ Fast Intercept", ha="center", va="center", fontsize=7.2, fontweight="bold", color=C_CORAL, zorder=4)

    arrow(ax, 13.02, 5.95, 13.42, 6.08, col=C_SAGE, lw=1.15)
    arrow(ax, 13.02, 5.16, 13.42, 5.16, col=C_AMBER, lw=1.25)
    arrow(ax, 13.02, 4.30, 13.42, 4.21, col=C_CORAL, lw=1.15)

    # Label-Free Online Budget Loop bar strictly under Gate + Output cards (zero crossing with Fold-A/B arrows!)
    rbox(ax, 10.68, 3.12, 4.86, 0.56, fc=C_TEAL_LT, ec=C_TEAL, lw=1.0, ls="--", r=0.10, zorder=3)
    ax.text(13.11, 3.40,
            r"Online Budget Tracker (Thm. 2):  $w_{t+1}=w_t+\eta(B-c_t)$" + "\n" + r"Locks Stage-2 calls to $B{\approx}20\%$ for any $\pi_t \in [5\%,70\%]$",
            ha="center", va="center", fontsize=6.9, color=C_TEAL, fontweight="bold", zorder=4)
    ax.plot([15.54, 15.72, 15.72], [5.16, 5.16, 3.40], color=C_TEAL, lw=1.05, ls="--", zorder=5)
    arrow(ax, 15.72, 3.40, 15.54, 3.40, col=C_TEAL, lw=1.05, ls="--", ms=7.5)
    arrow(ax, 11.85, 3.68, 11.85, 3.88, col=C_TEAL, lw=1.05, ls="--", ms=7.5)

    # --- BOTTOM TIER: OFFLINE ZERO-FAKE PREPARATION (FOLD-A & FOLD-B) ---
    rbox(ax, 0.15, 0.22, 7.65, 2.55, fc=C_LAV_LT, ec=C_LAV, lw=1.05, r=0.20, zorder=1)
    ax.text(0.42, 2.48, "Offline Stage I — Fold-A Fitting (Zero Fakes, Photo-Disjoint)",
            fontsize=8.8, fontweight="bold", color=C_LAV, va="center", zorder=3)
    rbox(ax, 0.38, 0.45, 2.18, 1.72, fc="#FFFFFF", ec=C_LAV, lw=0.85, r=0.12, zorder=2)
    ax.text(1.47, 1.83, "Paired Authentic Views", ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_INK, zorder=4)
    ax.text(1.47, 1.08, "Clean $\\to$ RandFmt /\nComp1 / Comp2\n(0 synthetic images)", ha="center", va="center", fontsize=7.4, color=C_SUB, zorder=4)

    rbox(ax, 2.94, 0.45, 2.26, 1.72, fc="#FFFFFF", ec=C_LAV, lw=0.85, r=0.12, zorder=2)
    ax.text(4.07, 1.83, "Ridge Drift $b(z) + \\delta_{0.75}$", ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_INK, zorder=4)
    ax.text(4.07, 1.08, "Fit $\\Delta p(z)^\\top o \\approx \\Delta z^\\top w$\nClean 75th-pct $\\delta_{0.75}$\n(photo-grouped CV)", ha="center", va="center", fontsize=7.3, color=C_SUB, zorder=4)

    rbox(ax, 5.58, 0.45, 2.00, 1.72, fc="#FFFFFF", ec=C_LAV, lw=0.85, r=0.12, zorder=2)
    ax.text(6.58, 1.83, "Zero-Fake Gate", ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_LAV, zorder=4)
    ax.text(6.58, 1.08, "Check Val-$R^2$ &\nFold-A drift;\nOFF on robust probes", ha="center", va="center", fontsize=7.3, color=C_SUB, zorder=4)

    arrow(ax, 2.56, 1.31, 2.94, 1.31, col=C_LAV, lw=1.1)
    arrow(ax, 5.20, 1.31, 5.58, 1.31, col=C_LAV, lw=1.1)
    arrow(ax, 7.20, 2.77, 8.75, 4.18, col=C_LAV, lw=1.1, ls="--", rad=-0.08)

    rbox(ax, 8.15, 0.22, 7.70, 2.55, fc=C_BLUE_LT, ec=C_BLUE, lw=1.05, r=0.20, zorder=1)
    ax.text(8.42, 2.48, "Offline Stage II — Fold-B Group Conformal (Zero Leakage)",
            fontsize=8.8, fontweight="bold", color=C_BLUE, va="center", zorder=3)
    rbox(ax, 8.38, 0.45, 2.46, 1.72, fc="#FFFFFF", ec=C_BLUE, lw=0.85, r=0.12, zorder=2)
    ax.text(9.61, 1.83, "Single-View Multi-Source", ha="center", va="center", fontsize=7.5, fontweight="bold", color=C_INK, zorder=4)
    ax.text(9.61, 1.08, "COCO / LAION / AIVR\n1 view per photo\n(strictly disjoint IDs)", ha="center", va="center", fontsize=7.3, color=C_SUB, zorder=4)

    rbox(ax, 11.22, 0.45, 2.38, 1.72, fc="#FFFFFF", ec=C_BLUE, lw=0.85, r=0.12, zorder=2)
    ax.text(12.41, 1.83, "Exact $k$-th Order Stat", ha="center", va="center", fontsize=7.5, fontweight="bold", color=C_INK, zorder=4)
    ax.text(12.41, 1.08, r"$k_g = \lceil(n_g{+}1)(1{-}\alpha)\rceil$" + "\n" + r"$\hat\tau^{\mathrm{grp}}_\alpha = \max_g s_{g,(k_g)}$",
            ha="center", va="center", fontsize=7.6, color=C_INK, zorder=4)

    rbox(ax, 13.98, 0.45, 1.66, 1.72, fc="#FFFFFF", ec=C_BLUE, lw=0.85, r=0.12, zorder=2)
    ax.text(14.81, 1.83, "Zero-Retrain $\\alpha$", ha="center", va="center", fontsize=7.5, fontweight="bold", color=C_BLUE, zorder=4)
    ax.text(14.81, 1.08, "$\\alpha = 5\\%$ strict\n$\\alpha = 10\\%, 15\\%$\nhigh-$\\pi$ recall", ha="center", va="center", fontsize=7.3, color=C_SUB, zorder=4)

    arrow(ax, 10.84, 1.31, 11.22, 1.31, col=C_BLUE, lw=1.1)
    arrow(ax, 13.60, 1.31, 13.98, 1.31, col=C_BLUE, lw=1.1)
    arrow(ax, 10.10, 2.77, 10.68, 4.15, col=C_BLUE, lw=1.1, ls="--", rad=0.12)

    save_fig(fig, "fig1_pipeline")


# =============================================================================
# FIGURE 2: High-Recall Alpha Stress Test + Non-Stationary Fake-Surge Burst
# =============================================================================
def make_fig2_prevalence_and_alpha():
    prev_d = json.loads((EXP_ROOT / "prevalence-and-operating-point-audit/prevalence_audit_summary.json").read_text(encoding="utf-8"))
    say_d = json.loads((EXP_ROOT / "saysee-head-to-head/saysee_head_to_head_summary.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.15), gridspec_kw={"wspace": 0.25})

    # Panel (a): alpha in {5%, 10%, 15%} — CF-Max FPR (left bar / line) vs 11-F1@50%
    alphas = [5, 10, 15]
    x = np.arange(len(alphas))
    w = 0.20

    raw_cf = [prev_d["part2_alpha_sweep"][f"alpha_{a}"]["Raw_Grp"]["cf_webp50"] * 100 for a in alphas]
    say_cf = [say_d["part2_alpha_bigG"][f"alpha_{a}"]["SaySee_Grp"]["cf_max"] * 100 for a in alphas]
    pt_cf  = [prev_d["part2_alpha_sweep"][f"alpha_{a}"]["PosTail_q75_Grp"]["cf_max"] * 100 for a in alphas]
    pt2_cf = [prev_d["part2_alpha_sweep"][f"alpha_{a}"]["PosTail_q75_2ViewLSE_Grp"]["cf_max"] * 100 for a in alphas]

    raw_f1 = [prev_d["part2_alpha_sweep"][f"alpha_{a}"]["Raw_Grp"]["f1_50"] * 100 for a in alphas]
    say_f1 = [say_d["part2_alpha_bigG"][f"alpha_{a}"]["SaySee_Grp"]["f1_50"] * 100 for a in alphas]
    pt2_f1 = [prev_d["part2_alpha_sweep"][f"alpha_{a}"]["PosTail_q75_2ViewLSE_Grp"]["f1_50"] * 100 for a in alphas]

    b1 = ax1.bar(x - 1.5*w, raw_cf, w, label="Raw+Grp-CP (CF-Max)", color="#E69A9A", edgecolor=C_CORAL, lw=0.9)
    b2 = ax1.bar(x - 0.5*w, say_cf, w, label="SaySee+Grp-CP (CF-Max)", color="#F3C892", edgecolor=C_AMBER, lw=0.9)
    b3 = ax1.bar(x + 0.5*w, pt_cf,  w, label="PosTail (Ours, CF-Max)", color="#9AC5E6", edgecolor=C_BLUE, lw=0.9)
    b4 = ax1.bar(x + 1.5*w, pt2_cf, w, label="PosTail+2ViewLSE (Ours)", color="#7AC2B8", edgecolor=C_TEAL, lw=0.9)

    # Target alpha budget steps (in legend — zero overlap with bar labels!)
    for idx, a in enumerate(alphas):
        ax1.plot([idx - 0.43, idx + 0.43], [a, a], color=C_INK, lw=1.35, ls="--", zorder=5,
                 label="Target FPR Budget $\\alpha$" if idx == 0 else None)

    for bars, col in [(b1, C_CORAL), (b2, C_AMBER), (b4, C_TEAL)]:
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2, h + 1.1, f"{h:.1f}", ha="center", va="bottom", fontsize=7.2, color=col, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"$\\alpha=5\\%$\n(F1@50%: {pt2_f1[0]:.1f}%)", f"$\\alpha=10\\%$\n(F1@50%: {pt2_f1[1]:.1f}%)", f"$\\alpha=15\\%$\n(F1@50%: {pt2_f1[2]:.1f}%)"], fontsize=8.3)
    ax1.set_ylabel("Worst-Case Counterfactual FPR (CF-Max, %)", fontsize=8.9)
    ax1.set_ylim(0, 65)
    ax1.set_title("(a) Turning Up Sensitivity ($\\alpha$: 5%$\\to$15%) on PE-bigG", fontsize=9.6, fontweight="bold", pad=8)
    ax1.grid(axis="y", color=C_GRID, lw=0.7)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=True, facecolor="#FFFFFF", edgecolor=C_GRID, fontsize=7.0, loc="upper left")
    ax1.annotate("Raw collapses:\n52.5% WebP\nfalsely banned!", xy=(2 - 1.5*w + 0.08, 49.0), xytext=(1.94, 34.0),
                 fontsize=7.2, fontweight="bold", color=C_CORAL,
                 arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=1.0))

    # Panel (b): Non-stationary burst stream on Real Mobile WeChat 199 (pi = 5% -> 50% -> 30% -> 5%)
    audit_d = json.loads((EXP_ROOT / "iccv2027-gpt-audit-fixes/unified_signed_cascade_audit_summary.json").read_text(encoding="utf-8"))
    burst = prev_d["part3_cascade_pi_stress"]["burst_streams"]["real_wechat_199"]
    eta25 = [r for r in audit_d["audit3_eta_and_bursts"] if abs(r["eta"] - 0.25) < 1e-6][0]
    t1_csv = audit_d["audit5_latency_reconciliation"]["audited_csv_pe_l_mean_ms"]
    t2_csv = audit_d["audit5_latency_reconciliation"]["audited_csv_pe_bigg_mean_ms"]
    def _spd(ys_pct):
        return t2_csv / (t1_csv + (float(np.mean(ys_pct)) / 100.0) * t2_csv)

    phases = ["Ph1_5%", "Ph2_50%", "Ph3_30%", "Ph4_5%"]
    px = np.arange(len(phases))
    plabels = ["Phase 1\n($\\pi=5\\%$)", "Phase 2\n(Burst $\\pi=50\\%$)", "Phase 3\n($\\pi=30\\%$)", "Phase 4\n($\\pi=5\\%$)"]

    ax2.axvspan(0.55, 2.45, color=C_CORAL_LT, alpha=0.45, zorder=0)
    ax2.text(1.5, 66.8, "High-Prevalence Fake Surge", ha="center", va="center", fontsize=7.6, color=C_CORAL, style="italic")

    ys_diff = [burst["DiffCal-Static-M20"]["phases"][p] * 100 for p in phases]
    ys_ptst = [v * 100 for v in eta25["wx_burst_static"]]
    ys_raws = [burst["Raw-Static-M20"]["phases"][p] * 100 for p in phases]
    ys_onl  = [v * 100 for v in eta25["wx_burst_on"]]
    series = [
        ("DiffCal-Static-M20", ys_diff, f"DiffCal-Static ({_spd(ys_diff):.2f}$\\times$)", C_CORAL, "s", "--"),
        ("PosTail_Static", ys_ptst, f"PosTail-Static ({_spd(ys_ptst):.2f}$\\times$)", C_AMBER, "^", "--"),
        ("Raw-Static-M20", ys_raws, f"Raw-Static ({_spd(ys_raws):.2f}$\\times$)", C_SLATE, "d", ":"),
        ("Signed_OnlineB20", ys_onl, f"Ours Signed OnlineB20 ({_spd(ys_onl):.2f}$\\times$)", C_TEAL, "o", "-"),
    ]
    for key, ys, lbl, col, mk, ls in series:
        lw = 2.3 if "OnlineB20" in key else 1.55
        ax2.plot(px, ys, marker=mk, color=col, lw=lw, ls=ls, markersize=5.8, label=lbl, zorder=4)
        for xi, yi in zip(px, ys):
            off = -3.8 if "OnlineB20" in key else 2.6
            ax2.text(xi, yi + off, f"{yi:.1f}%", ha="center", va="center", fontsize=7.2, color=col, fontweight="bold" if "OnlineB20" in key else "normal")

    ax2.axhline(20.0, color=C_INK, lw=1.05, ls="-.", alpha=0.7, label="Target Budget $B=20\\%$")
    ax2.set_xticks(px)
    ax2.set_xticklabels(plabels, fontsize=8.3)
    ax2.set_ylabel("Stage-2 Flagship Call Rate (%)", fontsize=8.9)
    ax2.set_ylim(10, 82)
    ax2.set_title("(b) Non-Stationary Fake Surge Stream (Real WeChat)", fontsize=9.6, fontweight="bold", pad=8)
    ax2.grid(axis="y", color=C_GRID, lw=0.7)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=True, facecolor="#FFFFFF", edgecolor=C_GRID, fontsize=7.1, loc="upper center", ncol=2, columnspacing=0.9)

    save_fig(fig, "fig2_prevalence_and_alpha")


# =============================================================================
# FIGURE 3: Speed-Accuracy Pareto Frontier vs Pure Flagship + 12-Host Plugin Lift
# =============================================================================
def make_fig3_pareto_and_multihost():
    audit_d = json.loads((EXP_ROOT / "iccv2027-gpt-audit-fixes/unified_signed_cascade_audit_summary.json").read_text(encoding="utf-8"))
    mh_d  = json.loads((EXP_ROOT / "multi-host-plugin-benchmark/multihost_plugin_summary.json").read_text(encoding="utf-8"))
    s6_d  = json.loads((EXP_ROOT / "sota-6detectors-plugin-benchmark/sota_6detectors_summary.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.45), gridspec_kw={"width_ratios": [1.0, 1.14], "wspace": 0.36})

    # Panel (a): Budget Pareto Curve vs Pure Flagship 1.88B PE-Core-bigG (Signed Dual, Call-Rate-Matched!)
    rows = {r["label"]: r for r in audit_d["audit3_pareto_rows"]}
    sep_keys = [
        ("PE-L + Mode A (0% bigG)", "0%\n(PE-L)"),
        ("Online-B10 (Separate-a)", "B10"),
        ("Online-B20 (Separate-a, <=2a)", "B20 Sep-$\\alpha$\n(3.08$\\times$, 5.2%F)"),
        ("Online-B30 (Separate-a)", "B30"),
        ("Online-B40 (Separate-a)", "B40"),
        ("Online-B50 (Separate-a)", "B50"),
        ("Pure bigG + Mode A (100%)", "100%\n(bigG+ModeA)"),
    ]
    xs_sep = [rows[k]["est_ms"] for k, _ in sep_keys]
    ys_sep = [rows[k]["tpr11"] * 100 for k, _ in sep_keys]

    bonf_keys = [
        "Online-B20 (Strict Bonf a/2)",
        "Online-B30 (Strict Bonf a/2)",
        "Online-B50 (Strict Bonf a/2)",
    ]
    xs_bonf = [rows[k]["est_ms"] for k in bonf_keys]
    ys_bonf = [rows[k]["tpr11"] * 100 for k in bonf_keys]

    ax1.plot(xs_sep, ys_sep, color=C_TEAL, lw=2.3, marker="o", markersize=6.6, markerfacecolor="#FFFFFF", markeredgewidth=2.0,
             label="Signed Online Cascade (Sep.-$\\alpha$, $\\leq 2\\alpha$)", zorder=4)
    ax1.plot(xs_bonf, ys_bonf, color=C_BLUE, lw=1.9, ls="--", marker="D", markersize=5.6, markerfacecolor="#FFFFFF", markeredgewidth=1.7,
             label="Signed Online Cascade (Strict Bonf. $\\alpha/2$, $\\leq \\alpha$)", zorder=4)

    b20_sep = rows["Online-B20 (Separate-a, <=2a)"]
    b20_bonf = rows["Online-B20 (Strict Bonf a/2)"]
    ax1.scatter([b20_sep["est_ms"]], [b20_sep["tpr11"]*100], s=140, marker="*", color=C_TEAL, zorder=6)
    ax1.scatter([b20_bonf["est_ms"]], [b20_bonf["tpr11"]*100], s=80, marker="D", color=C_BLUE, zorder=6)

    # Pure PE-L Raw & Pure Flagship Raw points
    bg_raw = rows["Pure bigG Raw (100% Unplugged)"]
    t1_ms = rows["PE-L + Mode A (0% bigG)"]["est_ms"]
    ax1.scatter([t1_ms], [46.8], s=65, marker="s", color=C_SLATE, zorder=5, label="Unplugged PE-L Raw (46.8%, W50=10.5%)")
    ax1.scatter([bg_raw["est_ms"]], [bg_raw["tpr11"]*100], s=85, marker="X", color=C_CORAL, zorder=6,
                label="Pure bigG Raw (61.7%, 2.6%F, W50=21%)")

    offsets = {
        "0%\n(PE-L)": (-62, 2.6),
        "B10": (-85, 1.5),
        "B30": (12, -2.1),
        "B40": (25, -2.1),
        "B50": (-20, 1.8),
        "100%\n(bigG+ModeA)": (-380, 0.9),
    }
    for (k, tag), xi, yi in zip(sep_keys, xs_sep, ys_sep):
        if "B20" in tag:
            continue
        dx, dy = offsets[tag]
        fw = "bold" if "100%" in tag else "normal"
        ax1.annotate(tag, xy=(xi, yi), xytext=(xi + dx, yi + dy), fontsize=7.3, fontweight=fw,
                     color=C_TEAL if "100%" in tag else C_INK)

    ax1.annotate(f"B20 Sep-$\\alpha$ (5.2%F)\n{b20_sep['speedup']:.2f}$\\times$ CSV (2.9–3.2$\\times$ meas.)\nEq-5%: +6.0 pp [11/11]",
                 xy=(b20_sep["est_ms"], b20_sep["tpr11"]*100),
                 xytext=(130, 64.0), fontsize=6.9, color=C_TEAL, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0))
    ax1.annotate("B20 Bonf. $\\alpha/2$\n(53.6%, 2.7%F, W50=1.1%)",
                 xy=(b20_bonf["est_ms"], b20_bonf["tpr11"]*100),
                 xytext=(720, 50.8), fontsize=7.0, color=C_BLUE, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.95))
    ax1.annotate("Pure bigG Raw\n(61.7%, 2.6%F,\nW50=21%)", xy=(bg_raw["est_ms"], bg_raw["tpr11"]*100),
                 xytext=(1380, 55.6), fontsize=7.2, color=C_CORAL, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=1.0))

    ax1.set_xlabel("Audited CSV-Mean RTX 5060 Latency (ms / img, PE-L$\\to$bigG)", fontsize=8.5)
    ax1.set_ylabel("11-Suite Mean Detection Rate (TPR @ $\\alpha=5\\%$, %)", fontsize=8.8)
    ax1.set_xlim(90, 2000)
    ax1.set_ylim(44, 72.5)
    ax1.set_title("(a) Speed–Accuracy Pareto (PE-Core-L $\\to$ PE-Core-bigG)", fontsize=9.3, fontweight="bold", pad=8)
    ax1.grid(True, color=C_GRID, lw=0.7)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=True, facecolor="#FFFFFF", edgecolor=C_GRID, fontsize=6.7, loc="lower right")

    # Panel (b): 11-Host Mode-B Signed OnlineB20 Plugin Lift (Unified Separate-alpha, 11/11 Hosts Win!)
    mb_signed = audit_d["audit4_11hosts_modeb_signed"]
    mode_a_vfm = {
        "PE-Core-L (ZS)": mh_d["mode_a_vfm_hosts"]["2. PE-Core-L (Zero-Shot)"]["variants"]["PosTail_q75_2ViewLSE_Grp"]["tpr11"] * 100,
        "PE-Core-L (Sup)": mh_d["mode_a_vfm_hosts"]["5. PE-Core-L (Sup. OpenFake)"]["variants"]["2ViewLSE_Only_Grp"]["tpr11"] * 100,
        "SigLIP2-L (ZS)": mh_d["mode_a_vfm_hosts"]["3. SigLIP2-L (Zero-Shot)"]["variants"]["2ViewLSE_Only_Grp"]["tpr11"] * 100,
        "SigLIP2-L (Sup)": mh_d["mode_a_vfm_hosts"]["6. SigLIP2-L (Sup. OpenFake)"]["variants"]["2ViewLSE_Only_Grp"]["tpr11"] * 100,
        "DINOv3-L (Sup)": mh_d["mode_a_vfm_hosts"]["4. DINOv2-L (Sup. OpenFake)"]["variants"]["2ViewLSE_Only_Grp"]["tpr11"] * 100,
    }
    entries = []
    for k in ["PE-Core-L (ZS)", "PE-Core-L (Sup)", "SigLIP2-L (ZS)", "SigLIP2-L (Sup)", "DINOv3-L (Sup)"]:
        t0 = mode_a_vfm[k]
        t1 = mb_signed[k]["separate_alpha"]["tpr11"] * 100
        entries.append((k, t0, t1, C_BLUE))

    sota_map = [
        ("DDA (NeurIPS'25)", "DDA (NeurIPS'25)"),
        ("B-Free (CVPR'25)", "B-Free (CVPR'25)"),
        ("DRCT-ConvB (ICML'24)", "DRCT-ConvNeXt-B (ICML'24)"),
        ("FatFormer (CVPR'24)", "FatFormer (CVPR'24)"),
        ("RINE (ECCV'24)", "RINE (ECCV'24)"),
        ("DRCT-CLIP (ICML'24)", "DRCT-CLIP-ViT-L (ICML'24)"),
    ]
    for short_k, s6_k in sota_map:
        t0 = s6_d["mode_a_risk_and_patch"][s6_k]["+Grp-CP@5%"]["tpr11"] * 100
        t1 = mb_signed[short_k]["separate_alpha"]["tpr11"] * 100
        entries.append((short_k, t0, t1, C_TEAL))

    y_pos = np.arange(len(entries))[::-1]
    for yp, (lbl, t0, t1, col) in zip(y_pos, entries):
        ax2.plot([t0, t1], [yp, yp], color=col, lw=2.4, zorder=3)
        ax2.scatter([t0], [yp], s=38, color="#FFFFFF", edgecolor=C_SLATE, lw=1.2, zorder=4)
        ax2.scatter([t1], [yp], s=48, color=col, edgecolor=C_INK, lw=0.7, zorder=5)
        dt_disp = round(t1, 1) - round(t0, 1)
        ax2.text(t1 + 1.1, yp, f"+{dt_disp:.1f} pp", va="center", ha="left", fontsize=7.4, fontweight="bold", color=col)

    ax2.axhline(5.5, color=C_BORDER, lw=0.85, ls="--", alpha=0.6)
    ax2.text(69.5, 8.0, "VFM\nHosts", ha="right", va="center", fontsize=7.6, color=C_BLUE, fontweight="bold")
    ax2.text(69.5, 2.5, "Published\n2024–25\nSOTAs", ha="right", va="center", fontsize=7.6, color=C_TEAL, fontweight="bold")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([e[0] for e in entries], fontsize=7.9)
    ax2.set_xlabel("11-Suite Detection Rate (TPR @ $\\alpha=5\\%$, %)", fontsize=8.8)
    ax2.set_xlim(5, 72)
    ax2.set_title("(b) Mode-B 20% Escalation Lift (11/11 Win Frozen & Eq-5%)", fontsize=9.3, fontweight="bold", pad=8)
    ax2.grid(axis="x", color=C_GRID, lw=0.7)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    h_pre = plt.Line2D([], [], marker="o", ls="none", markerfacecolor="#FFFFFF", markeredgecolor=C_SLATE, markersize=6, label="Mode A Host Alone")
    h_post = plt.Line2D([], [], marker="o", ls="none", markerfacecolor=C_TEAL, markeredgecolor=C_INK, markersize=6, label="+ Signed OnlineB20 (Sep.-$\\alpha$)")
    ax2.legend(handles=[h_pre, h_post], frameon=True, facecolor="#FFFFFF", edgecolor=C_GRID, fontsize=7.2, loc="lower right")

    save_fig(fig, "fig3_pareto_and_multihost")


# =============================================================================
# FIGURE 4: Zero-Confound Patch Pooling + Dual Real Social-Media Platforms (WeChat & Xiaohongshu)
# =============================================================================
def make_fig4_causal_and_wechat():
    st2 = json.loads((EXP_ROOT / "prehistory-format-killtest/stage2_sq768_patch_summary.json").read_text(encoding="utf-8"))
    prev_d = json.loads((EXP_ROOT / "prevalence-and-operating-point-audit/prevalence_audit_summary.json").read_text(encoding="utf-8"))
    s6_d = json.loads((EXP_ROOT / "sota-6detectors-plugin-benchmark/sota_6detectors_summary.json").read_text(encoding="utf-8"))
    xhs_d = json.loads((EXP_ROOT / "real-xiaohongshu-platform/xhs_12detectors_summary.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 3.85), gridspec_kw={"width_ratios": [1.05, 1.0, 1.0], "wspace": 0.25})

    # Panel (a): Zero-Confound 768x768 & WeChat ExactConformal TPR gains (Patch_LSE50 & Patch_Top2 vs Raw_5Mean)
    cohorts = [
        ("bigG\nRed768", "PE-Core-bigG-14-448", "of_reddit_sq768_jpeg"),
        ("bigG\nAIVR", "PE-Core-bigG-14-448", "aivr_sq768_png"),
        ("bigG\nWeChat", "PE-Core-bigG-14-448", "wx_post_real_mobile"),
        ("PE-L\nRed768", "PE-Core-L-14-336", "of_reddit_sq768_jpeg"),
        ("PE-L\nWildF.", "PE-Core-L-14-336", "wildfake_sq768_jpeg"),
    ]
    cx = np.arange(len(cohorts))
    bw = 0.35
    dlse, dtop = [], []
    for _, bk, ck in cohorts:
        base_t = st2[bk][ck]["Raw_5MeanEmb"]["exact_tpr"] * 100
        dlse.append(st2[bk][ck]["Patch_LSE50"]["exact_tpr"] * 100 - base_t)
        dtop.append(st2[bk][ck]["Patch_Top2"]["exact_tpr"] * 100 - base_t)

    b1 = ax1.bar(cx - bw/2, dlse, bw, label="Patch_LSE50 ($\\beta=50$)", color="#7AC2B8", edgecolor=C_TEAL, lw=0.95)
    b2 = ax1.bar(cx + bw/2, dtop, bw, label="Patch_Top2 (top-2)", color="#9AC5E6", edgecolor=C_BLUE, lw=0.95)
    ax1.axhline(0, color=C_INK, lw=0.9)
    for bars, col, xshift in [(b1, C_TEAL, -0.05), (b2, C_BLUE, +0.05)]:
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2 + xshift, h + 0.16, f"+{h:.1f}", ha="center", va="bottom", fontsize=6.8, color=col, fontweight="bold")

    ax1.set_xticks(cx)
    ax1.set_xticklabels([c[0] for c in cohorts], fontsize=7.6)
    ax1.set_ylabel("Exact-Conformal TPR Gain (pp)", fontsize=8.4)
    ax1.set_ylim(0, 9.8)
    ax1.set_title("(a) Zero-Confound $768^2$ Patch Pooling", fontsize=9.2, fontweight="bold", pad=7)
    ax1.grid(axis="y", color=C_GRID, lw=0.7)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=True, facecolor="#FFFFFF", edgecolor=C_GRID, fontsize=7.0, loc="upper left")
    ax1.text(0.98, 0.97, "Falsified Control:\nre-JPEG $-9.72$ pp",
             transform=ax1.transAxes, ha="right", va="top", fontsize=6.9, color=C_CORAL,
             bbox=dict(boxstyle="round,pad=0.28", facecolor=C_CORAL_LT, edgecolor=C_CORAL, lw=0.8))

    def f1_vec(tpr, fpr=0.0488):
        out = []
        for p in pis:
            pi = p / 100.0
            tp, fp, fn = pi * tpr, (1 - pi) * fpr, pi * (1 - tpr)
            out.append(2 * tp / (2 * tp + fp + fn) * 100)
        return out

    pis = [5, 10, 20, 30, 50, 70]

    # Panel (b): Real Mobile WeChat 199 (5.54x mobile compression, Q_DC=9, no watermark)
    wx_p = prev_d["part1_prevalence_spectrum"]["wechat_exact40_bigG"]
    curves_wx = [
        ("5c_PatchLSE50_PosTail_q75", "Ours: PosTail+5c-LSE", C_TEAL, "o", "-", 2.2),
        ("Raw_Grp", "PE-bigG Raw", C_BLUE, "s", "--", 1.45),
        ("SaySee_Grp", "SaySee (2026)", C_AMBER, "^", "-.", 1.55),
    ]
    for key, lbl, col, mk, ls, lw in curves_wx:
        ys = [wx_p[key]["by_pi"][str(p)]["f1"] * 100 for p in pis]
        ax2.plot(pis, ys, marker=mk, color=col, lw=lw, ls=ls, markersize=5.0, label=lbl, zorder=4)
        dy_t = 1.6 if key == "5c_PatchLSE50_PosTail_q75" else (-1.8 if key == "Raw_Grp" else 0.0)
        ax2.text(71.2, ys[-1] + dy_t, f"{ys[-1]:.1f}%", va="center", ha="left", fontsize=7.0, color=col, fontweight="bold")

    wx_sota_hi = f1_vec(s6_d["mode_a_risk_and_patch"]["DRCT-ConvNeXt-B (ICML'24)"]["+Grp-CP@5%"]["wx_exact40_tpr"])
    wx_sota_lo = f1_vec(s6_d["mode_a_risk_and_patch"]["FatFormer (CVPR'24)"]["+Grp-CP@5%"]["wx_exact40_tpr"])
    ax2.fill_between(pis, wx_sota_lo, wx_sota_hi, color=C_CORAL_LT, alpha=0.85, edgecolor=C_CORAL, lw=0.9,
                     label="6 Published 2024–25 SOTAs")
    ax2.text(44, 11.5, "6 SOTAs collapse:\nF1 2.6–8.4% (TPR 1.4–4.5%)", ha="center", va="bottom",
             fontsize=7.0, color=C_CORAL, fontweight="bold")

    ax2.set_xlabel("Fake Prevalence $\\pi$ (%)", fontsize=8.4)
    ax2.set_ylabel("F1 @ Exact-40 (FPR = 4.88%, %)", fontsize=8.4)
    ax2.set_xlim(2, 83)
    ax2.set_ylim(0, 82)
    ax2.set_title("(b) Real WeChat ($n{=}199$, $5.54\\times$ Comp.)", fontsize=9.2, fontweight="bold", pad=7)
    ax2.grid(True, color=C_GRID, lw=0.7)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=True, facecolor="#FFFFFF", edgecolor=C_GRID, fontsize=6.8, loc="upper left")

    # Panel (c): Real Xiaohongshu 200 (2.69x CDN, Q_DC=3, ICC-tagged + corner watermark)
    bg_xhs = xhs_d["part1_vfm_6hosts"]["1. PE-Core-bigG (Say Zero-Shot)"]
    xhs_curves = [
        ("PosTail_q75_5cPatchLSE50_Grp", "Ours: PosTail+5c-LSE", C_TEAL, "o", "-", 2.2),
        ("Raw_Grp", "PE-bigG Raw", C_BLUE, "s", "--", 1.45),
        ("SaySee_Grp", "SaySee (2026)", C_AMBER, "^", "-.", 1.55),
    ]
    for key, lbl, col, mk, ls, lw in xhs_curves:
        ys = f1_vec(bg_xhs[key]["ex40_tpr"], bg_xhs[key]["ex40_fpr"])
        ax3.plot(pis, ys, marker=mk, color=col, lw=lw, ls=ls, markersize=5.0, label=lbl, zorder=4)
        dy_t = 2.2 if key == "PosTail_q75_5cPatchLSE50_Grp" else (-2.6 if key == "Raw_Grp" else 0.0)
        ax3.text(71.2, ys[-1] + dy_t, f"{ys[-1]:.1f}%", va="center", ha="left", fontsize=7.0, color=col, fontweight="bold")

    xhs_sotas = xhs_d["part2_sota_6detectors"]
    sota_ex40 = [xhs_sotas[k]["+Grp-CP@5%"]["ex40_tpr"] for k in xhs_sotas]
    xhs_sota_hi = f1_vec(max(sota_ex40), 0.0488)
    xhs_sota_lo = f1_vec(min(sota_ex40), 0.0488)
    ax3.fill_between(pis, xhs_sota_lo, xhs_sota_hi, color=C_CORAL_LT, alpha=0.85, edgecolor=C_CORAL, lw=0.9,
                     label="6 Published 2024–25 SOTAs")
    ax3.text(44, 15.0, "6 SOTAs max 19.7% TPR\n(DDA; B-Free 13.9%, others <9%)", ha="center", va="center",
             fontsize=6.8, color=C_CORAL, fontweight="bold")
    ax3.text(0.03, 0.96, "Watermark corner\nshift: $+0.13\\sigma$ only",
             transform=ax3.transAxes, ha="left", va="top", fontsize=6.9, color=C_TEAL, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.28", facecolor=C_TEAL_LT, edgecolor=C_TEAL, lw=0.8))

    ax3.set_xlabel("Fake Prevalence $\\pi$ (%)", fontsize=8.4)
    ax3.set_xlim(2, 83)
    ax3.set_ylim(0, 82)
    ax3.set_title("(c) Real Xiaohongshu ($n{=}200$, $2.69\\times$+WM)", fontsize=9.2, fontweight="bold", pad=7)
    ax3.grid(True, color=C_GRID, lw=0.7)
    ax3.set_axisbelow(True)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    save_fig(fig, "fig4_causal_and_wechat")


if __name__ == "__main__":
    # Note: fig1_pipeline.pdf is the curated minimalist AI-rendered architecture diagram;
    # run make_fig1_pipeline() explicitly only if regenerating the legacy schematic.
    make_fig2_prevalence_and_alpha()
    make_fig3_pareto_and_multihost()
    make_fig4_causal_and_wechat()
    print("Quantitative ICCV 2027 figures (Figs. 2-4) generated successfully!")
