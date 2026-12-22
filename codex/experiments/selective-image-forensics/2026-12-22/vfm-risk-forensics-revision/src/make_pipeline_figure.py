"""
CVPR 2027 Figure 1 (`fig0_pipeline_overview.pdf / .png`):
Clean visual-first architecture diagram following modern CVPR/SAM-style design grammar:
  - Top tier: Left-to-right online inference & budgeted cascade with real sample photo,
    paired prompt card, frozen VFM pillars (snowflake glyph), colored embedding pills,
    circular math operators, visual 3-zone boundary slider bar, and conformal decision gate.
  - Bottom tier: Two soft-pastel zoom-in sub-panels (Offline Zero-Fake DiffCal Fitting on Fold D_A
    in soft lavender; Single-View Group-Conditional Split Conformal on Fold D_B in soft sky blue)
    with mini geometric orthogonal-projection & density-tail diagrams + clean bottom icon legend.
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Polygon, Rectangle
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from PIL import Image

OUT_DIR = Path(__file__).resolve().parent.parent / "results" / "figures"
PAPER_FIG_DIR = Path(__file__).resolve().parent.parent / "paper" / "figures"
SAMPLE_PHOTO = Path(r"D:\research\cache\coco_thumbs\cand_2_orig3.png")
OUT_DIR.mkdir(parents=True, exist_ok=True)
PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)

# Unified Soft-Pastel Academic Palette
C_INK      = "#1F2937"
C_SUB      = "#4B5563"
C_BORDER   = "#475569"
C_SLATE_BG = "#DCE8F0"
C_SLATE_BD = "#4A728A"
C_LAV_BG   = "#F4EFFA"
C_LAV_CARD = "#E6DCF5"
C_LAV_BD   = "#7E64A8"
C_SKY_BG   = "#ECF5FC"
C_SKY_CARD = "#D5E9F8"
C_SKY_BD   = "#4982AA"
C_CORAL_BG = "#FCE4E3"
C_CORAL_MD = "#E68A8C"
C_CORAL_BD = "#B84A4D"
C_SAGE_BG  = "#E5F3E8"
C_SAGE_MD  = "#82BD92"
C_SAGE_BD  = "#3E7A52"
C_AMBER_BG = "#FDF0DF"
C_AMBER_MD = "#F0A868"
C_AMBER_BD = "#B86622"
C_INPUT_BG = "#F3F6FA"


def rbox(ax, x, y, w, h, fc="#FFFFFF", ec=C_BORDER, lw=1.1, r=0.14, ls="-", zorder=2, alpha=1.0):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder, alpha=alpha
    )
    ax.add_patch(p)
    return p


def arrow(ax, x1, y1, x2, y2, col=C_INK, lw=1.25, ls="-", rad=0.0, zorder=6, ms=9.5):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>", color=col, lw=lw, linestyle=ls,
            mutation_scale=ms, shrinkA=0, shrinkB=0,
            connectionstyle=f"arc3,rad={rad}",
        ),
        zorder=zorder,
    )


def poly_arrow(ax, pts, col=C_INK, lw=1.25, ls="-", zorder=6, ms=9.5):
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    ax.plot(xs[:-1], ys[:-1], color=col, lw=lw, ls=ls, solid_capstyle="round", solid_joinstyle="round", zorder=zorder)
    arrow(ax, xs[-2], ys[-2], xs[-1], ys[-1], col=col, lw=lw, ls=ls, zorder=zorder, ms=ms)


def draw_snowflake(ax, cx, cy, r=0.14, col="#4A90C2", zorder=8):
    """Crisp vector snowflake icon indicating frozen VFM weights."""
    for ang in np.linspace(0, np.pi, 3, endpoint=False):
        dx, dy = r * np.cos(ang), r * np.sin(ang)
        ax.plot([cx - dx, cx + dx], [cy - dy, cy + dy], color=col, lw=1.25, solid_capstyle="round", zorder=zorder)
        for sgn in (-1, 1):
            bx, by = cx + sgn * 0.62 * dx, cy + sgn * 0.62 * dy
            for da in (-0.65, 0.65):
                vx, vy = 0.36 * r * np.cos(ang + da), 0.36 * r * np.sin(ang + da)
                ax.plot([bx, bx + sgn * vx], [by, by + sgn * vy], color=col, lw=0.9, solid_capstyle="round", zorder=zorder)
    ax.add_patch(Circle((cx, cy), r * 0.17, fc=col, ec="none", zorder=zorder + 1))


def draw_zero_fake_badge(ax, cx, cy, r=0.11, col=C_CORAL_BD, zorder=8):
    """Crisp circle-slash vector glyph for zero fake images."""
    ax.add_patch(Circle((cx, cy), r, fc=C_CORAL_BG, ec=col, lw=1.1, zorder=zorder))
    d = r * 0.68
    ax.plot([cx - d, cx + d], [cy + d, cy - d], color=col, lw=1.15, zorder=zorder + 1)


def draw_vector_pills(ax, x, y, n=5, pw=0.11, ph=0.26, gap=0.045, colors=None, label=None, zorder=5):
    if colors is None:
        colors = ["#6F9BB2", "#8EC47E", "#F0A868", "#EA898F", "#A78BFA"]
    tot_w = n * pw + (n - 1) * gap + 0.14
    rbox(ax, x, y, tot_w, ph + 0.12, fc="#FFFFFF", ec="#94A3B8", lw=0.85, r=0.07, zorder=zorder)
    for i in range(n):
        px = x + 0.07 + i * (pw + gap)
        rbox(ax, px, y + 0.06, pw, ph, fc=colors[i % len(colors)], ec="none", lw=0, r=0.04, zorder=zorder + 1)
    if label:
        ax.text(x + tot_w / 2, y - 0.14, label, ha="center", va="top", fontsize=8.4, color=C_INK, style="italic", zorder=zorder + 1)
    return tot_w


def draw_op_circle(ax, cx, cy, r, sym, fc=C_AMBER_MD, ec=C_AMBER_BD, text_col=C_INK, fs=10.5, zorder=7):
    ax.add_patch(Circle((cx, cy), r, fc=fc, ec=ec, lw=1.1, zorder=zorder))
    ax.text(cx, cy - 0.005, sym, ha="center", va="center", fontsize=fs, fontweight="bold", color=text_col, zorder=zorder + 1)


def main():
    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, ax = plt.subplots(figsize=(14.0, 6.05), dpi=300)
    ax.set_xlim(0, 14.0)
    ax.set_ylim(0, 6.05)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # =========================================================================
    # TOP TIER: Online Zero-Fake Calibration & Budgeted 2-Stage Cascade (y: 3.15..5.90)
    # =========================================================================
    # 1. Input Data Card (Sample Photo + Paired Text Prompts)
    rbox(ax, 0.18, 3.30, 1.88, 2.52, fc=C_INPUT_BG, ec=C_SLATE_BD, lw=1.2, r=0.14, zorder=2)
    ax.text(1.12, 5.69, "Input Image", ha="center", va="top", fontsize=8.8, fontweight="bold", color=C_INK, zorder=4)

    # Embed real COCO photo thumbnail (slightly brightened for crisp print legibility)
    if SAMPLE_PHOTO.exists():
        from PIL import ImageEnhance
        im = Image.open(SAMPLE_PHOTO).convert("RGB").resize((240, 155), Image.Resampling.LANCZOS)
        im = ImageEnhance.Brightness(im).enhance(1.22)
        im = ImageEnhance.Contrast(im).enhance(1.08)
        ib = OffsetImage(np.asarray(im), zoom=0.355)
        ab = AnnotationBbox(ib, (1.12, 5.04), frameon=True, pad=0.06,
                            bboxprops=dict(edgecolor=C_SLATE_BD, lw=0.9, facecolor="white"), zorder=4)
        ax.add_artist(ab)
    else:
        rbox(ax, 0.36, 4.62, 1.52, 0.85, fc="#CBD5E1", ec=C_SLATE_BD, lw=0.9, r=0.06, zorder=4)

    ax.text(1.12, 4.44, "+", ha="center", va="center", fontsize=11, fontweight="bold", color=C_INK, zorder=4)

    # Paired Text Prompts sub-card
    rbox(ax, 0.30, 3.42, 1.64, 0.86, fc="#FFFFFF", ec="#94A3B8", lw=0.9, r=0.09, zorder=4)
    ax.text(1.12, 4.18, "Paired Prompts ($w$)", ha="center", va="top", fontsize=7.6, fontweight="bold", color=C_INK, zorder=5)
    ax.add_patch(Circle((0.46, 3.88), 0.042, fc=C_SAGE_BD, ec="none", zorder=5))
    ax.text(0.56, 3.88, "Real photo", ha="left", va="center", fontsize=7.3, color=C_INK, zorder=5)
    ax.add_patch(Circle((0.46, 3.60), 0.042, fc=C_CORAL_BD, ec="none", zorder=5))
    ax.text(0.56, 3.60, "AI-generated", ha="left", va="center", fontsize=7.3, color=C_INK, zorder=5)

    # 2. Stage 1 Frozen VFM Pillar (PE-Core-L)
    rbox(ax, 2.42, 3.45, 1.38, 2.25, fc=C_SLATE_BG, ec=C_SLATE_BD, lw=1.25, r=0.16, zorder=3)
    draw_snowflake(ax, 2.66, 5.47, r=0.125, col="#3B82B6", zorder=6)
    ax.text(3.11, 4.74, "Stage 1\nVFM", ha="center", va="center", fontsize=9.6, fontweight="bold", color=C_INK, zorder=5)
    ax.text(3.11, 4.14, "PE-Core-L\n(102 ms)", ha="center", va="center", fontsize=7.7, color=C_SUB, zorder=5)
    ax.text(3.11, 3.64, "5-crop $L_2$", ha="center", va="center", fontsize=7.2, color=C_SLATE_BD, style="italic", zorder=5)

    arrow(ax, 2.06, 4.58, 2.40, 4.58)

    # Embedding vector z1
    z1_w = draw_vector_pills(ax, 4.06, 4.39, n=4, pw=0.10, ph=0.25, gap=0.04,
                             colors=["#6F9BB2", "#8EC47E", "#F0A868", "#EA898F"], label="$z_1$", zorder=5)
    arrow(ax, 3.80, 4.58, 4.04, 4.58)

    # 3. DiffCal Module 1 (with circular minus op)
    rbox(ax, 5.05, 4.02, 1.48, 1.12, fc=C_LAV_BG, ec=C_LAV_BD, lw=1.2, r=0.13, zorder=3)
    ax.text(5.79, 4.98, "DiffCal", ha="center", va="top", fontsize=8.8, fontweight="bold", color=C_LAV_BD, zorder=5)
    draw_op_circle(ax, 5.79, 4.55, 0.16, "$-$", fc=C_AMBER_MD, ec=C_AMBER_BD, fs=12, zorder=6)
    ax.text(5.79, 4.21, "$z_1^\\top w - b(z_1)$", ha="center", va="center", fontsize=7.6, color=C_INK, zorder=5)
    ax.text(5.79, 5.22, "0.007 ms CPU", ha="center", va="bottom", fontsize=7.1, color=C_SUB, style="italic", zorder=5)
    arrow(ax, 4.06 + z1_w, 4.58, 5.03, 4.58)

    # Dashed connector from Offline DiffCal (Bottom-Left) up into DiffCal box (clean zero text crossing!)
    poly_arrow(ax, [(4.95, 2.86), (4.95, 3.30), (5.79, 3.30), (5.79, 4.00)], col=C_LAV_BD, lw=1.15, ls="--", ms=8.5)

    # 4. Visual Boundary Decision Slider Bar (inspired by Ref 1's Presence Score bar!)
    rbox(ax, 6.84, 3.42, 2.26, 2.34, fc="#FFFFFF", ec="#94A3B8", lw=1.05, r=0.13, zorder=3)
    ax.text(7.97, 5.64, "Boundary Gate ($s_1$)", ha="center", va="top", fontsize=8.5, fontweight="bold", color=C_INK, zorder=5)

    # 3-zone visual slider bar
    bar_x, bar_y, bar_w, bar_h = 7.02, 4.42, 1.90, 0.34
    w_g, w_a, w_r = 0.66, 0.58, 0.66
    rbox(ax, bar_x, bar_y, w_g, bar_h, fc=C_SAGE_MD, ec=C_SAGE_BD, lw=0.8, r=0.06, zorder=4)
    rbox(ax, bar_x + w_g, bar_y, w_a, bar_h, fc=C_AMBER_MD, ec=C_AMBER_BD, lw=0.8, r=0.04, zorder=4)
    rbox(ax, bar_x + w_g + w_a, bar_y, w_r, bar_h, fc=C_CORAL_MD, ec=C_CORAL_BD, lw=0.8, r=0.06, zorder=4)
    ax.text(bar_x + w_g / 2, bar_y + bar_h / 2, "Real", ha="center", va="center", fontsize=7.4, fontweight="bold", color="white", zorder=5)
    ax.text(bar_x + w_g + w_a / 2, bar_y + bar_h / 2, "?", ha="center", va="center", fontsize=8.6, fontweight="bold", color=C_INK, zorder=5)
    ax.text(bar_x + w_g + w_a + w_r / 2, bar_y + bar_h / 2, "Fake", ha="center", va="center", fontsize=7.4, fontweight="bold", color="white", zorder=5)

    # Threshold ticks q_lo and q_hi
    ax.text(bar_x + w_g, bar_y - 0.08, "$q_{\\mathrm{lo}}$", ha="center", va="top", fontsize=7.6, color=C_INK, zorder=5)
    ax.text(bar_x + w_g + w_a, bar_y - 0.08, "$q_{\\mathrm{hi}}$", ha="center", va="top", fontsize=7.6, color=C_INK, zorder=5)

    # Fast-exit callout pills (top) and Escalate callout (bottom)
    rbox(ax, 7.02, 5.04, 0.88, 0.32, fc=C_SAGE_BG, ec=C_SAGE_BD, lw=0.85, r=0.07, zorder=4)
    ax.text(7.46, 5.20, "Fast Real", ha="center", va="center", fontsize=7.2, fontweight="bold", color=C_SAGE_BD, zorder=5)
    rbox(ax, 8.04, 5.04, 0.88, 0.32, fc=C_CORAL_BG, ec=C_CORAL_BD, lw=0.85, r=0.07, zorder=4)
    ax.text(8.48, 5.20, "Fast Fake", ha="center", va="center", fontsize=7.2, fontweight="bold", color=C_CORAL_BD, zorder=5)
    arrow(ax, bar_x + w_g / 2, bar_y + bar_h, 7.46, 5.03, col=C_SAGE_BD, lw=1.0, ms=7.5)
    arrow(ax, bar_x + w_g + w_a + w_r / 2, bar_y + bar_h, 8.48, 5.03, col=C_CORAL_BD, lw=1.0, ms=7.5)

    rbox(ax, 7.12, 3.55, 1.70, 0.42, fc=C_AMBER_BG, ec=C_AMBER_BD, lw=0.9, r=0.08, zorder=4)
    ax.text(7.97, 3.76, "Escalate 13–20%", ha="center", va="center", fontsize=7.5, fontweight="bold", color=C_AMBER_BD, zorder=5)
    arrow(ax, bar_x + w_g + w_a / 2, bar_y, 7.97, 3.98, col=C_AMBER_BD, lw=1.05, ms=7.5)

    arrow(ax, 6.53, 4.58, 6.82, 4.58)

    # 5. Stage 2 Flagship VFM Pillar (PE-Core-bigG) + DiffCal
    rbox(ax, 9.48, 3.45, 1.46, 2.25, fc=C_SLATE_BG, ec=C_SLATE_BD, lw=1.25, r=0.16, zorder=3)
    draw_snowflake(ax, 9.72, 5.47, r=0.125, col="#3B82B6", zorder=6)
    ax.text(10.21, 4.82, "Stage 2\nFlagship", ha="center", va="center", fontsize=9.2, fontweight="bold", color=C_INK, zorder=5)
    ax.text(10.21, 4.20, "PE-Core-bigG\n(1.88B, 1001 ms)", ha="center", va="center", fontsize=7.2, color=C_SUB, zorder=5)
    rbox(ax, 9.64, 3.58, 1.14, 0.34, fc=C_LAV_BG, ec=C_LAV_BD, lw=0.85, r=0.07, zorder=4)
    ax.text(10.21, 3.75, "+ DiffCal ($s_2$)", ha="center", va="center", fontsize=7.2, fontweight="bold", color=C_LAV_BD, zorder=5)

    poly_arrow(ax, [(8.82, 3.76), (9.22, 3.76), (9.22, 4.58), (9.46, 4.58)], col=C_AMBER_BD, lw=1.35, ms=9.5)

    # 6. Joint Conformal Decision Gate + Output Badge
    rbox(ax, 11.30, 3.60, 1.24, 1.96, fc=C_SKY_BG, ec=C_SKY_BD, lw=1.2, r=0.13, zorder=3)
    ax.text(11.92, 5.42, "Joint Gate", ha="center", va="top", fontsize=8.5, fontweight="bold", color=C_SKY_BD, zorder=5)
    draw_op_circle(ax, 11.92, 4.60, 0.22, "$>$", fc=C_AMBER_MD, ec=C_AMBER_BD, fs=12, zorder=6)
    ax.text(11.92, 4.10, "$S_{\\mathrm{casc}}(x)$\nvs. $\\hat{\\tau}_{\\alpha}^{\\mathrm{grp}}$", ha="center", va="center", fontsize=7.8, color=C_INK, zorder=5)

    arrow(ax, 10.94, 4.58, 11.28, 4.58)
    # Fast-exit bypass over Stage 2 directly into Joint Gate!
    poly_arrow(ax, [(7.97, 5.76), (7.97, 5.95), (11.92, 5.95), (11.92, 5.58)], col=C_SLATE_BD, lw=1.05, ls="--", ms=8.0)
    ax.text(9.95, 5.98, "80–87% fast exit (no Stage 2)", ha="center", va="bottom", fontsize=7.1, color=C_SLATE_BD, style="italic")

    # Conformal threshold arrow rising from Bottom-Right panel!
    poly_arrow(ax, [(11.92, 2.86), (11.92, 3.58)], col=C_SKY_BD, lw=1.25, ls="--", ms=8.5)

    # Output Decision Card
    rbox(ax, 12.82, 3.86, 1.04, 1.44, fc="#FFFFFF", ec=C_SLATE_BD, lw=1.2, r=0.12, zorder=3)
    ax.text(13.34, 5.14, "Output", ha="center", va="top", fontsize=8.4, fontweight="bold", color=C_INK, zorder=5)
    rbox(ax, 12.92, 4.62, 0.84, 0.30, fc=C_SAGE_BG, ec=C_SAGE_BD, lw=0.8, r=0.06, zorder=4)
    ax.text(13.34, 4.77, "Real", ha="center", va="center", fontsize=7.4, fontweight="bold", color=C_SAGE_BD, zorder=5)
    rbox(ax, 12.92, 4.24, 0.84, 0.30, fc=C_CORAL_BG, ec=C_CORAL_BD, lw=0.8, r=0.06, zorder=4)
    ax.text(13.34, 4.39, "Fake", ha="center", va="center", fontsize=7.4, fontweight="bold", color=C_CORAL_BD, zorder=5)
    ax.text(13.34, 4.01, "FPR $\\leq \\alpha$", ha="center", va="center", fontsize=7.3, fontweight="bold", color=C_SKY_BD, zorder=5)
    ax.text(13.34, 3.68, "3.3–4.4× faster", ha="center", va="top", fontsize=7.1, color=C_SUB, style="italic", zorder=5)
    arrow(ax, 12.54, 4.58, 12.80, 4.58)

    # =========================================================================
    # SUBTLE HORIZONTAL SEPARATOR (EXACT REF-2 DESIGN!)
    # =========================================================================
    ax.plot([0.18, 13.86], [3.02, 3.02], color="#CBD5E1", lw=1.0, ls="--", zorder=1)

    # =========================================================================
    # BOTTOM-LEFT ZOOM PANEL (Soft Lavender): Offline Zero-Fake DiffCal Fitting (Fold D_A)
    # =========================================================================
    rbox(ax, 0.18, 0.42, 7.66, 2.44, fc=C_LAV_BG, ec=C_LAV_BD, lw=1.25, r=0.16, zorder=2)
    ax.text(0.36, 2.74, "Offline Zero-Fake DiffCal Fitting (Fold $\\mathcal{D}_A$)",
            ha="left", va="top", fontsize=9.2, fontweight="bold", style="italic", color=C_INK, zorder=5)
    draw_zero_fake_badge(ax, 7.56, 2.66, r=0.11, zorder=6)

    # Stacked real-only asset cards (clean visible tabs like Ref 1 + mini 5x7 format grid glyph!)
    for idx, (lbl, fc_c, ec_c) in enumerate([
        ("1–4 Step Pairs", C_AMBER_BG, C_AMBER_BD),
        ("Multi-Src Reals", C_SAGE_BG, C_SAGE_BD),
        ("Format Grid 80×35", C_SKY_CARD, C_SKY_BD),
    ]):
        dx = idx * 0.09
        dy = (2 - idx) * 0.27
        rbox(ax, 0.34 + dx, 0.72 + dy, 1.54, 1.14, fc=fc_c, ec=ec_c, lw=0.95, r=0.09, zorder=3 + idx)
        ax.text(0.34 + dx + 0.77, 0.72 + dy + 1.07, lbl, ha="center", va="top", fontsize=7.2, fontweight="bold", color=C_INK, zorder=4 + idx)
    # Mini 4x6 grid glyph inside front card
    gx0, gy0 = 0.68, 0.84
    cell_cols = ["#FFFFFF", "#E0F2FE", "#BAE6FD", "#7DD3FC", "#E0E7FF", "#C7D2FE"]
    for rr in range(4):
        for cc in range(6):
            ax.add_patch(Rectangle((gx0 + cc * 0.19, gy0 + rr * 0.17), 0.15, 0.13,
                                   fc=cell_cols[(rr + cc) % len(cell_cols)], ec=C_SKY_BD, lw=0.45, zorder=7))
    ax.text(1.22, 0.55, "Real photos only", ha="center", va="center", fontsize=7.1, color=C_SUB, style="italic", zorder=7)

    # Mini Geometric Diagram: w-Orthogonal Subspace P_perp (Omega_perp w = 0)
    rbox(ax, 2.38, 0.64, 1.72, 1.76, fc="#FFFFFF", ec=C_LAV_BD, lw=0.95, r=0.11, zorder=4)
    ax.text(3.24, 2.31, "$w$-Orth. Precision", ha="center", va="top", fontsize=7.7, fontweight="bold", color=C_LAV_BD, zorder=5)
    # Draw tilted plane P_perp and perpendicular vector w!
    plane = Polygon([(2.54, 1.18), (3.14, 1.48), (3.94, 1.32), (3.34, 1.02)],
                    closed=True, fc=C_LAV_CARD, ec=C_LAV_BD, lw=0.9, zorder=5)
    ax.add_patch(plane)
    ox, oy = 3.24, 1.25
    arrow(ax, ox, oy, ox, 1.98, col=C_CORAL_BD, lw=1.4, ms=8.5, zorder=6)
    ax.text(ox + 0.10, 1.90, "$w$", ha="left", va="center", fontsize=8.5, fontweight="bold", color=C_CORAL_BD, zorder=7)
    # Right-angle square marker
    ax.plot([ox, ox + 0.11, ox + 0.11], [oy + 0.11, oy + 0.11, oy], color=C_INK, lw=0.8, zorder=7)
    ax.text(3.64, 1.18, "$P_\\perp$", ha="center", va="center", fontsize=8.0, fontweight="bold", color=C_LAV_BD, zorder=7)
    ax.text(3.24, 0.80, "$\\Omega_\\perp w = 0$\n50/50 $\\hat{\\Sigma}_f + \\hat{\\Sigma}_{\\mathrm{sem}}$",
            ha="center", va="center", fontsize=6.9, color=C_INK, zorder=6)

    arrow(ax, 2.10, 1.52, 2.36, 1.52)

    # Compound Prototypes + Differential Ridge Box
    rbox(ax, 4.38, 0.64, 1.62, 1.76, fc="#FFFFFF", ec=C_LAV_BD, lw=0.95, r=0.11, zorder=4)
    ax.text(5.19, 2.31, "Diff. Ridge ($\\hat{o}$)", ha="center", va="top", fontsize=7.7, fontweight="bold", color=C_LAV_BD, zorder=5)
    # Paired displacement glyph
    rbox(ax, 4.52, 1.62, 1.34, 0.42, fc=C_AMBER_BG, ec=C_AMBER_BD, lw=0.8, r=0.06, zorder=5)
    ax.text(5.19, 1.83, "$\\Delta P^\\top \\hat{o} = \\Delta s$", ha="center", va="center", fontsize=7.8, color=C_INK, zorder=6)
    # R^2 automatic gate pill
    rbox(ax, 4.52, 1.10, 1.34, 0.38, fc=C_SKY_BG, ec=C_SKY_BD, lw=0.8, r=0.06, zorder=5)
    ax.text(5.19, 1.29, "$R^2 < 0.55 \\Rightarrow K_0$", ha="center", va="center", fontsize=7.2, color=C_SKY_BD, fontweight="bold", zorder=6)
    ax.text(5.19, 0.82, "Cancels web\nprior history", ha="center", va="center", fontsize=6.8, color=C_SUB, style="italic", zorder=6)

    arrow(ax, 4.10, 1.52, 4.36, 1.52)

    # Optional LocOrth Cosine Cap Box
    rbox(ax, 6.26, 0.64, 1.42, 1.76, fc="#FFFFFF", ec=C_SAGE_BD, lw=0.95, ls="--", r=0.11, zorder=4)
    ax.text(6.97, 2.31, "LocOrth ($g_{\\mathrm{sup}}$)", ha="center", va="top", fontsize=7.6, fontweight="bold", color=C_SAGE_BD, zorder=5)
    # Mini circular support cap diagram!
    ax.add_patch(Circle((6.97, 1.55), 0.36, fc=C_SAGE_BG, ec=C_SAGE_BD, lw=1.0, ls="--", zorder=5))
    ax.scatter([6.86, 6.99, 7.08, 6.92, 7.03], [1.58, 1.66, 1.50, 1.44, 1.56], s=14, c=C_SAGE_BD, zorder=6)
    ax.scatter([6.52, 7.42], [1.80, 1.26], s=16, marker="x", c=C_CORAL_BD, lw=1.2, zorder=6)
    ax.text(6.97, 1.04, "LOO cap $\\tau_{\\cos}$", ha="center", va="center", fontsize=6.9, color=C_INK, zorder=6)
    ax.text(6.97, 0.78, "Zero cross-domain\nbleed (+0.0 pp)", ha="center", va="center", fontsize=6.5, color=C_SUB, style="italic", zorder=6)

    arrow(ax, 6.00, 1.52, 6.24, 1.52, ls="--", col=C_SAGE_BD)

    # =========================================================================
    # BOTTOM-RIGHT ZOOM PANEL (Soft Sky Blue): Single-View Conformal Control (Fold D_B)
    # =========================================================================
    rbox(ax, 8.12, 0.42, 5.74, 2.44, fc=C_SKY_BG, ec=C_SKY_BD, lw=1.25, r=0.16, zorder=2)
    ax.text(8.30, 2.74, "Single-View Conformal Risk Control (Fold $\\mathcal{D}_B$)",
            ha="left", va="top", fontsize=9.2, fontweight="bold", style="italic", color=C_INK, zorder=5)
    draw_zero_fake_badge(ax, 13.58, 2.66, r=0.11, zorder=6)

    # 3 Disjoint Real Source Groups -> 3 Mini Tail Curves -> MAX -> tau_grp!
    src_specs = [
        ("COCO", C_SAGE_BG, C_SAGE_BD, 2.08, 0.45),
        ("LAION", C_AMBER_BG, C_AMBER_BD, 1.50, 0.62),
        ("AI-vs-Real", C_LAV_CARD, C_LAV_BD, 0.92, 0.52),
    ]
    xg = np.linspace(-2.5, 2.8, 80)
    for name, bg_c, bd_c, cy, shift in src_specs:
        # Source pill
        rbox(ax, 8.30, cy - 0.19, 1.18, 0.38, fc=bg_c, ec=bd_c, lw=0.9, r=0.08, zorder=4)
        ax.text(8.89, cy, name, ha="center", va="center", fontsize=7.5, fontweight="bold", color=C_INK, zorder=5)
        arrow(ax, 9.48, cy, 9.76, cy, col=bd_c, lw=1.0, ms=7.5)

        # Mini density box + Gaussian curve + alpha tail fill!
        rbox(ax, 9.78, cy - 0.21, 1.56, 0.42, fc="#FFFFFF", ec="#94A3B8", lw=0.8, r=0.06, zorder=4)
        yg = np.exp(-0.5 * ((xg - shift) / 0.82) ** 2)
        px = 9.86 + (xg + 2.5) / 5.3 * 1.40
        py = (cy - 0.17) + yg * 0.30
        ax.plot(px, py, color=bd_c, lw=1.15, zorder=5)
        q_val = shift + 1.35
        qx = 9.86 + (q_val + 2.5) / 5.3 * 1.40
        tail_m = xg >= q_val
        ax.fill_between(px[tail_m], cy - 0.17, py[tail_m], color=C_CORAL_MD, alpha=0.65, zorder=5)
        ax.plot([qx, qx], [cy - 0.18, cy + 0.18], color=C_CORAL_BD, lw=1.0, ls="--", zorder=6)
        # Route into MAX circle
        poly_arrow(ax, [(11.34, cy), (11.62, cy), (11.62, 1.50), (11.78, 1.50)], col=C_SKY_BD, lw=0.95, ms=7.0)

    ax.text(9.86, 0.56, "1 independent view / unique photo ($\\mathcal{D}_A \\cap \\mathcal{D}_B = \\emptyset$)",
            ha="center", va="center", fontsize=6.9, color=C_SUB, style="italic", zorder=6)

    # Crisp Orange MAX Node (exact Ref 1 tribute!)
    draw_op_circle(ax, 12.04, 1.50, 0.25, "MAX", fc=C_AMBER_MD, ec=C_AMBER_BD, fs=7.8, zorder=7)
    arrow(ax, 12.29, 1.50, 12.58, 1.50, col=C_SKY_BD, lw=1.2)

    # Conformal Threshold Output Pill
    rbox(ax, 12.60, 0.94, 1.12, 1.12, fc="#FFFFFF", ec=C_SKY_BD, lw=1.1, r=0.10, zorder=4)
    ax.text(13.16, 1.82, "$\\hat{\\tau}_{\\alpha}^{\\mathrm{grp}}$", ha="center", va="center", fontsize=10.5, fontweight="bold", color=C_SKY_BD, zorder=5)
    ax.text(13.16, 1.34, "FPR $\\leq \\alpha$\n$\\forall$ mixture $\\omega$\n(Thm. 1)", ha="center", va="center", fontsize=6.9, color=C_INK, zorder=5)

    # =========================================================================
    # BOTTOM ICON LEGEND STRIP (CENTERED, EXACT REF-2 DESIGN!)
    # =========================================================================
    ly = 0.17
    draw_snowflake(ax, 2.25, ly, r=0.095, col="#3B82B6", zorder=6)
    ax.text(2.42, ly, "frozen parameters", ha="left", va="center", fontsize=8.0, color=C_INK, fontweight="bold")

    draw_zero_fake_badge(ax, 4.45, ly, r=0.09, zorder=6)
    ax.text(4.62, ly, "zero fake images", ha="left", va="center", fontsize=8.0, color=C_INK, fontweight="bold")

    draw_op_circle(ax, 6.50, ly, 0.095, "$-$", fc=C_AMBER_MD, ec=C_AMBER_BD, fs=8.5, zorder=6)
    ax.text(6.67, ly, "$w$-orthogonal offset", ha="left", va="center", fontsize=8.0, color=C_INK, fontweight="bold")

    draw_op_circle(ax, 8.95, ly, 0.13, "MAX", fc=C_AMBER_MD, ec=C_AMBER_BD, fs=5.2, zorder=6)
    ax.text(9.16, ly, "worst-source quantile", ha="left", va="center", fontsize=8.0, color=C_INK, fontweight="bold")

    ax.plot([11.35, 11.68], [ly, ly], color=C_SKY_BD, lw=1.25, ls="--")
    ax.text(11.77, ly, "offline $\\rightarrow$ online", ha="left", va="center", fontsize=8.0, color=C_INK, fontweight="bold")

    for target_dir in [OUT_DIR, PAPER_FIG_DIR]:
        fig.savefig(target_dir / "fig0_pipeline_overview.pdf", bbox_inches="tight", pad_inches=0.04, facecolor="white")
    fig.savefig(OUT_DIR / "fig0_pipeline_overview.png", dpi=300, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig)
    print("Saved redesigned CVPR Figure 1 (fig0_pipeline_overview.png/.pdf)")


if __name__ == "__main__":
    main()
