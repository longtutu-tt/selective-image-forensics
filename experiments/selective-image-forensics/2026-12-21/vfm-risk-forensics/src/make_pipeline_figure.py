"""
Generate publication-grade vector pipeline overview figure (CVPR Figure 1):
  D:\research\vfm-risk-forensics\results\figures\fig0_pipeline_overview.pdf / .png
Flat vector DeepMind/OpenAI-style academic schematic with zero text overlap.
"""

from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

FIG_DIR = Path(r"D:\research\vfm-risk-forensics\results\figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def add_box(ax, x, y, w, h, title, body="", fc="#EDF2F8", ec="#1B365D", lw=1.3,
            title_color="#1B365D", body_color="#2D3748", title_fs=9.0, body_fs=7.8,
            radius=0.015, title_bold=True, title_frac=0.67, body_frac=0.30, zorder=3):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.004,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder
    )
    ax.add_patch(patch)
    cx = x + w / 2.0
    if body:
        ax.text(cx, y + h * title_frac, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold" if title_bold else "normal",
                color=title_color, linespacing=1.15, zorder=zorder + 1)
        ax.text(cx, y + h * body_frac, body, ha="center", va="center",
                fontsize=body_fs, color=body_color, linespacing=1.22, zorder=zorder + 1)
    else:
        ax.text(cx, y + h / 2.0, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold" if title_bold else "normal",
                color=title_color, linespacing=1.2, zorder=zorder + 1)


def add_arrow(ax, x1, y1, x2, y2, color="#4A5568", lw=1.3, ls="-", rad=0.0, zorder=4):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=zorder
    )
    ax.add_patch(arr)


def main():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, ax = plt.subplots(figsize=(13.6, 5.2), dpi=300)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # =========================================================================
    # Three Outer Stage Containers (Soft Neutral Pastel Cards)
    # =========================================================================
    stages = [
        (0.012, 0.04, 0.430, 0.90, "#F7FAFC", "#4E79A7", "Stage A: Offline Zero-Fake Differential Calibration (Fold $\\mathcal{D}_A$)"),
        (0.458, 0.04, 0.212, 0.90, "#F5FBF9", "#0F8B8D", "Stage B: Risk Control ($\\mathcal{D}_B$)"),
        (0.686, 0.04, 0.302, 0.90, "#FFFBF5", "#D97706", "Stage C: Online Budgeted 2-Stage Cascade"),
    ]
    for sx, sy, sw, sh, fc, ec, stitle in stages:
        outer = FancyBboxPatch(
            (sx, sy), sw, sh,
            boxstyle="round,pad=0.004,rounding_size=0.018",
            facecolor=fc, edgecolor=ec, linewidth=1.4, linestyle="-", zorder=1
        )
        ax.add_patch(outer)
        # Header pill bar
        hdr = FancyBboxPatch(
            (sx + 0.008, sy + sh - 0.088), sw - 0.016, 0.072,
            boxstyle="round,pad=0.002,rounding_size=0.012",
            facecolor=ec, edgecolor="none", zorder=2
        )
        ax.add_patch(hdr)
        ax.text(sx + sw / 2.0, sy + sh - 0.052, stitle, ha="center", va="center",
                fontsize=8.9, fontweight="bold", color="white", zorder=3)

    # =========================================================================
    # STAGE A: Zero-Fake DiffCal (Fold D_A)
    # =========================================================================
    # Top row inputs inside Stage A
    add_box(ax, 0.028, 0.695, 0.185, 0.135,
            "Frozen 2026 VFM $\\phi(x)$",
            "5-crop $L_2$ embedding $z$\nPaired text direction $w$ (0 fakes)",
            fc="#EBF2FA", ec="#1B365D", title_fs=8.4, body_fs=7.3)
    add_box(ax, 0.236, 0.695, 0.190, 0.135,
            "Real-Only Assets ($\\mathcal{D}_A$)",
            "Format grid ($80\\times 35$) + multi-source\nreals + 1–4 step benign propagation",
            fc="#EBF2FA", ec="#1B365D", title_fs=8.4, body_fs=7.3)

    # Three core DiffCal modules
    add_box(ax, 0.028, 0.500, 0.398, 0.138,
            "1. Balanced 50/50 Strictly $w$-Orthogonal Precision ($\\Omega_\\perp w = 0$)",
            "$\\hat{\\Sigma}_{\\mathrm{bal}} = P_\\perp(\\frac{1}{2}\\hat{\\Sigma}_f + \\frac{1}{2}\\hat{\\Sigma}_{\\mathrm{sem}})P_\\perp$,   $P_\\perp = I - ww^\\top$\nEliminates authenticity-axis & narrow-domain style leakage",
            fc="white", ec="#4E79A7", title_fs=8.3, body_fs=7.3)

    add_box(ax, 0.028, 0.320, 0.398, 0.138,
            "2. Semantic-Free Paired-Displacement Compound Prototypes",
            "Cluster whitened $\\delta_i = z_i^{\\mathrm{comp}} - z_i^{\\mathrm{clean}}$ (cancels scene content)\nAugments 35-format grid $\\to$ $w$-invariant posterior $p_\\lambda(k\\mid z)$",
            fc="white", ec="#4E79A7", title_fs=8.3, body_fs=7.3)

    add_box(ax, 0.028, 0.135, 0.398, 0.142,
            "3. Reference-Invariant Differential Solver & Standardization",
            "$(p_\\lambda(z_{\\mathrm{dst}}) - p_\\lambda(z_{\\mathrm{src}}))^\\top o = (z_{\\mathrm{dst}} - z_{\\mathrm{src}})^\\top w$  (cancels web history)\nOutput: $s_{\\mathrm{DiffCal}}(z) = (z^\\top w - p_\\lambda(z)^\\top\\hat{o} - \\mu_0)/\\sigma_0$  (0.0072 ms/img)",
            fc="#EDF7F6", ec="#0F8B8D", title_color="#0B5D5F", title_fs=8.3, body_fs=7.3)

    # Footer badge in Stage A
    ax.text(0.227, 0.082, "Prop. 1: Exact $w$-invariance, bounded $b(z)$, & reference cancellation",
            ha="center", va="center", fontsize=7.5, style="italic", color="#1B365D")

    # Arrows inside Stage A
    add_arrow(ax, 0.120, 0.695, 0.120, 0.642, color="#4E79A7")
    add_arrow(ax, 0.331, 0.695, 0.331, 0.642, color="#4E79A7")
    add_arrow(ax, 0.227, 0.500, 0.227, 0.462, color="#4E79A7")
    add_arrow(ax, 0.227, 0.320, 0.227, 0.281, color="#0F8B8D")

    # =========================================================================
    # STAGE B: Exact Single-View Split Conformal (Fold D_B)
    # =========================================================================
    add_box(ax, 0.473, 0.665, 0.182, 0.165,
            "Photo-Disjoint Fold $\\mathcal{D}_B$",
            "$\\mathcal{D}_A \\cap \\mathcal{D}_B = \\emptyset$\nStrictly 1 independent view\nper unique authentic photo\n(exact exchangeability)",
            fc="white", ec="#0F8B8D", title_color="#0B5D5F", title_fs=8.2, body_fs=7.1,
            title_frac=0.80, body_frac=0.35)

    add_box(ax, 0.473, 0.410, 0.182, 0.195,
            "Group-Conditional\nConformal (DiffCal-Grp)",
            "$\\hat{\\tau}_\\alpha^{\\mathrm{grp}} = \\mathrm{max}_g\\, \\hat{\\tau}_\\alpha^{(g)}$\nUniformly bounds FPR $\\leq \\alpha$\nover any source mixture $\\omega$\n(zero density-ratio var.)",
            fc="#E6F5F3", ec="#0F8B8D", title_color="#0B5D5F", title_fs=8.0, body_fs=7.0,
            title_frac=0.79, body_frac=0.31)

    add_box(ax, 0.473, 0.150, 0.182, 0.200,
            "Zero-Fake Confidence &\nJoint Cascade Threshold",
            "Margin $|s - \\hat{\\tau}_\\alpha|/\\hat{\\sigma}_{B,m}$\nbeats ReSIDe on MLLMs\nJoint $\\hat{\\tau}_\\alpha^{\\mathrm{casc}}$ on $S_{\\mathrm{casc}}$\n(no Bonferroni penalty)",
            fc="white", ec="#0F8B8D", title_color="#0B5D5F", title_fs=7.9, body_fs=7.0,
            title_frac=0.79, body_frac=0.31)

    ax.text(0.564, 0.088, "Thm. 1: Finite-sample\nFPR $\\leq \\alpha$ guarantee",
            ha="center", va="center", fontsize=7.5, style="italic", color="#0B5D5F")

    # Arrows Stage A -> Stage B and inside Stage B
    add_arrow(ax, 0.431, 0.206, 0.468, 0.505, color="#0F8B8D", lw=1.5, rad=-0.09)
    add_arrow(ax, 0.564, 0.665, 0.564, 0.609, color="#0F8B8D")
    add_arrow(ax, 0.564, 0.410, 0.564, 0.354, color="#0F8B8D")

    # =========================================================================
    # STAGE C: Online Budgeted 2-Stage Cascade
    # =========================================================================
    add_box(ax, 0.702, 0.720, 0.270, 0.112,
            "Test Image $x$  $\\rightarrow$  Stage 1: PE-Core-L + DiffCal",
            "Fast score $z_1(x)$  (101.8 ms/img, 0 fakes)",
            fc="#FFF4E5", ec="#D97706", title_color="#9A3412", title_fs=8.1, body_fs=7.3)

    # 3-way routing decision boxes
    add_box(ax, 0.702, 0.515, 0.082, 0.130,
            "$z_1 < q_{\\mathrm{lo}}$",
            "Fast\nReal\n(Exit)",
            fc="#E6F4EA", ec="#2E7D32", title_color="#1B5E20", title_fs=8.0, body_fs=7.2)

    add_box(ax, 0.796, 0.515, 0.082, 0.130,
            "$q_{\\mathrm{lo}} \\leq z_1 \\leq q_{\\mathrm{hi}}$",
            "Uncertain\n(~13–20%)\nEscalate",
            fc="#FEF3C7", ec="#D97706", title_color="#92400E", title_fs=7.4, body_fs=7.1)

    add_box(ax, 0.890, 0.515, 0.082, 0.130,
            "$z_1 > q_{\\mathrm{hi}}$",
            "Fast\nFake\n(Exit)",
            fc="#FDECEC", ec="#C53030", title_color="#9B2C2C", title_fs=8.0, body_fs=7.2)

    # Stage 2 Flagship box
    add_box(ax, 0.702, 0.310, 0.270, 0.135,
            "Stage 2: Flagship PE-Core-bigG + DiffCal",
            "1.88B VFM (1,001 ms/img, called only on boundary)\nSame-family handoff $T_{\\mathrm{esc}} = z_2$ (or $T_{\\mathrm{LSE}}$ for peer)",
            fc="#EBF2FA", ec="#1B365D", title_color="#1B365D", title_fs=8.2, body_fs=7.2)

    # Final Joint Decision Box
    add_box(ax, 0.702, 0.135, 0.270, 0.118,
            "Joint Conformal Decision: $S_{\\mathrm{casc}}(x) > \\hat{\\tau}_\\alpha^{\\mathrm{casc}}$",
            "3.3–4.4$\\times$ faster than bigG | +10.2 to +13.8 pp TPR",
            fc="#1B365D", ec="#1B365D", title_color="white", body_color="#E2E8F0", title_fs=8.0, body_fs=7.3)

    ax.text(0.837, 0.082, "Strictly zero fake labels across calibration, thresholding, & cascade",
            ha="center", va="center", fontsize=7.4, style="italic", color="#9A3412")

    # Arrows inside Stage C & from Stage B -> Stage C
    add_arrow(ax, 0.760, 0.720, 0.743, 0.649, color="#2E7D32")
    add_arrow(ax, 0.837, 0.720, 0.837, 0.649, color="#D97706")
    add_arrow(ax, 0.914, 0.720, 0.931, 0.649, color="#C53030")
    add_arrow(ax, 0.837, 0.515, 0.837, 0.449, color="#D97706", lw=1.5)
    add_arrow(ax, 0.837, 0.310, 0.837, 0.257, color="#1B365D", lw=1.5)
    # Threshold arrow from Stage B -> Stage C final decision
    add_arrow(ax, 0.655, 0.210, 0.700, 0.194, color="#0F8B8D", lw=1.6, ls="--")

    plt.tight_layout(pad=0.2)
    out_png = FIG_DIR / "fig0_pipeline_overview.png"
    out_pdf = FIG_DIR / "fig0_pipeline_overview.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out_png} and {out_pdf}")


if __name__ == "__main__":
    main()
