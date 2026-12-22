"""
Generate CVPR Figure 3 (`fig6_cvpr_upgrade_audits.pdf / .png`) in unified pastel-serif CVPR visual style:
  (a) Zero-Fake Support-Gated Screenshots on PE-Core-bigG (48 External Phone UI + In-Domain U1-B)
  (b) Boundary Cascade vs. Equal-Budget Random Escalation (7-Core & All 11 Suites)
  (c) Covariance Weight Sensitivity (PE-Core-bigG, Flat Plateau alpha_cov >= 0.25)
"""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES_DIR = Path(str(__import__("pathlib").Path(__file__).resolve().parent.parent / "results"))
FIG_DIR = RES_DIR / "figures"
PAPER_FIG_DIR = Path(r"D:\research\vfm-risk-forensics\paper\figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)
PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)

# Unified Soft-Pastel Academic Palette (matching Fig. 1 & Fig. 2)
C_CORAL_FC = "#E88F91"
C_CORAL_EC = "#A84245"
C_SLATE_FC = "#6F9BB2"
C_SLATE_EC = "#355C70"
C_SAGE_FC  = "#82BD92"
C_SAGE_EC  = "#356B49"
C_AMBER    = "#D98236"
C_LAV      = "#8B6BB8"
C_GRAY     = "#8B98A8"


def main():
    sup = json.loads((RES_DIR / "support_gated_screenshot_audit.json").read_text(encoding="utf-8"))
    exp = json.loads((RES_DIR / "cvpr_upgrade_experiments.json").read_text(encoding="utf-8"))
    pat = json.loads((RES_DIR / "cvpr_upgrade_patch.json").read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "mathtext.fontset": "stix",
        "font.size": 8.9,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.85,
        "legend.fontsize": 7.2,
        "legend.framealpha": 0.95,
        "legend.edgecolor": "#CBD5E1",
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": "#CBD5E1",
        "grid.alpha": 0.45,
        "grid.linestyle": "--",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.10), dpi=300)

    # =========================================================================
    # Panel (a): External 48 Phone UI (LocOrth vs GDA) + In-Domain U1-B (+25 Hyb)
    # =========================================================================
    ax = axes[0]
    ext_bg = sup["external_phone"]["PE-Core-bigG-14-448"]
    u1_cl = sup["in_domain_u1b_check"]["PE-Core-bigG-14-448"]["mllml_clean"]

    xs_ext = np.array([0.0, 1.0, 2.0])
    xs_u1 = np.array([3.30, 4.30])
    w = 0.34

    ext_fpr = [ext_bg["self_cv_phone_fpr"][m] * 100 for m in ["base", "gda", "loc"]]
    ext_tpr = [ext_bg["core7_loso"]["mllmgenset_clean"][m]["tpr"] * 100 for m in ["base", "gda", "loc"]]
    u1_fpr = [u1_cl[m]["hyb_fpr"] * 100 for m in ["base", "loc"]]
    u1_t5 = [u1_cl[m]["all_t5"] * 100 for m in ["base", "loc"]]

    b_ef = ax.bar(xs_ext - w / 2, ext_fpr, w, color=C_CORAL_FC, edgecolor=C_CORAL_EC, lw=0.85, label="Unseen FPR (%) ↓")
    b_et = ax.bar(xs_ext + w / 2, ext_tpr, w, color=C_SLATE_FC, edgecolor=C_SLATE_EC, lw=0.85, label="MLLM-Clean TPR (%) ↑")
    b_uf = ax.bar(xs_u1 - w / 2, u1_fpr, w, color=C_CORAL_FC, edgecolor=C_CORAL_EC, lw=0.85)
    b_ut = ax.bar(xs_u1 + w / 2, u1_t5, w, color=C_SAGE_FC, edgecolor=C_SAGE_EC, lw=0.85, label="U1-B All T@5 (%) ↑")

    ax.axhline(5.0, color=C_CORAL_EC, ls="--", lw=1.05, label="Target FPR = 5.0%")
    ax.axvline(2.65, color="#94A3B8", ls=":", lw=1.1)

    for bars, col, is_fpr in [(b_ef, C_CORAL_EC, True), (b_et, C_SLATE_EC, False), (b_uf, C_CORAL_EC, True), (b_ut, C_SAGE_EC, False)]:
        for bar in bars:
            h = bar.get_height()
            ty = max(h + 1.8, 6.6) if (is_fpr and h < 5.0) else h + 1.8
            ax.text(bar.get_x() + bar.get_width() / 2.0, ty, f"{h:.1f}",
                    ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=col)

    ax.annotate("$-14.4$ pp\nbleed", xy=(1.0 + w / 2, ext_tpr[1] + 8.0), xytext=(1.0 + w / 2, 85.5),
                ha="center", fontsize=6.9, fontweight="bold", color=C_CORAL_EC,
                arrowprops=dict(arrowstyle="->", color=C_CORAL_EC, lw=0.95))

    ax.text(1.0, 100.5, "48 Ext. Phone UI", ha="center", va="bottom", fontsize=7.5, fontweight="bold", style="italic", color="#334155")
    ax.text(3.80, 100.5, "U1-B (+25 Hyb)", ha="center", va="bottom", fontsize=7.5, fontweight="bold", style="italic", color="#334155")

    ax.set_xticks(np.concatenate([xs_ext, xs_u1]))
    ax.set_xticklabels(["Base", "GDA\n(unb.)", "LocOrth\n(Ours)", "Base", "LocOrth\n(Ours)"])
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.grid(axis="y")
    ax.set_title("(a) Zero-Fake Support-Gated Screenshots\n(PE-Core-bigG, CF-Max = 5.0%)")
    ax.legend(loc="upper center", ncol=2, fontsize=6.6)

    # =========================================================================
    # Panel (b): Boundary Cascade vs. Exact-Budget Random Escalation
    # =========================================================================
    ax = axes[1]
    rows11 = exp["u3_expanded_cascade"]["binary_suites"]
    rows7 = rows11[:7]

    def curve_pts(rows):
        pel = (0.0, np.mean([r["pe_l"]["tpr"] for r in rows]) * 100)
        r10 = (np.mean([r["rand10"]["call"] for r in rows]) * 100, np.mean([r["rand10"]["tpr"] for r in rows]) * 100)
        c10 = (np.mean([r["casc10"]["call"] for r in rows]) * 100, np.mean([r["casc10"]["tpr"] for r in rows]) * 100)
        r20 = (np.mean([r["rand20"]["call"] for r in rows]) * 100, np.mean([r["rand20"]["tpr"] for r in rows]) * 100)
        c20 = (np.mean([r["casc20"]["call"] for r in rows]) * 100, np.mean([r["casc20"]["tpr"] for r in rows]) * 100)
        bg = (100.0, np.mean([r["bigg"]["tpr"] for r in rows]) * 100)
        return pel, r10, c10, r20, c20, bg

    p7 = curve_pts(rows7)
    p11 = curve_pts(rows11)

    ax.plot([p7[0][0], p7[2][0], p7[4][0], p7[5][0]], [p7[0][1], p7[2][1], p7[4][1], p7[5][1]],
            "-o", color=C_SAGE_EC, mfc=C_SAGE_FC, lw=2.0, ms=6.2, label="DiffCal Cascade (7-Core)")
    ax.plot([p7[0][0], p7[1][0], p7[3][0], p7[5][0]], [p7[0][1], p7[1][1], p7[3][1], p7[5][1]],
            "--s", color=C_GRAY, lw=1.35, ms=4.8, label="Random Escalation (7-Core)")

    ax.plot([p11[0][0], p11[2][0], p11[4][0], p11[5][0]], [p11[0][1], p11[2][1], p11[4][1], p11[5][1]],
            "-^", color=C_SLATE_EC, mfc=C_SLATE_FC, lw=2.0, ms=6.2, label="DiffCal Cascade (All 11)")
    ax.plot([p11[0][0], p11[1][0], p11[3][0], p11[5][0]], [p11[0][1], p11[1][1], p11[3][1], p11[5][1]],
            ":d", color="#B0BCC8", lw=1.35, ms=4.8, label="Random Escalation (All 11)")

    ax.annotate(f"+{p7[4][1]-p7[3][1]:.1f} pp vs. Rand\n(3.3× faster)",
                xy=(p7[4][0], p7[4][1]), xytext=(13, 70.2),
                arrowprops=dict(arrowstyle="->", color=C_SAGE_EC, lw=1.0),
                fontsize=7.2, fontweight="bold", color=C_SAGE_EC)
    ax.annotate(f"+{p11[4][1]-p11[3][1]:.1f} pp vs. Rand",
                xy=(p11[4][0], p11[4][1]), xytext=(46, 52.8),
                arrowprops=dict(arrowstyle="->", color=C_SLATE_EC, lw=1.0),
                fontsize=7.2, fontweight="bold", color=C_SLATE_EC)

    ax.set_xlabel("Stage-2 Flagship Call Rate (%)")
    ax.set_ylabel("Mean Deployed TPR at $\\alpha=5\\%$ (%)")
    ax.set_xlim(-4, 105)
    ax.set_ylim(40, 76)
    ax.grid(True)
    ax.set_title("(b) Boundary Cascade vs. Random\n(PE-L $\\rightarrow$ PE-bigG, 50 Draws)")
    ax.legend(loc="lower right", fontsize=6.9)

    # =========================================================================
    # Panel (c): Covariance Weight Sensitivity (alpha_cov)
    # =========================================================================
    ax = axes[2]
    sw = pat["u5_exact_parity"]["alpha_cov_sweep"]["PE-Core-bigG-14-448"]
    acovs = [r["alpha_cov"] for r in sw]
    ofr_auc = [r["ofr_auc"] * 100 for r in sw]
    mllm_auc = [r["mllm_auc"] * 100 for r in sw]
    cf_m = [r["cf_max"] * 100 for r in sw]

    ax.plot(acovs, mllm_auc, "-o", color=C_SLATE_EC, mfc=C_SLATE_FC, lw=2.0, ms=6.0, label="MLLM-Clean AUROC (%) ↑")
    ax.plot(acovs, ofr_auc, "-s", color=C_SAGE_EC, mfc=C_SAGE_FC, lw=2.0, ms=5.8, label="OF-Reddit AUROC (%) ↑")
    ax.axvline(0.50, color=C_AMBER, ls=":", lw=1.35, label="Default $\\alpha_{\\mathrm{cov}}=0.50$")
    ax.set_xlabel("Semantic Covariance Weight $\\alpha_{\\mathrm{cov}}$")
    ax.set_ylabel("AUROC (%)", color=C_SLATE_EC)
    ax.set_ylim(66, 101)
    ax.set_xticks(acovs)
    ax.grid(True)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_edgecolor("#475569")
    ax2.spines["right"].set_linewidth(0.85)
    ax2.plot(acovs, cf_m, "--^", color=C_CORAL_EC, mfc=C_CORAL_FC, lw=1.8, ms=6.0, label="CF-Max FPR (%) ↓")
    ax2.axhline(5.0, color=C_CORAL_EC, ls=":", lw=1.0, alpha=0.65)
    ax2.set_ylabel("Counterfactual Max FPR (%)", color=C_CORAL_EC)
    ax2.tick_params(axis="y", colors=C_CORAL_EC)
    ax2.set_ylim(0, 10.0)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=6.8)
    ax.set_title("(c) Covariance Weight Sensitivity\n(PE-Core-bigG, Flat $\\alpha_{\\mathrm{cov}}\\geq 0.25$)")

    plt.tight_layout(w_pad=1.8)
    for target_dir in [FIG_DIR, PAPER_FIG_DIR]:
        fig.savefig(target_dir / "fig6_cvpr_upgrade_audits.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_DIR / "fig6_cvpr_upgrade_audits.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved unified pastel-serif CVPR Figure 3 (fig6_cvpr_upgrade_audits.png/.pdf)")


if __name__ == "__main__":
    main()
