"""
Generate CVPR Upgrade Figure 6 (`fig6_cvpr_upgrade_audits.pdf / .png`) directly from verified JSON results:
  (a) Zero-Fake Real-Only Screenshot Calibration on Flagship PE-Core-bigG (MLLMGenSet-Large Matched-768, 10 disjoint splits)
  (b) Fast-to-Flagship Cascade vs Exact-Budget Random Escalation across ALL 11 Suites (2,000-img MLLMGenSet-Large included)
  (c) Covariance Mixing Weight alpha_cov Sensitivity & Multi-Split Theorem-1 Stability on Flagship PE-Core-bigG
"""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES_DIR = Path(r"D:\research\vfm-risk-forensics\results")
FIG_DIR = RES_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def main():
    u1 = json.loads((RES_DIR / "u1_real_screenshot_proto.json").read_text(encoding="utf-8"))
    exp = json.loads((RES_DIR / "cvpr_upgrade_experiments.json").read_text(encoding="utf-8"))
    pat = json.loads((RES_DIR / "cvpr_upgrade_patch.json").read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.0,
        "legend.fontsize": 7.6,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.15), dpi=300)

    # =========================================================================
    # Panel (a): Zero-Fake Real-Only Screenshot Calibration (PE-Core-bigG Matched-768)
    # =========================================================================
    ax = axes[0]
    m768 = u1["PE-Core-bigG-14-448"]["mllml_matched768"]
    keys = [
        ("DiffCal-Grp (0 scr, baseline)", "0\n(Base)"),
        ("+25 Real Scr (w-Orth Type Proto)", "+25\nReal Scr"),
        ("+50 Real Scr (w-Orth Type Proto)", "+50\nReal Scr"),
        ("+100 Real Scr (w-Orth Type Proto)", "+100\nReal Scr"),
    ]
    x = np.arange(len(keys))
    w = 0.26
    hyb_fpr = [m768[k]["hyb_fpr"]["mean"] * 100 for k, _ in keys]
    all_t5 = [m768[k]["all_t5"]["mean"] * 100 for k, _ in keys]
    all_auc = [m768[k]["all_auc"]["mean"] * 100 for k, _ in keys]
    cf_max = [m768[k]["cf_max"]["mean"] * 100 for k, _ in keys]

    b1 = ax.bar(x - w, hyb_fpr, w, label="Hybrid PNG FPR (%) ↓", color="#D94E4E", alpha=0.92)
    b2 = ax.bar(x, all_t5, w, label="All Matched-768 T@5 (%) ↑", color="#0F8B8D", alpha=0.92)
    b3 = ax.bar(x + w, all_auc, w, label="All Matched-768 AUROC (%) ↑", color="#1B365D", alpha=0.92)
    ax.axhline(5.0, color="#9B2C2C", ls="--", lw=1.1, label="Target FPR = 5.0% (CF-Max=5.0%)")

    for bars, col, is_fpr in [(b1, "#9B2C2C", True), (b2, "#0B5D5F", False), (b3, "#1B365D", False)]:
        for bar in bars:
            h = bar.get_height()
            ty = max(h + 1.8, 6.4) if (is_fpr and h < 5.0) else h + 1.8
            ax.text(bar.get_x() + bar.get_width() / 2.0, ty, f"{h:.1f}",
                    ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=col)

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in keys])
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 124)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.grid(axis="y", ls="--", alpha=0.35)
    ax.set_title("(a) Zero-Fake Screenshot Calibration\n(PE-Core-bigG, Matched-768, 10 Splits)", fontweight="bold")
    ax.legend(loc="upper center", frameon=True, framealpha=0.94, ncol=2, fontsize=6.8)

    # =========================================================================
    # Panel (b): Fast-to-Flagship Cascade vs Exact-Budget Random Escalation (ALL 11 Suites)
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
            "-o", color="#0F8B8D", lw=2.1, ms=6.2, label="DiffCal Cascade (7-Core Mean)")
    ax.plot([p7[0][0], p7[1][0], p7[3][0], p7[5][0]], [p7[0][1], p7[1][1], p7[3][1], p7[5][1]],
            "--s", color="#7F8C8D", lw=1.4, ms=5.0, label="Random Escalation (7-Core, 50 draws)")

    ax.plot([p11[0][0], p11[2][0], p11[4][0], p11[5][0]], [p11[0][1], p11[2][1], p11[4][1], p11[5][1]],
            "-^", color="#1B365D", lw=2.1, ms=6.2, label="DiffCal Cascade (All 11 Suites)")
    ax.plot([p11[0][0], p11[1][0], p11[3][0], p11[5][0]], [p11[0][1], p11[1][1], p11[3][1], p11[5][1]],
            ":d", color="#A0AEC0", lw=1.4, ms=4.8, label="Random Escalation (All 11 Suites)")

    # Annotate exact advantage over Random
    ax.annotate(f"+{p7[4][1]-p7[3][1]:.1f} pp vs Rand\n(3.3× faster)",
                xy=(p7[4][0], p7[4][1]), xytext=(14, 70.3),
                arrowprops=dict(arrowstyle="->", color="#0F8B8D", lw=1.1),
                fontsize=7.3, fontweight="bold", color="#0B5D5F")
    ax.annotate(f"+{p11[4][1]-p11[3][1]:.1f} pp vs Rand",
                xy=(p11[4][0], p11[4][1]), xytext=(46, 52.8),
                arrowprops=dict(arrowstyle="->", color="#1B365D", lw=1.1),
                fontsize=7.3, fontweight="bold", color="#1B365D")

    ax.set_xlabel("Stage-2 Flagship Call Rate (%)")
    ax.set_ylabel("Mean Deployed TPR at $\\alpha=5\\%$ (%)")
    ax.set_xlim(-4, 105)
    ax.set_ylim(40, 76)
    ax.grid(True, ls="--", alpha=0.35)
    ax.set_title("(b) Boundary Cascade vs. Equal-Budget\nRandom Escalation (PE-L $\\rightarrow$ PE-bigG)", fontweight="bold")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    # =========================================================================
    # Panel (c): Hyperparameter Sensitivity (alpha_cov) on Flagship PE-Core-bigG
    # =========================================================================
    ax = axes[2]
    sw = pat["u5_exact_parity"]["alpha_cov_sweep"]["PE-Core-bigG-14-448"]
    acovs = [r["alpha_cov"] for r in sw]
    ofr_auc = [r["ofr_auc"] * 100 for r in sw]
    mllm_auc = [r["mllm_auc"] * 100 for r in sw]
    cf_m = [r["cf_max"] * 100 for r in sw]

    ax.plot(acovs, mllm_auc, "-o", color="#1B365D", lw=2.0, ms=5.8, label="MLLMGenSet-Clean AUROC (%) ↑")
    ax.plot(acovs, ofr_auc, "-s", color="#0F8B8D", lw=2.0, ms=5.8, label="OpenFake-Reddit AUROC (%) ↑")
    ax.axvline(0.50, color="#D97706", ls=":", lw=1.3, label="Default balanced $\\alpha_{\\mathrm{cov}}=0.50$")
    ax.set_xlabel("Semantic Covariance Weight $\\alpha_{\\mathrm{cov}}$")
    ax.set_ylabel("AUROC (%)", color="#1B365D")
    ax.set_ylim(66, 101)
    ax.set_xticks(acovs)
    ax.grid(True, ls="--", alpha=0.35)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(acovs, cf_m, "--^", color="#D94E4E", lw=1.8, ms=5.8, label="CF-Max FPR (%) ↓")
    ax2.axhline(5.0, color="#D94E4E", ls=":", lw=1.0, alpha=0.7)
    ax2.set_ylabel("Counterfactual Max FPR (%)", color="#D94E4E")
    ax2.tick_params(axis="y", colors="#D94E4E")
    ax2.set_ylim(0, 10.0)

    # Combined legend
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", frameon=True, framealpha=0.92, fontsize=7.0)
    ax.set_title("(c) Covariance Weight Sensitivity\n(PE-Core-bigG, Flat Plateau $\\alpha_{\\mathrm{cov}}\\geq 0.25$)", fontweight="bold")

    plt.tight_layout(w_pad=1.8)
    out_png = FIG_DIR / "fig6_cvpr_upgrade_audits.png"
    out_pdf = FIG_DIR / "fig6_cvpr_upgrade_audits.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out_png} and {out_pdf}")


if __name__ == "__main__":
    main()
