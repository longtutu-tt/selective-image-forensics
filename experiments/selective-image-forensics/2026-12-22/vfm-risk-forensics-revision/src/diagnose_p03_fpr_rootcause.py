"""
P0-3 Root-Cause Diagnostic:
Why did DiffCal-Het suffer 16.1%/33.6% FPR on MLLMGenSet-Large (PE-Core-L), lower PPV5 on PE-Core-L,
and higher CF FPR on SigLIP2-ZS, while MultiSrc-Orth-See (K=35) and SaySee-3F stayed sharp?

Decomposes strictly under 1-view-per-unique-photo Split Conformal (strict Theorem 1 exchangeability):
  (A) Raw Say
  (B) SaySee-1F (non-orth, 1-src COCO K=35)
  (C) SaySee-3F (non-orth, 1-src COCO K=35 + Type + Content)
  (D) MultiSrc-Orth-See (orth-w, multi-src Sigma_sem, K=35, NO compound, NO cond_std)
  (E) MultiSrc-Orth-3F  (D + Type + Content)
  (F) DiffCal-Mean      (orth-w, multi-src Sigma_sem, K=55+ compound, NO cond_std)
  (G) DiffCal-Mean-3F   (F + Type + Content)
  (H) DiffCal-Het       (F / cond_std)
  (I) DiffCal-Mean-Grp  (F with worst-source Group-Conditional Conformal)
  (J) MultiSrc-Orth-Grp (D with worst-source Group-Conditional Conformal)
"""

from __future__ import annotations
import sys
import warnings
warnings.filterwarnings("ignore")
sys.path.append(r"D:\research\vfm-risk-forensics\pydeps")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score
from scipy.special import softmax

from run_kill_tests import _load, SeeCalibrator, conformal_quantile, eval_binary_at_tau, ppv_at_pi, FEAT_DIR
from run_full_benchmark import load_backbone_bundle, SUITE_EXCLUDE
from eval_step1_continuous_cal import load_source_views, fit_loso_calibrators, group_conformal_quantile
from eval_step2_pebigg_and_mllm import SemanticFamilySee


def sample_1view_fold_b(sv: dict, ks: list[str], seed: int = 2026):
    """Strict Theorem-1 exchangeability: EXACTLY 1 randomly sampled view per unique Fold-B photo."""
    rng = np.random.default_rng(seed)
    vnames = ["clean", "proc", "comp1", "comp2"]
    z_list, tag_list, pid_list = [], [], []
    for k in ks:
        n_half = len(sv[k]["clean"]) // 2
        n_b = len(sv[k]["clean"]) - n_half
        # Balanced random permutation of the 4 view types across unique photos
        v_assign = np.tile(np.arange(4), (n_b + 3) // 4)[:n_b]
        rng.shuffle(v_assign)
        zb = np.empty((n_b, sv[k]["clean"].shape[1]), dtype=np.float64)
        for i in range(n_b):
            zb[i] = sv[k][vnames[v_assign[i]]][n_half + i]
        z_list.append(zb)
        tag_list.extend([k] * n_b)
        pid_list.extend([f"{k}_{n_half + i}" for i in range(n_b)])
    assert len(set(pid_list)) == len(pid_list), "Duplicate Fold-B photo!"
    return np.vstack(z_list), np.array(tag_list)


def fit_multisrc_orth_see(z_grid: np.ndarray, w_unit: np.ndarray, z_sem_extra: np.ndarray, orig_idx: int = 0):
    """Strictly w-orthogonal K=35 format GDA with multi-source real semantic covariance (zero compound, zero cond_std)."""
    N, K, D = z_grid.shape
    w = w_unit.astype(np.float64)
    P = np.eye(D) - np.outer(w, w)
    z = z_grid.astype(np.float64)
    zp = z @ P
    s_all = np.einsum("nkd,d->nk", z, w)
    mu_p = zp.mean(axis=0)
    offsets = s_all.mean(axis=0) - s_all[:, orig_idx].mean()

    res_grid = (zp - mu_p[None, :, :]).reshape(-1, D)
    ze = z_sem_extra.astype(np.float64) @ P
    res_sem = ze - ze.mean(axis=0, keepdims=True)
    cov_grid = LedoitWolf().fit(res_grid).covariance_
    cov_sem = LedoitWolf().fit(res_sem).covariance_
    cov = P @ (0.5 * cov_grid + 0.5 * cov_sem) @ P
    prec = P @ np.linalg.pinv(cov + 1e-4 * np.eye(D), rcond=1e-5) @ P
    gA = mu_p @ prec
    gc = -0.5 * np.sum(gA * mu_p, axis=1)

    n_tr = int(N * 0.8)
    zv = zp[n_tr:].reshape(-1, D)
    yv = np.tile(np.arange(K), N - n_tr)
    logits = zv @ gA.T + gc[None, :]
    best_lam, best_nll = 0.05, 1e18
    for lam in [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]:
        p = softmax(lam * logits, axis=-1)
        nll = float(-np.mean(np.log(np.clip(p[np.arange(len(yv)), yv], 1e-12, None))))
        if nll < best_nll:
            best_nll, best_lam = nll, lam

    def score_fn(z_in: np.ndarray):
        z64 = z_in.astype(np.float64)
        p = softmax(best_lam * (z64 @ gA.T + gc[None, :]), axis=-1)
        return (z64 @ w) - (p @ offsets), p @ offsets

    return score_fn


def run_backbone_diag(prefix: str, mode: str, label: str, has_3f: bool = False):
    print("\n" + "=" * 145)
    print(f"P0-3 DIAGNOSTIC (Strict 1-View-Per-Photo Split Conformal, alpha=5%): {label}")
    print("=" * 145)
    if prefix == "pebigg":
        say = dict(np.load(FEAT_DIR / "pebigg_say_directions.npz", allow_pickle=True))
        w_unit = say["w_say"].astype(np.float64)
        w_unit /= np.linalg.norm(w_unit)
        proto = dict(np.load(FEAT_DIR / "pebigg_proto_fmt.npz", allow_pickle=True))
        z_grid = proto["z_grid"].astype(np.float64)
        see = SeeCalibrator(z_grid, list(proto["cond_names"]), w_unit)
        type_embs, content_embs = say["type_embs"], say["content_embs"]
    else:
        data_b, see, _, _, _ = load_backbone_bundle(prefix, mode=mode)
        w_unit = see.w_unit
        z_grid = np.load(FEAT_DIR / f"{prefix}_proto_fmt.npz")["z_grid"].astype(np.float64)
        if has_3f:
            tc = dict(np.load(FEAT_DIR / "pe_type_content_embs.npz", allow_pickle=True))
            type_embs, content_embs = tc["type_embs"], tc["content_embs"]
        else:
            type_embs = content_embs = None

    sv = load_source_views(prefix)
    loso = fit_loso_calibrators(prefix, see)

    # Fit per-excl MultiSrc-Orth-See and 3F semantic calibrators + strict 1-view Fold-B Z_cal
    models_by_excl = {}
    for excl in [None, "laion5b", "aivr20k_real"]:
        ks = [k for k in sv if k != excl]
        z_fa_clean = np.vstack([sv[k]["clean"][: len(sv[k]["clean"]) // 2] for k in ks])
        z_cal_1v, tags_1v = sample_1view_fold_b(sv, ks, seed=2026)
        ms_orth = fit_multisrc_orth_see(z_grid, w_unit, z_fa_clean, orig_idx=see.ref_idx)
        cal = loso[excl]["calibrator"]
        if has_3f:
            f_type = SemanticFamilySee(z_fa_clean, type_embs, w_unit, ref_idx=0)
            f_cont = SemanticFamilySee(z_fa_clean, content_embs, w_unit, ref_idx=None)
        else:
            f_type = f_cont = None
        models_by_excl[excl] = dict(z_cal_1v=z_cal_1v, tags_1v=tags_1v, ms_orth=ms_orth, cal=cal, f_type=f_type, f_cont=f_cont)

    suites = ["wildfake_clean", "wildfake_chain", "openfake_core", "openfake_reddit", "mllmgenset_clean", "mllmgenset_chain", "cf_orig", "cf_rescale_bicubic", "cf_triple_repost", "cf_webp50"]
    if prefix != "pebigg":
        suites += ["mllml_clean", "mllml_matched768"]
        meta = dict(np.load(FEAT_DIR / "mllml_meta.npz", allow_pickle=True))

    methods = ["Raw", "SaySee1F", "CtrZ", "MS-Orth35", "MS-Orth35-Grp", "DiffMean", "DiffMean-Grp", "DiffHet", "DiffHet-Grp", "DiffHet-Floor"]
    if has_3f:
        methods += ["SaySee3F", "MS-Orth3F", "MS-Orth3F-Grp", "DiffMean3F", "DiffMean3F-Grp", "DiffHet3F-Raw", "DiffHet3F-Fix"]

    def get_scores(mname: str, z: np.ndarray, excl):
        mp = models_by_excl[excl]
        cal = mp["cal"]
        if mname == "Raw":
            return see.score_all(z)["raw"]
        if mname == "SaySee1F":
            return see.score_all(z)["see"]
        if mname == "CtrZ":
            ss = see.score_all(z)
            return (ss["see"] - loso[excl]["mu_ref"]) / ss["cond_std"]
        if mname in ("MS-Orth35", "MS-Orth35-Grp"):
            return mp["ms_orth"](z)[0]
        if mname in ("DiffMean", "DiffMean-Grp"):
            return cal.score_all(z)["diff_mean"]
        if mname in ("DiffHet", "DiffHet-Grp"):
            return cal.score_all(z)["diff_het"]
        if mname == "DiffHet-Floor":
            sd = cal.score_all(z)
            g_std = float(np.sqrt(np.median(cal.cond_vars)))
            return (sd["diff_mean"] - cal.mu0) / np.maximum(sd["cond_std"], g_std)
        b_sem = mp["f_type"].offset(z) + mp["f_cont"].offset(z)
        if mname == "SaySee3F":
            return see.score_all(z)["see"] - b_sem
        if mname in ("MS-Orth3F", "MS-Orth3F-Grp"):
            return mp["ms_orth"](z)[0] - b_sem
        if mname in ("DiffMean3F", "DiffMean3F-Grp"):
            return cal.score_all(z)["diff_mean"] - b_sem
        if mname == "DiffHet3F-Raw":
            sd = cal.score_all(z)
            return (sd["diff_mean"] - b_sem - cal.mu0) / sd["cond_std"]
        if mname == "DiffHet3F-Fix":
            sd = cal.score_all(z)
            g_std = float(np.sqrt(np.median(cal.cond_vars)))
            return (sd["diff_mean"] - b_sem - cal.mu0) / np.maximum(sd["cond_std"], g_std)
        raise ValueError(mname)

    # Precompute 1-view Split Conformal thresholds per (excl, method)
    taus = {}
    for excl in [None, "laion5b", "aivr20k_real"]:
        mp = models_by_excl[excl]
        for mname in methods:
            sc_b = get_scores(mname, mp["z_cal_1v"], excl)
            if mname.endswith("-Grp"):
                taus[(excl, mname)] = group_conformal_quantile(sc_b, mp["tags_1v"], 0.05)
            else:
                taus[(excl, mname)] = conformal_quantile(sc_b, 0.05)

    # Print compact matrix: rows = methods, cols = key metrics
    hdr_cols = ["WF-Ch F/T", "OFC F/T", "OFR AUC F/T", "MLLM-Cl F/T", "CF-Max/Resc"]
    if prefix != "pebigg":
        hdr_cols += ["MLLML-Cl F/T", "HybPNG F/T", "M768 F/T"]
    print(f"{'Method':15s} | " + " | ".join(f"{c:14s}" for c in hdr_cols))
    print("-" * 145)

    # Load all needed suite arrays once
    sdata = {}
    for s in suites:
        d = _load(prefix, s)
        sdata[s] = (d["z_5crop"].astype(np.float64), d["label"].astype(int) if "label" in d else None)

    for mname in methods:
        cells = []
        # WF-Chain
        z, y = sdata["wildfake_chain"]
        m = eval_binary_at_tau(y, get_scores(mname, z, "laion5b"), taus[("laion5b", mname)])
        cells.append(f"{m['fpr']*100:4.1f}/{m['tpr']*100:4.1f}")
        # OF-Core
        z, y = sdata["openfake_core"]
        m = eval_binary_at_tau(y, get_scores(mname, z, None), taus[(None, mname)])
        cells.append(f"{m['fpr']*100:4.1f}/{m['tpr']*100:4.1f}")
        # OF-Reddit
        z, y = sdata["openfake_reddit"]
        sc = get_scores(mname, z, None)
        auc = roc_auc_score(y, sc)
        m = eval_binary_at_tau(y, sc, taus[(None, mname)])
        cells.append(f"{auc*100:4.1f} {m['fpr']*100:3.1f}/{m['tpr']*100:4.1f}")
        # MLLMGenSet clean
        z, y = sdata["mllmgenset_clean"]
        m = eval_binary_at_tau(y, get_scores(mname, z, None), taus[(None, mname)])
        cells.append(f"{m['fpr']*100:4.1f}/{m['tpr']*100:4.1f}")
        # CF max & rescale
        cf_fprs = {cf: float((get_scores(mname, sdata[cf][0], None) > taus[(None, mname)]).mean()) for cf in ["cf_orig", "cf_rescale_bicubic", "cf_triple_repost", "cf_webp50"]}
        cells.append(f"{max(cf_fprs.values())*100:4.1f}/{cf_fprs['cf_rescale_bicubic']*100:4.1f}")
        if prefix != "pebigg":
            # MLLML-clean ALL
            z, y = sdata["mllml_clean"]
            sc = get_scores(mname, z, None)
            m = eval_binary_at_tau(y, sc, taus[(None, mname)])
            cells.append(f"{m['fpr']*100:4.1f}/{m['tpr']*100:4.1f}")
            # Hybrid PNG-ONLY
            cat_m = np.array([str(s).split("/")[1] for s in meta["source"]])
            hyb_png = (cat_m == "Hybrid Images") & (meta["codec"] == "PNG")
            m_hp = eval_binary_at_tau(y[hyb_png], sc[hyb_png], taus[(None, mname)])
            cells.append(f"{m_hp['fpr']*100:4.1f}/{m_hp['tpr']*100:4.1f}")
            # Matched768 ALL
            z7, y7 = sdata["mllml_matched768"]
            m7 = eval_binary_at_tau(y7, get_scores(mname, z7, None), taus[(None, mname)])
            cells.append(f"{m7['fpr']*100:4.1f}/{m7['tpr']*100:4.1f}")
        print(f"{mname:15s} | " + " | ".join(f"{c:14s}" for c in cells))


def main():
    run_backbone_diag("pe", "say", "PE-Core-L-14-336 (Zero-Shot)", has_3f=True)
    run_backbone_diag("pebigg", "say", "PE-Core-bigG-14-448 (Flagship Zero-Shot)", has_3f=True)
    run_backbone_diag("siglip2", "say", "SigLIP2-L-384 (Zero-Shot)", has_3f=False)
    run_backbone_diag("dino", "openfake_full", "DINOv3-L-Full (Probe)", has_3f=False)


if __name__ == "__main__":
    main()
