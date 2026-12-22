"""
Reproducible Extra Audits:
1. Confound-Free Verification (resolution-matched min_side>=700 & codec-matched PNG-ONLY)
2. 5-Crop Dispersion (CropStd) Resolution Confounder Autopsy
3. Constructive Theorem-1 Assumption (A1) Verification (35-bank vs 36-bank adding 1 real-only rescale prototype)
4. 1,000-Bootstrap 95% CIs for Ours (CtrZ+Fisher6) minus SaySee across all 7 suites
"""

from __future__ import annotations
import io
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.append(r"D:\source-event-study\venv\Lib\site-packages")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from scipy.stats import rankdata

from run_kill_tests import _load, SeeCalibrator, conformal_quantile, weighted_conformal_quantile, estimate_nuisance_weights, ppv_at_pi, FEAT_DIR, RES_DIR
from eval_surgery1 import FisherFormatSpace
from run_full_benchmark import load_backbone_bundle, BINARY_SUITES, SUITE_EXCLUDE

DATA_DIR = Path(r"D:\research\vfm-risk-forensics\data")


def auroc(y, s):
    r = rankdata(s); n1 = np.sum(y == 1); n0 = np.sum(y == 0)
    return float((np.sum(r[y == 1]) - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def main():
    out = {"confound_free": [], "a1_ablation": [], "bootstrap_ci_pe_a5": []}
    pe_data, pe_see, pe_fs, _, pe_cals = load_backbone_bundle("pe", mode="say")
    mu_ref = pe_fs.mu_ref

    z_cal_all = np.vstack(list(pe_cals.values()))
    _, _, sc_cal_all = pe_fs.transform(z_cal_all)
    t_raw = conformal_quantile(sc_cal_all["raw"], 0.05)
    t_see = conformal_quantile(sc_cal_all["see"], 0.05)
    t_cz = conformal_quantile(sc_cal_all["ctrz"], 0.05)

    # 1. Confound-free verification
    for ds, tag in [("openfake_core", "openfake_core"), ("mllmgenset", "mllmgenset_clean"), ("mllmgenset", "mllmgenset_chain")]:
        t = pq.read_table(DATA_DIR / f"{ds}.parquet", columns=["raw_bytes"])
        raws = t["raw_bytes"].to_pylist()
        ws, hs, fmts = [], [], []
        for r in raws:
            im = Image.open(io.BytesIO(r))
            ws.append(im.size[0]); hs.append(im.size[1]); fmts.append(im.format)
        min_side = np.minimum(np.array(ws), np.array(hs))
        fmts = np.array(fmts)
        d = pe_data[tag]; y = d["label"]
        _, _, sc = pe_fs.transform(d["z_5crop"])
        cstd = d["crop_say"].std(axis=-1)
        for sub_name, mask in [("ALL", np.ones(len(y), dtype=bool)), ("min_side>=700", min_side >= 700), ("PNG-ONLY", fmts == "PNG")]:
            if np.sum(y[mask] == 0) < 15 or np.sum(y[mask] == 1) < 15:
                continue
            ym = y[mask]
            out["confound_free"].append({
                "suite": tag, "subset": sub_name, "n_real": int(np.sum(ym == 0)), "n_fake": int(np.sum(ym == 1)),
                "auc_min_side": auroc(ym, min_side[mask]),
                "auc_cropstd": auroc(ym, cstd[mask]),
                "auc_raw": auroc(ym, sc["raw"][mask]),
                "auc_see": auroc(ym, sc["see"][mask]),
                "auc_ctrz": auroc(ym, sc["ctrz"][mask]),
                "raw_fpr": float(np.mean(sc["raw"][mask][ym == 0] > t_raw)),
                "raw_tpr": float(np.mean(sc["raw"][mask][ym == 1] > t_raw)),
                "see_fpr": float(np.mean(sc["see"][mask][ym == 0] > t_see)),
                "see_tpr": float(np.mean(sc["see"][mask][ym == 1] > t_see)),
                "ctrz_fpr": float(np.mean(sc["ctrz"][mask][ym == 0] > t_cz)),
                "ctrz_tpr": float(np.mean(sc["ctrz"][mask][ym == 1] > t_cz)),
            })

    # 2. Constructive Assumption (A1) verification (35-bank vs 36-bank on disjoint 320 held-out CF reals)
    w_say = np.load(FEAT_DIR / "pe_say_directions.npz")["w_say"].astype(np.float64)
    proto = dict(np.load(FEAT_DIR / "pe_proto_fmt.npz", allow_pickle=True))
    zg35 = proto["z_grid"].astype(np.float64)
    cnames35 = list(proto["cond_names"])
    cf_orig = pe_data["cf_orig"]["z_5crop"]
    cf_resc = pe_data["cf_rescale_bicubic"]["z_5crop"]
    cf_trip = pe_data["cf_triple_repost"]["z_5crop"]
    cf_webp = pe_data["cf_webp50"]["z_5crop"]

    see36 = SeeCalibrator(zg35, cnames35, w_say)
    mu_36 = cf_resc[:80].mean(axis=0, keepdims=True)
    off_36 = float((cf_resc[:80] @ w_say - cf_orig[:80] @ w_say).mean())
    var_36 = 0.8 * float((cf_resc[:80] @ w_say).var(ddof=1)) + 0.2 * (see36.glob_std ** 2)
    see36.mu = np.vstack([see36.mu, mu_36])
    see36.offsets = np.append(see36.offsets, off_36)
    see36.cond_vars = np.append(see36.cond_vars, var_36)
    see36.cond_names = cnames35 + ["rescale_0.5x_2x"]
    see36.gda_A = see36.mu @ see36.prec
    see36.gda_c = -0.5 * np.sum(see36.gda_A * see36.mu, axis=1)
    sc36_cal = see36.score_all(z_cal_all)
    cz36_cal = (sc36_cal["see"] - mu_ref) / sc36_cal["cond_std"]
    t_cz36 = conformal_quantile(cz36_cal, 0.05)

    for name, arr in [("cf_orig[80:]", cf_orig[80:]), ("cf_rescale[80:]", cf_resc[80:]), ("cf_triple[80:]", cf_trip[80:]), ("cf_webp50[80:]", cf_webp[80:])]:
        _, _, s35 = pe_fs.transform(arr)
        s36 = see36.score_all(arr)
        cz36 = (s36["see"] - mu_ref) / s36["cond_std"]
        out["a1_ablation"].append({
            "suite": name, "fpr_35bank": float(np.mean(s35["ctrz"] > t_cz)),
            "fpr_36bank": float(np.mean(cz36 > t_cz36)),
            "p_resc_mean": float(see36.posterior(arr)[:, -1].mean()),
        })

    # 3. 1,000-Bootstrap 95% CIs (Ours CtrZ+Fish6 minus SaySee, PE-Core-L, alpha=5%)
    rng = np.random.default_rng(2026)
    cal_cache = {k: pe_fs.transform(z) for k, z in pe_cals.items()}
    for suite in BINARY_SUITES:
        ks = [k for k in pe_cals if k != SUITE_EXCLUDE[suite]]
        c_cal = np.vstack([cal_cache[k][0] for k in ks])
        s_see_cal = np.concatenate([cal_cache[k][2]["see"] for k in ks])
        s_cz_cal = np.concatenate([cal_cache[k][2]["ctrz"] for k in ks])
        t_s = conformal_quantile(s_see_cal, 0.05)
        d = pe_data[suite]; y = d["label"]
        c_t, _, sc_t = pe_fs.transform(d["z_5crop"])
        i0, i1 = np.where(y == 0)[0], np.where(y == 1)[0]
        tws = []
        for _ in range(20):
            idx = np.concatenate([rng.choice(i0, 285, True), rng.choice(i1, 15, True)])
            w6, _, _, _ = estimate_nuisance_weights(c_cal, c_t[idx], ess_floor=0.15, C=0.5)
            tws.append(weighted_conformal_quantile(s_cz_cal, w6, 0.05))
        t_f6 = float(np.median(tws))
        p_see, p_f6 = (sc_t["see"] > t_s), (sc_t["ctrz"] > t_f6)
        dfpr, dtpr, dppv = [], [], []
        for _ in range(1000):
            b0 = rng.choice(i0, len(i0), True)
            b1 = rng.choice(i1, len(i1), True)
            fs_, ts_ = float(p_see[b0].mean()), float(p_see[b1].mean())
            fo_, to_ = float(p_f6[b0].mean()), float(p_f6[b1].mean())
            dfpr.append(fo_ - fs_); dtpr.append(to_ - ts_)
            dppv.append(ppv_at_pi(to_, fo_, 0.05) - ppv_at_pi(ts_, fs_, 0.05))
        out["bootstrap_ci_pe_a5"].append({
            "suite": suite,
            "dfpr_mean": float(np.mean(dfpr)), "dfpr_ci95": [float(np.percentile(dfpr, 2.5)), float(np.percentile(dfpr, 97.5))],
            "dtpr_mean": float(np.mean(dtpr)), "dtpr_ci95": [float(np.percentile(dtpr, 2.5)), float(np.percentile(dtpr, 97.5))],
            "dppv5_mean": float(np.mean(dppv)), "dppv5_ci95": [float(np.percentile(dppv, 2.5)), float(np.percentile(dppv, 97.5))],
        })

    out_p = RES_DIR / "extra_audits_summary.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
