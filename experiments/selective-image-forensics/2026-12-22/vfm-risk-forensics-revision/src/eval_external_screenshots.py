r"""
100% Cross-Source External Real Phone Screenshot Zero-Fake Calibration Audit (`eval_external_screenshots.py`):
Takes 100% external authentic smartphone screenshots supplied by the user in:
    D:\research\vfm-risk-forensics\data\external_phone_screenshots\
Extracts 5-crop frozen embeddings for PE-Core-bigG-14-448 (vision-only FP16 streaming) and PE-Core-L-14-336 (FP16),
builds the strictly w-orthogonal two-type prototype (OrthTwoTypeCal: Fold-A natural photos vs. external real phone
screenshots, ZERO fake labels, ZERO overlap with MLLMGenSet-Large), and evaluates out-of-domain generalization across:
  1. Unseen external phone screenshots themselves (2-fold disjoint CV: baseline FPR vs. calibrated FPR)
  2. ALL 2,000 MLLMGenSet-Large images (Clean, Matched-768, and 6-step Chain) + Hybrid PNG-ONLY / Texture / Structure
  3. ALL 4 non-edited photographic counterfactuals (CF-Orig, CF-Rescale, CF-Repost, CF-WebP50)
  4. ALL 7 core binary suites (WildFake-Clean/Chain, AI-vs-Real, OpenFake-Core/Reddit, MLLMGenSet-Clean/Chain)
  5. Calibration count curve: n_scr in {10, 25} (10 random draws) and all N external screenshots.

Privacy guarantee: saves ONLY aggregate numerical metrics and anonymized counts/formats (no filenames or pixel data).
"""

from __future__ import annotations
import json
import os
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("HF_HOME", r"D:\research\cache\hf")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
sys.path.insert(0, r"D:\research\vfm-risk-forensics\pydeps")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
sys.path.append(r"D:\source-event-study\venv\Lib\site-packages")

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

from degradations import five_native_crops, resize_short_side
from extract_features_fast import _l2_norm_np
from run_kill_tests import _load, eval_binary_at_tau as _eb, FEAT_DIR, RES_DIR
from run_full_benchmark import load_backbone_bundle, BINARY_SUITES, CF_SUITES, SUITE_EXCLUDE
from eval_step1_continuous_cal import fit_loso_calibrators, load_source_views, group_conformal_quantile, tpr_at_exact_fpr
from eval_step2_pebigg_and_mllm import load_pebigg_bundle
from run_u1_pebigg_real_proto import OrthTwoTypeCal

EXT_DIR = Path(r"D:\research\vfm-risk-forensics\data\external_phone_screenshots")
EXT_DIR.mkdir(parents=True, exist_ok=True)


def ft(y, s, tau):
    d = _eb(y, s, tau)
    return float(d["fpr"]), float(d["tpr"])


def collect_images(img_dir: Path) -> list[Path]:
    exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    return sorted(p for p in img_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts)


@torch.no_grad()
def extract_pe_l(paths: list[Path], matched768: bool = False) -> np.ndarray:
    import open_clip
    model, _, _ = open_clip.create_model_and_transforms("hf-hub:timm/PE-Core-L-14-336")
    model = model.to("cuda", dtype=torch.float16).eval()
    mean_t = torch.tensor((0.5, 0.5, 0.5), device="cuda", dtype=torch.float16).view(1, 3, 1, 1)
    std_t = torch.tensor((0.5, 0.5, 0.5), device="cuda", dtype=torch.float16).view(1, 3, 1, 1)
    z_list = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        if matched768:
            im = resize_short_side(im, 768, resample=Image.Resampling.BICUBIC)
        crops = five_native_crops(im, 336)
        arr = np.stack([np.asarray(c, dtype=np.uint8) for c in crops], axis=0)
        x = torch.from_numpy(arr).to("cuda").permute(0, 3, 1, 2).to(torch.float16).div_(255.0)
        x.sub_(mean_t).div_(std_t)
        f = torch.nn.functional.normalize(model.encode_image(x).float(), dim=-1).cpu().numpy()
        z_list.append(_l2_norm_np(f.mean(axis=0, keepdims=True)))
    del model
    torch.cuda.empty_cache()
    return np.vstack(z_list).astype(np.float64)


@torch.no_grad()
def load_pebigg_vision_only():
    import gc
    import open_clip
    from safetensors import safe_open
    local_dir = Path(r"D:\research\cache\pe_core_bigg_448")
    with open(local_dir / "open_clip_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)["model_cfg"]
    with torch.device("meta"):
        full_meta = open_clip.model.CustomTextCLIP(
            embed_dim=cfg["embed_dim"],
            vision_cfg=cfg["vision_cfg"],
            text_cfg=cfg["text_cfg"],
        )
    visual = full_meta.visual
    del full_meta
    open_clip.model.convert_weights_to_fp16(visual)
    visual.to_empty(device="cuda")
    sd_target = dict(visual.named_parameters())
    sd_target.update(dict(visual.named_buffers()))
    loaded = 0
    with safe_open(str(local_dir / "open_clip_model.safetensors"), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            if not k.startswith("visual."):
                continue
            sub_k = k[len("visual."):]
            if sub_k in sd_target:
                tgt = sd_target[sub_k]
                t_cpu = sf.get_tensor(k)
                tgt.data.copy_(t_cpu.to(device="cuda", dtype=tgt.dtype))
                del t_cpu
                loaded += 1
    assert loaded == 621, f"Loaded {loaded} != expected 621"
    if hasattr(visual, "trunk") and hasattr(visual.trunk, "rope") and hasattr(visual.trunk.rope, "init_non_persistent_buffers"):
        visual.trunk.rope.init_non_persistent_buffers()
    visual.eval()
    gc.collect()
    torch.cuda.empty_cache()
    return visual


@torch.no_grad()
def extract_pe_bigg(paths: list[Path], matched768: bool = False, model=None) -> np.ndarray:
    own = model is None
    if own:
        model = load_pebigg_vision_only()
    mean_t = torch.tensor((0.5, 0.5, 0.5), device="cuda", dtype=torch.float16).view(1, 3, 1, 1)
    std_t = torch.tensor((0.5, 0.5, 0.5), device="cuda", dtype=torch.float16).view(1, 3, 1, 1)
    z_list = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        if matched768:
            im = resize_short_side(im, 768, resample=Image.Resampling.BICUBIC)
        crops = five_native_crops(im, 448)
        arr = np.stack([np.asarray(c, dtype=np.uint8) for c in crops], axis=0)
        x = torch.from_numpy(arr).to("cuda").permute(0, 3, 1, 2).to(torch.float16).div_(255.0)
        x.sub_(mean_t).div_(std_t)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            f = torch.nn.functional.normalize(model(x).float(), dim=-1).cpu().numpy()
        z_list.append(_l2_norm_np(f.mean(axis=0, keepdims=True)))
    if own:
        del model
        torch.cuda.empty_cache()
    return np.vstack(z_list).astype(np.float64)


def make_score_fn(cal, z_fa_clean, z_fa_all, z_scr):
    if z_scr is None:
        return lambda z_in: cal.score_all(z_in)["diff_cal"], None
    ot = OrthTwoTypeCal(z_fa_clean, z_scr, cal.w)
    res_fa = cal.score_all(z_fa_all)["diff_mean"] - ot.offset(z_fa_all)
    mu0, sig0 = float(res_fa.mean()), float(max(np.std(res_fa), 1e-6))
    fn = lambda z_in, _ot=ot, _m=mu0, _s=sig0: (cal.score_all(z_in)["diff_mean"] - _ot.offset(z_in) - _m) / _s
    return fn, ot


def main():
    img_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else EXT_DIR
    paths = collect_images(img_dir)
    if len(paths) < 5:
        print(f"[ERROR] Found only {len(paths)} images in {img_dir}. Need >= 5 real phone screenshots.")
        sys.exit(1)

    fmt_counts = Counter()
    for p in paths:
        with Image.open(p) as im:
            fmt_counts[str(im.format)] += 1

    print(f"Found {len(paths)} external real phone screenshots in {img_dir} (formats={dict(fmt_counts)})", flush=True)
    t0 = time.time()
    cache_p = FEAT_DIR / "external_phone_screenshots.npz"
    if cache_p.exists() and len(np.load(cache_p)["pe_clean"]) == len(paths):
        d = np.load(cache_p)
        z_ext = {
            ("pe", "mllml_clean"): d["pe_clean"].astype(np.float64),
            ("pe", "mllml_matched768"): d["pe_768"].astype(np.float64),
            ("pebigg", "mllml_clean"): d["pebigg_clean"].astype(np.float64),
            ("pebigg", "mllml_matched768"): d["pebigg_768"].astype(np.float64),
        }
        print(f"[CACHE] Loaded {cache_p}", flush=True)
    else:
        pe_c = extract_pe_l(paths, matched768=False)
        pe_7 = extract_pe_l(paths, matched768=True)
        bg_model = load_pebigg_vision_only()
        bg_c = extract_pe_bigg(paths, matched768=False, model=bg_model)
        bg_7 = extract_pe_bigg(paths, matched768=True, model=bg_model)
        del bg_model
        torch.cuda.empty_cache()
        z_ext = {
            ("pe", "mllml_clean"): pe_c,
            ("pe", "mllml_matched768"): pe_7,
            ("pebigg", "mllml_clean"): bg_c,
            ("pebigg", "mllml_matched768"): bg_7,
        }
        np.savez(
            cache_p,
            n_images=np.array([len(paths)]),
            pe_clean=z_ext[("pe", "mllml_clean")].astype(np.float16),
            pe_768=z_ext[("pe", "mllml_matched768")].astype(np.float16),
            pebigg_clean=z_ext[("pebigg", "mllml_clean")].astype(np.float16),
            pebigg_768=z_ext[("pebigg", "mllml_matched768")].astype(np.float16),
        )
        print(f"Extracted 5-crop embeddings for {len(paths)} phone screenshots in {time.time()-t0:.1f}s.", flush=True)

    meta = dict(np.load(FEAT_DIR / "mllml_meta.npz", allow_pickle=True))
    y_all = meta["label"].astype(np.int64)
    src_all = meta["source"]
    cod_all = meta["codec"]
    hyb_png_mask = ((y_all == 0) & (cod_all == "PNG") & (src_all == "Real/Hybrid Images")) | (
        (y_all == 1) & np.array([str(s).endswith("Hybrid Images") for s in src_all])
    )
    tex_mask = np.array([str(s).endswith("Texture Images") for s in src_all])
    str_mask = np.array([str(s).endswith("Structure Images") for s in src_all])

    out = {
        "n_external_screenshots": len(paths),
        "formats": dict(fmt_counts),
        "results": {},
        "self_cv_phone_fpr": {},
        "core7_impact": {},
        "subsample_curve": {},
    }

    for bname, prefix in [("PE-Core-bigG-14-448", "pebigg"), ("PE-Core-L-14-336", "pe")]:
        if prefix == "pebigg":
            _, loso = load_pebigg_bundle()
        else:
            _, see_ref, _, _, _ = load_backbone_bundle("pe", mode="say")
            loso = fit_loso_calibrators("pe", see_ref)
        mp = loso[None]
        cal = mp["calibrator"]
        sv = load_source_views(prefix, with_ids=True)
        z_fa_clean = np.vstack([sv[k]["clean"][: len(sv[k]["clean"]) // 2] for k in sv]).astype(np.float64)
        z_fa_all = np.vstack([sv[k][vn][: len(sv[k]["clean"]) // 2] for k in sv for vn in ["clean", "proc", "comp1", "comp2"]]).astype(np.float64)
        cf_z = {cf: _load(prefix, cf)["z_5crop"] for cf in CF_SUITES}

        # 1. Self held-out 2-fold CV on the external phone screenshots themselves
        z_sn = z_ext[(prefix, "mllml_clean")]
        fn_base, _ = make_score_fn(cal, z_fa_clean, z_fa_all, None)
        tau_base = group_conformal_quantile(fn_base(mp["Z_cal"]), mp["cal_src_tags"], 0.05)
        fpr_phone_base = float(np.mean(fn_base(z_sn) > tau_base))

        rng = np.random.default_rng(2026)
        perm = rng.permutation(len(paths))
        h = len(paths) // 2
        f_cv = []
        for tr, te in [(perm[:h], perm[h:]), (perm[h:], perm[:h])]:
            fn_cv, _ = make_score_fn(cal, z_fa_clean, z_fa_all, z_sn[tr])
            tau_cv = group_conformal_quantile(fn_cv(mp["Z_cal"]), mp["cal_src_tags"], 0.05)
            f_cv.append(float(np.mean(fn_cv(z_sn[te]) > tau_cv)))
        out["self_cv_phone_fpr"][bname] = {
            "baseline_fpr_on_48_phones": fpr_phone_base,
            "heldout_2fold_cv_fpr_on_phones": float(np.mean(f_cv)),
            "fold_fprs": f_cv,
        }
        print(f"\n>>> [SELF PHONE SCREENSHOTS ({len(paths)} imgs)] {bname}: Base FPR={fpr_phone_base*100:.1f}% -> 2-Fold Held-Out Phone FPR={np.mean(f_cv)*100:.1f}%", flush=True)

        # 2. Cross-source evaluation on MLLMGenSet-Large (Clean, Matched-768, Chain)
        out["results"][bname] = {}
        for view_tag in ["mllml_clean", "mllml_matched768", "mllml_chain"]:
            z_ml = _load(prefix, view_tag)["z_5crop"].astype(np.float64)
            z_scr_native = z_ext[(prefix, "mllml_clean")]
            z_scr_768 = z_ext[(prefix, "mllml_matched768")]
            print(f"\n=== 100% CROSS-SOURCE EXTERNAL PHONE SCREENSHOTS ({len(paths)} imgs): {bname} | {view_tag} ===")
            print(
                f"  {'Setting':38s} | {'All AUC':7s} {'All F/T':11s} {'All T@5':7s} | "
                f"{'HybPNG AUC':10s} {'HybPNG F/T':11s} {'Hyb T@5':7s} | {'Tex F/T':10s} {'Str F/T':10s} | {'CF-Max':6s} | {'Off':6s}"
            )
            print("  " + "-" * 144)
            out["results"][bname][view_tag] = {}

            configs = [
                ("DiffCal-Grp (0 scr, baseline)", None),
                (f"+{len(paths)} Ext Phone Scr (native, w-Orth)", z_scr_native),
            ]
            if view_tag == "mllml_matched768":
                configs.append((f"+{len(paths)} Ext Phone Scr (768px, w-Orth)", z_scr_768))

            for cname, z_scr in configs:
                score_fn, ot = make_score_fn(cal, z_fa_clean, z_fa_all, z_scr)
                tau = group_conformal_quantile(score_fn(mp["Z_cal"]), mp["cal_src_tags"], 0.05)
                s_ml = score_fn(z_ml)
                delta_w = float(ot.offsets[1]) if ot is not None else 0.0

                a_auc = float(roc_auc_score(y_all, s_ml))
                a_f, a_t = ft(y_all, s_ml, tau)
                a_t5 = tpr_at_exact_fpr(y_all, s_ml, 0.05)

                yh, sh = y_all[hyb_png_mask], s_ml[hyb_png_mask]
                h_auc = float(roc_auc_score(yh, sh))
                h_f, h_t = ft(yh, sh, tau)
                h_t5 = tpr_at_exact_fpr(yh, sh, 0.05)

                t_f, t_t = ft(y_all[tex_mask], s_ml[tex_mask], tau)
                s_f, s_t = ft(y_all[str_mask], s_ml[str_mask], tau)
                cf_fprs = {cf: float(np.mean(score_fn(cf_z[cf]) > tau)) for cf in CF_SUITES}
                cf_max = max(cf_fprs.values())

                print(
                    f"  {cname:38s} | {a_auc*100:6.1f}% {a_f*100:4.1f}/{a_t*100:4.1f}%  {a_t5*100:5.1f}%  | "
                    f"{h_auc*100:8.1f}%  {h_f*100:4.1f}/{h_t*100:4.1f}%  {h_t5*100:5.1f}%  | "
                    f"{t_f*100:4.1f}/{t_t*100:4.1f}% {s_f*100:4.1f}/{s_t*100:4.1f}% | {cf_max*100:5.1f}% | {delta_w:+.4f}"
                )
                out["results"][bname][view_tag][cname] = {
                    "all_auc": a_auc, "all_fpr": a_f, "all_tpr": a_t, "all_t5": a_t5,
                    "hyb_auc": h_auc, "hyb_fpr": h_f, "hyb_tpr": h_t, "hyb_t5": h_t5,
                    "tex_fpr": t_f, "tex_tpr": t_t, "str_fpr": s_f, "str_tpr": s_t,
                    "cf_max": cf_max, "cf_fprs": cf_fprs, "delta_w": delta_w,
                }

        # 3. Subsample sensitivity curve (n_scr in 10, 25 across 10 draws) on Matched-768 and Clean
        out["subsample_curve"][bname] = {}
        for view_tag in ["mllml_clean", "mllml_matched768"]:
            z_ml = _load(prefix, view_tag)["z_5crop"].astype(np.float64)
            z_sn = z_ext[(prefix, "mllml_clean")]
            out["subsample_curve"][bname][view_tag] = {}
            for k_n in [10, 25]:
                a_aucs, a_t5s, h_fprs, h_t5s = [], [], [], []
                for sd in range(10):
                    idx_s = np.random.default_rng(1000 + sd).choice(len(paths), size=k_n, replace=False)
                    fn_s, _ = make_score_fn(cal, z_fa_clean, z_fa_all, z_sn[idx_s])
                    tau_s = group_conformal_quantile(fn_s(mp["Z_cal"]), mp["cal_src_tags"], 0.05)
                    sm = fn_s(z_ml)
                    a_aucs.append(float(roc_auc_score(y_all, sm)))
                    a_t5s.append(tpr_at_exact_fpr(y_all, sm, 0.05))
                    hf, _ = ft(y_all[hyb_png_mask], sm[hyb_png_mask], tau_s)
                    h_fprs.append(hf)
                    h_t5s.append(tpr_at_exact_fpr(y_all[hyb_png_mask], sm[hyb_png_mask], 0.05))
                out["subsample_curve"][bname][view_tag][f"n={k_n}"] = {
                    "all_auc_mean": float(np.mean(a_aucs)), "all_auc_std": float(np.std(a_aucs)),
                    "all_t5_mean": float(np.mean(a_t5s)), "all_t5_std": float(np.std(a_t5s)),
                    "hyb_fpr_mean": float(np.mean(h_fprs)), "hyb_fpr_std": float(np.std(h_fprs)),
                    "hyb_t5_mean": float(np.mean(h_t5s)), "hyb_t5_std": float(np.std(h_t5s)),
                }
                print(
                    f"  [Subsample {bname} | {view_tag:16s} | n={k_n:2d} (10 draws)] "
                    f"All AUC={np.mean(a_aucs)*100:.1f}±{np.std(a_aucs)*100:.1f}% | "
                    f"All T@5={np.mean(a_t5s)*100:.1f}±{np.std(a_t5s)*100:.1f}% | "
                    f"HybPNG FPR={np.mean(h_fprs)*100:.1f}±{np.std(h_fprs)*100:.1f}% | "
                    f"Hyb T@5={np.mean(h_t5s)*100:.1f}±{np.std(h_t5s)*100:.1f}%",
                    flush=True,
                )

        # 4. Impact check on ALL 7 Core Photography Benchmarks (strict LOSO)
        print(f"\n  [Zero-Degradation Check on 7 Core Suites: {bname} (+{len(paths)} Ext Phone Scr, strict LOSO)]")
        out["core7_impact"][bname] = {}
        z_sn = z_ext[(prefix, "mllml_clean")]
        for sname in BINARY_SUITES:
            excl = SUITE_EXCLUDE[sname]
            mp_s = loso[excl]
            cal_s = mp_s["calibrator"]
            ks = [k for k in sv if k != excl]
            z_fc = np.vstack([sv[k]["clean"][: len(sv[k]["clean"]) // 2] for k in ks]).astype(np.float64)
            z_fa = np.vstack([sv[k][vn][: len(sv[k]["clean"]) // 2] for k in ks for vn in ["clean", "proc", "comp1", "comp2"]]).astype(np.float64)
            d_s = _load(prefix, sname)
            y_s, z_s = d_s["label"].astype(np.int64), d_s["z_5crop"].astype(np.float64)
            if sname == "ai_vs_real":
                y_s = 1 - y_s

            fn0, _ = make_score_fn(cal_s, z_fc, z_fa, None)
            tau0 = group_conformal_quantile(fn0(mp_s["Z_cal"]), mp_s["cal_src_tags"], 0.05)
            s0 = fn0(z_s)
            f0, t0_s = ft(y_s, s0, tau0)

            fn1, _ = make_score_fn(cal_s, z_fc, z_fa, z_sn)
            tau1 = group_conformal_quantile(fn1(mp_s["Z_cal"]), mp_s["cal_src_tags"], 0.05)
            s1 = fn1(z_s)
            f1, t1_s = ft(y_s, s1, tau1)
            print(
                f"    {sname:20s} | Base: AUC={roc_auc_score(y_s, s0)*100:5.1f}% F/T={f0*100:4.1f}/{t0_s*100:5.1f}% "
                f"| +ExtScr: AUC={roc_auc_score(y_s, s1)*100:5.1f}% F/T={f1*100:4.1f}/{t1_s*100:5.1f}% (dTPR={(t1_s-t0_s)*100:+.1f}pp)"
            )
            out["core7_impact"][bname][sname] = {
                "base_auc": float(roc_auc_score(y_s, s0)), "base_fpr": f0, "base_tpr": t0_s,
                "ext_auc": float(roc_auc_score(y_s, s1)), "ext_fpr": f1, "ext_tpr": t1_s,
            }

    out_p = RES_DIR / "external_phone_screenshots_audit.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved anonymized audit JSON: {out_p}", flush=True)


if __name__ == "__main__":
    main()
