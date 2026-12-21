"""
Cross-Source Real Phone Screenshot Zero-Fake Calibration Audit (`eval_external_screenshots.py`):
Takes 100% external authentic phone screenshots supplied by the user in:
    D:\research\vfm-risk-forensics\data\external_phone_screenshots\
Extracts 5-crop frozen embeddings for PE-Core-bigG-14-448 (vision-only FP16 streaming) and PE-Core-L-14-336 (FP16),
builds the strictly w-orthogonal two-type prototype (OrthTwoTypeCal: Fold-A natural photos vs. external real phone
screenshots, ZERO fake labels, ZERO overlap with MLLMGenSet-Large), and evaluates out-of-domain generalization across:
  - ALL 1,000 MLLMGenSet-Large reals & 1,000 frontier 2026 MLLM fakes (Clean & Matched-768)
  - ALL 449 Hybrid PNG-ONLY reals / 345 Hybrid fakes
  - Texture (181R/349F) & Structure (217R/306F)
  - ALL 4 non-edited photographic counterfactuals (CF-Orig, CF-Rescale, CF-Repost, CF-WebP50).
"""

from __future__ import annotations
import json
import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("HF_HOME", r"D:\research\cache\hf")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
sys.path.insert(0, r"D:\research\vfm-risk-forensics\pydeps")
sys.path.insert(0, r"D:\research\vfm-risk-forensics\src")
sys.path.append(r"D:\source-event-study\venv\Lib\site-packages")

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

from degradations import five_native_crops, resize_short_side
from extract_features_fast import _l2_norm_np
from run_kill_tests import _load, eval_binary_at_tau as _eb, FEAT_DIR, RES_DIR
from run_full_benchmark import load_backbone_bundle, CF_SUITES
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
    del model; torch.cuda.empty_cache()
    return np.vstack(z_list).astype(np.float64)


@torch.no_grad()
def extract_pe_bigg(paths: list[Path], matched768: bool = False) -> np.ndarray:
    from extract_step2_pebigg import load_pebigg_vision_only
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
        f = torch.nn.functional.normalize(model(x).float(), dim=-1).cpu().numpy()
        z_list.append(_l2_norm_np(f.mean(axis=0, keepdims=True)))
    del model; torch.cuda.empty_cache()
    return np.vstack(z_list).astype(np.float64)


def main():
    img_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else EXT_DIR
    paths = collect_images(img_dir)
    if len(paths) < 5:
        print(f"[ERROR] Found only {len(paths)} images in {img_dir}. Need >= 5 real phone screenshots.")
        sys.exit(1)

    print(f"Found {len(paths)} external real phone screenshots in {img_dir}", flush=True)
    t0 = time.time()
    z_ext = {
        ("pe", "mllml_clean"): extract_pe_l(paths, matched768=False),
        ("pe", "mllml_matched768"): extract_pe_l(paths, matched768=True),
        ("pebigg", "mllml_clean"): extract_pe_bigg(paths, matched768=False),
        ("pebigg", "mllml_matched768"): extract_pe_bigg(paths, matched768=True),
    }
    np.savez(
        FEAT_DIR / "external_phone_screenshots.npz",
        filenames=np.array([p.name for p in paths]),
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

    out = {"n_external_screenshots": len(paths), "filenames": [p.name for p in paths], "results": {}}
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

        out["results"][bname] = {}
        for view_tag in ["mllml_clean", "mllml_matched768"]:
            z_ml = _load(prefix, view_tag)["z_5crop"].astype(np.float64)
            z_scr_native = z_ext[(prefix, "mllml_clean")]
            z_scr_view = z_ext[(prefix, view_tag)]
            print(f"\n=== 100% CROSS-SOURCE EXTERNAL PHONE SCREENSHOTS ({len(paths)} imgs): {bname} | {view_tag} ===")
            print(
                f"  {'Setting':36s} | {'All AUC':7s} {'All F/T':11s} {'All T@5':7s} | "
                f"{'HybPNG AUC':10s} {'HybPNG F/T':11s} {'Hyb T@5':7s} | {'Tex F/T':10s} {'Str F/T':10s} | {'CF-Max':6s}"
            )
            print("  " + "-" * 134)
            out["results"][bname][view_tag] = {}

            configs = [
                ("DiffCal-Grp (0 scr, baseline)", None),
                (f"+{len(paths)} Ext Phone Scr (native, w-Orth)", z_scr_native),
            ]
            if view_tag == "mllml_matched768":
                configs.append((f"+{len(paths)} Ext Phone Scr (768px, w-Orth)", z_scr_view))

            for cname, z_scr in configs:
                if z_scr is None:
                    score_fn = lambda z_in: cal.score_all(z_in)["diff_cal"]
                else:
                    ot = OrthTwoTypeCal(z_fa_clean, z_scr, cal.w)
                    res_fa = cal.score_all(z_fa_all)["diff_mean"] - ot.offset(z_fa_all)
                    mu0, sig0 = float(res_fa.mean()), float(max(np.std(res_fa), 1e-6))
                    score_fn = lambda z_in, _ot=ot, _m=mu0, _s=sig0: (cal.score_all(z_in)["diff_mean"] - _ot.offset(z_in) - _m) / _s

                tau = group_conformal_quantile(score_fn(mp["Z_cal"]), mp["cal_src_tags"], 0.05)
                s_ml = score_fn(z_ml)

                a_auc = float(roc_auc_score(y_all, s_ml))
                a_f, a_t = ft(y_all, s_ml, tau)
                a_t5 = tpr_at_exact_fpr(y_all, s_ml, 0.05)

                yh, sh = y_all[hyb_png_mask], s_ml[hyb_png_mask]
                h_auc = float(roc_auc_score(yh, sh))
                h_f, h_t = ft(yh, sh, tau)
                h_t5 = tpr_at_exact_fpr(yh, sh, 0.05)

                t_f, t_t = ft(y_all[tex_mask], s_ml[tex_mask], tau)
                s_f, s_t = ft(y_all[str_mask], s_ml[str_mask], tau)
                cf_max = max(float(np.mean(score_fn(cf_z[cf]) > tau)) for cf in CF_SUITES)

                print(
                    f"  {cname:36s} | {a_auc*100:6.1f}% {a_f*100:4.1f}/{a_t*100:4.1f}%  {a_t5*100:5.1f}%  | "
                    f"{h_auc*100:8.1f}%  {h_f*100:4.1f}/{h_t*100:4.1f}%  {h_t5*100:5.1f}%  | "
                    f"{t_f*100:4.1f}/{t_t*100:4.1f}% {s_f*100:4.1f}/{s_t*100:4.1f}% | {cf_max*100:5.1f}%"
                )
                out["results"][bname][view_tag][cname] = {
                    "all_auc": a_auc, "all_fpr": a_f, "all_tpr": a_t, "all_t5": a_t5,
                    "hyb_auc": h_auc, "hyb_fpr": h_f, "hyb_tpr": h_t, "hyb_t5": h_t5,
                    "tex_fpr": t_f, "tex_tpr": t_t, "str_fpr": s_f, "str_tpr": s_t, "cf_max": cf_max,
                }

    out_p = RES_DIR / "external_phone_screenshots_audit.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_p}")


if __name__ == "__main__":
    main()
