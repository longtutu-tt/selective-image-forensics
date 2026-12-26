"""
Cross-Family Zero-Shot VLM Validation on OpenAI CLIP ViT-L/14 (224px)
(`antigravity/experiments/selective-image-forensics/2026-12-25/iccv2027-gpt-audit-fixes`)

Directly addresses reviewer concern [C005] ("PosTailCal only turns ON for Meta PE family")
by evaluating our exact zero-fake framework (`PosTailCalibrator` with strictly held-out 75/25
GDA temperature CV + leave-comp2-out Fold-A drift gate + `PatchLSE` / `2ViewLSE` + Group-CP)
on a completely independent non-PE VLM family: OpenAI CLIP ViT-L/14 (224px).

Strictly photo-disjoint 3-source Fold-A/B authentic splits (`coco`, `laion5b`, `aivr20k_real`)
with exact LOSO source exclusion (0 synthetic images, 0 test peeking).
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

warnings.filterwarnings("ignore")

VFM_ROOT = Path(r"D:\research\vfm-risk-forensics")
EXP_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent

for p in [
    VFM_ROOT / "pydeps",
    VFM_ROOT / "src",
    EXP_ROOT / "full-benchmark-and-2026-baselines",
    EXP_ROOT / "iccv2027-paper" / "code",
]:
    sys.path.insert(0, str(p))
sys.path.append(r"D:\source-event-study\venv\Lib\site-packages")

import numpy as np
import open_clip
import pyarrow.parquet as pq
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve

from degradations import (
    FORMAT_CONDITIONS,
    REF_CONDITION_NAME,
    apply_compound_chain,
    apply_format_condition,
    apply_non_edited_rescale,
    apply_random_compound_propagation,
    apply_triple_repost,
    five_native_crops,
    reencode,
)
from run_kill_tests import SeeCalibrator
from saysee_prompts import build_say_direction
from zero_fake_plugin import (
    PosTailCalibrator,
    exact_subset_avg_conformal,
    l2_normalize,
    patch_lse,
    std_group_conformal_quantile,
    two_view_lse,
)

CLIP_CKPT = Path(r"E:\ai科研帮\.botharness\fm-r2ba-reuse\weights\ViT-L-14.pt")
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
CROP_SZ = 224


def pauc_1_5(y: np.ndarray, s: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y, s)
    grid = np.linspace(0.01, 0.05, 401)
    return float(np.trapezoid(np.interp(grid, fpr, tpr), grid) / 0.04)


def load_parquet_cols(name: str):
    t = pq.read_table(VFM_ROOT / "data" / f"{name}.parquet")
    cols = t.column_names
    col_img = "raw_bytes" if "raw_bytes" in cols else "image"
    raws = [b["bytes"] if isinstance(b, dict) else b for b in t[col_img].to_pylist()]
    sids = [str(x) for x in t["sample_id"].to_pylist()] if "sample_id" in cols else [f"{name}_{i}" for i in range(len(raws))]
    srcs = [str(x) for x in t["source"].to_pylist()] if "source" in cols else [name] * len(raws)
    ys = np.array([int(x) for x in t["label"].to_pylist()], dtype=np.int64) if "label" in cols else np.zeros(len(raws), dtype=np.int64)
    return raws, sids, srcs, ys


@torch.inference_mode()
def encode_pil_5crops(visual, imgs: list[Image.Image], batch_imgs: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (z_5crop [N, D], z_center [N, D], z_all5 [N, 5, D]), all L2-normalized float64."""
    mean_t = torch.tensor(CLIP_MEAN, device="cuda", dtype=torch.bfloat16).view(1, 3, 1, 1)
    std_t = torch.tensor(CLIP_STD, device="cuda", dtype=torch.bfloat16).view(1, 3, 1, 1)
    z5_out, zc_out, zall_out = [], [], []
    for start in range(0, len(imgs), batch_imgs):
        chunk = imgs[start : start + batch_imgs]
        arrs = [np.stack([np.asarray(c, dtype=np.uint8) for c in five_native_crops(im, CROP_SZ)], axis=0) for im in chunk]
        arr = np.concatenate(arrs, axis=0)
        x = torch.from_numpy(arr).to("cuda", non_blocking=True).permute(0, 3, 1, 2).to(torch.bfloat16).div_(255.0)
        x.sub_(mean_t).div_(std_t)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            f = visual(x).float()
        f = torch.nn.functional.normalize(f, dim=-1).cpu().numpy().reshape(len(chunk), 5, -1)
        del x
        zall_out.append(f.astype(np.float32))
        zc_out.append(f[:, 0, :].astype(np.float32))
        zm = f.mean(axis=1)
        zm /= np.clip(np.linalg.norm(zm, axis=-1, keepdims=True), 1e-12, None)
        z5_out.append(zm.astype(np.float32))
    return (
        np.concatenate(z5_out, axis=0).astype(np.float64),
        np.concatenate(zc_out, axis=0).astype(np.float64),
        np.concatenate(zall_out, axis=0).astype(np.float64),
    )


def main():
    t0 = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    print("=== [1/5] Loading OpenAI CLIP ViT-L/14 (native open_clip AMP FP16) & Say direction ===", flush=True)
    with CLIP_CKPT.open("rb") as f:
        jit_m = torch.jit.load(f, map_location="cpu").eval()
    sd_jit = jit_m.state_dict()
    del jit_m
    model = open_clip.create_model("ViT-L-14", pretrained=None, precision="amp")
    missing, _ = model.load_state_dict(sd_jit, strict=False)
    assert len(missing) == 0, f"Missing keys: {missing}"
    model = model.cuda().eval()
    tokenizer = open_clip.get_tokenizer("ViT-L-14")

    @torch.inference_mode()
    def enc_txt(texts: list[str]) -> np.ndarray:
        outs = []
        for i in range(0, len(texts), 128):
            tok = tokenizer(texts[i : i + 128]).to("cuda")
            with torch.amp.autocast("cuda", dtype=torch.float16):
                z = model.encode_text(tok)
            z = torch.nn.functional.normalize(z.float(), dim=-1).cpu().numpy()
            outs.append(z)
        return np.concatenate(outs, axis=0)

    say_dirs = build_say_direction(enc_txt)
    w_say = say_dirs["w_say"].astype(np.float64)
    w_say /= np.linalg.norm(w_say)
    # Keep ONLY visual tower in BF16 weights + FP32 LayerNorm (~610 MB VRAM -> zero WDDM paging!)
    visual = model.visual.to(device="cuda", dtype=torch.bfloat16).eval()
    for mod in visual.modules():
        if isinstance(mod, torch.nn.LayerNorm):
            mod.float()
    del model
    torch.cuda.empty_cache()
    print(f"  Loaded OpenAI CLIP ViT-L/14 visual-only BF16 ({torch.cuda.memory_allocated()/1e6:.0f} MB VRAM, dim={len(w_say)}) in {time.perf_counter()-t0:.1f}s", flush=True)

    ex_pool = ThreadPoolExecutor(max_workers=8)
    n_cond = len(FORMAT_CONDITIONS)
    ref_idx = [c[0] for c in FORMAT_CONDITIONS].index(REF_CONDITION_NAME)

    cache_dir = Path(r"D:\research\cache\antigravity_scratch_20261225\clip_vitl14_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    print("=== [2/5] Extracting 50x35 COCO Format Prototype Grid ===", flush=True)
    proto_cache = cache_dir / "clip_vitl14_proto50x35.npy"
    if proto_cache.exists():
        z_grid = np.load(proto_cache).astype(np.float64)
        print(f"  Loaded cached proto grid {z_grid.shape}", flush=True)
    else:
        proto_raws, _, _, _ = load_parquet_cols("real_proto")
        n_proto = 50
        proto_pils = [Image.open(io.BytesIO(r)).convert("RGB") for r in proto_raws[:n_proto]]
        z_grid = np.zeros((n_proto, n_cond, len(w_say)), dtype=np.float64)
        for ci, (cname, sz, codec, q) in enumerate(FORMAT_CONDITIONS):
            proc_imgs = list(ex_pool.map(lambda im: apply_format_condition(im, sz, codec, q), proto_pils))
            z5, _, _ = encode_pil_5crops(visual, proc_imgs, batch_imgs=4)
            z_grid[:, ci, :] = z5
            if (ci + 1) % 7 == 0 or ci == 0:
                print(f"    proto cond {ci+1}/{n_cond} ({cname}) done at {time.perf_counter()-t0:.1f}s", flush=True)
        np.save(proto_cache, z_grid.astype(np.float32))

    print("=== [3/5] Extracting Strictly Photo-Disjoint 3-Source Fold-A & Fold-B Splits ===", flush=True)
    coco_raws, coco_sids, _, _ = load_parquet_cols("cal_real")
    ext_raws, ext_sids, ext_srcs, _ = load_parquet_cols("cal_extra_reals")
    rng = np.random.default_rng(20261226)

    # 300 COCO (150 FA + 150 FB), 250 laion5b (125 FA + 125 FB), 250 aivr20k_real (125 FA + 125 FB)
    sel_pils, sel_sids, sel_tags, is_fa = [], [], [], []
    coco_perm = rng.permutation(len(coco_raws))[:300]
    for j, i in enumerate(coco_perm):
        sel_pils.append(Image.open(io.BytesIO(coco_raws[i])).convert("RGB"))
        sel_sids.append(f"coco::{coco_sids[i]}")
        sel_tags.append("coco")
        is_fa.append(j < 150)

    ext_src_arr = np.array(ext_srcs)
    for sk in ["laion5b", "aivr20k_real"]:
        idxs = rng.permutation(np.where(ext_src_arr == sk)[0])[:250]
        for j, i in enumerate(idxs):
            sel_pils.append(Image.open(io.BytesIO(ext_raws[i])).convert("RGB"))
            sel_sids.append(f"{sk}::{ext_sids[i]}")
            sel_tags.append(sk)
            is_fa.append(j < 125)

    fa_idx = [i for i, f in enumerate(is_fa) if f]
    fb_idx = [i for i, f in enumerate(is_fa) if not f]
    assert len(set(sel_sids[i] for i in fa_idx) & set(sel_sids[i] for i in fb_idx)) == 0, "Photo leakage!"

    fa_pils = [sel_pils[i] for i in fa_idx]
    fa_pids = np.array([sel_sids[i] for i in fa_idx])
    fa_tags = np.array([sel_tags[i] for i in fa_idx])
    fa_pr = list(ex_pool.map(
        lambda args: apply_format_condition(args[0], *FORMAT_CONDITIONS[args[1]][1:]),
        [(im, int(np.random.default_rng(1000 + j).integers(0, n_cond))) for j, im in enumerate(fa_pils)],
    ))
    fa_c1 = list(ex_pool.map(lambda args: apply_random_compound_propagation(args[1], 11000 + args[0]), list(enumerate(fa_pils))))
    fa_c2 = list(ex_pool.map(lambda args: apply_random_compound_propagation(args[1], 21000 + args[0]), list(enumerate(fa_pils))))
    z_fa_cl, _, _ = encode_pil_5crops(visual, fa_pils, batch_imgs=4)
    z_fa_pr, _, _ = encode_pil_5crops(visual, fa_pr, batch_imgs=4)
    z_fa_c1, _, _ = encode_pil_5crops(visual, fa_c1, batch_imgs=4)
    z_fa_c2, _, _ = encode_pil_5crops(visual, fa_c2, batch_imgs=4)

    # Fold-B: strictly 1 randomly assigned view per unique photo
    fb_pils = [sel_pils[i] for i in fb_idx]
    fb_tags = np.array([sel_tags[i] for i in fb_idx])
    fb_views_imgs = []
    for j, im in enumerate(fb_pils):
        vtype = j % 4
        if vtype == 0:
            fb_views_imgs.append(im)
        elif vtype == 1:
            ci = int(np.random.default_rng(50000 + j).integers(0, n_cond))
            fb_views_imgs.append(apply_format_condition(im, *FORMAT_CONDITIONS[ci][1:]))
        elif vtype == 2:
            fb_views_imgs.append(apply_random_compound_propagation(im, 60000 + j))
        else:
            fb_views_imgs.append(apply_random_compound_propagation(im, 70000 + j))
    z_fb, zc_fb, z5_fb = encode_pil_5crops(visual, fb_views_imgs, batch_imgs=4)
    print(f"  Fold-A ({len(fa_idx)} x 4 views) & Fold-B ({len(fb_idx)} x 1 view) ready in {time.perf_counter()-t0:.1f}s", flush=True)

    # Fit exact LOSO PosTailCalibrator for all 3 folds (excl in [None, laion5b, aivr20k_real])
    pt_loso = {}
    for ex in [None, "laion5b", "aivr20k_real"]:
        m_fa = np.ones(len(fa_tags), dtype=bool) if ex is None else (fa_tags != ex)
        cal_ex = PosTailCalibrator(q_clean=0.75, alpha=0.05).fit_from_paired_authentic(
            z_grid=z_grid,
            ref_idx=ref_idx,
            w_dir=w_say,
            z_fa_clean=z_fa_cl[m_fa],
            z_fa_views=[z_fa_pr[m_fa], z_fa_c1[m_fa], z_fa_c2[m_fa]],
            photo_ids=fa_pids[m_fa],
            source_tags=fa_tags[m_fa],
            comp2_view_idx=-1,
        )
        pt_loso[ex] = cal_ex
        print(
            f"  [FOLD-A GATE | excl={str(ex):12s}] Val-R2={cal_ex.val_r2:.3f}, "
            f"FA_c2_FPR(-c2)={cal_ex.fa_comp2_fpr*100:.2f}%, Gate={'ON' if cal_ex.gate_active else 'OFF'}",
            flush=True,
        )

    see_cal = SeeCalibrator(z_grid.astype(np.float64), [c[0] for c in FORMAT_CONDITIONS], w_say)

    print("=== [4/5] Extracting 4 Counterfactuals + 6 Public Suites + WeChat 199 + Xiaohongshu 200 ===", flush=True)
    cf_raws, _, _, _ = load_parquet_cols("cf_reals")
    cf_pils = [Image.open(io.BytesIO(r)).convert("RGB") for r in cf_raws]
    cf_data = {
        "cf_orig": encode_pil_5crops(visual, cf_pils, batch_imgs=4),
        "cf_rescale": encode_pil_5crops(visual, list(ex_pool.map(apply_non_edited_rescale, cf_pils)), batch_imgs=4),
        "cf_triple": encode_pil_5crops(visual, list(ex_pool.map(apply_triple_repost, cf_pils)), batch_imgs=4),
        "cf_webp50": encode_pil_5crops(visual, list(ex_pool.map(lambda im: reencode(im, "webp", 50), cf_pils)), batch_imgs=4),
    }
    print(f"    encoded 4 counterfactuals (1,600 imgs) at {time.perf_counter()-t0:.1f}s", flush=True)

    suite_specs = [
        ("wildfake_clean", "wildfake", False, "laion5b"),
        ("wildfake_chain", "wildfake", True, "laion5b"),
        ("ai_vs_real", "ai_vs_real", False, "aivr20k_real"),
        ("openfake_core", "openfake_core", False, None),
        ("mllmgenset_clean", "mllmgenset", False, None),
        ("mllmgenset_chain", "mllmgenset", True, None),
    ]
    test_suites = {}
    suite_excl = {}
    for sname, pq_name, chain, ex in suite_specs:
        raws, _, _, ys = load_parquet_cols(pq_name)
        pils = [Image.open(io.BytesIO(r)).convert("RGB") for r in raws]
        if chain:
            pils = list(ex_pool.map(lambda args: apply_compound_chain(args[1], 90000 + args[0]), list(enumerate(pils))))
        test_suites[sname] = (*encode_pil_5crops(visual, pils, batch_imgs=4), ys)
        suite_excl[sname] = ex
        print(f"    encoded {sname:18s} ({len(ys):4d} imgs) at {time.perf_counter()-t0:.1f}s", flush=True)

    wx_man = json.loads((VFM_ROOT / "data/real_wechat_200/matched_manifest.json").read_text(encoding="utf-8"))
    wx_imgs = [Image.open(VFM_ROOT / "data/real_wechat_200/images" / r["wx_saved_filename"]).convert("RGB") for r in wx_man]
    wx_y = np.array([int(r["label"]) for r in wx_man], dtype=np.int64)
    test_suites["real_wechat_199"] = (*encode_pil_5crops(visual, wx_imgs, batch_imgs=4), wx_y)
    suite_excl["real_wechat_199"] = None

    xhs_man = json.loads((EXP_ROOT / "real-xiaohongshu-platform/xhs_matched_manifest.json").read_text(encoding="utf-8"))
    xhs_dir = Path(r"D:\research\vfm-risk-forensics\export_real_platform_200\xiaohongshu")
    sha_to_path = {hashlib.sha256(p.read_bytes()).hexdigest(): p for p in xhs_dir.iterdir() if p.is_file()}
    xhs_imgs = [Image.open(sha_to_path[r["xhs_sha256"]]).convert("RGB") for r in xhs_man]
    xhs_y = np.array([int(r["label"]) for r in xhs_man], dtype=np.int64)
    test_suites["real_xiaohongshu_200"] = (*encode_pil_5crops(visual, xhs_imgs, batch_imgs=4), xhs_y)
    suite_excl["real_xiaohongshu_200"] = None

    del visual
    torch.cuda.empty_cache()
    ex_pool.shutdown(wait=False)

    print("=== [5/5] Evaluating All Methods on OpenAI CLIP ViT-L/14 ===", flush=True)
    def score_method(mname: str, ex: str | None, z5: np.ndarray, zc: np.ndarray, zall: np.ndarray) -> np.ndarray:
        pt_cal = pt_loso[ex]
        raw = l2_normalize(z5) @ w_say
        if mname == "Raw + Grp-CP":
            return raw
        if mname == "SaySee + Grp-CP":
            return see_cal.score_all(l2_normalize(z5))["see"]
        if mname == "DiffCal + Grp-CP":
            return raw - pt_cal.estimate_drift(z5)
        if mname == "PosTail_q75 + Grp-CP":
            return pt_cal.score(z5, s_base=raw, respect_gate=True)
        if mname == "PosTail_q75 + 2ViewLSE":
            s2v = two_view_lse(raw, l2_normalize(zc) @ w_say, beta=50.0)
            return pt_cal.score(z5, s_base=s2v, respect_gate=True)
        if mname == "PosTail_q75 + 5c-PatchLSE":
            cs = np.einsum("ncd,d->nc", l2_normalize(zall), w_say)
            s5c = patch_lse(cs, beta=50.0)
            return pt_cal.score(z5, s_base=s5c, respect_gate=True)
        raise ValueError(mname)

    methods = [
        "Raw + Grp-CP",
        "SaySee + Grp-CP",
        "DiffCal + Grp-CP",
        "PosTail_q75 + Grp-CP",
        "PosTail_q75 + 2ViewLSE",
        "PosTail_q75 + 5c-PatchLSE",
    ]
    gate_str = ", ".join(
        f"{ex or 'full'}: R2={pt_loso[ex].val_r2:.3f}/c2={pt_loso[ex].fa_comp2_fpr*100:.2f}%({'ON' if pt_loso[ex].gate_active else 'OFF'})"
        for ex in [None, "laion5b", "aivr20k_real"]
    )
    lines = [
        "=" * 126,
        "CROSS-FAMILY ZERO-SHOT VLM VALIDATION: OPENAI CLIP ViT-L/14 (224px, Non-PE Architecture, 3-Source LOSO Fold-A/B)",
        f"Leave-comp2-Out Fold-A Gate (3/3 LOSO): {gate_str}",
        "=" * 126,
        f"  {'Method':27s} | {'CF-W50':6s} | {'CF-Max':6s} | {'6-Pub AUC':9s} | {'6-Pub pA':8s} | {'6-Pub F/T':11s} | {'6-Ex40':6s} | {'Wx Ex40':7s} | {'XHS Ex40':8s}",
    ]
    summary = {
        "backbone": "OpenAI CLIP ViT-L/14 (224px, zero-shot Say direction)",
        "loso_gates": {
            str(ex): {
                "val_r2": round(pt_loso[ex].val_r2, 4),
                "fa_comp2_fpr_leave_c2_out": round(pt_loso[ex].fa_comp2_fpr, 4),
                "gate_active": bool(pt_loso[ex].gate_active),
            }
            for ex in [None, "laion5b", "aivr20k_real"]
        },
        "methods": {},
    }
    pub_keys = [s[0] for s in suite_specs]
    for mn in methods:
        taus = {}
        for ex in [None, "laion5b", "aivr20k_real"]:
            m_fb = np.ones(len(fb_tags), dtype=bool) if ex is None else (fb_tags != ex)
            s_fb = score_method(mn, ex, z_fb[m_fb], zc_fb[m_fb], z5_fb[m_fb])
            taus[ex] = std_group_conformal_quantile(s_fb, fb_tags[m_fb], 0.05)

        cf_fprs = {ck: float(np.mean(score_method(mn, "laion5b", *cf_data[ck]) > taus["laion5b"])) for ck in cf_data}
        aucs, paucs, fprs, tprs, ex40s = [], [], [], [], []
        per_suite = {}
        for sk in pub_keys + ["real_wechat_199", "real_xiaohongshu_200"]:
            ex = suite_excl[sk]
            z5, zc, zall, y = test_suites[sk]
            sc = score_method(mn, ex, z5, zc, zall)
            auc = float(roc_auc_score(y, sc))
            pa = pauc_1_5(y, sc)
            fv = float(np.mean(sc[y == 0] > taus[ex]))
            tv = float(np.mean(sc[y == 1] > taus[ex]))
            _, et = exact_subset_avg_conformal(sc[y == 0], sc[y == 1], 40, 0.05)
            per_suite[sk] = {"auc": round(auc, 4), "pauc": round(pa, 4), "fpr": round(fv, 4), "tpr": round(tv, 4), "ex40": round(et, 4)}
            if sk in pub_keys:
                aucs.append(auc); paucs.append(pa); fprs.append(fv); tprs.append(tv); ex40s.append(et)
        rec = {
            "cf_webp50": round(cf_fprs["cf_webp50"], 4),
            "cf_max": round(max(cf_fprs.values()), 4),
            "cf_all": {k: round(v, 4) for k, v in cf_fprs.items()},
            "pub6_auc": round(float(np.mean(aucs)), 4),
            "pub6_pauc": round(float(np.mean(paucs)), 4),
            "pub6_fpr": round(float(np.mean(fprs)), 4),
            "pub6_tpr": round(float(np.mean(tprs)), 4),
            "pub6_ex40": round(float(np.mean(ex40s)), 4),
            "wx_ex40": per_suite["real_wechat_199"]["ex40"],
            "xhs_ex40": per_suite["real_xiaohongshu_200"]["ex40"],
            "per_suite": per_suite,
        }
        summary["methods"][mn] = rec
        lines.append(
            f"  {mn:27s} | {rec['cf_webp50']*100:5.2f}% | {rec['cf_max']*100:5.2f}% | {rec['pub6_auc']*100:8.2f}% | "
            f"{rec['pub6_pauc']*100:7.2f}% | {rec['pub6_fpr']*100:4.1f}/{rec['pub6_tpr']*100:4.1f}% | "
            f"{rec['pub6_ex40']*100:5.2f}% | {rec['wx_ex40']*100:6.2f}% | {rec['xhs_ex40']*100:7.2f}%"
        )

    rep = "\n".join(lines) + "\n"
    print("\n" + rep, flush=True)
    (OUT_DIR / "clip_vitl14_crossfamily_report.txt").write_bytes(rep.encode("utf-8"))
    (OUT_DIR / "clip_vitl14_crossfamily_summary.json").write_bytes((json.dumps(summary, indent=2) + "\n").encode("utf-8"))
    print(f"Completed OpenAI CLIP ViT-L/14 cross-family validation in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
