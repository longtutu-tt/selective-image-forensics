"""
Faithful Training-Free RIGID (He et al., 2024, arXiv:2405.20112) Baseline Audit
(`antigravity/experiments/selective-image-forensics/2026-12-25/iccv2027-gpt-audit-fixes`)

Closes CCFA Review [C005] by empirically evaluating training-free perturbation-stability
detection (RIGID: cosine similarity between frozen DINOv2-L [and DINOv3-L] representations of
image x and Gaussian-noise-perturbed image x + lambda * eps, averaged over K=5 draws,
default lambda=0.05 + sensitivity sweep lambda in {0.03, 0.05, 0.10}) across:
  1. Real Mobile WeChat 199 (n=199)
  2. Real Xiaohongshu 200 (n=200)
  3. 400 CF-Orig authentic vs WebP-50 / AVIF-50 / AVIF-35 / HEIC-40 + Two-Sided WildFake (500)
     and MLLMGenSet 2026 (139) synthetic cohorts.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import tarfile
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import timm
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score


def exact_subset_avg_conformal(real_scores: np.ndarray, fake_scores: np.ndarray, n_cal: int = 40, alpha: float = 0.05) -> tuple[float, float]:
    sr = np.sort(np.asarray(real_scores, dtype=np.float64))
    sf = np.asarray(fake_scores, dtype=np.float64)
    n_r = len(sr)
    n_te = n_r - n_cal
    k = int(math.ceil((n_cal + 1) * (1.0 - alpha)))
    if k > n_cal or n_te <= 0:
        return 0.0, 0.0
    tot = math.comb(n_r, n_cal)
    ef, et = 0.0, 0.0
    for r in range(k - 1, n_r - (n_cal - k)):
        w = (math.comb(r, k - 1) * math.comb(n_r - 1 - r, n_cal - k)) / tot
        tau = sr[r]
        n_gt = int(np.sum(sr > tau))
        up = n_r - 1 - r
        exp_gt = (n_gt * (up - (n_cal - k)) / up) if (up > 0 and n_gt > 0) else 0.0
        ef += w * (exp_gt / n_te)
        et += w * float(np.mean(sf > tau))
    return float(ef), float(et)


def pauc_1to5(y_true: np.ndarray, scores: np.ndarray) -> float:
    r = scores[y_true == 0]
    f = scores[y_true == 1]
    fprs = np.linspace(0.01, 0.05, 41)
    tprs = [float(np.mean(f > np.quantile(r, 1.0 - a))) for a in fprs]
    return float(np.trapezoid(tprs, fprs) / 0.04)


def std_conformal_quantile(scores: np.ndarray, alpha: float = 0.05) -> float:
    s = np.sort(np.asarray(scores, dtype=np.float64))
    n = len(s)
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    return float("inf") if (k > n or n == 0) else float(s[k - 1])


def f1_at_50(tpr: float, fpr: float) -> float:
    tp, fp, fn = 0.5 * tpr, 0.5 * fpr, 0.5 * (1.0 - tpr)
    return float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0


@torch.inference_mode()
def extract_rigid_cos(model, img_tensors_01: torch.Tensor, lam: float = 0.05, k_draws: int = 5, batch_size: int = 32, seed: int = 2027) -> np.ndarray:
    """Compute RIGID cosine stability cos(f(x), f(clamp(x + lam*eps, 0, 1))) averaged over K draws."""
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda", dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda", dtype=torch.float32).view(1, 3, 1, 1)
    n = img_tensors_01.shape[0]
    gen = torch.Generator(device="cuda").manual_seed(seed)
    cos_out = np.zeros(n, dtype=np.float64)

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        x01 = img_tensors_01[start:end].to("cuda", non_blocking=True)
        xn = (x01 - mean) / std
        with torch.autocast("cuda", dtype=torch.float16):
            z0 = torch.nn.functional.normalize(model(xn).float(), dim=-1)
        csum = torch.zeros(end - start, device="cuda", dtype=torch.float32)
        for _ in range(k_draws):
            noise = torch.randn(x01.shape, generator=gen, device="cuda", dtype=torch.float32)
            xp = torch.clamp(x01 + lam * noise, 0.0, 1.0)
            xpn = (xp - mean) / std
            with torch.autocast("cuda", dtype=torch.float16):
                zp = torch.nn.functional.normalize(model(xpn).float(), dim=-1)
            csum += (z0 * zp).sum(dim=-1)
        cos_out[start:end] = (csum / float(k_draws)).cpu().numpy()
    return cos_out


def eval_pair(r_scores: np.ndarray, f_scores: np.ndarray, tau_clean: float | None = None, n_cal: int = 40) -> dict:
    y = np.concatenate([np.zeros(len(r_scores), dtype=int), np.ones(len(f_scores), dtype=int)])
    s = np.concatenate([r_scores, f_scores])
    auc = float(roc_auc_score(y, s))
    pa = pauc_1to5(y, s)
    ef, et = exact_subset_avg_conformal(r_scores, f_scores, n_cal=n_cal, alpha=0.05)
    out = {
        "auc": round(auc, 4),
        "pauc_1_5": round(pa, 4),
        "ex40_fpr": round(ef, 4),
        "ex40_tpr": round(et, 4),
        "ex40_f1_50": round(f1_at_50(et, ef), 4),
        "mean_score_real": round(float(r_scores.mean()), 5),
        "mean_score_fake": round(float(f_scores.mean()), 5),
    }
    if tau_clean is not None:
        frz_f = float(np.mean(r_scores > tau_clean))
        frz_t = float(np.mean(f_scores > tau_clean))
        out["clean_tau_fpr"] = round(frz_f, 4)
        out["clean_tau_tpr"] = round(frz_t, 4)
        out["clean_tau_f1_50"] = round(f1_at_50(frz_t, frz_f), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle-tar", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--dinov3-local", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    with tarfile.open(args.bundle_tar, "r") as tf:
        tf.extractall(args.work_dir)
    manifest = json.loads((args.work_dir / "manifest.json").read_text(encoding="utf-8"))

    # Preload all 224x224 PNGs into CPU float32 [0,1] tensors (tiny: ~6000*224*224*3*4 ~ 3.5 GB RAM)
    tensors = {}
    for gname, info in manifest.items():
        arrs = []
        for i in range(info["n"]):
            with Image.open(args.work_dir / gname / f"{i:04d}.png") as im:
                arrs.append(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0)
        tensors[gname] = torch.from_numpy(np.stack(arrs, axis=0)).permute(0, 3, 1, 2).contiguous()
    print(f"Loaded {len(tensors)} cohort groups into RAM in {time.perf_counter()-t0:.1f}s", flush=True)

    backbones = [
        ("RIGID_DINOv2_L14", "vit_large_patch14_dinov2.lvd142m", {"img_size": 224}),
    ]
    if args.dinov3_local is not None and args.dinov3_local.exists():
        backbones.append(("RIGID_DINOv3_L16", "vit_large_patch16_dinov3.lvd1689m", {"img_size": 224}))

    results = {"protocol": "Faithful RIGID (He et al., 2024): s(x) = -mean_k cos(f(x), f(clamp(x + lam*eps_k, 0, 1))), K=5 draws", "backbones": {}}
    report_lines = [
        "=" * 112,
        "FAITHFUL TRAINING-FREE RIGID (He et al., 2024) BASELINE AUDIT — CLOSES CCFA [C005]",
        "Real Mobile WeChat 199 | Real Xiaohongshu 200 | 400 CF-Orig + WebP50/AVIF50/AVIF35/HEIC40 + 2-Sided WF & MLLM",
        "=" * 112,
    ]

    for b_label, model_name, mk in backbones:
        print(f"\n=== Evaluating {b_label} ({model_name}) ===", flush=True)
        if b_label == "RIGID_DINOv3_L16" and args.dinov3_local is not None:
            model = timm.create_model(model_name, pretrained=False, num_classes=0, **mk)
            from safetensors.torch import load_file
            sd = load_file(str(args.dinov3_local))
            model.load_state_dict(sd, strict=False)
        else:
            model = timm.create_model(model_name, pretrained=True, num_classes=0, **mk)
        model = model.to("cuda").eval()

        b_out = {}
        for lam in (0.05, 0.03, 0.10):
            # Official RIGID score: s = -cos(f(x), f(x + lam*eps)) (higher = more sensitive to noise = fake)
            scores = {}
            for gname, x_t in tensors.items():
                # Only run full codec matrix for canonical lam=0.05; run WeChat/XHS/Orig/WebP50 for lam sweep
                if lam != 0.05 and gname not in {"wechat_199", "xhs_200", "cf_orig", "wf_orig", "mllm_orig", "cf_webp50", "wf_webp50"}:
                    continue
                scores[gname] = -extract_rigid_cos(model, x_t, lam=lam, k_draws=5, batch_size=32, seed=2027)

            tau_clean = std_conformal_quantile(scores["cf_orig"], alpha=0.05)
            wx_y = np.array(manifest["wechat_199"]["labels"])
            xhs_y = np.array(manifest["xhs_200"]["labels"])

            lam_res = {
                "tau_cf_orig_5pct": round(tau_clean, 5),
                "wechat_199": eval_pair(scores["wechat_199"][wx_y == 0], scores["wechat_199"][wx_y == 1], tau_clean=tau_clean, n_cal=40),
                "xhs_200": eval_pair(scores["xhs_200"][xhs_y == 0], scores["xhs_200"][xhs_y == 1], tau_clean=tau_clean, n_cal=40),
                "wf_orig": eval_pair(scores["cf_orig"], scores["wf_orig"], tau_clean=tau_clean, n_cal=40),
                "mllm_orig": eval_pair(scores["cf_orig"], scores["mllm_orig"], tau_clean=tau_clean, n_cal=40),
                "wf_webp50": eval_pair(scores["cf_webp50"], scores["wf_webp50"], tau_clean=tau_clean, n_cal=40),
                "cf_clean_tau_fprs": {
                    k: round(float(np.mean(scores[f"cf_{k}"] > tau_clean)), 4)
                    for k in ("orig", "webp50", "avif50", "avif35", "heic40")
                    if f"cf_{k}" in scores
                },
            }
            if lam == 0.05:
                for ck in ("webp50", "avif50", "avif35", "heic40"):
                    lam_res[f"wf_{ck}"] = eval_pair(scores[f"cf_{ck}"], scores[f"wf_{ck}"], tau_clean=tau_clean, n_cal=40)
                    lam_res[f"mllm_{ck}"] = eval_pair(scores[f"cf_{ck}"], scores[f"mllm_{ck}"], tau_clean=tau_clean, n_cal=40)
            b_out[f"lam_{lam:.2f}"] = lam_res

            w_r, x_r = lam_res["wechat_199"], lam_res["xhs_200"]
            line = (
                f"  {b_label:16s} (lam={lam:.2f}) | Wx AUC={w_r['auc']*100:5.2f}% Ex40={w_r['ex40_tpr']*100:5.2f}% (F1={w_r['ex40_f1_50']*100:5.1f}%) | "
                f"XHS AUC={x_r['auc']*100:5.2f}% Ex40={x_r['ex40_tpr']*100:5.2f}% (F1={x_r['ex40_f1_50']*100:5.1f}%) | "
                f"Orig WF/MLLM AUC={lam_res['wf_orig']['auc']*100:5.1f}/{lam_res['mllm_orig']['auc']*100:5.1f}% | "
                f"CF-W50 FPR={lam_res['cf_clean_tau_fprs']['webp50']*100:5.1f}%"
            )
            print(line, flush=True)
            report_lines.append(line)
            if lam == 0.05:
                cf_f = lam_res["cf_clean_tau_fprs"]
                l2 = (
                    f"    -> Unseen 2-Sided (lam=0.05): CF FPR (W50/A50/A35/H40) = "
                    f"{cf_f['webp50']*100:.1f}/{cf_f['avif50']*100:.1f}/{cf_f['avif35']*100:.1f}/{cf_f['heic40']*100:.1f}% | "
                    f"2S-WF Ex40={lam_res['wf_avif50']['ex40_tpr']*100:.1f}/{lam_res['wf_avif35']['ex40_tpr']*100:.1f}/{lam_res['wf_heic40']['ex40_tpr']*100:.1f}% | "
                    f"2S-MLLM Ex40={lam_res['mllm_avif50']['ex40_tpr']*100:.1f}/{lam_res['mllm_avif35']['ex40_tpr']*100:.1f}/{lam_res['mllm_heic40']['ex40_tpr']*100:.1f}%"
                )
                print(l2, flush=True)
                report_lines.append(l2)

        results["backbones"][b_label] = b_out
        del model
        gc.collect()
        torch.cuda.empty_cache()

    results["elapsed_s"] = round(time.perf_counter() - t0, 1)
    (args.out_dir / "rigid_baseline_audit_summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "rigid_baseline_audit_report.txt").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"\nSaved RIGID baseline audit in {results['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
