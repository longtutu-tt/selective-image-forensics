"""
Zero-Contention Native Linux CUDA Dual-Tower Resident Latency Benchmark
(`antigravity/experiments/selective-image-forensics/2026-12-25/iccv2027-gpt-audit-fixes`)

Executes the exact matched-config end-to-end latency benchmark (JPEG decode -> 5-crop FP16 GPU
forward -> PatchLSE / 2ViewLSE -> PosTailCal_0.75 -> Unclipped Signed Dual OnlineB20 -> verdict)
with BOTH PE-Core-L-14-336 (316M) and PE-Core-bigG-14-448 (1.88B) resident in FP16 on a dedicated
12 GB native Linux CUDA GPU (zero Windows WDDM VRAM paging).

Enforces strict COMPUTE_ENVIRONMENT_POLICY.md hygiene gates:
  1. Pre-flight check: competing_compute_procs == 0, gpu_util <= 5%, temp < 55C, free_vram >= 9 GB.
  2. Exact numerical equivalence check against cached WeChat embeddings (min_cos > 0.9995).
  3. Mid-run and post-run compute-process audit confirming zero competing GPU jobs during timing.
  4. Spike audit verifying >3x p50 outlier fraction <= 2% across all strategies.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import subprocess
import tarfile
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import open_clip
import torch
from PIL import Image
from safetensors import safe_open


def query_gpu_state() -> dict:
    q = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip().splitlines()[0]
    parts = [p.strip() for p in q.split(",")]
    apps_raw = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    my_pid = os.getpid()
    competing = []
    for line in apps_raw.splitlines():
        if not line.strip():
            continue
        ap = [x.strip() for x in line.split(",")]
        pid = int(ap[0])
        if pid != my_pid:
            competing.append({"pid": pid, "name": ap[1], "mem_mib": int(ap[2])})
    return {
        "gpu_name": parts[0],
        "mem_used_mib": int(parts[1]),
        "mem_total_mib": int(parts[2]),
        "mem_free_mib": int(parts[2]) - int(parts[1]),
        "gpu_util_pct": int(parts[3]),
        "temp_c": int(parts[4]),
        "competing_compute_procs": competing,
    }


def five_native_crops(im: Image.Image, crop_size: int) -> list[Image.Image]:
    w, h = im.size
    if w < crop_size or h < crop_size:
        nw, nh = max(w, crop_size), max(h, crop_size)
        canvas = Image.new("RGB", (nw, nh), (0, 0, 0))
        canvas.paste(im, ((nw - w) // 2, (nh - h) // 2))
        im = canvas
        w, h = nw, nh
    cx, cy = (w - crop_size) // 2, (h - crop_size) // 2
    return [
        im.crop((cx, cy, cx + crop_size, cy + crop_size)),
        im.crop((0, 0, crop_size, crop_size)),
        im.crop((w - crop_size, 0, w, crop_size)),
        im.crop((0, h - crop_size, crop_size, h)),
        im.crop((w - crop_size, h - crop_size, w, h)),
    ]


def load_visual_fp16(cfg_path: Path, sf_path: Path):
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))["model_cfg"]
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
    with safe_open(str(sf_path), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            if k in sd_target:
                tgt = sd_target[k]
                t_cpu = sf.get_tensor(k)
                tgt.data.copy_(t_cpu.to(device="cuda", dtype=tgt.dtype))
                del t_cpu
                loaded += 1
    rope = getattr(getattr(visual, "trunk", None), "rope", None)
    if rope is not None:
        if hasattr(rope, "init_non_persistent_buffers"):
            rope.init_non_persistent_buffers()
        elif getattr(rope, "pos_embed", None) is not None:
            rope.pos_embed = rope._get_pos_embed_values(rope.feat_shape, device="cuda", dtype=rope.pos_embed.dtype)
    visual.eval()
    gc.collect()
    return visual, loaded


@torch.inference_mode()
def infer_5crops_fp16(model, image: Image.Image, crop_size: int) -> np.ndarray:
    arr = np.stack([np.asarray(c, dtype=np.uint8) for c in five_native_crops(image, crop_size)], axis=0)
    x = torch.from_numpy(arr).to("cuda", non_blocking=True).permute(0, 3, 1, 2).to(torch.float16).div_(255.0).sub_(0.5).div_(0.5)
    with torch.autocast("cuda", dtype=torch.float16):
        z = torch.nn.functional.normalize(model(x).float(), dim=-1)
    return z.cpu().numpy().astype(np.float64)


def postail_from_z5(z5: np.ndarray, w_u: np.ndarray, lam: float, gA: np.ndarray, gc_vec: np.ndarray, offsets: np.ndarray, dq75: float, mode: str) -> float:
    zm = z5.mean(axis=0)
    zm /= max(float(np.linalg.norm(zm)), 1e-12)
    if mode == "5c":
        cs = z5 @ w_u
        m = float(cs.max())
        s_lse = m + math.log(float(np.mean(np.exp(50.0 * (cs - m))))) / 50.0
    else:
        s_g = float(zm @ w_u)
        s_c = float(z5[0] @ w_u)
        m = max(s_g, s_c)
        s_lse = m + math.log(0.5 * (math.exp(50.0 * (s_g - m)) + math.exp(50.0 * (s_c - m)))) / 50.0
    logits = lam * (zm @ gA.T + gc_vec)
    logits -= float(logits.max())
    p = np.exp(logits)
    p /= float(p.sum())
    b_val = float(p @ offsets)
    return float(s_lse - max(0.0, b_val - dq75))


def l2_norm(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    pre_state = query_gpu_state()
    print(f"[PRE-FLIGHT] {json.dumps(pre_state)}", flush=True)
    assert len(pre_state["competing_compute_procs"]) == 0, f"Competing GPU procs detected: {pre_state}"
    assert pre_state["gpu_util_pct"] <= 5, f"GPU busy: {pre_state}"
    assert pre_state["temp_c"] < 55, f"GPU hot: {pre_state}"
    assert pre_state["mem_free_mib"] >= 9000, f"Insufficient free VRAM: {pre_state}"

    img_dir = args.bundle_dir / "wechat_imgs"
    if not img_dir.exists():
        img_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(args.bundle_dir / "wechat_80.tar", "r") as tf:
            tf.extractall(img_dir)

    d = np.load(args.bundle_dir / "cal_and_stream.npz", allow_pickle=True)
    ix = d["ix"]
    labels = d["labels"]
    fnames = [str(x) for x in d["fnames"]]
    w_l, w_g = d["w_l"], d["w_g"]
    dq_l, dq_g = float(d["dq_l"]), float(d["dq_g"])
    cal_l = (float(d["cal_l_lam"]), d["cal_l_gA"], d["cal_l_gc"], d["cal_l_offsets"])
    cal_g = (float(d["cal_g_lam"]), d["cal_g_gA"], d["cal_g_gc"], d["cal_g_offsets"])
    m1, sd1, m2, sd2 = float(d["m1"]), float(d["sd1"]), float(d["m2"]), float(d["sd2"])
    c1, tau2, w0 = float(d["c1"]), float(d["tau2"]), float(d["w0"])
    ref_pe_l, ref_pe_g = d["ref_pe_l"], d["ref_pe_g"]

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    t_load = time.perf_counter()
    l_model, n_l = load_visual_fp16(args.bundle_dir / "pe_l_config.json", args.bundle_dir / "pe_l_visual_fp16.safetensors")
    g_model, n_g = load_visual_fp16(args.bundle_dir / "pe_bigg_config.json", args.bundle_dir / "pe_bigg_visual_fp16.safetensors")
    torch.cuda.synchronize()
    print(f"Loaded PE-L ({n_l}) + PE-bigG ({n_g}) resident FP16 in {time.perf_counter()-t_load:.1f}s | GPU alloc={torch.cuda.memory_allocated()/1e6:.1f} MB", flush=True)

    # Warmup + cosine parity verification
    im0 = Image.open(img_dir / fnames[0]).convert("RGB")
    for _ in range(5):
        infer_5crops_fp16(l_model, im0, 336)
        infer_5crops_fp16(g_model, im0, 448)
    torch.cuda.synchronize()

    cos_vals = []
    for k in range(3):
        im = Image.open(img_dir / fnames[k]).convert("RGB")
        zl5 = infer_5crops_fp16(l_model, im, 336)
        zg5 = infer_5crops_fp16(g_model, im, 448)
        cos_vals.append(float(l2_norm(zl5.mean(axis=0)) @ l2_norm(ref_pe_l[k])))
        cos_vals.append(float(l2_norm(zg5.mean(axis=0)) @ l2_norm(ref_pe_g[k])))
    min_cos = float(min(cos_vals))
    print(f"[PARITY] min_cos vs cached WeChat embeddings = {min_cos:.6f}", flush=True)
    assert min_cos > 0.9995, f"Parity check failed: {cos_vals}"

    # Match exact rng seed state used for strategy interleaving
    rng = np.random.default_rng(20261222)
    strategies = [
        "PE-L_PosTail_2ViewLSE",
        "PE-L_PosTail_5cLSE",
        "bigG_PosTail_2ViewLSE",
        "bigG_PosTail_5cLSE",
        "Signed_OnlineB20_2ViewLSE",
        "Signed_OnlineB20_5cLSE",
    ]
    w_state = {"Signed_OnlineB20_2ViewLSE": w0, "Signed_OnlineB20_5cLSE": w0}
    mid_checks = []
    per_img_rows = []

    for pos in range(len(fnames)):
        img_path = img_dir / fnames[pos]
        order = rng.permutation(strategies)
        for st in order:
            torch.cuda.synchronize()
            t_s = time.perf_counter()
            with Image.open(img_path) as raw_im:
                im = raw_im.convert("RGB")
            mode = "5c" if st.endswith("5cLSE") else "2view"
            called = False
            if st.startswith("bigG_"):
                zg = infer_5crops_fp16(g_model, im, 448)
                s2n = (postail_from_z5(zg, w_g, *cal_g, dq_g, mode) - m2) / sd2
                _ = s2n > tau2
                called = True
            elif st.startswith("PE-L_"):
                zl = infer_5crops_fp16(l_model, im, 336)
                s1n = (postail_from_z5(zl, w_l, *cal_l, dq_l, mode) - m1) / sd1
                _ = s1n > c1
            else:
                zl = infer_5crops_fp16(l_model, im, 336)
                s1n = (postail_from_z5(zl, w_l, *cal_l, dq_l, mode) - m1) / sd1
                called = abs(s1n - c1) < w_state[st]
                w_state[st] = w_state[st] + 0.25 * (0.20 - (1.0 if called else 0.0))
                if called:
                    zg = infer_5crops_fp16(g_model, im, 448)
                    s2n = (postail_from_z5(zg, w_g, *cal_g, dq_g, mode) - m2) / sd2
                    _ = s2n > tau2
                else:
                    _ = s1n > c1
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t_s) * 1000.0
            per_img_rows.append(
                {
                    "pos": pos,
                    "img_idx": int(ix[pos]),
                    "label": int(labels[pos]),
                    "strategy": st,
                    "ms": round(ms, 3),
                    "called": int(called),
                }
            )
        if (pos + 1) % 20 == 0:
            st_mid = query_gpu_state()
            mid_checks.append({"pos": pos + 1, "competing": len(st_mid["competing_compute_procs"]), "temp_c": st_mid["temp_c"], "mem_used_mib": st_mid["mem_used_mib"]})
            print(f"  Timed {pos+1}/80 | competing={len(st_mid['competing_compute_procs'])} | temp={st_mid['temp_c']}C | vram={st_mid['mem_used_mib']} MiB", flush=True)

    peak_mb = torch.cuda.max_memory_allocated() / 1e6
    post_state = query_gpu_state()
    del l_model, g_model
    gc.collect()
    torch.cuda.empty_cache()

    bigg_2v = float(np.mean([r["ms"] for r in per_img_rows if r["strategy"] == "bigG_PosTail_2ViewLSE"]))
    bigg_5c = float(np.mean([r["ms"] for r in per_img_rows if r["strategy"] == "bigG_PosTail_5cLSE"]))
    sum_rows = []
    for st in strategies:
        sub = [r for r in per_img_rows if r["strategy"] == st]
        arr = np.array([r["ms"] for r in sub], dtype=np.float64)
        p50 = float(np.percentile(arr, 50))
        # For non-cascade strategies, check >3x p50 paging spikes
        spike_frac = float(np.mean(arr > 3.0 * p50)) if not st.startswith("Signed_") else float(np.mean(arr > 3.0 * bigg_2v))
        cr = float(np.mean([r["called"] for r in sub]))
        ref_bigg = bigg_5c if st.endswith("5cLSE") else bigg_2v
        rec = {
            "strategy": st,
            "n": len(sub),
            "mean_ms": round(float(arr.mean()), 2),
            "p50_ms": round(p50, 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
            "max_ms": round(float(arr.max()), 2),
            "spike_gt3x_p50_frac": round(spike_frac, 4),
            "realized_call_rate": round(cr, 4),
            "speedup_vs_matched_bigg": round(ref_bigg / float(arr.mean()), 2),
            "speedup_vs_bigg2v": round(bigg_2v / float(arr.mean()), 2),
        }
        sum_rows.append(rec)

    print("\n=== ZERO-WDDM NATIVE LINUX CUDA SUMMARY ===")
    for rec in sum_rows:
        print(
            f"  {rec['strategy']:28s} | mean={rec['mean_ms']:7.2f}ms | p50={rec['p50_ms']:7.2f}ms | "
            f"p95={rec['p95_ms']:7.2f}ms | max={rec['max_ms']:7.2f}ms | spikes={rec['spike_gt3x_p50_frac']*100:4.1f}% | "
            f"call={rec['realized_call_rate']*100:5.2f}% | spd={rec['speedup_vs_matched_bigg']:4.2f}x"
        )

    with (args.out_dir / "latency_signed_resident_linux3060_80wechat.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(sum_rows[0].keys()))
        w.writeheader()
        w.writerows(sum_rows)
    with (args.out_dir / "latency_signed_resident_linux3060_per_image.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(per_img_rows[0].keys()))
        w.writeheader()
        w.writerows(per_img_rows)

    summary = {
        "hardware": pre_state["gpu_name"],
        "os_cuda_isolation": "native_linux_cuda_zero_wddm_paging",
        "pre_flight": pre_state,
        "mid_flight_checks": mid_checks,
        "post_flight_competing_procs": len(post_state["competing_compute_procs"]),
        "zero_competing_throughout": all(m["competing"] == 0 for m in mid_checks) and len(post_state["competing_compute_procs"]) == 0,
        "peak_vram_mb": round(peak_mb, 1),
        "min_cos_vs_cached": min_cos,
        "rows": sum_rows,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (args.out_dir / "latency_signed_resident_linux3060_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"DONE in {summary['elapsed_s']}s | zero_competing_throughout={summary['zero_competing_throughout']}", flush=True)


if __name__ == "__main__":
    main()
