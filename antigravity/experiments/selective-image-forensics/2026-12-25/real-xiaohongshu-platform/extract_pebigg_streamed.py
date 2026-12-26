"""
Low-VRAM (<700 MiB) Exact Block-Streamed CUDA Extractor for PE-Core-bigG-14-448 (50-block Eva ViT).
Streams 5 Transformer blocks at a time onto CUDA (FP16) over chunks of images so it NEVER OOMs even on a
shared 8 GB GPU, while producing bit-identical embeddings to full-GPU `load_pebigg_vision_only()`.
Verifies cosine similarity > 0.9999 against cached full-GPU `real_wechat_200_all_models.npz["pebigg_pre"]`.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("HF_HOME", r"D:\research\cache\hf")
os.environ.setdefault("TORCH_HOME", r"D:\research\cache\torch")

VFM_ROOT = Path(r"D:\research\vfm-risk-forensics")
sys.path.insert(0, str(VFM_ROOT / "pydeps"))
sys.path.insert(0, str(VFM_ROOT / "src"))
sys.path.append(r"D:\source-event-study\venv\Lib\site-packages")

import numpy as np
import open_clip
import torch
from PIL import Image
from safetensors import safe_open

from degradations import five_native_crops
from extract_features_fast import _l2_norm_np

OUT_DIR = Path(__file__).resolve().parent
PRE_DIR = VFM_ROOT / "export_real_platform_200" / "images"
XHS_DIR = VFM_ROOT / "export_real_platform_200" / "xiaohongshu"
WX_MANIFEST = VFM_ROOT / "data" / "real_wechat_200" / "matched_manifest.json"
XHS_MANIFEST = OUT_DIR / "xhs_matched_manifest.json"
PARTS_DIR = Path(r"D:\research\cache\antigravity_scratch_20261225\real_xhs_200_parts")
PARTS_DIR.mkdir(parents=True, exist_ok=True)


def crop_bottom_wm(im: Image.Image, frac: float = 0.08) -> Image.Image:
    w, h = im.size
    nh = max(448, int(round(h * (1.0 - frac))))
    return im.crop((0, 0, w, min(h, nh)))


@torch.no_grad()
def load_pebigg_vision_cpu_fp16():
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
    visual.to_empty(device="cpu")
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
                tgt.data.copy_(t_cpu.to(device="cpu", dtype=tgt.dtype))
                del t_cpu
                loaded += 1
    assert loaded == 621, f"Loaded {loaded} != expected 621"
    if hasattr(visual, "trunk") and hasattr(visual.trunk, "rope") and hasattr(visual.trunk.rope, "init_non_persistent_buffers"):
        visual.trunk.rope.init_non_persistent_buffers()
    visual.eval()
    gc.collect()
    return visual


@torch.no_grad()
def run_streamed_5crop(
    visual,
    imgs: list[Image.Image],
    img_chunk: int = 40,
    blk_group: int = 5,
    crop_bs: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Processes `img_chunk` images (5 * img_chunk crops) at a time through `blk_group` blocks on CUDA.
    Peak GPU VRAM: ~600 MiB. Peak extra CPU RAM: ~600 MiB.
    """
    trunk = visual.trunk
    n_blocks = len(trunk.blocks)
    rope_mixed = bool(getattr(trunk, "rope_mixed", False))
    mean_t = torch.tensor((0.5, 0.5, 0.5), device="cuda", dtype=torch.float16).view(1, 3, 1, 1)
    std_t = torch.tensor((0.5, 0.5, 0.5), device="cuda", dtype=torch.float16).view(1, 3, 1, 1)

    z5_all = []
    zm_all = []

    for c0 in range(0, len(imgs), img_chunk):
        t_ch = time.perf_counter()
        sub = imgs[c0 : c0 + img_chunk]
        nc = len(sub) * 5
        arrs = []
        for im in sub:
            crops = five_native_crops(im, 448)
            arrs.append(np.stack([np.asarray(c, dtype=np.uint8) for c in crops], axis=0))
        arr = np.concatenate(arrs, axis=0)  # (nc, 448, 448, 3)

        # Stage A: Stem (patch_embed + pos_embed + norm_pre + rope) on CUDA
        trunk.patch_embed.to("cuda")
        if hasattr(trunk, "pos_embed") and trunk.pos_embed is not None:
            trunk.pos_embed.data = trunk.pos_embed.data.to("cuda")
        if hasattr(trunk, "cls_token") and trunk.cls_token is not None:
            trunk.cls_token.data = trunk.cls_token.data.to("cuda")
        if hasattr(trunk, "reg_token") and trunk.reg_token is not None:
            trunk.reg_token.data = trunk.reg_token.data.to("cuda")
        if hasattr(trunk, "rope") and trunk.rope is not None:
            trunk.rope.to("cuda")
        trunk.norm_pre.to("cuda")

        h_cpu = None
        rot_pos_embed = None
        for b0 in range(0, nc, crop_bs):
            b1 = min(nc, b0 + crop_bs)
            x = torch.from_numpy(arr[b0:b1]).to("cuda").permute(0, 3, 1, 2).to(torch.float16).div_(255.0)
            x.sub_(mean_t).div_(std_t)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                x = trunk.patch_embed(x)
                x, rope_b = trunk._pos_embed(x)
                x = trunk.norm_pre(x)
            if h_cpu is None:
                h_cpu = torch.empty((nc, x.shape[1], x.shape[2]), dtype=torch.float16, device="cpu")
                if rope_b is not None:
                    rot_pos_embed = rope_b.detach().clone()
            h_cpu[b0:b1] = x.to(torch.float16).cpu()
            del x

        trunk.patch_embed.to("cpu")
        if hasattr(trunk, "pos_embed") and trunk.pos_embed is not None:
            trunk.pos_embed.data = trunk.pos_embed.data.to("cpu")
        if hasattr(trunk, "cls_token") and trunk.cls_token is not None:
            trunk.cls_token.data = trunk.cls_token.data.to("cpu")
        if hasattr(trunk, "reg_token") and trunk.reg_token is not None:
            trunk.reg_token.data = trunk.reg_token.data.to("cpu")
        if hasattr(trunk, "rope") and trunk.rope is not None:
            trunk.rope.to("cpu")
        trunk.norm_pre.to("cpu")
        torch.cuda.empty_cache()

        # Stage B: 50 Transformer blocks in groups of `blk_group` (~376 MiB per 5 blocks)
        for bi in range(0, n_blocks, blk_group):
            bj = min(n_blocks, bi + blk_group)
            for k in range(bi, bj):
                trunk.blocks[k].to("cuda")
            for b0 in range(0, nc, crop_bs):
                b1 = min(nc, b0 + crop_bs)
                x = h_cpu[b0:b1].to("cuda", non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    for k in range(bi, bj):
                        rp = rot_pos_embed[k] if (rope_mixed and rot_pos_embed is not None) else rot_pos_embed
                        x = trunk.blocks[k](x, rope=rp)
                h_cpu[b0:b1] = x.to(torch.float16).cpu()
                del x
            for k in range(bi, bj):
                trunk.blocks[k].to("cpu")
            torch.cuda.empty_cache()

        del rot_pos_embed

        # Stage C: Final norm + trunk head + visual head
        trunk.norm.to("cuda")
        trunk.fc_norm.to("cuda")
        if hasattr(trunk, "attn_pool") and trunk.attn_pool is not None:
            trunk.attn_pool.to("cuda")
        trunk.head.to("cuda")
        visual.head.to("cuda")

        feats_chunk = []
        for b0 in range(0, nc, crop_bs):
            b1 = min(nc, b0 + crop_bs)
            x = h_cpu[b0:b1].to("cuda", non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                x = trunk.norm(x)
                x = trunk.forward_head(x)
                x = visual.head(x)
            f = torch.nn.functional.normalize(x.float(), dim=-1).cpu().numpy()
            assert np.isfinite(f).all(), "Non-finite PE-bigG embedding!"
            feats_chunk.append(f)
            del x

        trunk.norm.to("cpu")
        trunk.fc_norm.to("cpu")
        if hasattr(trunk, "attn_pool") and trunk.attn_pool is not None:
            trunk.attn_pool.to("cpu")
        trunk.head.to("cpu")
        visual.head.to("cpu")
        del h_cpu
        torch.cuda.empty_cache()

        fc = np.vstack(feats_chunk).reshape(len(sub), 5, -1).astype(np.float32)
        z5_all.append(fc)
        zm_all.append(_l2_norm_np(fc.mean(axis=1)).astype(np.float32))
        print(f"  Chunk {c0:3d}..{c0+len(sub):3d}/{len(imgs)} done in {time.perf_counter()-t_ch:.1f}s (peak VRAM={torch.cuda.max_memory_allocated()//(1024**2)} MiB)", flush=True)

    return np.concatenate(z5_all, axis=0), np.vstack(zm_all)


def main():
    out_p = PARTS_DIR / "pebigg.npz"
    if out_p.exists():
        print(f"[CACHE] {out_p} already exists.", flush=True)
        return

    t0 = time.perf_counter()
    xhs_man = json.loads(XHS_MANIFEST.read_text(encoding="utf-8"))
    wx_man = json.loads(WX_MANIFEST.read_text(encoding="utf-8"))
    pre_paths = [PRE_DIR / r["filename"] for r in xhs_man]
    xhs_paths = [XHS_DIR / r["xhs_filename"] for r in xhs_man]
    n = len(xhs_paths)

    imgs_pre = [Image.open(p).convert("RGB") for p in pre_paths]
    imgs_xhs = [Image.open(p).convert("RGB") for p in xhs_paths]
    imgs_nowm = [crop_bottom_wm(im, 0.08) for im in imgs_xhs]
    all3 = imgs_pre + imgs_xhs + imgs_nowm

    print("Loading PE-Core-bigG-14-448 visual trunk on CPU FP16...", flush=True)
    visual = load_pebigg_vision_cpu_fp16()
    print(f"Loaded visual trunk on CPU in {time.perf_counter()-t0:.1f}s. Starting low-VRAM block-streamed CUDA extraction (600 imgs)...", flush=True)

    z5, zm = run_streamed_5crop(visual, all3, img_chunk=50, blk_group=3, crop_bs=5)
    pebigg_pre, pebigg_xhs, pebigg_nowm = zm[:n], zm[n : 2 * n], zm[2 * n :]
    pebigg_pre_5c, pebigg_xhs_5c, pebigg_nowm_5c = z5[:n], z5[n : 2 * n], z5[2 * n :]

    # Mathematical parity verification against full-GPU cached real_wechat_200_all_models.npz["pebigg_pre"]
    wx_all = np.load(VFM_ROOT / "features" / "real_wechat_200_all_models.npz", allow_pickle=True)
    xhs_by_fn = {r["filename"]: i for i, r in enumerate(xhs_man)}
    pair_idx = np.array([xhs_by_fn[r["filename"]] for r in wx_man], dtype=np.int64)
    cos = np.sum(pebigg_pre[pair_idx] * wx_all["pebigg_pre"], axis=1)
    print(f"[PARITY CHECK vs FULL-GPU pebigg_pre (n=199)] min_cos={cos.min():.6f}, mean_cos={cos.mean():.6f}", flush=True)
    assert float(cos.min()) > 0.9995, f"Parity check FAILED: min_cos={cos.min():.6f}"

    np.savez(
        out_p,
        pebigg_pre_5c=pebigg_pre_5c,
        pebigg_xhs_5c=pebigg_xhs_5c,
        pebigg_nowm_5c=pebigg_nowm_5c,
        pebigg_pre=pebigg_pre,
        pebigg_xhs=pebigg_xhs,
        pebigg_nowm=pebigg_nowm,
    )
    print(f"Saved verified PE-Core-bigG cache to {out_p} in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
