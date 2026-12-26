# Real Xiaohongshu Social-Media Platform Benchmark (n = 200 Paired Images)

Complete 12-detector (`3` zero-shot VLMs + `3` supervised VFM probes + `6` published 2024–2025 end-to-end SOTA detectors), faithful `SaySee (2026)` head-to-head, Mode A/B plugin, paired Pre-Platform vs. Real Mobile WeChat vs. Real Xiaohongshu comparison, and lossless watermark-sensitivity ablation.

## 1. Real Platform Forensic Profile (`match_xiaohongshu_200.py`)

- **Matched coverage**: **200 / 200** unique original images matched 1-to-1 from `239` downloaded Xiaohongshu files (`0` missing, `0` low-similarity unmatched, `38` duplicate groups cleanly deduplicated; `min sim_comb = 0.998837`, `median = 0.999942`, `dhash64` median Hamming `= 0`).
- **Composition (zero overlap with Fold-A/Fold-B)**: `100` unseen authentic natural photographs (`50` DOCCI + `50` Reddit) + `100` unseen 2026 frontier MLLM synthetic photographs (`25` each of FLUX.2, Qwen Image 2.1, GPT Image 2, Nano Banana 2); **`199 / 199` exact photo-level overlap** with our Real Mobile WeChat benchmark.
- **Contrasting platform pipeline vs. WeChat**:
  - **Pre-Platform Input**: `1024px` long side, JPEG Q=98 `4:4:4`, `Q_DC_luma = 1`, median `469.0 KiB`.
  - **Real Mobile WeChat (`n=199`)**: Aggressive mobile compression (`5.54x` median reduction to `86.6 KiB`, JPEG `4:2:0`, `Q_DC_luma = 9`, EXIF/ICC stripped, no watermark).
  - **Real Xiaohongshu (`n=200`)**: Moderate CDN re-encoding (`2.69x` median reduction to `183.2 KiB`, JPEG `4:2:0`, `Q_DC_luma = 3`, `Q_DC_chroma = 3`, `100%` SHA-256 changed, `0/200` resolution changed, EXIF stripped `0/200`, ICC profile embedded `200/200`) **plus a real semi-transparent bottom-right platform corner watermark** (`BR corner max diff >= 20` on `160/200` photos; median corner diff `2.65 px` vs. `1.78 px` top-left).

## 2. Headline Verified Results (`run_xiaohongshu_12detectors.py`, 100% Frozen Fold-A/B + Exact-40, alpha = 5%)

- **PE-Core-bigG-14-448 (Zero-Shot)** — Low-VRAM exact block-streamed CUDA parity verified against full-GPU `pebigg_pre` (`n=199`: `min_cos = 0.999969`, `mean_cos = 0.999997`):
  - `SaySee (Grp@5%)`: Frozen `F/T = 1.0% / 31.0%` (`DOCCI=0.0%`), `pAUC[1..5%] = 43.00%`, `Exact-40 TPR = 46.81%`.
  - `PosTail_q75 (Grp@5%)`: Frozen `F/T = 3.0% / 53.0%` (**+22.0 pp** over SaySee), `DOCCI=0.0%`, `pAUC = 51.50%`, `Exact-40 TPR = 53.54%` (**+6.73 pp**).
  - `PosTail_q75 + 2ViewLSE (Grp@5%)`: Frozen `F/T = 5.0% / 58.0%` (**+27.0 pp**), `DOCCI=0.0% / Reddit=10.0%`, `pAUC = 54.75%`, `Exact-40 TPR = 56.45%` (**+9.64 pp**), per-generator frozen TPR: FLUX.2 `100%`, Qwen Image 2.1 `80%`, GPT Image 2 `32%`, Nano Banana 2 `20%`.
  - `PosTail_q75 + 5c-PatchLSE50 (Grp@5%)`: Frozen `F/T = 5.0% / 59.0%`, `DOCCI=0.0%`, `pAUC = 55.00%`, `Exact-40 TPR = 56.69%` (**+9.88 pp** over SaySee; Qwen Image 2.1 `92%`).
- **PE-Core-L-14-336 (Zero-Shot)**: `SaySee (Grp@5%)` `Exact-40 TPR = 20.08%` (`pAUC = 13.50%`) -> `PosTail_q75 + 2ViewLSE` **`41.98%`** (**+21.90 pp, >2x SaySee**; `pAUC = 39.75%`, `DOCCI FPR = 0.0%`).
- **6 Published End-to-End 2024–2025 SOTAs**:
  - Milder Xiaohongshu compression lets `DDA` (`19.72%` Exact-40 TPR, `62.9%` AUC) and `B-Free` (`13.89%` Exact-40 TPR, `57.4%` AUC) recover partially vs. WeChat (`3.6%` / `3.1%`), yet native thresholds still suffer up to `84.0%` FPR (`DRCT-CLIP`), `13.0%` (`DDA`), and `12.0%` (`DRCT-ConvNeXt-B`), which `+Grp-CP@5%` brings down to `11.0%` / `2.0%` / `2.0%`.
  - `5c-PatchLSE50` doubles `DRCT-ConvNeXt-B` (`8.33% -> 16.23%`) and `FatFormer` (`3.64% -> 7.43%`).
  - Even on Xiaohongshu's milder CDN transcode, the strongest supervised SOTA (`DDA`, `19.7%`) remains nearly **3x behind** zero-shot `PE-Core-bigG + Plugin` (`56.7%`).
- **Mode B (`OnlineB20`, ~20% budget)**:
  - **11 / 11** Stage-1 hosts improve frozen TPR (`+2.3` to `+19.6 pp`) while keeping calls at `18.8%–21.6%` and `DOCCI FPR <= 3.2%` (`0.0%` on 7/11 hosts).
  - Under a non-stationary 4-phase prevalence burst (`pi: 5% -> 50% -> 30% -> 5%`, `N=400` sampled from XHS-200), `Static-M20` blows up to **`52.50%` calls** (`[55%, 44%, 60%, 51%]`), whereas `OnlineB20` stays locked at **`21.00%` calls** (`[22%, 22%, 19%, 21%]`).
- **Watermark-Sensitivity & Corner Diagnostic (`XHS` vs. lossless bottom-8%-cropped `XHS-NoWM` and `4c-NoBR-LSE50`)**:
  - Xiaohongshu's bottom-right watermark induces only a `+0.13 sigma` corner shift on `PE-Core-bigG` and `+0.07 sigma` on `PE-Core-L` (vs. `-0.57 sigma` on `DRCT-CLIP-ViT-L`).
  - Both `PosTail_q75 + 4c-NoBR-LSE50` (`55.08%` Exact-40 TPR, `58.0%` frozen TPR) and `XHS-NoWM` (`54.43%` Exact-40 TPR) confirm performance is governed by platform transcoding rather than watermark artifacts.

## 3. Files in This Folder

- `match_xiaohongshu_200.py`: Read-only 1-to-1 matcher and codec/watermark forensic auditor.
- `xhs_matched_manifest.json`, `xhs_matching_and_forensics_audit.json`, `xhs_matching_and_forensics_audit.txt`: Verified 200-image matching manifest and forensic audit (no raw pixels committed).
- `extract_pebigg_streamed.py`: Low-VRAM (`475 MiB` peak) exact block-streamed CUDA extractor for `PE-Core-bigG-14-448` with full-GPU parity assertion.
- `run_xiaohongshu_12detectors.py`: Complete 12-detector + SaySee + Mode A/B + Watermark evaluation script.
- `xhs_12detectors_report.txt`, `xhs_12detectors_summary.json`: Full raw verified numerical outputs.
