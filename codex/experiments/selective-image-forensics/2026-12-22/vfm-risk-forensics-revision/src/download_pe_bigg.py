"""Fast 8-stream HTTPS downloader for timm/PE-Core-bigG-14-448 into D:/research/cache/pe_core_bigg_448."""

from __future__ import annotations
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OUT = Path(r"D:\research\cache\pe_core_bigg_448")
OUT.mkdir(parents=True, exist_ok=True)
BASE = "https://huggingface.co/timm/PE-Core-bigG-14-448/resolve/main"


def dl_small(fn: str):
    dst = OUT / fn
    if dst.exists() and dst.stat().st_size > 0:
        print(f"  [SKIP] {fn}", flush=True)
        return
    req = urllib.request.Request(f"{BASE}/{fn}", headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
    dst.write_bytes(data)
    print(f"  [OK] {fn} ({len(data)/1e6:.2f} MB)", flush=True)


def main():
    for fn in ["open_clip_config.json", "tokenizer_config.json", "special_tokens_map.json", "tokenizer.json", "vocab.json", "merges.txt"]:
        dl_small(fn)

    fn = "open_clip_model.safetensors"
    dst = OUT / fn
    url = f"{BASE}/{fn}"
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        total = int(r.headers["Content-Length"])
        host = r.url.split("/")[2]
    print(f"Downloading {fn}: {total/1e6:.1f} MB from {host}", flush=True)

    if dst.exists() and dst.stat().st_size == total:
        print("Already complete!", flush=True)
        return

    n_parts = 12
    chunk_sz = (total + n_parts - 1) // n_parts
    t0 = time.time()

    def fetch_part(pi: int) -> Path:
        s = pi * chunk_sz
        e = min(total - 1, (pi + 1) * chunk_sz - 1)
        pf = OUT / f"{fn}.part{pi:02d}"
        if pf.exists() and pf.stat().st_size == (e - s + 1):
            print(f"  part {pi:02d} cached", flush=True)
            return pf
        for attempt in range(6):
            try:
                rq = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={s}-{e}"})
                with urllib.request.urlopen(rq, timeout=180) as resp, open(pf, "wb") as f:
                    got = 0
                    while True:
                        buf = resp.read(1024 * 1024)
                        if not buf:
                            break
                        f.write(buf)
                        got += len(buf)
                if got == (e - s + 1):
                    print(f"  part {pi:02d} OK ({got/1e6:.1f} MB, {time.time()-t0:.1f}s)", flush=True)
                    return pf
            except Exception as ex:
                print(f"  part {pi:02d} retry {attempt}: {ex}", flush=True)
                time.sleep(2)
        raise RuntimeError(f"Failed part {pi}")

    with ThreadPoolExecutor(max_workers=12) as ex:
        part_files = list(ex.map(fetch_part, range(n_parts)))

    with open(dst, "wb") as out_f:
        for pf in part_files:
            with open(pf, "rb") as in_f:
                while True:
                    b = in_f.read(8 * 1024 * 1024)
                    if not b:
                        break
                    out_f.write(b)
            pf.unlink()
    assert dst.stat().st_size == total
    dt = time.time() - t0
    print(f"COMPLETE {dst} ({total/1e6:.1f} MB) in {dt:.1f}s ({total/1e6/dt:.1f} MB/s)", flush=True)


if __name__ == "__main__":
    main()
