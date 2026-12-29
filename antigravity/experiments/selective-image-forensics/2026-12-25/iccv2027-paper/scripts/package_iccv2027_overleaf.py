"""
Build 100% double-blind anonymous submission archives on D: drive for ICCV 2027:
  1. iccv2027_overleaf_latex.zip   (upload directly to Overleaf; compiles main.tex & suppl_main.tex)
  2. iccv2027_code_anonymous.zip   (upload to CMT/OpenReview supplementary code slot)
  3. Ready-to-upload main.pdf & suppl.pdf copies alongside a manifest + leak check.

Excludes local figure-generation helper scripts (`scripts/`) and any temporary files so
zero local paths, usernames, or metadata can ever leak into Overleaf or OpenReview.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent.parent
RELEASE_DIR = PAPER_DIR / "release"
OUT_ROOT = Path(r"D:\research\iccv2027_submission_ready")
OUT_ROOT.mkdir(parents=True, exist_ok=True)
RELEASE_DIR.mkdir(parents=True, exist_ok=True)

BANNED = [
    "longtutu",
    "liandanshi",
    "172.27",
    "jnuzh",
    "openjnu",
    "antigravity",
    "codex",
    "c:\\users",
    "d:\\research",
    "e:\\ai",
    "小红薯",
    "6a3cc396",
    "github.com/longtutu",
]

LATEX_INCLUDE = [
    "main.tex",
    "suppl_main.tex",
    "preamble.tex",
    "iccv.sty",
    "ieeenat_fullname.bst",
    "main.bib",
    "sec/0_abstract.tex",
    "sec/1_intro.tex",
    "sec/2_related.tex",
    "sec/3_method.tex",
    "sec/4_experiments.tex",
    "sec/5_conclusion.tex",
    "figures/fig1_pipeline.pdf",
    "figures/fig2_prevalence_and_alpha.pdf",
    "figures/fig3_pareto_and_multihost.pdf",
    "figures/fig4_causal_and_wechat.pdf",
    "figures/fig_suppl_qualitative.pdf",
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check_text_leaks(rel_name: str, data: bytes) -> list[tuple[str, str]]:
    try:
        txt = data.decode("utf-8", errors="ignore").lower()
    except Exception:
        return []
    return [(rel_name, b) for b in BANNED if b in txt]


def check_pdf_leaks(rel_name: str, data: bytes) -> list[tuple[str, str]]:
    """Scan PDF binary stream & metadata dictionary for banned strings or non-empty /Author tags."""
    txt = data.decode("latin-1", errors="ignore")
    low = txt.lower()
    found = [(rel_name, b) for b in BANNED if b in low]
    for m in re.finditer(r"/Author\s*\(([^)]+)\)", txt):
        val = m.group(1).strip()
        if val and val.lower() not in {"anonymous", "anonymous author(s)"}:
            found.append((rel_name, f"non_empty_pdf_author:{val}"))
    return found


def main():
    leaks = []

    # 1. Overleaf LaTeX ZIP (only clean TeX + Bib + Style + Vector/PDF figures)
    overleaf_zip = OUT_ROOT / "iccv2027_overleaf_latex.zip"
    overleaf_files = []
    with zipfile.ZipFile(overleaf_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in LATEX_INCLUDE:
            src = PAPER_DIR / rel
            assert src.exists(), f"Missing required file: {src}"
            raw = src.read_bytes()
            suf = src.suffix.lower()
            if suf in {".tex", ".bib", ".sty", ".bst"}:
                leaks.extend(check_text_leaks(f"overleaf:{rel}", raw))
            elif suf == ".pdf":
                leaks.extend(check_pdf_leaks(f"overleaf:{rel}", raw))
            zf.writestr(rel, raw)
            overleaf_files.append({"path": rel, "bytes": len(raw), "sha256": sha256_bytes(raw)})

    # 2. Anonymous Code Supplement ZIP (only clean code/ files, no __pycache__)
    code_zip = OUT_ROOT / "iccv2027_code_anonymous.zip"
    code_dir = PAPER_DIR / "code"
    code_files = []
    with zipfile.ZipFile(code_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(code_dir.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts or p.suffix in {".pyc", ".pyo"}:
                continue
            rel = p.relative_to(code_dir).as_posix()
            raw = p.read_bytes()
            leaks.extend(check_text_leaks(f"code:{rel}", raw))
            zf.writestr(f"zero_fake_plugin_code/{rel}", raw)
            code_files.append({"path": rel, "bytes": len(raw), "sha256": sha256_bytes(raw)})

    # 3. Copy & scan compiled PDFs for convenience + sync sanitized release/ copies
    for pdf_name in ["main.pdf", "suppl.pdf"]:
        src = PAPER_DIR / pdf_name
        assert src.exists(), f"Missing {src}"
        raw_pdf = src.read_bytes()
        leaks.extend(check_pdf_leaks(f"pdf:{pdf_name}", raw_pdf))
        (OUT_ROOT / pdf_name).write_bytes(raw_pdf)

    assert not leaks, f"DOUBLE-BLIND LEAKS DETECTED: {leaks}"

    sanitized_manifest = {
        "out_root": "iccv2027_submission_ready",
        "double_blind_leaks": 0,
        "pdf_metadata_checked": True,
        "overleaf_zip": {
            "path": "iccv2027_overleaf_latex.zip",
            "bytes": overleaf_zip.stat().st_size,
            "sha256": sha256_bytes(overleaf_zip.read_bytes()),
            "file_count": len(overleaf_files),
            "files": overleaf_files,
        },
        "code_zip": {
            "path": "iccv2027_code_anonymous.zip",
            "bytes": code_zip.stat().st_size,
            "sha256": sha256_bytes(code_zip.read_bytes()),
            "file_count": len(code_files),
            "files": code_files,
        },
    }
    manifest_txt = json.dumps(sanitized_manifest, indent=2) + "\n"
    (OUT_ROOT / "PACKAGE_MANIFEST.json").write_text(manifest_txt, encoding="utf-8")
    (RELEASE_DIR / "PACKAGE_MANIFEST.json").write_text(manifest_txt, encoding="utf-8")
    (RELEASE_DIR / "iccv2027_overleaf_latex.zip").write_bytes(overleaf_zip.read_bytes())
    (RELEASE_DIR / "iccv2027_code_anonymous.zip").write_bytes(code_zip.read_bytes())
    print(f"[OK] Built {overleaf_zip} ({overleaf_zip.stat().st_size/1024:.1f} KiB, {len(overleaf_files)} files)")
    print(f"[OK] Built {code_zip} ({code_zip.stat().st_size/1024:.1f} KiB, {len(code_files)} files)")
    print(f"[OK] Synced release/ & copied main.pdf/suppl.pdf -> {OUT_ROOT}")
    print("[OK] Double-blind text + PDF metadata scan: 0 leaks")


if __name__ == "__main__":
    main()
