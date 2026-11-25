#!/usr/bin/env python3
"""Compile the standalone arXiv manuscript, validate abstract length and layout,
and build/smoke-test paper/arxiv-source.zip."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import zipfile

PAPER = Path(__file__).resolve().parent
REPO = PAPER.parent
BUILD_TMP = PAPER / ".build-tmp"
ARXIV_FILES = [
    "main.tex",
    "sections/abstract.tex",
    "sections/body.tex",
] + sorted(str(p.relative_to(PAPER)) for p in (PAPER / "figs").glob("*.pdf"))

ARXIV_ABSTRACT_CHAR_LIMIT = 1920
ABSTRACT_MIN_WORDS = 200
ABSTRACT_MAX_WORDS = 245


def find_pdflatex() -> str:
    for cand in (shutil.which("pdflatex"), "/Library/TeX/texbin/pdflatex"):
        if cand and Path(cand).is_file():
            return cand
    raise RuntimeError("pdflatex not found on PATH or /Library/TeX/texbin/pdflatex")


def validate_abstract() -> dict:
    abs_path = PAPER / "sections" / "abstract.tex"
    text = abs_path.read_text(encoding="utf-8").strip()
    chars = len(text)
    chars_crlf = len(text.replace("\n", "\r\n"))
    words = len(text.split())
    non_ascii = [c for c in text if ord(c) > 127]
    latex_tokens = [c for c in text if c in "\\${}%~^_"]

    assert not non_ascii, f"Non-ASCII characters found in abstract: {non_ascii}"
    assert not latex_tokens, f"LaTeX syntax characters found in abstract: {latex_tokens}"
    assert ABSTRACT_MIN_WORDS <= words <= ABSTRACT_MAX_WORDS, (
        f"Abstract word count {words} outside [{ABSTRACT_MIN_WORDS}, {ABSTRACT_MAX_WORDS}]"
    )
    assert chars <= ARXIV_ABSTRACT_CHAR_LIMIT and chars_crlf <= ARXIV_ABSTRACT_CHAR_LIMIT, (
        f"Abstract exceeds arXiv 1,920-character limit (LF={chars}, CRLF={chars_crlf})"
    )
    return {"chars_lf": chars, "chars_crlf": chars_crlf, "words": words}


def compile_latex(workdir: Path, pdflatex: str, passes: int = 3) -> Path:
    for _ in range(passes):
        res = subprocess.run(
            [pdflatex, "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
            cwd=workdir,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"pdflatex failed:\n{res.stdout[-4000:]}")

    log = (workdir / "main.log").read_text(encoding="utf-8", errors="replace")
    defects = re.findall(
        r"Overfull \\hbox[^\n]*|Float too large[^\n]*|Missing character[^\n]*|"
        r"LaTeX Warning: Reference[^\n]*undefined|"
        r"Package natbib Warning: Citation[^\n]*undefined|"
        r"There were undefined (?:references|citations)",
        log,
    )
    if defects:
        raise RuntimeError(f"LaTeX layout or reference defects: {defects}")
    pdf = workdir / "main.pdf"
    if not pdf.is_file():
        raise RuntimeError("pdflatex produced no main.pdf")
    return pdf


def check_pdf_text(pdf_path: Path) -> dict:
    try:
        from pypdf import PdfReader
    except ImportError:
        return {"sha256": hashlib.sha256(pdf_path.read_bytes()).hexdigest()}

    reader = PdfReader(str(pdf_path))
    full_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    if "??" in full_text or "\ufffd" in full_text:
        raise RuntimeError(f"Unresolved glyph or '??' found in {pdf_path}")
    if "Georgios Politis" not in full_text:
        raise RuntimeError(f"Author missing from compiled arXiv PDF {pdf_path}")
    uris = set()
    for page in reader.pages:
        for annot in page.get("/Annots") or []:
            uri = annot.get_object().get("/A", {}).get("/URI")
            if uri:
                uris.add(str(uri))
    expected_repo_url = (
        "https://github.com/setloop-io/"
        "Self-Persisting-Prompt-Injection-and-Suffix-Cache-Staleness-in-Context-Language-Models"
    )
    if expected_repo_url not in uris:
        raise RuntimeError(f"Expected GitHub repository hyperlink missing from compiled PDF: {expected_repo_url}")
    return {
        "pages": len(reader.pages),
        "extracted_words": len(full_text.split()),
        "pdf_author_metadata": (reader.metadata.author or "") if reader.metadata else "",
        "sha256": hashlib.sha256(pdf_path.read_bytes()).hexdigest(),
    }


def build_arxiv_zip(pdflatex: str) -> Path:
    bundle = PAPER / "arxiv-source.zip"
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in ARXIV_FILES:
            src = PAPER / rel
            if not src.is_file():
                raise RuntimeError(f"Missing arXiv source file: {rel}")
            zf.write(src, arcname=rel)

    with tempfile.TemporaryDirectory(prefix="arxiv-smoke-") as tmp:
        tmp_path = Path(tmp)
        with zipfile.ZipFile(bundle, "r") as zf:
            zf.extractall(tmp_path)
        compile_latex(tmp_path, pdflatex, passes=3)
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-zip", action="store_true", help="Skip building paper/arxiv-source.zip")
    args = parser.parse_args()

    pdflatex = find_pdflatex()
    abs_stats = validate_abstract()

    if BUILD_TMP.exists():
        shutil.rmtree(BUILD_TMP)
    BUILD_TMP.mkdir(parents=True, exist_ok=True)
    for rel in ARXIV_FILES:
        dst = BUILD_TMP / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PAPER / rel, dst)

    built_pdf = compile_latex(BUILD_TMP, pdflatex, passes=3)
    out_pdf = PAPER / "main.pdf"
    shutil.copy2(built_pdf, out_pdf)
    pdf_stats = check_pdf_text(out_pdf)
    shutil.rmtree(BUILD_TMP, ignore_errors=True)

    zip_sha = None
    if not args.no_zip:
        bundle = build_arxiv_zip(pdflatex)
        zip_sha = hashlib.sha256(bundle.read_bytes()).hexdigest()

    print(
        json.dumps(
            {
                "abstract": abs_stats,
                "pdf": pdf_stats,
                "arxiv_source_zip_sha256": zip_sha,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
