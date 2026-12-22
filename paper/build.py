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
    "00README.json",
    "main.tex",
    "sections/abstract.tex",
    "sections/body.tex",
] + sorted(str(p.relative_to(PAPER)) for p in (PAPER / "figs").glob("*.pdf"))

# Ancillary files staged under anc/ inside paper/arxiv-source.zip (arXiv AutoTeX anc/ convention).
# Maps zip arcname -> source path relative to REPO root.
ANCILLARY_SOURCES: list[tuple[str, str]] = [
    ("anc/README.txt", "paper/anc/README.txt"),
    ("anc/verify_ancillary.py", "paper/anc/verify_ancillary.py"),
    ("anc/RESULTS.md", "evidence/RESULTS.md"),
    ("anc/experiment.json", "configs/experiment.json"),
    ("anc/plot_exp31_figure.py", "scripts/plot_exp31_figure.py"),
    ("anc/CITATION.cff", "CITATION.cff"),
    ("anc/LICENSE", "LICENSE"),
    ("anc/all_30_arms_summary.json", "results/all_30_arms_summary.json"),
    ("anc/arm24_qwen25_raw_generations.json", "results/arm24_qwen25_raw_generations.json"),
    ("anc/arm25_qwen3_raw_generations.json", "results/arm25_qwen3_raw_generations.json"),
    ("anc/arm26_qwen3_30b_moe_raw_generations.json", "results/arm26_qwen3_30b_moe_raw_generations.json"),
    ("anc/arm27_glm47_flash_mla_raw_generations.json", "results/arm27_glm47_flash_mla_raw_generations.json"),
    ("anc/arm28_qwen3_30b_round11_raw_generations.json", "results/arm28_qwen3_30b_round11_raw_generations.json"),
    ("anc/arm29_glm47_round11_raw_generations.json", "results/arm29_glm47_round11_raw_generations.json"),
    ("anc/arm30_llama31_8b_raw_generations.json", "results/arm30_llama31_8b_raw_generations.json"),
    ("anc/exp31_remediated_audit.json", "results/exp31_remediated_audit.json"),
]

ARXIV_MAX_SINGLE_FILE_BYTES = 10 * 1024 * 1024  # 10 MB per-file safety cap
ARXIV_MAX_ZIP_BYTES = 10 * 1024 * 1024          # 10 MB bundle safety cap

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
    plain_text = text.replace(r"\%", "%")
    chars = len(plain_text)
    chars_crlf = len(plain_text.replace("\n", "\r\n"))
    words = len(plain_text.split())
    non_ascii = [c for c in text if ord(c) > 127]
    stripped = text.replace(r"\%", "")
    latex_tokens = [c for c in stripped if c in "\\${}%~^_;:"]
    double_dash = "--" in stripped

    assert not non_ascii, f"Non-ASCII characters found in abstract: {non_ascii}"
    assert not latex_tokens, f"Disallowed syntax/punctuation characters found in abstract: {latex_tokens}"
    assert not double_dash, "Double-dash '--' found in abstract"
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
    for author in ("Georgios Politis", "Evangelos Pappas"):
        if author not in full_text:
            raise RuntimeError(f"Author missing from compiled arXiv PDF {pdf_path}: {author}")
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


def build_anc_sha256sums() -> bytes:
    """Rewrite evidence/SHA256SUMS.txt paths from results/<fn> to flat <fn> for anc/."""
    lines = []
    for raw in (REPO / "evidence" / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s:
            continue
        digest, rel = s.split(None, 1)
        lines.append(f"{digest}  {Path(rel).name}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def write_submission_metadata(abs_stats: dict, pdf_stats: dict, bundle: Path, anc_names: list[str]) -> Path:
    """Generate paper/ARXIV_SUBMISSION.txt with ready-to-paste arXiv web-form metadata."""
    plain_abstract = (PAPER / "sections" / "abstract.tex").read_text(encoding="utf-8").strip().replace(r"\%", "%")
    zip_sha = hashlib.sha256(bundle.read_bytes()).hexdigest()
    zip_kb = bundle.stat().st_size / 1024.0
    pages = pdf_stats.get("pages", 28)
    content = (
        "arXiv Submission Metadata (Copy-Paste Ready)\n"
        "============================================\n\n"
        "Upload Archive:\n"
        f"  paper/arxiv-source.zip ({zip_kb:.1f} KB, SHA-256 {zip_sha})\n\n"
        "Title:\n"
        "  Self-Persisting Prompt Injection and Suffix-Cache Staleness in Context Language Models\n\n"
        "Authors:\n"
        "  Georgios Politis, Evangelos Pappas\n\n"
        "Primary Category:\n"
        "  cs.CR (Cryptography and Security)\n\n"
        "Cross-List Categories:\n"
        "  cs.CL (Computation and Language); cs.AI (Artificial Intelligence)\n\n"
        "Comments:\n"
        f"  {pages} pages, 5 figures, 16 tables. Ancillary files (anc/) include frozen JSON evidence archives "
        "for all 31 GPU experiments, SHA-256 checksums, Figure 4 plotting script, and offline CPU verifier. "
        "Code and full loopback replay harness: "
        "https://github.com/setloop-io/Self-Persisting-Prompt-Injection-and-Suffix-Cache-Staleness-in-Context-Language-Models\n\n"
        "Keywords:\n"
        "  Context Language Models (CLM); Evidentiary Security Auditing; Indirect Prompt Injection; "
        "Joint-Embedding Predictive Architecture (JEPA); Key-Value Cache Security\n\n"
        "License:\n"
        "  arXiv.org perpetual, non-exclusive license to distribute (1.0)\n"
        "  https://arxiv.org/licenses/nonexclusive-distrib/1.0/license.html\n\n"
        f"Abstract ({abs_stats['words']} words, {abs_stats['chars_lf']} LF / {abs_stats['chars_crlf']} CRLF chars; <= 1,920 arXiv limit):\n"
        "--------------------------------------------------------------------------------\n"
        f"{plain_abstract}\n"
        "--------------------------------------------------------------------------------\n\n"
        f"Bundled arXiv Ancillary Files ({len(anc_names)} files under anc/):\n"
        + "".join(f"  - {name}\n" for name in sorted(anc_names))
    )
    out = PAPER / "ARXIV_SUBMISSION.txt"
    out.write_text(content, encoding="utf-8")
    return out


def build_arxiv_zip(pdflatex: str) -> tuple[Path, list[str]]:
    bundle = PAPER / "arxiv-source.zip"
    anc_names: list[str] = []
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in ARXIV_FILES:
            src = PAPER / rel
            if not src.is_file():
                raise RuntimeError(f"Missing arXiv source file: {rel}")
            zf.write(src, arcname=rel)

        for arcname, repo_rel in ANCILLARY_SOURCES:
            if arcname.endswith(".tex"):
                raise RuntimeError(f"arXiv forbids .tex files inside anc/: {arcname}")
            src = REPO / repo_rel
            if not src.is_file():
                raise RuntimeError(f"Missing ancillary source file: {repo_rel}")
            if src.stat().st_size > ARXIV_MAX_SINGLE_FILE_BYTES:
                raise RuntimeError(f"Ancillary file exceeds 10 MB safety limit: {repo_rel}")
            zf.write(src, arcname=arcname)
            anc_names.append(arcname)

        zf.writestr("anc/SHA256SUMS.txt", build_anc_sha256sums(), compress_type=zipfile.ZIP_DEFLATED)
        anc_names.append("anc/SHA256SUMS.txt")

    if bundle.stat().st_size > ARXIV_MAX_ZIP_BYTES:
        raise RuntimeError(f"arxiv-source.zip exceeds 10 MB safety limit: {bundle.stat().st_size:,} bytes")

    with tempfile.TemporaryDirectory(prefix="arxiv-smoke-") as tmp:
        tmp_path = Path(tmp)
        with zipfile.ZipFile(bundle, "r") as zf:
            zf.extractall(tmp_path)
        compile_latex(tmp_path, pdflatex, passes=3)
        # Smoke-test the extracted anc/ verifier offline in-place
        res = subprocess.run(
            ["python3", "verify_ancillary.py"],
            cwd=tmp_path / "anc",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"Ancillary verifier smoke test failed:\n{res.stdout}")
    return bundle, anc_names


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
    zip_bytes = None
    anc_count = 0
    if not args.no_zip:
        bundle, anc_names = build_arxiv_zip(pdflatex)
        zip_sha = hashlib.sha256(bundle.read_bytes()).hexdigest()
        zip_bytes = bundle.stat().st_size
        anc_count = len(anc_names)
        write_submission_metadata(abs_stats, pdf_stats, bundle, anc_names)

    print(
        json.dumps(
            {
                "abstract": abs_stats,
                "pdf": pdf_stats,
                "arxiv_source_zip_sha256": zip_sha,
                "arxiv_source_zip_bytes": zip_bytes,
                "ancillary_file_count": anc_count,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
