"""OCR for images and PDFs using Python libraries, with a persistent cache.

  - PDF  -> PyMuPDF (`fitz`) extracts embedded text. If a PDF has little/no text
            it's scanned, so each page is rendered to an image and run through OCR.
  - image -> RapidOCR (ONNX) reads the text.

RapidOCR is a pip-only OCR engine (no system tesseract needed). The model loads
once per process and is reused. Results are cached under config.OCR_CACHE_DIR
keyed by absolute path + mtime, so re-OCR'ing an unchanged file is instant.
"""
from __future__ import annotations

import functools
import hashlib
import os

import config

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".gif"}


@functools.lru_cache(maxsize=1)
def _engine():
    """Lazily build the RapidOCR engine (heavy import) and reuse it."""
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR()


def _ocr_image(img) -> str:
    """Run OCR on an image given as a file path (str) or raw image bytes."""
    result, _ = _engine()(img)
    if not result:
        return "(no text recognized)"
    return "\n".join(line[1] for line in result)


def _cache_path(abspath: str) -> str:
    try:
        mtime = os.path.getmtime(abspath)
    except OSError:
        mtime = 0
    key = hashlib.sha1(f"{abspath}:{mtime}".encode()).hexdigest()
    return os.path.join(config.OCR_CACHE_DIR, key + ".txt")


def _read_pdf(abspath: str) -> str:
    import fitz  # PyMuPDF

    doc = fitz.open(abspath)
    try:
        embedded = "\n".join(page.get_text() for page in doc).strip()
        if len(embedded) >= config.PDF_TEXT_MIN_CHARS:
            return embedded  # real text PDF, no OCR needed

        # Scanned PDF: render each page and OCR it.
        pages = []
        for i, page in enumerate(doc, 1):
            if i > config.OCR_MAX_PAGES:
                pages.append(f"... (stopped at {config.OCR_MAX_PAGES} pages)")
                break
            pix = page.get_pixmap(dpi=config.OCR_DPI)
            pages.append(f"--- page {i} ---\n{_ocr_image(pix.tobytes('png'))}")
        return "\n\n".join(pages).strip() or "(no text recognized)"
    finally:
        doc.close()


def _resolve(path: str) -> str | None:
    """Resolve a path against the main dir, then the knowledge dir."""
    if os.path.isabs(path):
        return path if os.path.isfile(path) else None
    for base in (config.MAIN_DIR, config.KNOWLEDGE_DIR):
        cand = os.path.realpath(os.path.join(base, path))
        if os.path.isfile(cand):
            return cand
    return None


def ocr_file(path: str) -> str:
    """Extract text from an image or PDF. Relative paths resolve against the main
    dir, then the knowledge dir."""
    abspath = _resolve(path)
    if not abspath:
        return f"ERROR: no such file: {path}"

    cache_file = _cache_path(abspath)
    if os.path.exists(cache_file):
        with open(cache_file, encoding="utf-8") as f:
            return "[cached] " + f.read()

    ext = os.path.splitext(abspath)[1].lower()
    try:
        if ext == ".pdf":
            text = _read_pdf(abspath)
        elif ext in IMAGE_EXTS:
            text = _ocr_image(abspath)
        else:
            return f"ERROR: unsupported file type {ext!r} (images and PDFs only)"
    except ImportError as e:
        return f"ERROR: OCR library not installed ({e}). pip install pymupdf rapidocr-onnxruntime"
    except Exception as e:
        return f"ERROR: OCR failed: {e}"

    os.makedirs(config.OCR_CACHE_DIR, exist_ok=True)
    with open(cache_file, "w", encoding="utf-8") as f:
        f.write(text)
    return text
