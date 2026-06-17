"""Pluggable file indexers: how to extract text from each kind of file.

The content index (indexer.py) doesn't know how to read any specific file type —
it asks this registry. Built-ins handle text files and PDFs/images (via OCR).

Add your own without touching core code: drop a `.py` file in the indexers dir
(config.INDEXERS_DIR, default ~/.search_agent/indexers/) that defines a
module-level list:

    INDEXERS = [MyIndexer()]

where each indexer has:
    name           a short label (str)
    extensions     a set of lowercase extensions it handles, e.g. {".html"}
    extract(path)  -> str | None   the file's text, or None to skip it

You can subclass `FileIndexer` or just duck-type those three attributes. A custom
indexer for an extension overrides the built-in one (most-recently-registered
wins). See example_indexers/html_indexer.py for a working example.
"""
from __future__ import annotations

import importlib.util
import os

import config
import ocr


class FileIndexer:
    """Base class for indexers. Subclass and set `name`/`extensions`, override
    `extract`. (Subclassing is optional — duck typing works too.)"""

    name = "base"
    extensions: set[str] = set()

    def extract(self, path: str) -> str | None:
        raise NotImplementedError


class TextIndexer(FileIndexer):
    name = "text"
    extensions = set(config.INDEX_TEXT_EXTS)

    def extract(self, path: str) -> str | None:
        try:
            with open(path, encoding="utf-8", errors="ignore") as f:
                return f.read(config.INDEX_PER_FILE_CHARS * 4)
        except OSError:
            return None


class OcrIndexer(FileIndexer):
    name = "ocr"
    extensions = ocr.IMAGE_EXTS | {".pdf"}

    def extract(self, path: str) -> str | None:
        text = ocr.ocr_file(path)
        if text.startswith("[cached] "):
            text = text[len("[cached] "):]
        return None if text.startswith("ERROR") else text


_REGISTRY: list = []


def register(indexer) -> None:
    """Register an indexer. Newest wins for overlapping extensions, so custom
    indexers override built-ins."""
    _REGISTRY.insert(0, indexer)


def get(ext: str):
    for ind in _REGISTRY:
        if ext in getattr(ind, "extensions", ()):
            return ind
    return None


def extract(path: str) -> tuple[str | None, str | None]:
    """Return (indexer_name, text) for a path, or (None, None) if unhandled."""
    ind = get(os.path.splitext(path)[1].lower())
    if ind is None:
        return None, None
    try:
        return getattr(ind, "name", "?"), ind.extract(path)
    except Exception:
        return getattr(ind, "name", "?"), None


def extensions() -> set:
    out: set = set()
    for ind in _REGISTRY:
        out |= set(getattr(ind, "extensions", ()))
    return out


def registered_names() -> list[str]:
    # de-duplicated, in priority order
    seen, names = set(), []
    for ind in _REGISTRY:
        n = getattr(ind, "name", "?")
        if n not in seen:
            seen.add(n)
            names.append(n)
    return names


def load_custom(dir_path: str | None = None) -> list[str]:
    """Import each .py in the indexers dir and register its `INDEXERS`."""
    dir_path = dir_path or config.INDEXERS_DIR
    os.makedirs(dir_path, exist_ok=True)
    loaded = []
    for fname in sorted(os.listdir(dir_path)):
        if not fname.endswith(".py") or fname.startswith("_"):
            continue
        try:
            spec = importlib.util.spec_from_file_location(
                f"custom_indexer_{fname[:-3]}", os.path.join(dir_path, fname))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            for ind in getattr(mod, "INDEXERS", []):
                if hasattr(ind, "extensions") and hasattr(ind, "extract"):
                    register(ind)
                    loaded.append(getattr(ind, "name", fname))
        except Exception as e:  # a broken custom indexer must not crash the app
            print(f"[file_indexers] failed to load {fname}: {e}")
    return loaded


# Built-ins first; custom indexers registered after so they take precedence.
register(TextIndexer())
register(OcrIndexer())
load_custom()
