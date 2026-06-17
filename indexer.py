"""Content index: what is *inside* the documents, not just where they are.

`--init` / `/init` extracts text from every document in the two focus dirs
(PDFs and images via OCR, text files directly) and stores it in one JSON index.
The agent then searches that index with the `search_documents` tool to find which
document mentions something — fast, and without re-OCR'ing files on every query.
"""
from __future__ import annotations

import json
import os
from collections import Counter

import config
import file_indexers


def _display_name(path: str) -> str:
    """Label a path by which focus dir it's in, e.g. 'knowledge:invoice.png'."""
    for base, label in ((config.KNOWLEDGE_DIR, "knowledge"), (config.MAIN_DIR, "main")):
        if path == base or path.startswith(base + os.sep):
            return f"{label}:{os.path.relpath(path, base)}"
    return path


def _candidates() -> list[str]:
    """Indexable files across both focus dirs (deduped, pruned of noise/hidden).
    'Indexable' = any extension some registered file-indexer handles."""
    indexable = file_indexers.extensions()
    seen: set[str] = set()
    out: list[str] = []
    for base in config.CONTENT_INDEX_DIRS:
        if not os.path.isdir(base):
            continue
        for root, dirs, names in os.walk(base):
            dirs[:] = [d for d in dirs if d not in config.PROFILE_IGNORE_DIRS
                       and not (config.PROFILE_SKIP_HIDDEN and d.startswith("."))]
            for n in names:
                if config.PROFILE_SKIP_HIDDEN and n.startswith("."):
                    continue
                if os.path.splitext(n)[1].lower() not in indexable:
                    continue
                p = os.path.realpath(os.path.join(root, n))
                if p not in seen:
                    seen.add(p)
                    out.append(p)
    return out


def build_index() -> dict:
    """(Re)build the content index using the registered file-indexers.
    Returns stats: indexed/skipped/truncated and a per-indexer breakdown."""
    candidates = _candidates()
    truncated = len(candidates) > config.INDEX_MAX_FILES
    candidates = candidates[: config.INDEX_MAX_FILES]

    files: dict[str, dict] = {}
    skipped = 0
    by_indexer: Counter = Counter()
    for path in candidates:
        indexer_name, text = file_indexers.extract(path)
        if not text or not text.strip():
            skipped += 1
            continue
        text = text[: config.INDEX_PER_FILE_CHARS]
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            mtime = 0
        files[path] = {"name": _display_name(path), "text": text,
                       "chars": len(text), "mtime": mtime, "indexer": indexer_name}
        by_indexer[indexer_name] += 1

    os.makedirs(config.DATA_DIR, exist_ok=True)
    with open(config.CONTENT_INDEX_FILE, "w", encoding="utf-8") as f:
        json.dump({"files": files}, f)
    return {"indexed": len(files), "skipped": skipped, "truncated": truncated,
            "by_indexer": dict(by_indexer)}


def _load() -> dict:
    try:
        with open(config.CONTENT_INDEX_FILE, encoding="utf-8") as f:
            return json.load(f).get("files", {})
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def search_index(query: str) -> str:
    """Find indexed documents whose contents match the query (for the tool)."""
    files = _load()
    if not files:
        return "No content index yet. Build it by running /init."
    q = query.lower().strip()
    words = q.split()
    if not q:
        return "empty query"

    hits = []
    for info in files.values():
        low = info["text"].lower()
        pos = low.find(q)
        if pos < 0 and len(words) > 1 and all(w in low for w in words):
            pos = low.find(words[0])
        if pos >= 0:
            start = max(0, pos - 50)
            snippet = info["text"][start:start + config.INDEX_SNIPPET_CHARS]
            hits.append(f"- {info['name']}: …{' '.join(snippet.split())}…")

    if not hits:
        return f"No indexed document matches {query!r}. (Index has {len(files)} documents.)"
    shown = hits[: config.INDEX_MAX_RESULTS]
    more = f"\n... (+{len(hits) - len(shown)} more)" if len(hits) > len(shown) else ""
    return f"Found in {len(shown)} document(s):\n" + "\n".join(shown) + more


def index_for_prompt() -> str:
    """A preview of indexed document contents for the system prompt."""
    files = _load()
    if not files:
        return "\nNo document content index yet (run /init to build one)."
    items = list(files.values())
    shown = items[: config.INDEX_LIST_MAX]
    lines = []
    for info in shown:
        preview = " ".join(info["text"].split())[: config.INDEX_PREVIEW_CHARS]
        lines.append(f"- {info['name']}: {preview}")
    more = f"\n... (+{len(items) - len(shown)} more indexed)" if len(items) > len(shown) else ""
    return ("\nIndexed document contents (use the `search_documents` tool to search "
            "these precisely; built by /init):\n" + "\n".join(lines) + more)
