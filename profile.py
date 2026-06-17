"""Build a map of the search root so the agent makes better first tool calls.

`python agent.py --init` scans the search root (pruning build/cache/vcs noise),
works out where each kind of file lives, the biggest directories, and what
changed recently, and writes it to config.PROFILE_FILE. That map is loaded into
the system prompt on every run, so the agent already knows the terrain and aims
its first search instead of scanning blindly.
"""
from __future__ import annotations

import os
import subprocess
from collections import Counter
from datetime import datetime

import config

ENV = {**os.environ, "PATH": config.SUBPROCESS_PATH}

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".gif"}
DOC_EXTS = {".pdf", ".doc", ".docx", ".odt", ".txt", ".md", ".rtf", ".epub"}
CODE_EXTS = {".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".kt", ".c", ".cpp",
             ".h", ".hpp", ".go", ".rs", ".rb", ".sh", ".php", ".cs"}


def _run(cmd: list[str], timeout: int) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout, env=ENV).stdout
    except subprocess.TimeoutExpired:
        return ""


def _prune() -> list[str]:
    """find expression that skips ignored (and hidden) dirs: ( ... ) -prune -o"""
    names = sorted(config.PROFILE_IGNORE_DIRS)
    parts: list[str] = []
    for d in names:
        parts += ["-name", d, "-o"]
    if config.PROFILE_SKIP_HIDDEN:
        parts += ["-name", ".*", "-o"]   # prune all dotdirs/dotfiles
    return ["("] + parts[:-1] + [")", "-prune", "-o"]


def _find_category(root: str, exts: set[str], timeout: int = 60) -> Counter:
    """Top-level locations of files with the given extensions (targeted, so it
    never truncates the way a full listing does)."""
    clause: list[str] = ["("]
    for ext in sorted(exts):
        clause += ["-iname", f"*{ext}", "-o"]
    clause = clause[:-1] + [")"]
    cmd = ["find", root, *_prune(), "-type", "f", *clause, "-print"]
    out = _run(cmd, timeout)
    return Counter(_top_component(p, root) for p in out.splitlines() if p)


def _top_component(path: str, root: str) -> str:
    """First path component under root, e.g. /home/u/Downloads/x -> 'Downloads'."""
    rel = os.path.relpath(path, root)
    return "(root)" if os.sep not in rel else rel.split(os.sep)[0]


def _fmt_locations(counter: Counter) -> str:
    top = counter.most_common(config.PROFILE_TOP_N)
    return ", ".join(f"{name} ({n})" for name, n in top) or "—"


def build_profile(root: str) -> str:
    root = os.path.realpath(root)

    files = _run(["find", root, *_prune(), "-type", "f", "-print"],
                 config.PROFILE_SCAN_TIMEOUT).splitlines()
    truncated = len(files) > config.PROFILE_MAX_FILES
    files = files[: config.PROFILE_MAX_FILES]

    ext_counts: Counter = Counter()
    dir_counts: Counter = Counter()
    for path in files:
        ext_counts[os.path.splitext(path)[1].lower() or "(no ext)"] += 1
        dir_counts[_top_component(path, root)] += 1

    # "Where things live" via targeted finds so PDFs/images always surface
    # accurately, regardless of how many other files exist.
    cat_locations = {
        "Documents": _find_category(root, DOC_EXTS),
        "Images": _find_category(root, IMAGE_EXTS),
        "Code": _find_category(root, CODE_EXTS),
    }

    # Largest directories (du in MB so we can sort numerically).
    du = _run(["du", "-m", "--max-depth=1", root], 60).splitlines()
    sizes = []
    for line in du:
        try:
            mb_str, p = line.split("\t", 1)
            mb = int(mb_str)
        except ValueError:
            continue
        name = os.path.basename(p.rstrip("/")) or p
        if os.path.realpath(p) == root:
            continue
        if config.PROFILE_SKIP_HIDDEN and name.startswith("."):
            continue
        sizes.append((mb, name))
    sizes.sort(reverse=True)

    # Recently modified top-level areas (last 7 days).
    recent = _run(["find", root, *_prune(), "-type", "f", "-mtime", "-7", "-print"], 60)
    recent_dirs: Counter = Counter(_top_component(p, root) for p in recent.splitlines())

    # --- assemble markdown ---
    ts = datetime.now().isoformat(timespec="seconds")
    L = [f"# Workspace profile: {root}", f"_generated {ts}; {len(files)} files"
         + (" (truncated)" if truncated else "") + "_", ""]

    L.append("## Top-level folders (by file count)")
    for name, n in dir_counts.most_common(config.PROFILE_TOP_N):
        L.append(f"- {name}/ — {n} files")
    L.append("")

    L.append("## File types (by count)")
    for ext, n in ext_counts.most_common(config.PROFILE_TOP_N):
        L.append(f"- {ext}: {n}")
    L.append("")

    L.append("## Where things live")
    for cat in ("Documents", "Images", "Code"):
        if cat_locations.get(cat):
            L.append(f"- {cat}: {_fmt_locations(cat_locations[cat])}")
    L.append("")

    if sizes:
        L.append("## Largest folders")
        for mb, name in sizes[: config.PROFILE_TOP_N]:
            human = f"{mb/1024:.1f}G" if mb >= 1024 else f"{mb}M"
            L.append(f"- {name}/ — {human}")
        L.append("")

    if recent_dirs:
        L.append("## Changed in last 7 days")
        L.append("- " + _fmt_locations(recent_dirs))
        L.append("")

    return "\n".join(L).strip() + "\n"


def write_profile(root: str) -> str:
    """Build the profile, save it, and return the markdown."""
    text = build_profile(root)
    os.makedirs(config.DATA_DIR, exist_ok=True)
    with open(config.PROFILE_FILE, "w", encoding="utf-8") as f:
        f.write(text)
    return text


def profile_for_prompt() -> str:
    """The saved profile, for the system prompt, or '' if not built yet."""
    try:
        with open(config.PROFILE_FILE, encoding="utf-8") as f:
            return ("\nMap of the search root (from `--init`; use it to target your "
                    "first search; verify before trusting if files may have moved):\n"
                    + f.read())
    except FileNotFoundError:
        return ""
