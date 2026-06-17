"""Data handlers: for files that can't be grepped and need their own index +
query interface (Liberty .lib, large tabular data, databases, ...).

Unlike `file_indexers` (which extract flat text for the content index), a data
handler:
  - builds a STRUCTURED index for one file into a per-file index dir
    (lazily, on first query; cached and only rebuilt when the file changes), and
  - answers QUERIES against that index.

The agent reaches these through the `query_file(path, request)` tool. The huge
project data is therefore never bulk-indexed — a heavy index is built only for
the specific file the user actually asks about.

Custom/site handlers (e.g. your Liberty→DuckDB pipeline): drop a `.py` in
config.DATA_HANDLERS_DIR defining `HANDLERS = [MyHandler()]`, where each handler
has `name`, `extensions`, `build_index(path, index_dir)` and
`query(path, index_dir, request) -> str`. See example_handlers/liberty_handler.py.
"""
from __future__ import annotations

import glob
import hashlib
import importlib.util
import json
import os
import re
import shutil

import config
import liberty


class DataHandler:
    """Base class. Subclass and set name/extensions, implement build_index/query.
    (Subclassing is optional — duck typing the same attributes works too.)"""

    name = "base"
    extensions: set[str] = set()

    def build_index(self, path: str, index_dir: str) -> None:
        """Parse `path` and write index artifacts into `index_dir`."""
        raise NotImplementedError

    def query(self, path: str, index_dir: str, request: str) -> str:
        """Answer `request` using the index in `index_dir`."""
        raise NotImplementedError


# --- registry ---------------------------------------------------------------
_REGISTRY: list = []


def register(handler) -> None:
    _REGISTRY.insert(0, handler)  # newest wins, so custom handlers override


def get(ext: str):
    for h in _REGISTRY:
        if ext in getattr(h, "extensions", ()):
            return h
    return None


def handled_extensions() -> set:
    out: set = set()
    for h in _REGISTRY:
        out |= set(getattr(h, "extensions", ()))
    return out


def registered_names() -> list[str]:
    return [getattr(h, "name", "?") for h in _REGISTRY]


# --- lazy per-file index cache ---------------------------------------------
def _manifest_path() -> str:
    return os.path.join(config.DATA_INDEX_DIR, "manifest.json")


def _load_manifest() -> dict:
    try:
        with open(_manifest_path(), encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _save_manifest(man: dict) -> None:
    os.makedirs(config.DATA_INDEX_DIR, exist_ok=True)
    with open(_manifest_path(), "w", encoding="utf-8") as f:
        json.dump(man, f, indent=2)


def _signature(path: str) -> str:
    st = os.stat(path)
    return f"{int(st.st_mtime)}:{st.st_size}"


def _index_dir_for(path: str) -> str:
    h = hashlib.sha1(path.encode()).hexdigest()[:16]
    return os.path.join(config.DATA_INDEX_DIR, h)


def ensure_index(path: str, handler) -> tuple[str, bool]:
    """Build the index for `path` if missing or stale. Returns (index_dir, built)."""
    sig = _signature(path)
    index_dir = _index_dir_for(path)
    man = _load_manifest()
    rec = man.get(path)
    if rec and rec.get("sig") == sig and os.path.isdir(index_dir) and os.listdir(index_dir):
        return index_dir, False  # fresh cache hit

    shutil.rmtree(index_dir, ignore_errors=True)
    os.makedirs(index_dir, exist_ok=True)
    handler.build_index(path, index_dir)
    man[path] = {"sig": sig, "handler": getattr(handler, "name", "?"),
                 "dir": index_dir}
    _save_manifest(man)
    return index_dir, True


# --- path resolution + entry point -----------------------------------------
def _resolve(path: str) -> str | None:
    if os.path.isabs(path):
        return path if os.path.isfile(path) else None
    for base in (config.MAIN_DIR, config.KNOWLEDGE_DIR):
        cand = os.path.realpath(os.path.join(base, path))
        if os.path.isfile(cand):
            return cand
    return None


def query_file(path: str, request: str) -> str:
    """Build/refresh the index for a data file and run `request` against it."""
    abspath = _resolve(path)
    if not abspath:
        return f"ERROR: no such file: {path}"
    ext = os.path.splitext(abspath)[1].lower()
    handler = get(ext)
    if handler is None:
        exts = ", ".join(sorted(handled_extensions())) or "(none configured)"
        return (f"No data handler for {ext!r}. Handlers exist for: {exts}. "
                f"For this file use `search` (grep) or `ocr` instead.")
    try:
        index_dir, built = ensure_index(abspath, handler)
    except Exception as e:
        return f"ERROR building index for {os.path.basename(abspath)}: {e}"
    note = "(indexed just now) " if built else ""
    try:
        return note + handler.query(abspath, index_dir, request or "schema")
    except Exception as e:
        return f"ERROR querying {os.path.basename(abspath)}: {e}"


def compare_files(path_a: str, path_b: str, request: str) -> str:
    """Compare two data files of the same type (e.g. two Liberty libraries)."""
    a, b = _resolve(path_a), _resolve(path_b)
    if not a:
        return f"ERROR: no such file: {path_a}"
    if not b:
        return f"ERROR: no such file: {path_b}"
    ea, eb = os.path.splitext(a)[1].lower(), os.path.splitext(b)[1].lower()
    if ea != eb:
        return f"ERROR: can only compare files of the same type ({ea} vs {eb})."
    handler = get(ea)
    if handler is None:
        return f"No data handler for {ea!r}."
    if not hasattr(handler, "compare"):
        return f"The {getattr(handler, 'name', ea)} handler does not support comparison."
    try:
        dir_a, _ = ensure_index(a, handler)
        dir_b, _ = ensure_index(b, handler)
        return handler.compare(a, dir_a, b, dir_b, request or "")
    except Exception as e:
        return f"ERROR comparing: {e}"


def _resolve_many(paths: str, exts: set) -> list[str]:
    """Resolve a glob, a directory, or a comma/space list into matching files."""
    s = (paths or "").strip()
    bases = (config.MAIN_DIR, config.KNOWLEDGE_DIR)
    found: list[str] = []
    if any(ch in s for ch in "*?["):
        pats = [s] if os.path.isabs(s) else [os.path.join(b, s) for b in bases]
        for p in pats:
            found += glob.glob(p, recursive=True)
    elif os.path.isdir(s) or any(os.path.isdir(os.path.join(b, s)) for b in bases):
        dirs = [s] if os.path.isabs(s) else [os.path.join(b, s) for b in bases]
        for d in dirs:
            for ext in exts:
                found += glob.glob(os.path.join(d, "**", "*" + ext), recursive=True)
    else:
        for tok in re.split(r"[,\s]+", s):
            r = _resolve(tok) if tok else None
            if r:
                found.append(r)
    out, seen = [], set()
    for c in found:
        rp = os.path.realpath(c)
        if rp not in seen and os.path.isfile(rp) and os.path.splitext(rp)[1].lower() in exts:
            seen.add(rp)
            out.append(rp)
    return sorted(out)


def liberty_trend(paths: str, cell: str, attribute: str,
                  axis: str = "voltage", at: str = "") -> str:
    """Trend a Liberty cell attribute across many .lib corners, with optional
    interpolation/extrapolation to a target operating point."""
    handler = get(".lib")
    if handler is None or not hasattr(handler, "trend"):
        return "No Liberty handler available."
    files = _resolve_many(paths, handler.extensions)
    if not files:
        return f"No .lib files matched {paths!r}."
    at_val = None
    if str(at).strip():
        try:
            at_val = float(at)
        except ValueError:
            return f"'at' must be a number, got {at!r}."
    indexed = []
    for f in files:
        try:
            d, _ = ensure_index(f, handler)
            indexed.append((f, d))
        except Exception as e:
            return f"ERROR indexing {os.path.basename(f)}: {e}"
    return handler.trend(indexed, cell, attribute, axis, at_val)


def load_custom(dir_path: str | None = None) -> list[str]:
    dir_path = dir_path or config.DATA_HANDLERS_DIR
    os.makedirs(dir_path, exist_ok=True)
    loaded = []
    for fname in sorted(os.listdir(dir_path)):
        if not fname.endswith(".py") or fname.startswith("_"):
            continue
        try:
            spec = importlib.util.spec_from_file_location(
                f"data_handler_{fname[:-3]}", os.path.join(dir_path, fname))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            for h in getattr(mod, "HANDLERS", []):
                if hasattr(h, "extensions") and hasattr(h, "build_index") and hasattr(h, "query"):
                    register(h)
                    loaded.append(getattr(h, "name", fname))
        except Exception as e:
            print(f"[data_handlers] failed to load {fname}: {e}")
    return loaded


# --- built-in: tabular files (.csv/.tsv) via sqlite ------------------------
def _safe_col(name: str, i: int) -> str:
    cleaned = "".join(c if c.isalnum() else "_" for c in name.strip()).strip("_")
    return cleaned or f"col{i}"


class TabularHandler(DataHandler):
    """Index a CSV/TSV into SQLite so it can be queried with SQL instead of
    grepped. Demonstrates the data-handler pattern with zero external deps."""

    name = "tabular"
    extensions = {".csv", ".tsv"}

    def build_index(self, path: str, index_dir: str) -> None:
        import csv
        import sqlite3
        delim = "\t" if path.lower().endswith(".tsv") else ","
        con = sqlite3.connect(os.path.join(index_dir, "data.db"))
        try:
            with open(path, newline="", encoding="utf-8", errors="ignore") as f:
                reader = csv.reader(f, delimiter=delim)
                headers = next(reader, [])
                cols = [_safe_col(h, i) for i, h in enumerate(headers)] or ["col0"]
                con.execute(f"CREATE TABLE data ({', '.join(c + ' TEXT' for c in cols)})")
                con.execute("CREATE TABLE _meta (cols TEXT)")
                con.execute("INSERT INTO _meta VALUES (?)", (",".join(cols),))
                ins = f"INSERT INTO data VALUES ({', '.join('?' * len(cols))})"
                batch = []
                for row in reader:
                    row = (list(row) + [""] * len(cols))[: len(cols)]
                    batch.append(row)
                    if len(batch) >= 5000:
                        con.executemany(ins, batch)
                        batch = []
                if batch:
                    con.executemany(ins, batch)
            con.commit()
        finally:
            con.close()

    def query(self, path: str, index_dir: str, request: str) -> str:
        import sqlite3
        con = sqlite3.connect(os.path.join(index_dir, "data.db"))
        try:
            cols = con.execute("SELECT cols FROM _meta").fetchone()[0].split(",")
            req = (request or "").strip()
            if req.lower() in ("", "schema", "columns", "info"):
                n = con.execute("SELECT COUNT(*) FROM data").fetchone()[0]
                return (f"Table `data`: {n} rows. Columns: {', '.join(cols)}.\n"
                        f"Query by passing SQLite SELECT, e.g. "
                        f"\"SELECT * FROM data WHERE {cols[0]}='x' LIMIT 20\".")
            if not req.lower().lstrip("( ").startswith("select"):
                return "Only SELECT queries are allowed. Send 'schema' to see columns."
            cur = con.execute(req)
            headers = [d[0] for d in cur.description] if cur.description else []
            rows = cur.fetchmany(50)
            if not rows:
                return "(no rows)"
            return "\n".join([" | ".join(headers)]
                             + [" | ".join(str(c) for c in r) for r in rows])
        except sqlite3.Error as e:
            return f"SQL error: {e}. Send 'schema' to see columns."
        finally:
            con.close()


register(TabularHandler())
register(liberty.LibertyHandler())
load_custom()
