"""Self-contained Liberty (.lib) indexer — no external pipeline, no extra deps.

Liberty timing libraries are huge, deeply-nested structured files you can't grep
usefully. This module streams the file (so it handles multi-GB libs without
loading them into memory), extracts the structure that matters for lookups —
library attrs, cells, and pins — and writes it into a SQLite database that the
agent can then query with SQL via the `query_file` tool.

Liberty grammar we handle:
    group:            name (args) { ... }       e.g. cell (INVX1) { ... }
    simple attribute: name : value ;            e.g. area : 0.52 ;
    complex attribute:name (args) ;             e.g. values ("...","...") ;  (skipped)
    plus /* block comments */ and "quoted strings".

We index simple attributes at cell and pin scope (area, leakage, direction,
capacitance, ...); deeper groups (timing, internal_power, LUTs) are walked for
structure but their bulky tables are not stored.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3

# A token is a quoted string, a single punctuation char, or a run of other chars.
_TOKEN_RE = re.compile(r'"(?:[^"\\]|\\.)*"|[{}();:,]|[^\s{}();:,]+')


def _iter_tokens(path: str):
    """Yield Liberty tokens from a file, streaming line by line and stripping
    /* ... */ comments (which may span lines)."""
    in_comment = False
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts, i = [], 0
            while i < len(line):
                if in_comment:
                    end = line.find("*/", i)
                    if end == -1:
                        i = len(line)
                    else:
                        i, in_comment = end + 2, False
                    continue
                start = line.find("/*", i)
                if start == -1:
                    parts.append(line[i:])
                    break
                parts.append(line[i:start])
                i, in_comment = start + 2, True
            for m in _TOKEN_RE.finditer("".join(parts)):
                yield m.group(0)


class _PushBack:
    """One-token-lookahead wrapper around the token generator."""

    def __init__(self, it):
        self._it = it
        self._buf = None

    def next(self):
        if self._buf is not None:
            tok, self._buf = self._buf, None
            return tok
        return next(self._it, None)

    def push(self, tok):
        self._buf = tok


def _clean(s: str) -> str:
    return s.strip().strip('"').strip()


def parse(path: str, on_cell, on_lib) -> None:
    """Stream-parse a .lib. Calls on_cell(cell_group) when each cell closes and
    on_lib(library_group) at the end. A group is a dict
    {type, name, attrs, children}; nested groups (pin -> timing -> cell_rise...)
    hang off `children`, and complex attributes (e.g. LUT `values`) are captured
    in `attrs`. Cells are emitted and dropped as they close, so only one cell's
    subtree is in memory at a time (handles multi-GB libs)."""
    toks = _PushBack(_iter_tokens(path))
    stack: list[dict] = []

    while True:
        tok = toks.next()
        if tok is None:
            break
        if tok == "}":
            if not stack:
                continue
            grp = stack.pop()
            if grp["type"] == "cell":
                on_cell(grp)                       # full subtree, then dropped
            elif grp["type"] == "library":
                on_lib(grp)
            elif stack and stack[-1]["type"] != "library":
                stack[-1]["children"].append(grp)  # nest under cell/pin/timing
            continue
        if tok in ("{", "}", "(", ")", ":", ";", ","):
            continue  # stray punctuation

        name = tok.lower()
        nxt = toks.next()
        if nxt is None:
            break

        if nxt == "(":  # group header or complex attribute
            depth, args = 1, []
            while True:
                t = toks.next()
                if t is None:
                    break
                if t == "(":
                    depth += 1
                elif t == ")":
                    depth -= 1
                    if depth == 0:
                        break
                else:
                    args.append(t)
            after = toks.next()
            if after == "{":
                stack.append({"type": name, "name": _clean(" ".join(args)),
                              "attrs": {}, "children": []})
            else:  # complex attribute, e.g. values("...","...") ;
                if stack:
                    stack[-1]["attrs"][name] = _clean(" ".join(args))
                if after is not None and after != ";":
                    toks.push(after)
        elif nxt == ":":  # simple attribute
            val = []
            while True:
                t = toks.next()
                if t is None or t == ";":
                    break
                val.append(t)
            if stack:
                stack[-1]["attrs"][name] = _clean(" ".join(val))
        elif nxt == "{":  # group with no args
            stack.append({"type": name, "name": "", "attrs": {}, "children": []})
        elif nxt != ";":
            toks.push(nxt)


_NUM_RE = re.compile(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?")
_LUT_TYPES = {"cell_rise", "cell_fall", "rise_transition", "fall_transition",
              "rise_constraint", "fall_constraint"}


def _nums(s: str) -> list[float]:
    return [float(x) for x in _NUM_RE.findall(s or "")]


def _simple(attrs: dict) -> dict:
    """Drop bulky captured values (e.g. LUT strings) from an attrs dict before
    storing it as JSON."""
    return {k: v for k, v in attrs.items() if len(str(v)) <= 200}


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _lin(x1, y1, x2, y2, x0):
    return (y1 + y2) / 2 if x2 == x1 else y1 + (y2 - y1) * (x0 - x1) / (x2 - x1)


def interp_extrap(points: list[tuple], x0: float) -> tuple[float, str]:
    """Piecewise-linear interpolation within the data range, linear extrapolation
    outside it. `points` = [(x, y), ...]. Returns (estimate, how)."""
    pts = sorted(set(points))
    if len(pts) == 1:
        return pts[0][1], "single point (no inter/extrapolation possible)"
    xs = [p[0] for p in pts]
    if x0 < xs[0]:
        return _lin(*pts[0], *pts[1], x0), "extrapolated (below characterized range)"
    if x0 > xs[-1]:
        return _lin(*pts[-2], *pts[-1], x0), "extrapolated (above characterized range)"
    for i in range(len(pts) - 1):
        if xs[i] <= x0 <= xs[i + 1]:
            return _lin(*pts[i], *pts[i + 1], x0), "interpolated"
    return pts[-1][1], "interpolated"


_V_RE = re.compile(r"(\d+)p(\d+)v", re.I)        # 0p72v -> 0.72
_T_RE = re.compile(r"(m|n)?(\d+)c(?:\b|_)", re.I)  # m40c -> -40, 125c -> 125


def _from_filename(path: str, axis: str):
    """Fallback: read the operating point from common PDK file naming."""
    name = os.path.basename(path).lower()
    if axis == "voltage":
        m = _V_RE.search(name)
        return float(f"{m.group(1)}.{m.group(2)}") if m else None
    m = _T_RE.search(name)
    if m:
        t = float(m.group(2))
        return -t if m.group(1) else t
    return None


class LibertyHandler:
    """Built-in data handler for .lib files. Indexes cells/pins into SQLite."""

    name = "liberty"
    extensions = {".lib"}

    def _db(self, index_dir: str) -> str:
        return os.path.join(index_dir, "lib.db")

    def build_index(self, path: str, index_dir: str) -> None:
        con = sqlite3.connect(self._db(index_dir))
        try:
            con.execute("CREATE TABLE library(name TEXT, attrs TEXT)")
            con.execute("CREATE TABLE cells(name TEXT, area REAL, leakage REAL, attrs TEXT)")
            con.execute("CREATE TABLE pins(cell TEXT, name TEXT, direction TEXT, "
                        "capacitance REAL, attrs TEXT)")
            con.execute("CREATE TABLE timing(cell TEXT, pin TEXT, related_pin TEXT, "
                        "arc TEXT, vmin REAL, vmax REAL, vmean REAL, n INTEGER)")
            cells: list = []
            pins: list = []
            timing: list = []
            libs: list = []

            def flush():
                if cells:
                    con.executemany("INSERT INTO cells VALUES (?,?,?,?)", cells)
                    cells.clear()
                if pins:
                    con.executemany("INSERT INTO pins VALUES (?,?,?,?,?)", pins)
                    pins.clear()
                if timing:
                    con.executemany("INSERT INTO timing VALUES (?,?,?,?,?,?,?,?)", timing)
                    timing.clear()

            def on_cell(cell):
                cname, ca = cell["name"], cell["attrs"]
                cells.append((cname, _f(ca.get("area")),
                              _f(ca.get("cell_leakage_power")), json.dumps(_simple(ca))))
                for ch in cell["children"]:
                    if ch["type"] != "pin":
                        continue
                    pa = ch["attrs"]
                    pins.append((cname, ch["name"], pa.get("direction"),
                                 _f(pa.get("capacitance")), json.dumps(_simple(pa))))
                    for tg in ch["children"]:
                        if tg["type"] != "timing":
                            continue
                        related = tg["attrs"].get("related_pin", "")
                        for lut in tg["children"]:
                            if lut["type"] not in _LUT_TYPES:
                                continue
                            vals = _nums(lut["attrs"].get("values", ""))
                            if not vals:
                                continue
                            timing.append((cname, ch["name"], related, lut["type"],
                                           min(vals), max(vals),
                                           sum(vals) / len(vals), len(vals)))
                if len(cells) >= 1000:
                    flush()

            def on_lib(lib):
                libs.append((lib["name"], json.dumps(_simple(lib["attrs"]))))

            parse(path, on_cell, on_lib)
            flush()
            if libs:
                con.executemany("INSERT INTO library VALUES (?,?)", libs)
            con.execute("CREATE INDEX idx_cells_name ON cells(name)")
            con.execute("CREATE INDEX idx_pins_cell ON pins(cell)")
            con.execute("CREATE INDEX idx_timing_cell ON timing(cell, pin)")
            con.commit()
        finally:
            con.close()

    # --- query: high-level verbs + SQL fallback ---------------------------
    _HELP = ("Liberty commands: 'cells' (list cells), 'cells like INV%' (filter), "
             "'cell NAME' (one cell's attributes + pins), 'attributes' (all "
             "attribute names), 'attributes NAME' (one cell's attributes), "
             "'pins NAME' (a cell's pins), or a raw 'SELECT ...'. To compare two "
             "libraries use the compare_files tool.")

    def query(self, path: str, index_dir: str, request: str) -> str:
        con = sqlite3.connect(self._db(index_dir))
        try:
            r = (request or "").strip()
            if r.lower().startswith("list "):
                r = r[5:].strip()
            low = r.lower()
            parts = r.split()
            verb = parts[0].lower() if parts else ""
            arg = parts[1] if len(parts) > 1 else None

            if low in ("", "schema", "tables", "info", "help"):
                return self._schema(con)
            if verb == "cells":
                return self._list_cells(con, parts[1:])
            if verb == "cell" and arg:
                return self._cell_detail(con, arg)
            if verb in ("attributes", "attrs"):
                return self._cell_attrs(con, arg) if arg else self._attr_keys(con)
            if verb == "pins":
                return self._list_pins(con, arg)
            if verb == "timing" and arg:
                return self._list_timing(con, arg)
            if low.lstrip("( ").startswith(("select", "with")):
                return self._sql(con, r)
            return "Unrecognized request. " + self._HELP
        except sqlite3.Error as e:
            return f"error: {e}. {self._HELP}"
        finally:
            con.close()

    def _schema(self, con) -> str:
        out = []
        for t in ("library", "cells", "pins", "timing"):
            cols = [c[1] for c in con.execute(f"PRAGMA table_info({t})")]
            n = con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            out.append(f"- {t}({', '.join(cols)}) — {n} rows")
        return ("Liberty index (attrs columns hold JSON of all simple attributes):\n"
                + "\n".join(out) + "\n" + self._HELP)

    def _list_cells(self, con, rest: list[str]) -> str:
        where, params, limit = "", [], 500
        i = 0
        while i < len(rest):
            w = rest[i].lower()
            if w == "like" and i + 1 < len(rest):
                where = "WHERE name LIKE ?"
                params.append(rest[i + 1])
                i += 2
            elif w.isdigit():
                limit = int(w)
                i += 1
            else:
                i += 1
        total = con.execute("SELECT COUNT(*) FROM cells").fetchone()[0]
        rows = con.execute(f"SELECT name, area, leakage FROM cells {where} "
                           f"ORDER BY name LIMIT ?", params + [limit]).fetchall()
        head = f"{len(rows)} of {total} cells:"
        body = "\n".join(f"- {n}  area={a}  leakage={lk}" for n, a, lk in rows)
        return head + "\n" + body + ("\n… (raise the limit to see more)"
                                     if len(rows) < total else "")

    def _cell_detail(self, con, name: str) -> str:
        row = con.execute("SELECT name, attrs FROM cells WHERE name=? COLLATE NOCASE "
                          "OR name LIKE ? LIMIT 1", [name, name]).fetchone()
        if not row:
            return f"No cell named {name!r}."
        attrs = json.loads(row[1] or "{}")
        pins = con.execute("SELECT name, direction, capacitance FROM pins WHERE cell=?",
                           [row[0]]).fetchall()
        lines = [f"cell {row[0]}:"]
        lines += [f"  {k} = {v}" for k, v in sorted(attrs.items())]
        lines.append(f"  pins ({len(pins)}):")
        lines += [f"    {n}  dir={d}  cap={c}" for n, d, c in pins]
        return "\n".join(lines)

    def _cell_attrs(self, con, name: str) -> str:
        row = con.execute("SELECT name, attrs FROM cells WHERE name=? COLLATE NOCASE "
                          "OR name LIKE ? LIMIT 1", [name, name]).fetchone()
        if not row:
            return f"No cell named {name!r}."
        attrs = json.loads(row[1] or "{}")
        return f"Attributes of {row[0]}:\n" + "\n".join(
            f"  {k} = {v}" for k, v in sorted(attrs.items()))

    def _attr_keys(self, con) -> str:
        from collections import Counter
        cell_keys: Counter = Counter()
        pin_keys: Counter = Counter()
        for (a,) in con.execute("SELECT attrs FROM cells"):
            cell_keys.update(json.loads(a or "{}").keys())
        for (a,) in con.execute("SELECT attrs FROM pins"):
            pin_keys.update(json.loads(a or "{}").keys())
        def fmt(c):
            return ", ".join(f"{k} ({n})" for k, n in c.most_common())
        return (f"Cell attributes: {fmt(cell_keys) or '—'}\n"
                f"Pin attributes: {fmt(pin_keys) or '—'}")

    def _list_pins(self, con, cell: str | None) -> str:
        if cell:
            rows = con.execute("SELECT name, direction, capacitance FROM pins "
                               "WHERE cell=? COLLATE NOCASE", [cell]).fetchall()
            if not rows:
                return f"No pins for cell {cell!r}."
            return f"Pins of {cell}:\n" + "\n".join(
                f"- {n}  dir={d}  cap={c}" for n, d, c in rows)
        n = con.execute("SELECT COUNT(*) FROM pins").fetchone()[0]
        return f"{n} pins total. Use 'pins CELLNAME' to list a cell's pins."

    def _list_timing(self, con, cell: str) -> str:
        rows = con.execute("SELECT pin, related_pin, arc, vmin, vmax FROM timing "
                           "WHERE cell=? COLLATE NOCASE", [cell]).fetchall()
        if not rows:
            return (f"No timing arcs indexed for {cell!r}. "
                    "(Only cell_rise/fall, rise/fall_transition, *_constraint LUTs are kept.)")
        lines = [f"Timing arcs of {cell} (min/max over each LUT):"]
        lines += [f"- pin {p} <- {rp or '?'}  {a}: min={mn:g} max={mx:g}"
                  for p, rp, a, mn, mx in rows]
        lines.append("Trend a delay across corners with attribute "
                     "'timing:PIN:ARC' (e.g. timing:Y:cell_rise).")
        return "\n".join(lines)

    def _sql(self, con, req: str) -> str:
        cur = con.execute(req)
        headers = [d[0] for d in cur.description] if cur.description else []
        rows = cur.fetchmany(50)
        if not rows:
            return "(no rows)"
        return "\n".join([" | ".join(headers)]
                         + [" | ".join(str(c) for c in r) for r in rows])

    # --- compare two liberty libraries ------------------------------------
    def compare(self, path_a, dir_a, path_b, dir_b, request: str) -> str:
        a_name, b_name = os.path.basename(path_a), os.path.basename(path_b)
        ca = sqlite3.connect(self._db(dir_a))
        cb = sqlite3.connect(self._db(dir_b))
        try:
            cells_a = self._cells_dict(ca)
            cells_b = self._cells_dict(cb)
            set_a, set_b = set(cells_a), set(cells_b)
            common = set_a & set_b

            r = (request or "").strip()
            if r.lower().startswith("compare "):
                r = r[8:].strip()
            parts = r.split()
            verb = parts[0].lower() if parts else ""
            arg = parts[1] if len(parts) > 1 else None

            if verb == "cell" and arg:
                return self._compare_one_cell(arg, cells_a, cells_b, a_name, b_name)
            if verb in ("attr", "attribute") and arg:
                return self._compare_attr(arg.lower(), common, cells_a, cells_b, a_name, b_name)
            if verb in ("area", "leakage"):
                return self._compare_attr(verb, common, cells_a, cells_b, a_name, b_name)
            return self._compare_summary(set_a, set_b, common, cells_a, cells_b, a_name, b_name)
        finally:
            ca.close()
            cb.close()

    # friendly attribute aliases users may type in compare requests
    _ATTR_ALIAS = {"leakage": "cell_leakage_power"}

    @staticmethod
    def _cells_dict(con) -> dict:
        d = {}
        for name, area, leakage, attrs in con.execute(
                "SELECT name, area, leakage, attrs FROM cells"):
            a = json.loads(attrs or "{}")
            a.setdefault("area", area)  # area is a real attr; ensure present
            d[name] = a
        return d

    @staticmethod
    def _cap(items, n=40):
        items = list(items)
        extra = f" … (+{len(items) - n} more)" if len(items) > n else ""
        return ", ".join(items[:n]) + extra

    def _compare_summary(self, set_a, set_b, common, ca, cb, an, bn) -> str:
        only_a = sorted(set_a - set_b)
        only_b = sorted(set_b - set_a)
        area_changed = []
        for c in common:
            va, vb = _f(ca[c].get("area")), _f(cb[c].get("area"))
            if va is not None and vb is not None and va != vb:
                area_changed.append((c, va, vb))
        lines = [
            f"Comparing A={an} vs B={bn}",
            f"- cells: {len(set_a)} in A, {len(set_b)} in B, {len(common)} common",
            f"- only in A ({len(only_a)}): {self._cap(only_a)}",
            f"- only in B ({len(only_b)}): {self._cap(only_b)}",
            f"- cells with different area ({len(area_changed)}): "
            + self._cap([f"{c} {va}->{vb}" for c, va, vb in area_changed[:40]]),
            "Drill in: compare_files(..., 'cell NAME') or '<attr>' (e.g. 'leakage').",
        ]
        return "\n".join(lines)

    def _compare_attr(self, key, common, ca, cb, an, bn) -> str:
        key = self._ATTR_ALIAS.get(key, key)
        changed = []
        for c in sorted(common):
            va, vb = ca[c].get(key), cb[c].get(key)
            fa, fb = _f(va), _f(vb)
            if fa is not None and fb is not None:
                if fa != fb:
                    changed.append(f"{c}: {fa} -> {fb} (Δ {fb - fa:+.4g})")
            elif str(va) != str(vb):
                changed.append(f"{c}: {va} -> {vb}")
        if not changed:
            return f"No differences in '{key}' across {len(common)} common cells (A={an}, B={bn})."
        return (f"'{key}' differs in {len(changed)} of {len(common)} common cells "
                f"(A={an} -> B={bn}):\n" + "\n".join("- " + c for c in changed[:80]))

    def _compare_one_cell(self, name, ca, cb, an, bn) -> str:
        a = {k: v for k, v in (ca.get(name) or {}).items()}
        b = {k: v for k, v in (cb.get(name) or {}).items()}
        if not a and not b:
            return f"Cell {name!r} not found in either library."
        if not a:
            return f"Cell {name!r} only in B={bn}."
        if not b:
            return f"Cell {name!r} only in A={an}."
        keys = sorted(set(a) | set(b))
        diffs = [f"  {k}: {a.get(k)} -> {b.get(k)}" for k in keys if str(a.get(k)) != str(b.get(k))]
        if not diffs:
            return f"Cell {name}: identical attributes in A={an} and B={bn}."
        return f"Cell {name} differences (A={an} -> B={bn}):\n" + "\n".join(diffs)

    # --- trends + interpolation/extrapolation across many libraries -------
    def _op_value(self, con, nom_key: str, path: str, axis: str):
        row = con.execute("SELECT attrs FROM library LIMIT 1").fetchone()
        if row:
            v = _f(json.loads(row[0] or "{}").get(nom_key))
            if v is not None:
                return v
        return _from_filename(path, axis)  # fallback to PDK file naming

    def _cell_value(self, con, cell: str, attr: str):
        attr = self._ATTR_ALIAS.get(attr.lower(), attr.lower())
        row = con.execute("SELECT area, leakage, attrs FROM cells WHERE name=? "
                          "COLLATE NOCASE OR name LIKE ? LIMIT 1", [cell, cell]).fetchone()
        if not row:
            return None
        area, leak, attrs = row
        if attr == "area":
            return _f(area)
        a = json.loads(attrs or "{}")
        if attr == "cell_leakage_power":
            return _f(leak) if leak is not None else _f(a.get(attr))
        return _f(a.get(attr))

    def _metric_value(self, con, cell: str, attribute: str):
        """Resolve a metric to a number. Supports cell-level attrs, plus
        'pin:PIN:attr' (e.g. pin:A:capacitance) and
        'timing:PIN:ARC[:agg]' (agg = max|min|mean, default max)."""
        attribute = (attribute or "").strip()
        low = attribute.lower()
        if low.startswith("pin:"):
            parts = attribute.split(":")
            pin = parts[1] if len(parts) > 1 else ""
            attr = (parts[2] if len(parts) > 2 else "capacitance").lower()
            attr = self._ATTR_ALIAS.get(attr, attr)
            row = con.execute("SELECT capacitance, attrs FROM pins WHERE cell=? "
                              "COLLATE NOCASE AND name=? COLLATE NOCASE LIMIT 1",
                              [cell, pin]).fetchone()
            if not row:
                return None
            if attr == "capacitance":
                return _f(row[0])
            return _f(json.loads(row[1] or "{}").get(attr))
        if low.startswith("timing:"):
            parts = attribute.split(":")
            pin = parts[1] if len(parts) > 1 else ""
            arc = parts[2].lower() if len(parts) > 2 else ""
            agg = parts[3].lower() if len(parts) > 3 else "max"
            col = {"max": "vmax", "min": "vmin", "mean": "vmean"}.get(agg, "vmax")
            fn = {"max": "MAX", "min": "MIN", "mean": "AVG"}.get(agg, "MAX")
            q = f"SELECT {fn}({col}) FROM timing WHERE cell=? COLLATE NOCASE AND " \
                f"pin=? COLLATE NOCASE"
            params = [cell, pin]
            if arc:
                q += " AND arc=? COLLATE NOCASE"
                params.append(arc)
            row = con.execute(q, params).fetchone()
            return _f(row[0]) if row else None
        return self._cell_value(con, cell, attribute)

    def trend(self, files: list[tuple], cell: str, attribute: str,
              axis: str, at) -> str:
        """files = [(path, index_dir), ...]. Build (axis_value, attr_value) series
        across libraries, show the trend, and inter/extrapolate to `at` if given."""
        axis = (axis or "voltage").lower()
        nom_key = {"voltage": "nom_voltage", "temperature": "nom_temperature"}.get(axis)
        if not nom_key:
            return "axis must be 'voltage' or 'temperature'."
        attr = attribute  # may be a cell attr, 'pin:PIN:attr', or 'timing:PIN:ARC'

        series, skipped = [], []
        for path, index_dir in files:
            con = sqlite3.connect(self._db(index_dir))
            try:
                x = self._op_value(con, nom_key, path, axis)
                y = self._metric_value(con, cell, attr)
            finally:
                con.close()
            label = os.path.basename(path)
            if x is None or y is None:
                skipped.append(f"{label} ({axis}={x}, {attr}={y})")
            else:
                series.append((x, y, label))

        if not series:
            return (f"No data points for cell {cell!r} / attribute {attr!r} along "
                    f"{axis}. Skipped: {', '.join(skipped) or 'none'}.")
        series.sort()
        lines = [f"Trend of {attr} for cell {cell} vs {axis} ({len(series)} corners):"]
        lines += [f"  {axis}={x:g}: {attr}={y:g}   [{lbl}]" for x, y, lbl in series]

        if len(series) >= 2 and series[0][0] != series[-1][0]:
            (x0, y0), (x1, y1) = series[0][:2], series[-1][:2]
            slope = (y1 - y0) / (x1 - x0)
            pct = (y1 - y0) / y0 * 100 if y0 else float("nan")
            lines.append(f"  range: {attr} {y0:g} -> {y1:g} over {axis} {x0:g} -> "
                         f"{x1:g}  (slope {slope:+.4g}/{axis}, {pct:+.1f}% overall)")
        if at is not None:
            est, how = interp_extrap([(x, y) for x, y, _ in series], at)
            lines.append(f"  estimate at {axis}={at:g}: {attr} ≈ {est:.6g}  ({how})")
        if skipped:
            lines.append(f"  (skipped {len(skipped)}: {', '.join(skipped)})")
        return "\n".join(lines)
