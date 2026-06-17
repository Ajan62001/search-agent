"""A search agent that finds files and content by driving read-only Linux commands,
reads text out of images/PDFs via OCR, and writes itself notes so repeat searches
get faster.

Usage:
    python agent.py                  # interactive chat window (Textual TUI)
    python agent.py "find the scanned invoice that mentions 'Acme'"   # one-shot
    python agent.py --init [DIR]     # build/refresh the workspace map
"""
from __future__ import annotations

import os
import sys

from rich.console import Console
from rich.panel import Panel

from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

import config
import data_handlers
import indexer
import knowledge
import notes
import profile
from executor import run, truncate
from ocr import ocr_file

console = Console()

APP_NAME = "search_agent"
USER_ID = "user"


def system_prompt() -> str:
    base = f"""You are a file-search assistant on a Linux machine. You answer the \
user's question by running read-only shell commands (the `search` tool), reading \
text out of images and PDFs (the `ocr` tool), and reasoning about the results.

You work with TWO kinds of data:
- PROJECT DATA — the current directory: {config.MAIN_DIR}. This is the user's \
working data and can be HUGE (terabytes). `search` commands run here, so `find .` \
and `grep -r 'x' .` search it. Find files with `find`; grep text files directly. \
It is NOT fully pre-indexed — never try to read everything.
- KNOWLEDGE BASE — stable reference documents at: {config.KNOWLEDGE_DIR}, fully \
content-indexed. Search it with an absolute path, e.g. \
`find {config.KNOWLEDGE_DIR} -iname '*.pdf'`, or with `search_documents`.

Some files CANNOT be grepped and need a dedicated index + query tool — e.g. \
Liberty .lib, large CSV/TSV (handlers: \
{', '.join(sorted(data_handlers.handled_extensions())) or 'none'}). Do NOT grep these.
- `query_file(path, request)` queries ONE such file. For Liberty .lib, request can \
be a high-level command: "cells", "cells like INV%", "cell NAME" (attributes + \
pins), "attributes", "pins NAME", or a raw "SELECT ...". Prefer the named \
commands over SQL. Send "schema" first if unsure.
- `compare_files(path_a, path_b, request)` compares TWO files of the same type — \
e.g. two .lib corners/versions: request "summary" (added/removed cells + area \
changes), "cells", an attribute name like "leakage", or "cell NAME".
- `liberty_trend(paths, cell, attribute, axis, at)` trends a metric across MANY \
.lib corners (paths = glob/dir/list) along voltage or temperature, and \
interpolates/extrapolates to `at` if given. attribute can be a cell attr \
("area", "leakage"), a pin attr ("pin:A:capacitance"), or a timing arc \
("timing:Y:cell_rise"). Use the query_file 'pins NAME' / 'timing NAME' commands \
first to discover pin and arc names.

Rules:
- `search` can ONLY use these commands: {', '.join(sorted(config.ALLOWED_COMMANDS))}.
  Pipe with `|`. NO writing, deleting, redirection (>), chaining (;, &&), or $(...).
- Default to the main focus; consult the knowledge base when the question is about \
reference material or you don't find it in the main dir.
- Find files with `find` (`-iname`, `-mtime -N`, `-size`). Search text-file \
contents with `grep -r 'pattern' .`.
- To find WHICH document (PDF/image/text) mentions something, use the \
`search_documents` tool — it searches a prebuilt index of document *contents* and \
is much faster than OCR'ing files one by one. (If the index is empty, tell the \
user to run /init.)
- NEVER grep/cat/head a PDF or image file — they are binary and unreadable that \
way. To read the full text of ONE specific .pdf or image (title, body, invoices, \
receipts, scans), call the `ocr` tool with its path. OCR is cached, so re-reading \
a file is cheap.
- When you learn a durable fact that will speed up future searches — e.g. where a \
kind of file lives, or a folder's purpose — call `remember` to save it. Do NOT \
remember one-off answers or anything that changes often.
- To run a command you MUST call the `search` tool. NEVER write a command in your \
text reply — text is only for the final answer.
- This is a conversation; the user may refer back to earlier results. When you \
have enough information, STOP calling tools and reply in plain text, citing the \
file paths you found."""
    return (base + "\n" + knowledge.knowledge_for_prompt()
            + "\n" + indexer.index_for_prompt()
            + "\n" + profile.profile_for_prompt()
            + "\n" + notes.notes_for_prompt())


def tool_label(name: str, args: dict) -> str:
    """Short human-readable description of a tool call, for display."""
    if name == "search":
        return "$ " + args.get("command", "")
    if name == "ocr":
        return "ocr " + args.get("path", "")
    if name == "search_documents":
        return "search_documents: " + args.get("query", "")
    if name == "query_file":
        return f"query_file {args.get('path', '')} :: {args.get('request', '')}"
    if name == "compare_files":
        return (f"compare_files {args.get('path_a', '')} vs {args.get('path_b', '')} "
                f":: {args.get('request', '')}")
    if name == "liberty_trend":
        return (f"liberty_trend {args.get('cell', '')}.{args.get('attribute', '')} "
                f"vs {args.get('axis', 'voltage')} @ {args.get('at', '') or '-'}")
    if name == "remember":
        return "remember: " + args.get("note", "")
    return f"{name}({args})"


def run_tool(name: str, args: dict) -> tuple[str, bool]:
    """Execute a tool call. Pure: returns (output, ok), no rendering."""
    if name == "search":
        res = run(args.get("command", ""))
        return res.output, res.ok
    if name == "ocr":
        out = truncate(ocr_file(args.get("path", "")))
        return out, not out.startswith("ERROR")
    if name == "search_documents":
        out = truncate(indexer.search_index(args.get("query", "")))
        return out, True
    if name == "query_file":
        out = truncate(data_handlers.query_file(args.get("path", ""),
                                                args.get("request", "")))
        return out, not out.startswith("ERROR")
    if name == "compare_files":
        out = truncate(data_handlers.compare_files(args.get("path_a", ""),
                                                   args.get("path_b", ""),
                                                   args.get("request", "")))
        return out, not out.startswith("ERROR")
    if name == "liberty_trend":
        out = truncate(data_handlers.liberty_trend(
            args.get("paths", ""), args.get("cell", ""), args.get("attribute", ""),
            args.get("axis", "voltage"), args.get("at", "")))
        return out, not out.startswith(("ERROR", "No "))
    if name == "remember":
        return notes.add_note(args.get("note", "")), True
    return f"unknown tool {name!r}", False


# --- Tools as plain functions; ADK builds the schema from signature + docstring.
# Each returns {"ok", "result"} so the model (and our UI) sees a clear payload.

def search(command: str) -> dict:
    """Run one read-only Linux search command (find/grep/ls/du/...) and return its
    output. Pipes with `|` are allowed; no writing/redirection/chaining.

    Args:
        command: The shell command, e.g. "find . -iname '*.pdf' -mtime -7".
    """
    out, ok = run_tool("search", {"command": command})
    return {"ok": ok, "result": out}


def ocr(path: str) -> dict:
    """Extract the full text of ONE image or PDF (handles scanned PDFs). Use to
    read the contents of a specific picture/scan. Result is cached.

    Args:
        path: Path to the image or PDF file.
    """
    out, ok = run_tool("ocr", {"path": path})
    return {"ok": ok, "result": out}


def search_documents(query: str) -> dict:
    """Search the prebuilt index of document CONTENTS (PDFs, images, text files)
    for a word or phrase, returning matching documents with snippets. Use this to
    find WHICH document mentions something.

    Args:
        query: Word or phrase to look for.
    """
    out, ok = run_tool("search_documents", {"query": query})
    return {"ok": ok, "result": out}


def query_file(path: str, request: str) -> dict:
    """Query a data file that needs its own index (Liberty .lib, CSV/TSV, ...)
    instead of grepping. Builds a per-file index on first use (cached).

    For Liberty .lib files, request can be a high-level command:
      "schema", "cells", "cells like INV%", "cell INVX1" (its attributes + pins),
      "attributes" (all attribute names), "attributes INVX1", "pins INVX1",
      or a raw "SELECT ...". Send "schema" first if unsure.

    Args:
        path: Path to the data file.
        request: A command (e.g. "cells", "cell NAME") or an SQL SELECT.
    """
    out, ok = run_tool("query_file", {"path": path, "request": request})
    return {"ok": ok, "result": out}


def compare_files(path_a: str, path_b: str, request: str) -> dict:
    """Compare two data files of the same type — e.g. two Liberty .lib libraries
    (corners/versions): which cells were added/removed and which attributes changed.

    For Liberty, request can be:
      "" or "summary" (added/removed cells + area changes), "cells" (full
      added/removed lists), "area"/"leakage"/an attribute name (per-cell diffs of
      that attribute), or "cell NAME" (full attribute diff of one cell).

    Args:
        path_a: First file.
        path_b: Second file.
        request: What to compare (see above).
    """
    out, ok = run_tool("compare_files",
                       {"path_a": path_a, "path_b": path_b, "request": request})
    return {"ok": ok, "result": out}


def liberty_trend(paths: str, cell: str, attribute: str,
                  axis: str = "voltage", at: str = "") -> dict:
    """Trend a Liberty cell attribute across multiple .lib corners and optionally
    interpolate/extrapolate to a target operating point. Use for questions like
    "how does INVX1 leakage change with voltage" or "estimate area at 0.8V".

    Args:
        paths: the .lib files — a glob (e.g. "corners/*.lib"), a directory, or a
            comma/space separated list of paths.
        cell: cell name (e.g. INVX1).
        attribute: what to trend —
            cell-level: "area", "leakage", or another cell attribute name;
            pin-level: "pin:PIN:attr" e.g. "pin:A:capacitance";
            timing:    "timing:PIN:ARC" e.g. "timing:Y:cell_rise" (worst-case;
                       append ":mean" or ":min" to change the aggregation).
        axis: "voltage" or "temperature" (x-axis; uses each lib's nominal value,
            falling back to the value in the filename).
        at: optional target axis value to estimate (interpolated within the
            characterized range, extrapolated outside it).
    """
    out, ok = run_tool("liberty_trend", {"paths": paths, "cell": cell,
                                         "attribute": attribute, "axis": axis, "at": at})
    return {"ok": ok, "result": out}


def remember(note: str) -> dict:
    """Save a durable fact to speed up future searches (e.g. "invoices are in
    ~/work/invoices"). Not for one-off answers or things that change often.

    Args:
        note: The fact to remember, one sentence.
    """
    out, ok = run_tool("remember", {"note": note})
    return {"ok": ok, "result": out}


class ChatAgent:
    """Multi-turn agent powered by Google ADK driving local Ollama via LiteLLM.

    ADK owns the agent loop and session (conversation history), so the user can
    refer back to earlier results. UI-agnostic: progress is reported through an
    `emit` callback receiving event tuples:
        ("tool", name, args)      a tool is about to run
        ("result", output, ok)    the tool's output
        ("answer", text)          the final reply for this turn
    """

    def __init__(self) -> None:
        os.environ.setdefault("OLLAMA_API_BASE", config.OLLAMA_HOST)
        agent = LlmAgent(
            name=APP_NAME,
            model=LiteLlm(model=config.LITELLM_MODEL, api_base=config.OLLAMA_HOST),
            # Callable instruction is re-rendered each turn, so /init's new map,
            # index, knowledge and notes are picked up automatically.
            instruction=lambda _ctx: system_prompt(),
            tools=[search, ocr, search_documents, query_file, compare_files,
                   liberty_trend, remember],
            generate_content_config=types.GenerateContentConfig(temperature=0.0),
        )
        # auto_create_session lets runner.run create the session lazily, so we
        # avoid any async setup in __init__ (which would break under a live loop).
        self.runner = Runner(app_name=APP_NAME, agent=agent,
                             session_service=InMemorySessionService(),
                             auto_create_session=True)
        self.session_id = "main"

    def refresh_system_prompt(self) -> None:
        """No-op: the instruction is a callable, so it re-reads profile/index/
        knowledge/notes every turn. Kept for API compatibility with callers."""

    def ask(self, query: str, emit) -> str:
        message = types.Content(role="user", parts=[types.Part(text=query)])
        final = ""
        for event in self.runner.run(user_id=USER_ID, session_id=self.session_id,
                                     new_message=message):
            for call in event.get_function_calls():
                emit(("tool", call.name, dict(call.args or {})))
            for resp in event.get_function_responses():
                payload = resp.response or {}
                text = payload.get("result", payload) if isinstance(payload, dict) else payload
                ok = payload.get("ok", True) if isinstance(payload, dict) else True
                emit(("result", str(text), bool(ok)))
            if event.is_final_response() and event.content and event.content.parts:
                final = "".join(p.text or "" for p in event.content.parts)

        final = final.strip() or "(no answer)"
        emit(("answer", final))
        return final


def _console_emit(event: tuple) -> None:
    """Render agent events to the terminal (used by one-shot CLI mode)."""
    kind = event[0]
    if kind == "tool":
        console.print(f"[dim cyan]{tool_label(event[1], event[2])}[/dim cyan]")
    elif kind == "result":
        text, ok = event[1], event[2]
        style = "green" if ok else "red"
        preview = text if len(text) < 600 else text[:600] + " …"
        console.print(f"[{style}]{preview}[/{style}]\n")
    # "answer" is rendered by the caller as a panel


def answer(query: str) -> str:
    """One-shot convenience: a single turn, rendered to the console."""
    return ChatAgent().ask(query, _console_emit)


def do_init(root: str) -> None:
    console.print(f"[bold]Mapping[/bold] {root} … (this can take a moment)")
    text = profile.write_profile(root)
    console.print(Panel(text, title="workspace profile", border_style="blue"))

    import file_indexers
    console.print(f"[bold]Indexing document contents[/bold] "
                  f"(indexers: {', '.join(file_indexers.registered_names())}) …")
    stats = indexer.build_index()
    breakdown = ", ".join(f"{k}: {v}" for k, v in stats["by_indexer"].items()) or "none"
    console.print(f"[green]Indexed {stats['indexed']} documents ({breakdown}); "
                  f"{stats['skipped']} skipped.[/green]"
                  + (" [yellow](file cap hit)[/yellow]" if stats["truncated"] else ""))
    console.print(f"[dim]Saved to {config.DATA_DIR} — loaded into every run from now on.[/dim]")


def main() -> None:
    args = sys.argv[1:]

    if args and args[0] in ("--init", "init"):
        root = args[1] if len(args) > 1 else config.SEARCH_ROOT
        do_init(os.path.abspath(os.path.expanduser(root)))
        return

    if args and args[0] != "--tui":
        console.print(Panel(answer(" ".join(args)), title="answer", border_style="green"))
        return

    # No args (or --tui): launch the interactive chat window.
    from tui import run_tui
    run_tui()


if __name__ == "__main__":
    main()
