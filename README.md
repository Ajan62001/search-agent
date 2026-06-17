# search agent

A local AI agent that finds files and content by driving **read-only Linux
commands** (`find`, `grep`, `ls`, `du`, ...), reads text out of **images and
PDFs via OCR** (Python libraries — no system tesseract), and writes itself
**notes** so repeat searches get faster. An LLM decides what to do, a sandboxed
executor runs it safely, and the loop repeats until the agent can answer.

The agent loop and conversation/session are handled by the **Google Agent
Development Kit (ADK)**, driving a **local Ollama** model through **LiteLLM** — so
it stays offline and private (no API key, nothing leaves your machine).

It works with **two kinds of data**: the **project data** (the directory you launch
it from — can be terabytes) and a stable **knowledge base** (reference documents).
The knowledge base is fully content-indexed; the huge project data is mapped and
queried on demand. Files that can't be grepped (Liberty `.lib`, large CSVs, ...)
get their own index + query tool. See [Focus directories](#focus-directories) and
[Data handlers](#data-handlers-files-that-need-indexing).

```
query → [LLM picks a tool] → [search | ocr | remember] → [LLM reads result] → … → answer
```

## Setup

```bash
pip install -r requirements.txt     # google-adk, litellm, pymupdf, rapidocr, textual
ollama pull qwen2.5:7b-instruct      # tool-calling model (default); keep `ollama serve` running
```

The loop runs on **Google ADK** with **LiteLLM** pointed at local Ollama
(`ollama_chat/<model>`) — no API key, fully offline. Set `SEARCH_AGENT_MODEL` to
use another Ollama tool-calling model.

OCR uses pure-Python libraries — **PyMuPDF** (`fitz`) for PDF text/page rendering
and **RapidOCR** (ONNX) for images. No system `tesseract` needed. RapidOCR
downloads its small model on first use.

## Use

```bash
python agent.py --init                 # map your files once (recommended first step)
python agent.py --init ~/work          # ...or map a specific directory
python agent.py                        # open the interactive chat window (TUI)
python agent.py "find pdfs I downloaded in the last week"   # one-shot query
python agent.py "what does the scanned receipt in ~/Downloads say?"
```

## Chat window (TUI)

Running with no arguments opens a full-screen **chat window** (built on
[Textual](https://textual.textualize.io/)): a scrolling transcript on top, an
input box at the bottom. As the agent works, its tool calls (`⚙ $ find …`) and
their output stream into the transcript live. The conversation is **multi-turn** —
the agent remembers earlier results, so you can say *"how many of those?"* or
*"open the second one"*. The agent runs in a background thread, so typing and
scrolling stay responsive while it searches. Press **Ctrl+C** / **Ctrl+Q** to quit.

Slash commands (type them in the input box):

| Command | Action |
|---|---|
| `/init [DIR]` | Rebuild the workspace map (default: the main focus dir). Refreshes the agent's context immediately — no restart needed. |
| `/help` | List commands. |
| `/quit` | Exit. |

## `--init`: map + content index

`--init` (or `/init` in the chat) does two things:

1. **Maps the workspace** → `~/.search_agent/profile.md`: where documents/images/
   code cluster, the largest folders, what changed recently. Prunes hidden dirs and
   build/cache/vcs noise; "where things live" uses targeted per-type `find`s so
   PDFs/images surface accurately even in a huge tree.
2. **Indexes document contents** → `~/.search_agent/content_index.json`: it extracts
   the text of every document in the two focus dirs using the registered
   [file indexers](#custom-file-indexers) (text files, and PDFs/images via OCR by
   default) so the agent knows *what's inside* each file.

Both are loaded into the system prompt every run, so the agent aims its first
search instead of scanning blindly. With the content index, finding *which*
document mentions something is instant — via the `search_documents` tool, with no
re-OCR. Re-run `--init` when files change. Indexing is bounded by
`INDEX_MAX_FILES` and reuses the OCR cache, so re-runs are fast.

## Focus directories

The agent works with two kinds of data:

- **Project data** — the directory you launch the agent from (`config.MAIN_DIR`,
  defaults to the current working directory). This is the working data and can be
  **huge (TBs)**. Commands run here, so `find .` searches it. It is **not** bulk
  content-indexed — it's mapped by `--init` (a fast catalog) and queried on
  demand: `grep`/`find` via `search`, and structured/huge files via `query_file`
  (see [Data handlers](#data-handlers-files-that-need-indexing)).
- **Knowledge base** — `~/search_knowledge` by default (`config.KNOWLEDGE_DIR`).
  Drop reference documents here (PDFs, scans, manuals, notes). Small and stable,
  so it gets a **full content index** and a listing in the prompt. `ocr` resolves
  a bare filename against it.

Override either with `SEARCH_AGENT_MAIN` / `SEARCH_AGENT_KNOWLEDGE`:

```bash
cd ~/my-project                                   # main focus = this dir
SEARCH_AGENT_KNOWLEDGE=~/docs python agent.py     # knowledge = ~/docs
```

## Custom file indexers

Indexing is pluggable. The content index doesn't hardcode how to read each file
type — it asks a **registry** of indexers (`file_indexers.py`). Built-ins:

| Indexer | Handles | How |
|---|---|---|
| `text` | `.txt .md .csv .log .json .yaml ...` | read directly |
| `ocr`  | `.pdf` + images | PyMuPDF text / RapidOCR |

Add your own — no core changes. Drop a `.py` file in `~/.search_agent/indexers/`
that defines a module-level `INDEXERS` list, where each item has `name`,
`extensions`, and `extract(path) -> str | None`:

```python
class HtmlIndexer:
    name = "html"
    extensions = {".html", ".htm"}
    def extract(self, path):
        ...                      # return the file's text, or None to skip
INDEXERS = [HtmlIndexer()]
```

A working example ships in [`example_indexers/html_indexer.py`](example_indexers/html_indexer.py)
(strips HTML to text using only the stdlib). Enable it with:

```bash
cp example_indexers/html_indexer.py ~/.search_agent/indexers/
python agent.py --init      # now .html files are indexed & searchable
```

A custom indexer overrides a built-in for the same extension (e.g. ship a smarter
`.pdf` reader). `--init` prints which indexer handled how many files. Ideas:
`.docx` (python-docx), `.epub`, `.ipynb`, source code with symbol extraction,
audio transcripts, etc.

## Data handlers: files that need indexing

Some files can't be grepped — they must be parsed/indexed first, then queried
(Liberty `.lib` timing libraries, large CSV/TSV, databases, ...). These are
handled by **data handlers** (`data_handlers.py`), separate from content
indexers:

- A handler declares `extensions` and implements `build_index(path, index_dir)`
  and `query(path, index_dir, request)`.
- The agent calls **`query_file(path, request)`**. The framework builds the
  per-file index **lazily on first use** and **caches** it (rebuilt only when the
  file's mtime/size changes) — so terabytes of data are never bulk-indexed; only
  the file you actually ask about gets indexed.

Built-in handlers (both self-contained, stdlib only — no external deps):

- **`tabular`** (`.csv`/`.tsv`) → SQLite; query with `SELECT`.
- **`liberty`** (`.lib`) → streams and parses Liberty timing libraries into SQLite
  tables `library`, `cells(name, area, leakage, attrs)`, `pins(cell, name,
  direction, capacitance, attrs)`, and `timing(cell, pin, related_pin, arc, vmin,
  vmax, vmean, n)` — the latter aggregates each timing arc's LUT values (the full
  LUT isn't stored, only min/max/mean). The `attrs` columns hold JSON of all
  simple attributes. The parser is streaming (one cell's subtree in memory at a
  time), so multi-GB libs are fine. Implemented in `liberty.py`.

Liberty supports high-level commands (no SQL needed) via `query_file(path, ...)`:

| request | result |
|---|---|
| `cells` / `cells like INV%` | list cells (name, area, leakage) |
| `cell INVX1` | one cell's attributes + its pins |
| `attributes` | all attribute names (cell + pin), with counts |
| `attributes INVX1` | that cell's attributes |
| `pins INVX1` | that cell's pins |
| `timing INVX1` | that cell's timing arcs (min/max per LUT) |
| `SELECT ...` | raw SQL for power users |

**Compare two libraries** (corners/versions) with `compare_files(a, b, request)`:

| request | result |
|---|---|
| `summary` (default) | cells only-in-A / only-in-B + cells whose area changed |
| `cells` | full added/removed lists |
| `leakage` / `area` / `<attr>` | per-cell diffs of that attribute (with Δ) |
| `cell NAND2X1` | full attribute diff of one cell across the two libs |

```text
> compare stdcells.lib and stdcells_ff.lib — what changed?
  compare_files ... :: summary
  only in A (1): DFFX1   only in B (1): AOI21X1
  area changed (1): NAND2X1 0.798->0.812
```

**Trends + interpolation/extrapolation across corners** with
`liberty_trend(paths, cell, attribute, axis, at)`. Treats a set of `.lib` files
(a glob/dir/list) as data points along `voltage` or `temperature` — using each
lib's `nom_voltage`/`nom_temperature` (falling back to the value in the filename,
e.g. `0p72v`). The `attribute` can be:

- a **cell** attribute — `area`, `leakage`, ...
- a **pin** attribute — `pin:A:capacitance`
- a **timing** arc — `timing:Y:cell_rise` (worst-case; append `:mean`/`:min`)

It reports the trend + slope + overall %, and if `at` is given, **interpolates**
within the characterized range or **extrapolates** beyond it (linear):

```text
> how does INVX1's worst-case cell_rise delay (pin Y) trend with voltage? estimate at 0.84V
  liberty_trend INVX1.timing:Y:cell_rise vs voltage @ 0.84
  voltage=0.72: 0.070   voltage=0.80: 0.058   voltage=0.88: 0.048
  slope -0.1375/voltage, -31.4% overall
  estimate at voltage=0.84: 0.053  (interpolated)
```

The first `query_file`/`compare_files`/`liberty_trend` on a `.lib` builds the
SQLite index once; later calls hit the cache (rebuilt only if the file changes).

Add your own handler for another format: drop a `.py` in `~/.search_agent/handlers/`
defining `HANDLERS = [MyHandler()]` (with `name`, `extensions`,
`build_index(path, index_dir)`, `query(path, index_dir, request)`).

## The tools

- **`search(command)`** — one read-only shell command (find/grep/ls/du/...), pipes allowed.
- **`ocr(path)`** — extract text from an image or PDF. Text PDFs use PyMuPDF;
  scanned PDFs and images are read with RapidOCR. Relative paths resolve against
  the main dir then the knowledge dir. Results are **cached by path+mtime**, so
  re-reading an unchanged file is instant.
- **`search_documents(query)`** — search the content index built by `/init` to find
  which documents (incl. PDFs/images) mention a word or phrase, with snippets. No
  re-OCR; much faster than reading files one by one.
- **`query_file(path, request)`** — query a file that needs its own index (Liberty
  `.lib`, CSV/TSV, ...). For Liberty: `cells`, `cell NAME`, `attributes`, `pins NAME`,
  or SQL. See [Data handlers](#data-handlers-files-that-need-indexing).
- **`compare_files(path_a, path_b, request)`** — compare two files of the same type,
  e.g. two Liberty `.lib` corners/versions (added/removed cells, attribute diffs).
- **`liberty_trend(paths, cell, attribute, axis, at)`** — trend a Liberty cell
  attribute across many corners vs voltage/temperature, with interpolation/
  extrapolation to a target operating point.
- **`remember(note)`** — save a durable fact (e.g. *"invoices live in ~/work/invoices"*).
  Saved notes load into the system prompt on the next run, so the agent skips the
  re-scan and goes straight to the right place. This is what makes it faster over time.

The agent gets its bearings from two layers of context: the **`--init` map**
(broad, regenerated on demand) and **notes** (specific facts learned mid-search).

## How it's built

| File          | Role |
|---------------|------|
| `agent.py`    | `ChatAgent` (ADK `Runner`/`LlmAgent` + LiteLLM/Ollama), tool functions, one-shot CLI, and `--init`. UI-agnostic: reports progress via an `emit` callback. |
| `tui.py`      | The Textual chat window. Drives `ChatAgent` in a worker thread and streams events into the transcript. |
| `executor.py` | Safe command execution + validation. |
| `ocr.py`      | OCR via PyMuPDF (PDF text/render) + RapidOCR (images), plus the result cache. |
| `knowledge.py`| Lists the knowledge-base folder into the prompt. |
| `indexer.py`  | Content index builder + `search_documents`; delegates extraction to `file_indexers`. |
| `file_indexers.py` | Pluggable content-indexer registry + built-ins; loads custom indexers from `~/.search_agent/indexers/`. |
| `data_handlers.py` | Data-handler framework (lazy per-file index + cache) + `query_file`; built-in tabular + liberty handlers; loads custom handlers from `~/.search_agent/handlers/`. |
| `liberty.py`  | Self-contained streaming Liberty (`.lib`) parser → SQLite (cells/pins/attrs). stdlib only. |
| `notes.py`    | Persistent self-notes (JSON), loaded into the prompt each run. |
| `profile.py`  | `--init` workspace map: file-type locations, biggest dirs, recent changes. |
| `config.py`   | Model, limits, search root, allowlist, data dir, OCR & profile settings. |

Persistent data lives in `~/.search_agent/` (`notes.json` + `ocr_cache/`); set
`SEARCH_AGENT_DATA` to move it.

## Safety model

The agent can only **read** the filesystem. `executor.validate()` enforces this:

- **Allowlist** — only the commands in `config.ALLOWED_COMMANDS` may run.
  `awk`/`sed` are deliberately excluded (they can execute commands via `system()`
  / `e` and would bypass the allowlist).
- **No redirection/chaining** — `>`, `<`, `;`, `&`, `||`, backticks, `$(...)` are
  rejected. The check ignores quoted spans, so a regex like `grep -oP '(?<=x)'`
  is still allowed.
- **No exec/write arguments** — `find -exec`, `-delete`, `-fprintf`, `--output`,
  `-i`/`--in-place` are blocked (otherwise `find . -exec rm {} +` would slip
  through as an "allowed" `find`).
- **Pipelines** — `|` is allowed; every segment's command is checked.
- **`xargs`** — its target command is also checked, so `find | xargs grep` works
  but `find | xargs rm` is blocked.
- **Bounded** — explicit PATH, per-command `timeout`, output truncation, brief
  stderr, and a max step count.

Known minor gap: the short form `sort -o FILE` can still write a sorted file
(can't blanket-ban `-o` because `find` uses it for logical OR). No exec, no delete.

## Tuning (`config.py`)

- `SEARCH_ROOT` — where it's allowed to look (default `~`). Set narrower for
  speed: `SEARCH_AGENT_ROOT=~/Documents python agent.py "..."`.
- `MODEL` — any Ollama tool-calling model (`SEARCH_AGENT_MODEL=...`).
- `COMMAND_TIMEOUT`, `MAX_STEPS`, `MAX_OUTPUT_*` — loop and output limits.

## Ideas to extend

- Swap one generic `search` tool for typed tools (`find_files`, `grep_content`)
  if the model picks bad commands.
- Add a `read_file` tool with a line budget for reading matches in context.
- Cache `locate`/`updatedb` for instant name search.
- Add a `--backend claude` option for harder queries (pluggable LLM).
