"""Configuration for the search agent."""
import os

# --- Persistent data (notes the agent writes + OCR cache) ---
DATA_DIR = os.environ.get("SEARCH_AGENT_DATA", os.path.expanduser("~/.search_agent"))
NOTES_FILE = os.path.join(DATA_DIR, "notes.json")
OCR_CACHE_DIR = os.path.join(DATA_DIR, "ocr_cache")
PROFILE_FILE = os.path.join(DATA_DIR, "profile.md")
CONTENT_INDEX_FILE = os.path.join(DATA_DIR, "content_index.json")
# Drop custom file-indexer .py files here (see file_indexers.py / example_indexers/).
INDEXERS_DIR = os.path.join(DATA_DIR, "indexers")
# Per-file structured indexes (Liberty/CSV/...) + drop-in data handlers.
DATA_INDEX_DIR = os.path.join(DATA_DIR, "data_index")
DATA_HANDLERS_DIR = os.path.join(DATA_DIR, "handlers")

# --- Content index (what is *inside* documents; built by --init/`/init`) ---
INDEX_TEXT_EXTS = {".txt", ".md", ".csv", ".log", ".rst", ".json", ".yaml",
                   ".yml", ".ini", ".cfg", ".tsv"}
INDEX_MAX_FILES = 300        # cap documents indexed (bounds OCR time)
INDEX_PER_FILE_CHARS = 6000  # text stored per document
INDEX_LIST_MAX = 25          # docs previewed in the prompt
INDEX_PREVIEW_CHARS = 130    # preview length per doc in the prompt
INDEX_SNIPPET_CHARS = 160    # snippet length in search results
INDEX_MAX_RESULTS = 12       # max hits returned by search_documents

# --- `--init` workspace profiling ---
# Dirs pruned from the profile scan (build/cache/vcs noise). Searches are not
# limited by this — it only keeps the *map* meaningful and the scan fast.
PROFILE_IGNORE_DIRS = {
    ".git", "node_modules", "__pycache__", ".cache", ".npm", ".cargo",
    ".rustup", ".gradle", ".pub-cache", "venv", ".venv", "site-packages",
    ".local", "snap", ".mozilla", ".docker", ".ollama", "Trash",
}
PROFILE_SKIP_HIDDEN = True   # skip dotdirs/dotfiles in the map (caches/config)
PROFILE_SCAN_TIMEOUT = 90    # seconds for the file-listing scan
PROFILE_MAX_FILES = 300_000  # cap paths processed (keeps init bounded)
PROFILE_TOP_N = 8            # how many entries per section

MAX_NOTES = 80            # cap stored notes (oldest dropped)
NOTES_IN_PROMPT = 25      # how many recent notes to load into context

# --- OCR (Python libraries: PyMuPDF + RapidOCR) ---
OCR_MAX_PAGES = 12        # cap pages OCR'd from a scanned PDF (speed)
OCR_DPI = 200             # render DPI for scanned PDF pages
PDF_TEXT_MIN_CHARS = 40   # below this, treat a PDF as scanned and OCR it
KNOWLEDGE_LIST_MAX = 60   # max knowledge-base files listed in the prompt

# --- LLM backend (local Ollama, driven through Google ADK via LiteLLM) ---
MODEL = os.environ.get("SEARCH_AGENT_MODEL", "qwen2.5:7b-instruct")
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
# LiteLLM uses the `ollama_chat/` provider prefix for Ollama's tool-calling API.
LITELLM_MODEL = os.environ.get("SEARCH_AGENT_LITELLM_MODEL", f"ollama_chat/{MODEL}")

# --- Agent loop ---
MAX_STEPS = 10              # hard cap on tool-call rounds, prevents infinite loops
COMMAND_TIMEOUT = 20        # seconds per command
MAX_OUTPUT_CHARS = 4000     # truncate command output before feeding back to the model
MAX_OUTPUT_LINES = 120

# --- Focus directories ---
# MAIN_DIR: the agent's primary focus — the directory it was launched from.
#   Commands run here, so `find .` searches it. Override with SEARCH_AGENT_MAIN.
# KNOWLEDGE_DIR: a curated folder where the user drops reference documents
#   (PDFs, scans, notes). Used as secondary knowledge. Override with
#   SEARCH_AGENT_KNOWLEDGE.
MAIN_DIR = os.path.abspath(os.environ.get("SEARCH_AGENT_MAIN", os.getcwd()))
KNOWLEDGE_DIR = os.path.abspath(os.environ.get(
    "SEARCH_AGENT_KNOWLEDGE", os.path.expanduser("~/search_knowledge")))

# Back-compat alias: the default root that commands run in and relative paths
# resolve against is the main focus directory.
SEARCH_ROOT = MAIN_DIR

# Which dirs get a full eager CONTENT index (text of every doc). The knowledge
# base is small/stable, so we index it. The project data (MAIN_DIR) can be huge
# (TBs), so it is NOT bulk-indexed — it's mapped (--init catalog) and handled
# on demand (grep via `search`, structured files via `query_file`).
CONTENT_INDEX_DIRS = [KNOWLEDGE_DIR]

# Read-only commands the agent may use. Anything not here is rejected.
# NOTE: awk/sed are deliberately excluded — they can execute commands
# (awk system(), sed e/w) and would bypass this allowlist. rg is excluded
# because on this machine `rg` is a shell function, not a binary on PATH.
ALLOWED_COMMANDS = {
    "find", "grep", "egrep", "fgrep",
    "ls", "stat", "file", "wc", "head", "tail", "cat",
    "sort", "uniq", "cut", "tr", "echo", "basename", "dirname",
    "du", "realpath", "xargs",
}

# Redirection / chaining / substitution. Checked against the command with all
# quoted spans removed, so these chars are fine *inside* a quoted regex
# (e.g. grep -oP '(?<=x)') but rejected as real shell operators.
FORBIDDEN_SUBSTRINGS = {">", "<", ";", "&", "||", "`", "$(", "${", "\n"}

# Argument tokens that let an otherwise-allowed command execute or write:
#   find -exec/-delete/-fprint... , sort/etc --output , sed -i
# Checked as exact tokens against the parsed command.
FORBIDDEN_ARGS = {
    "-exec", "-execdir", "-ok", "-okdir", "-delete",
    "-fprint", "-fprintf", "-fprint0", "-fls",
    "--output", "-i", "--in-place",
}

# Explicit PATH for subprocess so find/grep/pdftotext resolve deterministically.
SUBPROCESS_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
