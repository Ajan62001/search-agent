"""Example custom file indexer: extract readable text from HTML files.

Uses only the standard library (no extra deps). To ENABLE it, copy this file
into your indexers dir:

    cp example_indexers/html_indexer.py ~/.search_agent/indexers/

Then run `--init` (or `/init` in the chat). After that, .html/.htm files are
indexed and searchable with the `search_documents` tool.

This shows the indexer contract — an object with `name`, `extensions`, and
`extract(path) -> str | None`, exposed via a module-level `INDEXERS` list. No
need to import anything from the app (duck typing is enough).
"""
from html.parser import HTMLParser


class _TextExtractor(HTMLParser):
    _SKIP = {"script", "style", "head", "meta", "noscript"}

    def __init__(self) -> None:
        super().__init__()
        self.chunks: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self._skip += 1

    def handle_endtag(self, tag):
        if tag in self._SKIP and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip and data.strip():
            self.chunks.append(data.strip())


class HtmlIndexer:
    name = "html"
    extensions = {".html", ".htm"}

    def extract(self, path: str) -> str | None:
        try:
            with open(path, encoding="utf-8", errors="ignore") as f:
                raw = f.read()
        except OSError:
            return None
        parser = _TextExtractor()
        parser.feed(raw)
        return " ".join(parser.chunks) or None


INDEXERS = [HtmlIndexer()]
