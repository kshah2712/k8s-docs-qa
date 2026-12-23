"""Turn a documentation HTML page into structured sections of typed blocks."""
import re

from bs4 import BeautifulSoup, Comment, NavigableString, Tag

CLUTTER = ", ".join([
    "script", "style", "noscript", "nav", "footer", "header", "aside", "form", "button", "svg",
    "iframe", "img", ".td-sidebar", ".td-toc", ".td-page-meta", ".td-breadcrumbs", ".breadcrumb",
    ".taxonomy", "#pre-footer", "#feedback", "[class*=feedback]", ".pageinfo-banner",
    ".deprecation-warning", ".announcement", ".nav-tabs", ".td-heading-self-link", ".sr-only",
    ".mermaid", ".td-page-meta__lastmod",
])
HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
BLOCK_TAGS = HEADINGS | {"p", "div", "ul", "ol", "li", "pre", "table", "dl", "dt", "dd",
                         "blockquote", "section", "article", "details", "summary", "figure"}
NOTE_CLASSES = {"alert", "feature-state-notice", "admonition"}


def tidy(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


class Builder:
    def __init__(self, title: str):
        self.path: list[tuple[int, str]] = []
        self.sections = [{"heading": title, "path": [], "anchor": "", "blocks": []}]
        self.inline: list[str] = []

    def add(self, kind: str, text: str) -> None:
        if text.strip():
            self.sections[-1]["blocks"].append({"type": kind, "text": text})

    def flush(self) -> None:
        text = tidy("".join(self.inline))
        self.inline = []
        self.add("text", text)

    def heading(self, level: int, text: str, anchor: str) -> None:
        self.flush()
        self.path = [(lv, t) for lv, t in self.path if lv < level] + [(level, text)]
        self.sections.append({"heading": text, "path": [t for _, t in self.path],
                              "anchor": anchor, "blocks": []})


def render_table(table: Tag) -> str:
    rows = []
    for tr in table.find_all("tr"):
        cells = [tidy(c.get_text()).replace("|", "\\|") for c in tr.find_all(["th", "td"], recursive=False)]
        if cells:
            rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def render_list(node: Tag, depth: int = 0) -> list[str]:
    lines = []
    for number, li in enumerate(node.find_all("li", recursive=False), start=1):
        nested = [c.extract() for c in li.find_all(["ul", "ol"])
                  if c.find_parent("li") is li]
        marker = f"{number}." if node.name == "ol" else "-"
        text = tidy(li.get_text(" " if li.find("p") else ""))
        if text:
            lines.append(f"{'  ' * depth}{marker} {text}")
        for child in nested:
            lines.extend(render_list(child, depth + 1))
    return lines


def walk(node: Tag, out: Builder) -> None:
    for child in node.children:
        if isinstance(child, NavigableString):
            if not isinstance(child, Comment):
                out.inline.append(str(child))
            continue
        name = child.name
        classes = set(child.get("class", []))
        if name in HEADINGS:
            text = tidy(child.get_text()).rstrip("¶# ").strip()
            if text:
                out.heading(int(name[1]), text, child.get("id", ""))
        elif name == "pre":
            out.flush()
            # Exactly as shown on the page: no stripping, no whitespace collapsing.
            out.add("code", child.get_text())
        elif name == "table" and not child.find("pre"):
            out.flush()
            out.add("table", render_table(child))
        elif name in ("ul", "ol") and not child.find(["pre", "table"]):
            out.flush()
            out.add("list", "\n".join(render_list(child)))
        elif classes & NOTE_CLASSES:
            out.flush()
            if child.find(["pre", "table"]):
                walk(child, out)  # keep code inside notes intact
                out.flush()
            else:
                out.add("note", tidy(child.get_text(" " if child.find("p") else "")))
        elif name == "br":
            out.inline.append(" ")
        elif name in BLOCK_TAGS or child.find(list(BLOCK_TAGS)):
            out.flush()
            walk(child, out)
            out.flush()
        else:
            out.inline.append(child.get_text())


def clean_html(html: bytes | str, url: str) -> dict:
    # html5lib parses like a browser does, which matters for whitespace inside <pre>.
    soup = BeautifulSoup(html, "html5lib")
    content = soup.select_one("div.td-content") or soup.select_one("main") or soup.select_one("article")
    if content is None:
        raise ValueError("no main content found")
    for element in content.select(CLUTTER):
        element.decompose()

    h1 = content.find("h1") or soup.find("h1")
    title = tidy(h1.get_text()) if h1 else tidy(soup.title.get_text() if soup.title else url)
    if h1 and h1.parent:
        h1.extract()

    builder = Builder(title)
    walk(content, builder)
    builder.flush()
    sections = [s for s in builder.sections if s["blocks"]]
    if not sections:
        raise ValueError("page has no content after cleaning")
    return {"url": url, "title": title, "sections": sections}
