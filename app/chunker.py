"""Split cleaned pages into chunks. A code block is never split."""
import hashlib
import re

CHUNKER_VERSION = "1"


def split_block(block: dict, limit: int) -> list[str]:
    text, kind = block["text"], block["type"]
    if kind == "code":
        return ["```\n" + text + ("" if text.endswith("\n") else "\n") + "```"]
    if len(text) <= limit:
        return [text]
    if kind == "table":
        header, *rows = text.split("\n")
        return [f"{header}\n{part}" for part in pack(rows, max(limit - len(header), 200), "\n")]
    if kind == "list":
        return pack(text.split("\n"), limit, "\n")
    return pack(re.split(r"(?<=[.!?])\s+", text), limit, " ")


def pack(pieces: list[str], limit: int, joiner: str) -> list[str]:
    packed, current = [], ""
    for piece in pieces:
        if current and len(current) + len(joiner) + len(piece) > limit:
            packed.append(current)
            current = ""
        current = f"{current}{joiner}{piece}" if current else piece
    if current:
        packed.append(current)
    return packed


def chunk_page(page: dict, limit: int = 1400) -> list[dict]:
    chunks, seen = [], {}
    for section in page["sections"]:
        heading = " > ".join(section["path"]) or section["heading"]
        parts: list[str] = []
        for block in section["blocks"]:
            pieces = split_block(block, limit)
            if block["type"] == "note" and not pieces[0].lower().startswith(("note", "caution", "warning")):
                pieces[0] = "Note: " + pieces[0]
            parts.extend(pieces)
        for text in pack(parts, limit, "\n\n"):
            digest = hashlib.sha1(f"{page['url']}|{heading}|{text}".encode()).hexdigest()
            seen[digest] = seen.get(digest, 0) + 1
            url = page["url"] + (f"#{section['anchor']}" if section["anchor"] else "")
            chunks.append({
                "id": f"{digest}-{seen[digest]}",
                "text": text,
                "metadata": {"page_url": page["url"], "source_url": url,
                             "title": page["title"], "section": heading},
            })
    return chunks


def embedding_text(chunk: dict) -> str:
    """Headings are prepended so a short chunk still carries its topic."""
    meta = chunk["metadata"]
    return f"{meta['title']} > {meta['section']}\n\n{chunk['text']}"
