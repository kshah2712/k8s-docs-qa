"""Index cleaned pages. Safe to run repeatedly.

    python -m app.indexer
"""
import hashlib
import json
import logging
from pathlib import Path

from app.chunker import CHUNKER_VERSION, chunk_page, embedding_text
from app.config import Settings
from app.embeddings import Embedder
from app.store import open_collection

log = logging.getLogger("indexer")


def page_hash(chunks: list[dict], model: str) -> str:
    """Changes if the content, its metadata, the chunker or the embedding model changes."""
    payload = json.dumps([CHUNKER_VERSION, model, chunks], sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def index(settings: Settings, embedder=None, collection=None) -> dict:
    embedder = embedder or Embedder(settings.embed_model)
    collection = collection if collection is not None else open_collection(settings)
    stats = {"indexed": 0, "unchanged": 0, "removed_chunks": 0}
    live_pages = set()

    files = sorted((Path(settings.data_dir) / "pages").glob("*.json"))
    if not files:
        raise SystemExit("No cleaned pages found. Run `python -m app.scraper` first.")

    for path in files:
        page = json.loads(path.read_text(encoding="utf-8"))
        url = page["url"]
        live_pages.add(url)
        chunks = chunk_page(page, settings.chunk_chars)
        digest = page_hash(chunks, embedder.name)
        existing = collection.get(where={"page_url": url}, include=["metadatas"])
        new_ids = {c["id"] for c in chunks}

        if set(existing["ids"]) == new_ids and all(m["page_hash"] == digest for m in existing["metadatas"]):
            stats["unchanged"] += 1
            continue

        # Write the new chunks first, then delete the stale ones, so the page never disappears.
        collection.upsert(
            ids=[c["id"] for c in chunks],
            documents=[c["text"] for c in chunks],
            metadatas=[{**c["metadata"], "page_hash": digest} for c in chunks],
            embeddings=embedder.documents([embedding_text(c) for c in chunks]),
        )
        stale = [i for i in existing["ids"] if i not in new_ids]
        if stale:
            collection.delete(ids=stale)
        stats["indexed"] += 1
        stats["removed_chunks"] += len(stale)
        log.info("indexed %s (%d chunks, %d stale removed)", url, len(chunks), len(stale))

    # Pages that are gone (removed from urls.txt, or now 404).
    everything = collection.get(include=["metadatas"])
    orphans = [i for i, m in zip(everything["ids"], everything["metadatas"]) if m["page_url"] not in live_pages]
    if orphans:
        collection.delete(ids=orphans)
        stats["removed_chunks"] += len(orphans)

    stats["total_chunks"] = collection.count()
    log.info("done: %s", stats)
    return stats


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    index(Settings())
