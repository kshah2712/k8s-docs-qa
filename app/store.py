"""Thin wrapper around a persistent ChromaDB collection."""
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.config import Settings


class StoreError(Exception):
    pass


def open_collection(settings: Settings):
    try:
        client = chromadb.PersistentClient(
            path=str(Path(settings.data_dir) / "chroma"),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        return client.get_or_create_collection(
            "docs", metadata={"hnsw:space": "cosine"}, embedding_function=None
        )
    except Exception as exc:
        raise StoreError(f"cannot open vector database: {exc}") from exc
