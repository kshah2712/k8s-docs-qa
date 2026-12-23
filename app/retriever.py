"""Dense search, optionally fused with a small BM25 keyword search (reciprocal rank fusion)."""
import math
import re
from collections import Counter

from app.store import StoreError


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def bm25_ranking(query: str, docs: dict[str, str], k1: float = 1.5, b: float = 0.75) -> list[str]:
    tokens = {i: tokenize(t) for i, t in docs.items()}
    average = sum(map(len, tokens.values())) / max(len(tokens), 1)
    frequency = Counter(term for words in tokens.values() for term in set(words))
    scores = {}
    for doc_id, words in tokens.items():
        counts = Counter(words)
        score = 0.0
        for term in set(tokenize(query)):
            if counts[term]:
                idf = math.log(1 + (len(tokens) - frequency[term] + 0.5) / (frequency[term] + 0.5))
                norm = k1 * (1 - b + b * len(words) / average)
                score += idf * counts[term] * (k1 + 1) / (counts[term] + norm)
        if score:
            scores[doc_id] = score
    return sorted(scores, key=scores.get, reverse=True)


class Retriever:
    def __init__(self, collection, embedder, top_k: int = 5, mode: str = "hybrid"):
        self.collection = collection
        self.embedder = embedder
        self.top_k = top_k
        self.mode = mode

    def search(self, question: str) -> list[dict]:
        """Return the top chunks. `score` is always the cosine similarity to the question."""
        try:
            total = self.collection.count()
            if total == 0:
                raise StoreError("the index is empty; run `python -m app.indexer`")
            # The corpus is a few hundred chunks, so scoring all of them is cheap.
            result = self.collection.query(
                query_embeddings=[self.embedder.query(question)],
                n_results=total,
                include=["documents", "metadatas", "distances"],
            )
        except StoreError:
            raise
        except Exception as exc:
            raise StoreError(f"vector search failed: {exc}") from exc

        chunks = {
            i: {"id": i, "text": doc, "score": 1 - dist, **meta}
            for i, doc, meta, dist in zip(result["ids"][0], result["documents"][0],
                                          result["metadatas"][0], result["distances"][0])
        }
        order = result["ids"][0]
        if self.mode == "hybrid":
            keyword = bm25_ranking(question, {i: f"{c['section']} {c['text']}" for i, c in chunks.items()})
            fused = Counter()
            for ranking in (order, keyword):
                for rank, doc_id in enumerate(ranking):
                    fused[doc_id] += 1 / (60 + rank)
            order = sorted(order, key=lambda i: fused[i], reverse=True)
        return [chunks[i] for i in order[: self.top_k]]
