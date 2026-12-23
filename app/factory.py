"""Wire the pieces together. Used by both the API and the evaluation script."""
from app.answerer import Answerer
from app.config import Settings
from app.embeddings import Embedder
from app.llm import LLMClient
from app.retriever import Retriever
from app.store import open_collection


def build_answerer(settings: Settings | None = None) -> Answerer:
    settings = settings or Settings()
    retriever = Retriever(open_collection(settings), Embedder(settings.embed_model),
                          settings.top_k, settings.retrieval_mode)
    return Answerer(retriever, LLMClient(settings), settings.min_score)
