"""Local embeddings with fastembed (ONNX, CPU only, no PyTorch)."""
from functools import cached_property


class Embedder:
    def __init__(self, model_name: str):
        self.name = model_name

    @cached_property
    def model(self):
        from fastembed import TextEmbedding
        return TextEmbedding(model_name=self.name)

    def documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self.model.passage_embed(texts)]

    def query(self, text: str) -> list[float]:
        # bge models retrieve better when the query carries this instruction.
        if "bge" in self.name.lower():
            text = "Represent this sentence for searching relevant passages: " + text
        return next(iter(self.model.query_embed([text]))).tolist()
