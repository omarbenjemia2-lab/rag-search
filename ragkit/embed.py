from typing import Protocol

import numpy as np


class Embedder(Protocol):
    def encode_docs(self, texts: list[str]) -> np.ndarray: ...
    def encode_queries(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    # bge models expect an instruction prefix on the query side only
    BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", batch_size: int = 64, device=None):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=device)
        self.batch_size = batch_size
        self.query_prefix = self.BGE_QUERY_PREFIX if "bge" in model_name.lower() else ""

    def _encode(self, texts):
        return self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 1000,
            convert_to_numpy=True,
        ).astype(np.float32)

    def encode_docs(self, texts):
        return self._encode(texts)

    def encode_queries(self, texts):
        return self._encode([self.query_prefix + t for t in texts])


class TfidfEmbedder:
    """Sparse baseline, also used in the tests so they don't need to download a model."""

    def __init__(self, fit_texts: list[str]):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vec = TfidfVectorizer(sublinear_tf=True, stop_words="english")
        self.vec.fit(fit_texts)

    def _encode(self, texts):
        return self.vec.transform(texts).toarray().astype(np.float32)  # rows are already l2-normed

    def encode_docs(self, texts):
        return self._encode(texts)

    def encode_queries(self, texts):
        return self._encode(texts)
