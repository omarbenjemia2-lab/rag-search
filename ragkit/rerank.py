class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", batch_size: int = 32, device=None):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, device=device)
        self.batch_size = batch_size

    def rerank(self, query: str, candidates: list[tuple[str, str]], k: int = 10) -> list[tuple[str, float]]:
        """candidates = [(id, text), ...]"""
        if not candidates:
            return []
        pairs = [(query, text) for _, text in candidates]
        scores = self.model.predict(pairs, batch_size=self.batch_size)
        ranked = sorted(zip((cid for cid, _ in candidates), scores), key=lambda x: x[1], reverse=True)
        return [(cid, float(s)) for cid, s in ranked[:k]]
