from pathlib import Path

import numpy as np


class DenseIndex:
    """Brute force inner product search. SciFact is ~5k docs so no need for FAISS here."""

    def __init__(self, vectors: np.ndarray, ids: list[str]):
        assert len(vectors) == len(ids)
        self.vectors = vectors
        self.ids = ids

    def search(self, qvecs: np.ndarray, k: int = 10) -> list[list[tuple[str, float]]]:
        scores = qvecs @ self.vectors.T
        k = min(k, scores.shape[1])
        top = np.argpartition(-scores, k - 1, axis=1)[:, :k]

        results = []
        for row, idx in zip(scores, top):
            idx = idx[np.argsort(-row[idx])]
            results.append([(self.ids[i], float(row[i])) for i in idx])
        return results

    def save(self, path: str | Path):
        np.savez(path, vectors=self.vectors, ids=np.array(self.ids))

    @classmethod
    def load(cls, path: str | Path):
        data = np.load(path)
        return cls(data["vectors"], data["ids"].tolist())
