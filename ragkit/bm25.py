import math
import re
from collections import Counter, defaultdict

_TOKEN = re.compile(r"[a-z0-9]+")

# small list on purpose, BM25 idf already handles most of the frequent words
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is",
    "it", "of", "on", "or", "that", "the", "to", "was", "were", "with",
}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25:
    def __init__(self, texts: list[str], ids: list[str], k1: float = 1.2, b: float = 0.75):
        self.ids = ids
        self.k1 = k1
        self.b = b

        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.doc_len = []
        for i, text in enumerate(texts):
            tf = Counter(tokenize(text))
            self.doc_len.append(sum(tf.values()))
            for term, freq in tf.items():
                self.postings[term].append((i, freq))

        n = len(texts)
        self.avgdl = sum(self.doc_len) / max(n, 1)
        self.idf = {
            term: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5))
            for term, p in self.postings.items()
        }

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        scores: dict[int, float] = defaultdict(float)
        for term in set(tokenize(query)):
            if term not in self.postings:
                continue
            idf = self.idf[term]
            for i, tf in self.postings[term]:
                norm = self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avgdl)
                scores[i] += idf * tf * (self.k1 + 1) / (tf + norm)

        top = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]
        return [(self.ids[i], s) for i, s in top]
