from dataclasses import dataclass

from .data import Doc


@dataclass
class Chunk:
    id: str
    doc_id: str
    text: str


def chunk_doc(doc: Doc, size: int = 200, overlap: int = 40) -> list[Chunk]:
    # word-based windows. good enough for abstracts, would switch to a
    # tokenizer-aware splitter for long docs
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")

    words = doc.full_text.split()
    if len(words) <= size:
        return [Chunk(f"{doc.id}#0", doc.id, " ".join(words))]

    chunks = []
    step = size - overlap
    for i, start in enumerate(range(0, len(words), step)):
        window = words[start : start + size]
        chunks.append(Chunk(f"{doc.id}#{i}", doc.id, " ".join(window)))
        if start + size >= len(words):
            break
    return chunks


def chunk_corpus(corpus: dict[str, Doc], size: int = 200, overlap: int = 40) -> list[Chunk]:
    out = []
    for doc in corpus.values():
        out.extend(chunk_doc(doc, size, overlap))
    return out
