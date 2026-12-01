import os
import re

from .chunking import Chunk

SYSTEM = (
    "Answer the question using only the provided sources. "
    "Cite sources inline like [1] or [2][3]. "
    "If the sources don't contain the answer, say you don't know."
)


def build_prompt(question: str, chunks: list[Chunk]) -> str:
    ctx = "\n\n".join(f"[{i + 1}] {c.text}" for i, c in enumerate(chunks))
    return f"Sources:\n{ctx}\n\nQuestion: {question}"


def extract_citations(answer: str, n_sources: int) -> list[int]:
    found = {int(m) for m in re.findall(r"\[(\d+)\]", answer)}
    return sorted(i for i in found if 1 <= i <= n_sources)


def answer(question: str, chunks: list[Chunk], model: str | None = None) -> dict:
    # works with anything that speaks the OpenAI API (OpenAI, Ollama, vLLM...)
    # set OPENAI_BASE_URL to point somewhere else
    from openai import OpenAI

    client = OpenAI()
    model = model or os.getenv("RAG_MODEL", "gpt-4o-mini")
    resp = client.chat.completions.create(
        model=model,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": build_prompt(question, chunks)},
        ],
    )
    text = resp.choices[0].message.content
    cited = extract_citations(text, len(chunks))
    return {
        "answer": text,
        "sources": [chunks[i - 1].doc_id for i in cited],
        "uncited_answer": len(cited) == 0,
    }
