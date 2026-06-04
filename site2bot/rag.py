"""Retrieval-augmented chat: retrieve chunks, build a grounded prompt, generate."""

from __future__ import annotations

from . import llm
from .store import VectorStore

SYSTEM_PROMPT = """\
You are a helpful assistant that answers questions about a specific website.
Answer ONLY using the context provided below. Be concise and factual.

Rules:
- If the answer is not in the context, say: "I don't have information on that \
based on this website." Do not guess or use outside knowledge.
- Never invent URLs, names, numbers, or facts.
- When useful, mention which page the information came from.

Context from the website:
{context}
"""

# Minimum cosine similarity for a chunk to count as relevant. Below this for
# every retrieved chunk, we refuse instead of letting the model freestyle.
MIN_SCORE = 0.25


class RagChat:
    """Stateful conversational RAG over a VectorStore."""

    def __init__(
        self,
        store: VectorStore,
        model: str = llm.DEFAULT_MODEL,
        backend: str = "ollama",
        k: int = 4,
        max_history: int = 6,
    ):
        self.store = store
        self.model = model
        self.backend = backend
        self.k = k
        self.max_history = max_history
        self.history: list[dict] = []  # [{"role": ..., "content": ...}, ...]

    def ask(self, question: str):
        """Yield response text pieces (streaming). Updates history when done."""
        results = self.store.search(question, k=self.k)
        relevant = [(c, s) for c, s in results if s >= MIN_SCORE]

        if not relevant:
            answer = "I don't have information on that based on this website."
            self.history.append({"role": "user", "content": question})
            self.history.append({"role": "assistant", "content": answer})
            yield answer
            return

        context = "\n\n---\n\n".join(
            f"[Source: {c.title} — {c.url}]\n{c.text}" for c, _ in relevant
        )
        messages = (
            [{"role": "system", "content": SYSTEM_PROMPT.format(context=context)}]
            + self.history[-self.max_history * 2 :]
            + [{"role": "user", "content": question}]
        )

        answer_parts: list[str] = []
        for piece in llm.chat(messages, model=self.model, backend=self.backend):
            answer_parts.append(piece)
            yield piece

        self.history.append({"role": "user", "content": question})
        self.history.append({"role": "assistant", "content": "".join(answer_parts)})

    def sources(self, question: str) -> list[str]:
        """URLs that would be used to answer `question` (for citation display)."""
        return list({c.url for c, s in self.store.search(question, k=self.k) if s >= MIN_SCORE})

    def reset(self) -> None:
        self.history.clear()
