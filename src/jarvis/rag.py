from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .chunking import join_context
from .embeddings import embed_texts
from .ollama_client import ChatMessage, OllamaClient
from .pinecone_store import PineconeStore


SYSTEM_PROMPT = """You are Jarvis, an enterprise AI assistant.

Rules:
- Answer using the provided company context when relevant.
- If the context is missing the answer, say you don't know and ask a clarifying question.
- Be concise, actionable, and professional.
- When you cite, reference the source filename.
"""


@dataclass(frozen=True)
class RetrievedChunk:
    source: str
    score: float
    text: str


def retrieve_context(
    store: PineconeStore,
    embedding_model: str,
    question: str,
    top_k: int,
) -> list[RetrievedChunk]:
    q_vec = embed_texts(embedding_model, [question])[0]
    matches = store.query(q_vec, top_k=top_k)

    out: list[RetrievedChunk] = []
    for m in matches:
        md: dict[str, Any] = m.metadata or {}
        out.append(
            RetrievedChunk(
                source=str(md.get("source", "unknown")),
                score=float(m.score or 0.0),
                text=str(md.get("text", "")),
            )
        )
    return out


def build_prompt_context(chunks: list[RetrievedChunk], max_chars: int) -> str:
    blocks: list[str] = []
    for c in chunks:
        if not c.text.strip():
            continue
        blocks.append(f"[Source: {c.source} | score={c.score:.3f}]\n{c.text.strip()}")
    return join_context(blocks, max_chars=max_chars)


def answer_with_rag_stream(
    ollama: OllamaClient,
    store: PineconeStore,
    embedding_model: str,
    question: str,
    chat_history: list[ChatMessage],
    top_k: int,
    max_context_chars: int,
):
    retrieved = retrieve_context(store, embedding_model, question, top_k=top_k)
    context = build_prompt_context(retrieved, max_chars=max_context_chars)

    user_content = (
        "Use the CONTEXT to answer the QUESTION.\n\n"
        "CONTEXT:\n"
        f"{context if context.strip() else '[No relevant context found]'}\n\n"
        "QUESTION:\n"
        f"{question}\n"
    )

    messages: list[ChatMessage] = [ChatMessage(role="system", content=SYSTEM_PROMPT)]
    # Keep recent history for conversational continuity
    messages.extend(chat_history[-8:])
    messages.append(ChatMessage(role="user", content=user_content))

    return ollama.chat_stream(messages)
