from __future__ import annotations

import streamlit as st

from src.jarvis.config import get_settings
from src.jarvis.embeddings import embedding_dimension
from src.jarvis.ollama_client import ChatMessage, OllamaClient
from src.jarvis.pinecone_store import PineconeStore
from src.jarvis.rag import answer_with_rag_stream


st.set_page_config(page_title="Jarvis – Enterprise Assistant", layout="centered")


@st.cache_resource(show_spinner=False)
def _init_clients_cached(
    ollama_base_url: str,
    ollama_model: str,
    pinecone_api_key: str,
    pinecone_index_name: str,
    pinecone_cloud: str,
    pinecone_region: str,
    pinecone_namespace: str,
    embedding_model: str,
    ollama_temperature: float,
    ollama_num_predict: int,
    ollama_num_ctx: int,
):
    dim = embedding_dimension(embedding_model)
    store = PineconeStore(
        api_key=pinecone_api_key,
        index_name=pinecone_index_name,
        cloud=pinecone_cloud,
        region=pinecone_region,
        dimension=dim,
        namespace=pinecone_namespace,
    )
    ollama = OllamaClient(
        base_url=ollama_base_url,
        model=ollama_model,
        timeout_s=300,
        options={
            "temperature": ollama_temperature,
            "num_predict": ollama_num_predict,
            "num_ctx": ollama_num_ctx,
        },
    )
    return store, ollama


def _render_header():
    st.title("Jarvis")
    st.caption("Local LLaMA (Ollama) + Pinecone RAG over enterprise knowledge")


def main():
    _render_header()

    with st.sidebar:
        st.subheader("Settings")
        st.markdown("Configure via `.env` (see `.env.example`).")
        st.markdown("**Tip:** Run `python ingest.py --data_dir data` first.")
        st.divider()
        show_debug = st.checkbox("Show debug", value=False)

    try:
        settings = get_settings()
        store, ollama = _init_clients_cached(
            ollama_base_url=settings.ollama_base_url,
            ollama_model=settings.ollama_model,
            pinecone_api_key=settings.pinecone_api_key,
            pinecone_index_name=settings.pinecone_index_name,
            pinecone_cloud=settings.pinecone_cloud,
            pinecone_region=settings.pinecone_region,
            pinecone_namespace=settings.pinecone_namespace,
            embedding_model=settings.embedding_model,
            ollama_temperature=settings.ollama_temperature,
            ollama_num_predict=settings.ollama_num_predict,
            ollama_num_ctx=settings.ollama_num_ctx,
        )
    except Exception as e:
        st.error(f"Configuration/init error: {e}")
        st.stop()

    if show_debug:
        with st.sidebar:
            st.markdown("**Runtime**")
            st.write({
                "OLLAMA_BASE_URL": settings.ollama_base_url,
                "OLLAMA_MODEL": settings.ollama_model,
                "PINECONE_INDEX": settings.pinecone_index_name,
                "PINECONE_NAMESPACE": settings.pinecone_namespace,
                "EMBEDDING_MODEL": settings.embedding_model,
                "TOP_K": settings.top_k,
            })

    if "messages" not in st.session_state:
        st.session_state.messages = []  # list[dict]

    # Display history
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    user_text = st.chat_input("Ask about your enterprise knowledge…")
    if not user_text:
        return

    st.session_state.messages.append({"role": "user", "content": user_text})
    with st.chat_message("user"):
        st.markdown(user_text)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        acc = ""

        history = [
            ChatMessage(role=m["role"], content=m["content"])
            for m in st.session_state.messages
            if m["role"] in ("user", "assistant")
        ]

        try:
            token_stream = answer_with_rag_stream(
                ollama=ollama,
                store=store,
                embedding_model=settings.embedding_model,
                question=user_text,
                chat_history=history,
                top_k=settings.top_k,
                max_context_chars=settings.max_context_chars,
            )
            for tok in token_stream:
                acc += tok
                placeholder.markdown(acc)
        except Exception as e:
            st.error(f"Jarvis error: {e}")
            st.stop()

    st.session_state.messages.append({"role": "assistant", "content": acc})


if __name__ == "__main__":
    main()
