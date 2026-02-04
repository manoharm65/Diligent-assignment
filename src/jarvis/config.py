from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    ollama_base_url: str
    ollama_model: str
    ollama_temperature: float
    ollama_num_predict: int
    ollama_num_ctx: int

    pinecone_api_key: str
    pinecone_index_name: str
    pinecone_cloud: str
    pinecone_region: str
    pinecone_namespace: str

    embedding_model: str

    top_k: int
    chunk_size: int
    chunk_overlap: int
    max_context_chars: int


def get_settings() -> Settings:
    load_dotenv()

    def require(name: str) -> str:
        value = os.getenv(name)
        if not value:
            raise RuntimeError(f"Missing required environment variable: {name}")
        return value

    return Settings(
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.1"),
        ollama_temperature=float(os.getenv("OLLAMA_TEMPERATURE", "0.2")),
        ollama_num_predict=int(os.getenv("OLLAMA_NUM_PREDICT", "256")),
        ollama_num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "2048")),
        pinecone_api_key=require("PINECONE_API_KEY"),
        pinecone_index_name=os.getenv("PINECONE_INDEX_NAME", "enterprise-knowledge"),
        pinecone_cloud=os.getenv("PINECONE_CLOUD", "aws"),
        pinecone_region=os.getenv("PINECONE_REGION", "us-east-1"),
        pinecone_namespace=os.getenv("PINECONE_NAMESPACE", "default"),
        embedding_model=os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ),
        top_k=int(os.getenv("TOP_K", "5")),
        chunk_size=int(os.getenv("CHUNK_SIZE", "900")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "120")),
        max_context_chars=int(os.getenv("MAX_CONTEXT_CHARS", "6000")),
    )
