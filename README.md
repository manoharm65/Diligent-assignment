# Build Your Own Jarvis – Personal AI Assistant (Local)

This project is a **working enterprise-style Jarvis assistant** that runs locally:

- **LLM (Self-hosted):** LLaMA via **Ollama** (no cloud LLM API)
- **RAG:** Retrieval-Augmented Generation using your enterprise docs
- **Vector DB:** **Pinecone** for storage + retrieval
- **Embeddings:** **sentence-transformers** (local)
- **UI:** **Streamlit** conversational chatbot

## What problem this solves (simple)
You want a chatbot that answers questions using your company’s knowledge (policies, SOPs, runbooks, docs). The assistant:
1) stores your documents as vectors in Pinecone, 2) retrieves the most relevant chunks for each question, 3) asks the local LLaMA model (Ollama) to answer using that retrieved context.

## System Architecture
- **Ingestion** (`ingest.py`)
  - Loads files from `data/` (`.txt`, `.md`, `.pdf`)
  - Chunks text
  - Embeds chunks using sentence-transformers
  - Upserts vectors + metadata into Pinecone
- **Chat (RAG)** (`app.py`)
  - Embeds the user question
  - Queries Pinecone Top-K
  - Builds a grounded prompt with retrieved context
  - Calls local Ollama chat API
  - Streams answer in Streamlit UI

## 1) Prerequisites

### Install Ollama & pull a LLaMA model
1. Install Ollama: https://ollama.com
2. Pull a model (example):

```bash
ollama pull llama3.1
```

Make sure Ollama is running (default base URL: `http://localhost:11434`).

### Pinecone
Create a Pinecone account and API key.

## 2) Setup (Windows PowerShell)

```powershell
cd D:\Projects\GITHUB_CLONE\jarvis_assistant
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

copy .env.example .env
notepad .env
```

Set `PINECONE_API_KEY` in `.env`.

## 3) Add enterprise knowledge

Put your documents into `data/`.

Example files are included. Ingest them:

```powershell
python ingest.py --data_dir data
```

## 4) Run the chatbot UI

```powershell
streamlit run app.py
```

Open the URL printed by Streamlit (usually `http://localhost:8501`).

## Tips
- If you change `EMBEDDING_MODEL`, re-ingest into a fresh index (dimension must match).
- Keep sensitive docs in a private Pinecone project/namespace.
