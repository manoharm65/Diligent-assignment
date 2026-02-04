from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


SUPPORTED_EXTS = {".txt", ".md", ".pdf"}


@dataclass(frozen=True)
class Document:
    path: str
    text: str


def _read_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    pages: list[str] = []
    for p in reader.pages:
        extracted = p.extract_text() or ""
        pages.append(extracted)
    return "\n\n".join(pages)


def load_documents(data_dir: str) -> list[Document]:
    root = Path(data_dir).resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Data directory not found: {root}")

    docs: list[Document] = []
    for file_path in root.rglob("*"):
        if not file_path.is_file():
            continue
        if file_path.suffix.lower() not in SUPPORTED_EXTS:
            continue

        try:
            if file_path.suffix.lower() == ".pdf":
                text = _read_pdf(file_path)
            else:
                text = _read_text_file(file_path)

            text = (text or "").strip()
            if text:
                docs.append(Document(path=os.path.relpath(file_path, root), text=text))
        except Exception as e:
            # Skip unreadable files but keep ingestion running
            print(f"[WARN] Failed to load {file_path}: {e}")

    return docs
