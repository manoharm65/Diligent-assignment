from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Iterable

from pinecone import Pinecone, ServerlessSpec


@dataclass(frozen=True)
class VectorMatch:
    id: str
    score: float
    metadata: dict[str, Any]


class PineconeStore:
    def __init__(
        self,
        api_key: str,
        index_name: str,
        cloud: str,
        region: str,
        dimension: int,
        namespace: str,
    ) -> None:
        self._pc = Pinecone(api_key=api_key)
        self._index_name = index_name
        self._namespace = namespace

        existing = {i.name for i in self._pc.list_indexes()}
        created = False
        if index_name not in existing:
            self._pc.create_index(
                name=index_name,
                dimension=dimension,
                metric="cosine",
                spec=ServerlessSpec(cloud=cloud, region=region),
            )
            created = True

        # Wait briefly for index readiness only when creating it.
        if created:
            for _ in range(90):
                desc = self._pc.describe_index(index_name)
                if getattr(desc, "status", None) and desc.status.get("ready"):
                    break
                time.sleep(1)

        self._index = self._pc.Index(index_name)

    @property
    def namespace(self) -> str:
        return self._namespace

    def upsert(
        self,
        vectors: list[tuple[str, list[float], dict[str, Any]]],
        batch_size: int = 100,
    ) -> None:
        for i in range(0, len(vectors), batch_size):
            batch = vectors[i : i + batch_size]
            self._index.upsert(vectors=batch, namespace=self._namespace)

    def query(
        self,
        vector: list[float],
        top_k: int,
        filter: dict[str, Any] | None = None,
    ) -> list[VectorMatch]:
        res = self._index.query(
            vector=vector,
            top_k=top_k,
            include_metadata=True,
            namespace=self._namespace,
            filter=filter,
        )

        matches: list[VectorMatch] = []
        for m in getattr(res, "matches", []) or []:
            matches.append(
                VectorMatch(
                    id=m.get("id") if isinstance(m, dict) else m.id,
                    score=m.get("score") if isinstance(m, dict) else m.score,
                    metadata=m.get("metadata") if isinstance(m, dict) else (m.metadata or {}),
                )
            )
        return matches
