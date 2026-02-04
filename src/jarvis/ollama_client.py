from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Iterable, Iterator

import requests


@dataclass(frozen=True)
class ChatMessage:
    role: str  # system | user | assistant
    content: str


class OllamaClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_s: int = 120,
        options: dict | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout_s = timeout_s
        self._options = options or {}

    def chat_stream(self, messages: list[ChatMessage]) -> Iterator[str]:
        url = f"{self._base_url}/api/chat"
        payload = {
            "model": self._model,
            "messages": [m.__dict__ for m in messages],
            "stream": True,
            "options": self._options,
        }

        with requests.post(url, json=payload, stream=True, timeout=self._timeout_s) as r:
            r.raise_for_status()
            for line in r.iter_lines(decode_unicode=True):
                if not line:
                    continue
                obj = json.loads(line)
                if obj.get("error"):
                    raise RuntimeError(obj["error"])
                msg = obj.get("message") or {}
                token = msg.get("content")
                if token:
                    yield token
                if obj.get("done"):
                    break

    def chat(self, messages: list[ChatMessage]) -> str:
        return "".join(self.chat_stream(messages))
