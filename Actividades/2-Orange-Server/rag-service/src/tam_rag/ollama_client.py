"""Minimal Ollama HTTP client: embeddings, streaming chat and the domain classifier."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Iterator, Sequence

import numpy as np


class OllamaError(RuntimeError):
    """Ollama is unreachable or returned an invalid response."""


class OllamaClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        chat_model: str = "qwen3:0.6b",
        embed_model: str = "qwen3-embedding:0.6b",
        timeout: float = 180.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.chat_model = chat_model
        self.embed_model = embed_model
        self.timeout = timeout
        self.last_usage: dict | None = None

    def _request(self, path: str, payload: dict | None = None, timeout: float | None = None):
        url = f"{self.base_url}{path}"
        data = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(url, data=data, headers=headers)
        try:
            return urllib.request.urlopen(request, timeout=timeout or self.timeout)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:400]
            raise OllamaError(f"Ollama respondió {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise OllamaError(f"No se pudo conectar con Ollama en {self.base_url}: {exc}") from exc

    def models(self, timeout: float = 3.0) -> list[str]:
        try:
            with self._request("/api/tags", timeout=timeout) as response:
                payload = json.load(response)
        except (OllamaError, ValueError):
            return []
        return [item.get("name", "") for item in payload.get("models", [])]

    def available(self, timeout: float = 3.0) -> bool:
        return bool(self.models(timeout=timeout))

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        payload = {
            "model": self.embed_model,
            "input": list(texts),
            "truncate": True,
        }
        with self._request("/api/embed", payload) as response:
            body = json.load(response)
        vectors = body.get("embeddings")
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            raise OllamaError("Ollama devolvió embeddings vacíos o con otra cantidad.")
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(texts):
            raise OllamaError("Ollama devolvió embeddings con una forma inesperada.")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return matrix / norms

    def chat_options(self, num_ctx: int, num_predict: int, temperature: float) -> dict:
        return {
            "num_ctx": num_ctx,
            "num_predict": num_predict,
            "temperature": temperature,
            "top_p": 0.9,
            "repeat_penalty": 1.05,
        }

    def stream_chat(
        self,
        messages: list[dict],
        options: dict,
        timeout: float | None = None,
    ) -> Iterator[str]:
        self.last_usage = None
        self.last_finish_reason = None
        payload = {
            "model": self.chat_model,
            "messages": messages,
            "stream": True,
            "think": False,
            "options": options,
        }
        with self._request("/api/chat", payload, timeout=timeout) as response:
            for raw_line in response:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                except ValueError:
                    continue
                if chunk.get("error"):
                    raise OllamaError(str(chunk["error"]))
                message = chunk.get("message") or {}
                content = message.get("content") or ""
                if content:
                    yield content
                if chunk.get("done"):
                    self.last_finish_reason = chunk.get("done_reason")
                    self.last_usage = {
                        key: chunk[key]
                        for key in (
                            "prompt_eval_count",
                            "eval_count",
                            "prompt_eval_duration",
                            "eval_duration",
                            "total_duration",
                        )
                        if chunk.get(key) is not None
                    }
                    break
