"""OpenAI-compatible client for OpenCode Go (chat and embeddings)."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Iterator, Sequence

import numpy as np


class OpenCodeError(RuntimeError):
    """OpenCode Go is unreachable or returned an invalid response."""


class OpenCodeClient:
    USER_AGENT = "opencode/2.4.2"

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str = "beam-free",
        timeout: float = 180.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.last_usage: dict | None = None

    @property
    def provider(self) -> str:
        return "opencode-go"

    def _headers(self, stream: bool = False) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if stream else "application/json",
            "User-Agent": self.USER_AGENT,
            # OpenCode Go requires a session header to route the request.
            "x-opencode-session": str(uuid.uuid4()),
        }

    def _model_data(self, timeout: float = 5.0) -> list[dict]:
        request = urllib.request.Request(f"{self.base_url}/models", headers=self._headers())
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = json.load(response)
        except (urllib.error.HTTPError, urllib.error.URLError, OSError, ValueError):
            return []
        data = payload.get("data") or []
        return [item for item in data if isinstance(item, dict)]

    def models(self, timeout: float = 5.0) -> list[str]:
        return [item.get("id", "") for item in self._model_data(timeout)]

    def model_catalog(self, timeout: float = 5.0) -> list[dict]:
        catalog = []
        for item in self._model_data(timeout):
            cost = item.get("cost") or {}
            text = cost.get("text") or {}
            price_in = (text.get("input") or {}).get("price", 0) or 0
            price_out = (text.get("output") or {}).get("price", 0) or 0
            catalog.append(
                {
                    "id": item.get("id", ""),
                    "name": item.get("name", item.get("id", "")),
                    "type": item.get("type", "chat"),
                    "free": price_in == 0 and price_out == 0,
                    "cost_input": price_in,
                }
            )
        return catalog

    def available(self, timeout: float = 5.0) -> bool:
        return bool(self.models(timeout=timeout))

    def chat_options(self, num_ctx: int, num_predict: int, temperature: float) -> dict:
        # beam-free and deepseek-v4.1-flash are reasoning models: reasoning
        # tokens count against max_tokens. A 1024 budget was consumed by
        # reasoning and cut long grounded answers mid-sentence. Keep 4096 for
        # the answer plus reasoning; the prompt stays well below the context.
        return {
            "temperature": temperature,
            "max_tokens": max(num_predict, 4096),
            "top_p": 0.9,
            "reasoning_effort": "low",
        }

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        payload = {"model": self.model, "input": list(texts)}
        request = urllib.request.Request(
            f"{self.base_url}/embeddings",
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(),
        )
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    body = json.load(response)
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")[:500]
                last_error = OpenCodeError(f"OpenCode Go respondió {exc.code}: {detail}")
                if exc.code != 429 and exc.code < 500:
                    raise last_error from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_error = OpenCodeError(f"No se pudo conectar con OpenCode Go: {exc}")
            if attempt < 2:
                time.sleep(2**attempt)
        else:
            raise last_error or OpenCodeError("OpenCode Go no respondió.")
        data = body.get("data") or []
        data = sorted(data, key=lambda item: item.get("index", 0))
        vectors = np.asarray([item.get("embedding") for item in data], dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(texts):
            raise OpenCodeError("OpenCode Go devolvió embeddings con una forma inesperada.")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms

    def stream_chat(
        self,
        messages: list[dict],
        options: dict,
        timeout: float | None = None,
    ) -> Iterator[str]:
        self.last_usage = None
        self.last_finish_reason = None
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            **options,
        }
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(stream=True),
        )
        try:
            response = urllib.request.urlopen(request, timeout=timeout or self.timeout)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:500]
            raise OpenCodeError(f"OpenCode Go respondió {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise OpenCodeError(f"No se pudo conectar con OpenCode Go: {exc}") from exc

        with response:
            for raw_line in response:
                line = raw_line.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except ValueError:
                    continue
                if chunk.get("usage"):
                    self.last_usage = chunk["usage"]
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                if choice.get("finish_reason"):
                    self.last_finish_reason = choice["finish_reason"]
                delta = choice.get("delta") or {}
                content = delta.get("content") or ""
                if content:
                    yield content
