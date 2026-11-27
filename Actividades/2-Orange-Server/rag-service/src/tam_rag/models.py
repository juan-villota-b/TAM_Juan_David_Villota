"""Runtime model selection: chat and embedding providers with a persisted choice."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from .config import Config
from .ollama_client import OllamaClient
from .opencode_client import OpenCodeClient


class ModelSelectionError(RuntimeError):
    """The requested provider or model is not supported."""


class RuntimeModels:
    """Holds the live chat and embedding clients.

    The selection is global for this single-user service. It is persisted in
    ``<data_dir>/models.json`` so a restart keeps the chosen models.
    """

    CHAT_PROVIDERS = {"ollama", "opencode-go"}
    EMBED_PROVIDERS = {"ollama", "opencode-go"}

    def __init__(
        self,
        cfg: Config,
        chat=None,
        embedder=None,
    ) -> None:
        self.cfg = cfg
        self.lock = threading.RLock()
        self.embed_version = 0
        self.local_enabled = False
        self._catalog_cache: tuple[float, dict] | None = None
        self.path = Path(cfg.data_dir) / "models.json"
        self.chat_provider = cfg.chat_provider
        self.chat_model = cfg.chat_model
        self.embed_provider = cfg.embed_provider
        self.embed_model = cfg.embed_model
        self._load_selection()
        self.local = OllamaClient(cfg.ollama_url, cfg.chat_model, cfg.embed_model)
        self.chat = chat if chat is not None else self._build_chat(
            self.chat_provider, self.chat_model
        )
        self.embedder = embedder if embedder is not None else self._build_embedder(
            self.embed_provider, self.embed_model
        )

    # ---------------------------------------------------------------- selection
    @staticmethod
    def _split(value: str) -> tuple[str, str]:
        provider, _, model = (value or "").partition("/")
        if not provider or not model:
            raise ModelSelectionError(f"Modelo inválido: {value!r}. Usá 'proveedor/modelo'.")
        return provider, model

    def _build_chat(self, provider: str, model: str):
        if provider == "opencode-go":
            if not self.cfg.opencode_api_key:
                raise ModelSelectionError("OPENCODE_API_KEY no está configurada.")
            return OpenCodeClient(self.cfg.opencode_base_url, self.cfg.opencode_api_key, model)
        if provider == "ollama":
            return OllamaClient(self.cfg.ollama_url, model, self.cfg.embed_model)
        raise ModelSelectionError(f"Proveedor de chat no soportado: {provider}")

    def _build_embedder(self, provider: str, model: str):
        if provider == "opencode-go":
            if not self.cfg.opencode_api_key:
                raise ModelSelectionError("OPENCODE_API_KEY no está configurada.")
            return OpenCodeClient(self.cfg.opencode_base_url, self.cfg.opencode_api_key, model)
        if provider == "ollama":
            return OllamaClient(self.cfg.ollama_url, self.cfg.chat_model, model)
        raise ModelSelectionError(f"Proveedor de embeddings no soportado: {provider}")

    def set_chat(self, value: str) -> None:
        provider, model = self._split(value)
        if provider not in self.CHAT_PROVIDERS:
            raise ModelSelectionError(f"Proveedor de chat no soportado: {provider}")
        if provider == "ollama" and not self.local_enabled:
            raise ModelSelectionError(
                "Los modelos locales están desactivados. Conectá Ollama desde la página."
            )
        client = self._build_chat(provider, model)
        with self.lock:
            self.chat = client
            self.chat_provider = provider
            self.chat_model = model
            self._catalog_cache = None
            self._save_selection()

    def set_embedding(self, value: str) -> None:
        provider, model = self._split(value)
        if provider not in self.EMBED_PROVIDERS:
            raise ModelSelectionError(f"Proveedor de embeddings no soportado: {provider}")
        if provider == "ollama" and not self.local_enabled:
            raise ModelSelectionError(
                "Los modelos locales están desactivados. Conectá Ollama desde la página."
            )
        client = self._build_embedder(provider, model)
        with self.lock:
            self.embedder = client
            self.embed_provider = provider
            self.embed_model = model
            self.embed_version += 1
            self._catalog_cache = None
            self._save_selection()

    def embedding_client(self):
        """Return the current embedder and its version without holding the lock later."""
        with self.lock:
            return self.embedder, self.embed_version

    def set_local_enabled(self, enabled: bool) -> None:
        with self.lock:
            self.local_enabled = bool(enabled)
            self._catalog_cache = None

    def invalidate_catalog(self) -> None:
        with self.lock:
            self._catalog_cache = None

    def chat_options(self, num_ctx: int, num_predict: int, temperature: float) -> dict:
        return self.chat.chat_options(num_ctx, num_predict, temperature)

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "chat_provider": self.chat_provider,
                "chat_model": self.chat_model,
                "chat_value": f"{self.chat_provider}/{self.chat_model}",
                "embed_provider": self.embed_provider,
                "embed_model": self.embed_model,
                "embed_value": f"{self.embed_provider}/{self.embed_model}",
            }

    # ---------------------------------------------------------------- catalog
    def available(self) -> dict:
        now = time.monotonic()
        if self._catalog_cache and now - self._catalog_cache[0] < 30:
            cached = dict(self._catalog_cache[1])
            cached["current"] = self.snapshot()
            return cached
        local = self.local.models() if self.local_enabled else []
        local_embeddings = [name for name in local if "embed" in name.lower()]
        local_chat = [name for name in local if "embed" not in name.lower()]

        chat: list[dict] = []
        embedding: list[dict] = [
            {
                "value": f"ollama/{name}",
                "label": f"Ollama · {name}",
                "provider": "ollama",
                "model": name,
                "free": True,
            }
            for name in local_embeddings
        ]
        for name in local_chat:
            chat.append(
                {
                    "value": f"ollama/{name}",
                    "label": f"ollama · {name}",
                    "provider": "ollama",
                    "model": name,
                    "free": True,
                }
            )

        if self.cfg.opencode_api_key:
            catalog = OpenCodeClient(
                self.cfg.opencode_base_url, self.cfg.opencode_api_key, self.cfg.chat_model
            ).model_catalog()
            for item in catalog:
                model_id = item.get("id", "")
                if not model_id:
                    continue
                if item.get("type") == "embedding":
                    embedding.append(
                        {
                            "value": f"opencode-go/{model_id}",
                            "label": f"OpenCode Go · {item.get('name', model_id)}",
                            "provider": "opencode-go",
                            "model": model_id,
                            "free": bool(item.get("free")),
                            "cost_input": item.get("cost_input", 0),
                        }
                    )
                elif item.get("free"):
                    chat.append(
                        {
                            "value": f"opencode-go/{model_id}",
                            "label": f"OpenCode Go · {item.get('name', model_id)}",
                            "provider": "opencode-go",
                            "model": model_id,
                            "free": True,
                        }
                    )

        if not self.local_enabled:
            chat = [item for item in chat if item["provider"] != "ollama"]
            embedding = [item for item in embedding if item["provider"] != "ollama"]

        current = self.snapshot()
        chat_value = current["chat_value"]
        embed_value = current["embed_value"]
        if (
            (self.local_enabled or current["chat_provider"] != "ollama")
            and not any(item["value"] == chat_value for item in chat)
        ):
            chat.insert(
                0,
                {
                    "value": chat_value,
                    "label": f"{current['chat_provider']} · {current['chat_model']}",
                    "provider": current["chat_provider"],
                    "model": current["chat_model"],
                    "free": None,
                },
            )
        if (
            (self.local_enabled or current["embed_provider"] != "ollama")
            and not any(item["value"] == embed_value for item in embedding)
        ):
            embedding.insert(
                0,
                {
                    "value": embed_value,
                    "label": f"{current['embed_provider']} · {current['embed_model']}",
                    "provider": current["embed_provider"],
                    "model": current["embed_model"],
                    "free": None,
                },
            )
        result = {"chat": chat, "embedding": embedding, "current": current}
        self._catalog_cache = (now, {"chat": chat, "embedding": embedding})
        return result

    # ---------------------------------------------------------------- persistence
    def _load_selection(self) -> None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(data, dict):
            return
        if data.get("chat_provider") in self.CHAT_PROVIDERS and data.get("chat_model"):
            self.chat_provider = str(data["chat_provider"])
            self.chat_model = str(data["chat_model"])
        if data.get("embed_provider") in self.EMBED_PROVIDERS and data.get("embed_model"):
            self.embed_provider = str(data["embed_provider"])
            self.embed_model = str(data["embed_model"])

    def _save_selection(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "chat_provider": self.chat_provider,
            "chat_model": self.chat_model,
            "embed_provider": self.embed_provider,
            "embed_model": self.embed_model,
        }
        self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
