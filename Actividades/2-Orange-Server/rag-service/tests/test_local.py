import pytest

from tam_rag.config import Config
from tam_rag.models import ModelSelectionError, RuntimeModels

from conftest import FakeOllama


class LocalCatalog:
    def models(self, timeout=3):
        return ["qwen3:0.6b", "qwen3-embedding:0.6b"]


def test_runtime_models_reject_ollama_when_local_is_off(tmp_path):
    cfg = Config(data_dir=tmp_path / "data")
    models = RuntimeModels(cfg, chat=FakeOllama(), embedder=FakeOllama())
    with pytest.raises(ModelSelectionError):
        models.set_chat("ollama/qwen3:0.6b")
    with pytest.raises(ModelSelectionError):
        models.set_embedding("ollama/qwen3-embedding:0.6b")


def test_catalog_hides_local_models_until_enabled(tmp_path):
    cfg = Config(data_dir=tmp_path / "data")
    models = RuntimeModels(cfg, chat=FakeOllama(), embedder=FakeOllama())
    models.local = LocalCatalog()

    data = models.available()
    assert all(item["provider"] != "ollama" for item in data["chat"])
    assert all(item["provider"] != "ollama" for item in data["embedding"])

    models.set_local_enabled(True)
    data = models.available()
    assert any(item["provider"] == "ollama" for item in data["chat"])
    assert any(item["provider"] == "ollama" for item in data["embedding"])
