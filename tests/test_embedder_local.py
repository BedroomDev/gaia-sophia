"""LocalEmbedder: max_seq_length setting, with a fake sentence_transformers module."""

from __future__ import annotations

import asyncio
import sys
import types
from collections.abc import Sequence
from typing import Any

import pytest

from gaia.config import Settings
from gaia.rag.embedder import LocalEmbedder, build_embedder

DEFAULT_SEQ = 128


class FakeModel:
    """Stands in for ``SentenceTransformer``; remembers every instance."""

    instances: list[FakeModel] = []

    def __init__(self, name: str) -> None:
        self.name = name
        self.max_seq_length = DEFAULT_SEQ
        FakeModel.instances.append(self)

    def get_sentence_embedding_dimension(self) -> int:
        return 8

    def encode(self, texts: Sequence[str], normalize_embeddings: bool = False) -> list[list[float]]:
        return [[1.0] + [0.0] * 7 for _ in texts]


@pytest.fixture
def fake_st(monkeypatch: pytest.MonkeyPatch) -> type[FakeModel]:
    FakeModel.instances = []
    module: Any = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = FakeModel
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    return FakeModel


def test_default_keeps_the_model_window(fake_st: type[FakeModel]) -> None:
    embedder = LocalEmbedder("tiny-model")
    assert embedder.max_seq_length == 0
    assert asyncio.run(embedder.embed(["a", "b"])) == [[1.0] + [0.0] * 7] * 2
    assert fake_st.instances[0].max_seq_length == DEFAULT_SEQ
    assert embedder.dim == 8
    assert embedder.name == "local:tiny-model"


def test_positive_value_widens_the_window(fake_st: type[FakeModel]) -> None:
    embedder = LocalEmbedder("tiny-model", max_seq_length=384)
    assert embedder.max_seq_length == 384
    asyncio.run(embedder.embed(["a"]))
    assert fake_st.instances[0].max_seq_length == 384
    assert embedder.name == "local:tiny-model"  # the name does not carry the window


def test_build_embedder_passes_the_setting(fake_st: type[FakeModel]) -> None:
    settings = Settings(_env_file=None, embedder="local", local_max_seq_length=256)
    embedder = build_embedder(settings)
    assert isinstance(embedder, LocalEmbedder)
    assert embedder.max_seq_length == 256
    asyncio.run(embedder.embed(["a"]))
    assert fake_st.instances[0].max_seq_length == 256

    default = build_embedder(Settings(_env_file=None, embedder="local"))
    assert isinstance(default, LocalEmbedder) and default.max_seq_length == 0


def test_setting_defaults_to_model_window() -> None:
    assert Settings(_env_file=None).local_max_seq_length == 0
