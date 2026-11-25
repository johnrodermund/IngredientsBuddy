import sys
import types

import pytest

from ingredientsbuddy.embeddings import FastEmbedder


@pytest.fixture
def fake_fastembed(monkeypatch):
    created = []

    class TextEmbedding:
        def __init__(self, model_name, **kwargs):
            created.append((model_name, kwargs))

        def embed(self, texts):
            return [[0.5] * 384 for _ in texts]

    monkeypatch.setitem(sys.modules, "fastembed", types.SimpleNamespace(TextEmbedding=TextEmbedding))
    return created


def test_offline_mode_loads_local_files_only(fake_fastembed, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert FastEmbedder().embed(["salt"]) == [[0.5] * 384]
    assert fake_fastembed == [("BAAI/bge-small-en-v1.5", {"local_files_only": True})]


def test_online_mode_may_download(fake_fastembed, monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    FastEmbedder().embed(["salt"])
    assert fake_fastembed == [("BAAI/bge-small-en-v1.5", {"local_files_only": False})]
