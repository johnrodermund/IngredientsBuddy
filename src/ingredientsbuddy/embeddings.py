import os
from typing import Any, Protocol


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class FastEmbedder:
    """fastembed model, loaded lazily on first use so imports and tests stay offline.

    With HF_HUB_OFFLINE=1 (set in the production image, which bakes the model in) the model is
    loaded from the local cache only and the Hugging Face hub is never contacted.
    """

    dim = 384

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5") -> None:
        self.model = model
        self._engine: Any = None

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if self._engine is None:
            from fastembed import TextEmbedding

            offline = os.environ.get("HF_HUB_OFFLINE") == "1"
            self._engine = TextEmbedding(model_name=self.model, local_files_only=offline)
        return [[float(x) for x in v] for v in self._engine.embed(texts)]
