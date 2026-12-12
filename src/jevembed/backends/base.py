from dataclasses import dataclass, field
import threading
from typing import Protocol


@dataclass(frozen=True)
class EmbeddingInput:
    role: str
    instruction: str
    text: str


@dataclass
class EmbeddingBatch:
    vectors: list
    input_tokens: int | None
    usage_source: str = "backend"
    metadata: dict = field(default_factory=dict)


class EmbeddingBackend(Protocol):
    def encode(self, items: list[EmbeddingInput]) -> EmbeddingBatch: ...


class DecisionBackend(Protocol):
    """Native heads return a standard response and per-question diagnostics."""

    def prepare(self) -> dict: ...

    def evaluate(self, request: dict, plans: list) -> tuple[dict, dict]: ...


class LocalModelBackend:
    """Shared lazy loading and synchronization; subclasses implement _load()."""

    def __init__(self, *, config, model=None):
        self.config = config
        self._model = model
        self._lock = threading.RLock()
        self.metadata = {}

    def prepare(self):
        with self._lock:
            if self._model is None:
                self._load()
            return self.metadata

    def _load(self):
        raise NotImplementedError
