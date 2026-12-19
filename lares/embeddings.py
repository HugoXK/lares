"""Embedding providers for semantic retrieval.

The retrieval score blends token relevance with vector similarity when a query
embedding is available (see ``memory.retrieve``). Providers are a seam like
everything else:

- ``DeterministicEmbedder`` — signed hash projection of the same deterministic
  token stream the keyword scorer uses. Zero dependencies, offline, stable.
  It carries structural overlap, not semantics; the semantic win comes from a
  configured provider.
- ``OpenAICompatibleEmbedder`` — any ``POST /embeddings`` endpoint
  (OpenAI, DeepSeek, vLLM, Ollama, ...), stdlib ``urllib`` only.

Embeddings are stored per relic in the ``memory_embeddings`` table (schema
v25) so they never bloat API payloads. The row is keyed by
``(tenant_id, memory_id, model)``, so a model change occupies its own row
instead of overwriting a vector from an incompatible space. The production
upgrade path is a pgvector column behind the same ``Repository`` port.
"""

from __future__ import annotations

import hashlib
import json
import math
import urllib.error
import urllib.request
from typing import Any, List, Optional, Protocol, Sequence

from .memory import cosine, tokens  # noqa: F401  (re-exported for callers)

__all__ = [
    "cosine",
    "DEFAULT_DIM",
    "DeterministicEmbedder",
    "EmbeddingProvider",
    "OpenAICompatibleEmbedder",
    "build_provider",
]

DEFAULT_DIM = 256


class EmbeddingProvider(Protocol):
    name: str

    def embed(self, texts: Sequence[str]) -> List[List[float]]: ...


class DeterministicEmbedder:
    """Signed hash projection over the deterministic token stream."""

    def __init__(self, dim: int = DEFAULT_DIM) -> None:
        self.dim = max(16, int(dim))
        # The projection space depends on the dimension: a different dim is a
        # different vector space, so it must land in its own identity row.
        self.name = f"deterministic-hash-{self.dim}"

    def _project(self, text: str) -> List[float]:
        vector = [0.0] * self.dim
        for token in tokens(text):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[bucket] += sign
        norm = math.sqrt(sum(value * value for value in vector))
        if norm <= 0.0:
            return vector
        return [value / norm for value in vector]

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        return [self._project(text or "") for text in texts]


class OpenAICompatibleEmbedder:
    """Embeddings gateway for OpenAI-compatible ``POST /embeddings``."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        *,
        timeout: float = 30.0,
        max_batch: int = 64,
    ) -> None:
        if not base_url:
            raise ValueError("base_url is required")
        if not api_key:
            raise ValueError("api_key is required")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        # Models may share a dimension yet live in incompatible spaces; keep
        # the model id in the provider identity so reads never mix them.
        self.name = f"openai-compatible-embeddings:{self.model}"
        self.timeout = timeout
        self.max_batch = max(4, int(max_batch))

    def _request(self, chunk: Sequence[str]) -> List[List[float]]:
        body = json.dumps(
            {"model": self.model, "input": [str(text) for text in chunk]}
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/embeddings",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "User-Agent": "lares/0.1",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = ""
            try:
                detail = error.read().decode("utf-8")[:200]
            except Exception:
                detail = ""
            raise ValueError(f"embedding provider HTTP {error.code}: {detail}")
        except Exception as error:
            raise ValueError(f"embedding call failed: {error}")

        vectors: List[List[float]] = []
        try:
            for item in payload["data"]:
                vectors.append([float(x) for x in item["embedding"]])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"invalid embedding response: {error}")
        if len(vectors) != len(chunk):
            raise ValueError("embedding response length mismatch")
        return vectors

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        result: List[List[float]] = []
        batch = [str(text or "") for text in texts]
        for start in range(0, len(batch), self.max_batch):
            result.extend(self._request(batch[start : start + self.max_batch]))
        return result


def build_provider(
    config: Optional[Any] = None,
    *,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
) -> EmbeddingProvider:
    """Build an embedding provider from explicit values or a ``Config``."""

    resolved_base = base_url or getattr(config, "embedding_base_url", None)
    resolved_key = api_key or getattr(config, "embedding_api_key", None)
    resolved_model = model or getattr(config, "embedding_model", None)

    if resolved_base and resolved_key and resolved_model:
        return OpenAICompatibleEmbedder(
            resolved_base,
            resolved_key,
            resolved_model,
            timeout=getattr(config, "embedding_timeout", 5.0),
        )
    return DeterministicEmbedder(
        getattr(config, "embedding_dim", DEFAULT_DIM) or DEFAULT_DIM
    )
