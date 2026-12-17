"""Approved-reply embedding centroid distance for persona drift (#26).

Builds a unit centroid from a character's consented, approved replies, then
measures a reply's cosine distance from it. Vectors are validated (finite,
consistent dimension, non-zero); provider failures, model/dimension changes and
zero centroids raise typed ``CentroidError`` instead of fabricating a score.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

from .memory import cosine

CENTROID_VERSION = "approved-centroid/1"
DEFAULT_MIN_APPROVED = 3
DEFAULT_DISTANCE_THRESHOLD = 0.35
_ZERO_NORM = 1e-12


class CentroidError(ValueError):
    """A centroid cannot be built, serialized, or compared safely."""


def _model_name(embedder: Any) -> str:
    for attribute in ("model", "name"):
        value = getattr(embedder, attribute, None)
        if value is not None and str(value).strip():
            return str(value).strip()
    return type(embedder).__name__


def _vector(raw: Any, *, path: str) -> List[float]:
    if isinstance(raw, (str, bytes, bytearray, Mapping)) or not isinstance(raw, Sequence):
        raise CentroidError(f"{path} must be a sequence of numbers")
    if not raw:
        raise CentroidError(f"{path} must not be empty")
    values: List[float] = []
    for index, item in enumerate(raw):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise CentroidError(f"{path}[{index}] must be a number")
        number = float(item)
        if not math.isfinite(number):
            raise CentroidError(f"{path}[{index}] must be finite")
        values.append(number)
    return values


def _normalise(vector: Sequence[float]) -> List[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm <= _ZERO_NORM:
        raise CentroidError("vector has zero norm")
    return [value / norm for value in vector]


def _embed(embedder: Any, texts: Sequence[str]) -> List[List[float]]:
    if not hasattr(embedder, "embed"):
        raise CentroidError("embedder must expose embed(texts)")
    try:
        raw = embedder.embed(list(texts))
    except Exception as error:
        raise CentroidError(f"embedding provider failed: {type(error).__name__}") from None
    if isinstance(raw, (str, bytes, bytearray, Mapping)) or not isinstance(raw, Sequence):
        raise CentroidError("embedding provider returned a non-sequence")
    if len(raw) != len(texts):
        raise CentroidError(
            f"embedding provider returned {len(raw)} vectors for {len(texts)} texts"
        )
    return [_vector(item, path=f"embedding[{index}]") for index, item in enumerate(raw)]


def _threshold(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CentroidError("threshold must be a number")
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 2.0:
        raise CentroidError("threshold must be between 0 and 2")
    return number


def _minimum(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise CentroidError("min_samples must be a positive integer")
    return value


@dataclass(frozen=True)
class ApprovedReplyCentroid:
    """An immutable, serializable centroid of one character's approved voice."""

    character_id: str
    model: str
    dimension: int
    centroid: Tuple[float, ...]
    sample_count: int
    threshold: float = DEFAULT_DISTANCE_THRESHOLD

    def __post_init__(self) -> None:
        if not isinstance(self.character_id, str) or not self.character_id.strip():
            raise CentroidError("character_id must be a non-empty string")
        if not isinstance(self.model, str) or not self.model.strip():
            raise CentroidError("model must be a non-empty string")
        if isinstance(self.dimension, bool) or not isinstance(self.dimension, int) or self.dimension < 1:
            raise CentroidError("dimension must be a positive integer")
        vector = _vector(self.centroid, path="centroid")
        if self.dimension != len(vector):
            raise CentroidError("centroid length does not match dimension")
        _normalise(vector)
        if not math.isclose(math.sqrt(sum(value * value for value in vector)), 1.0,
                            rel_tol=1e-9, abs_tol=1e-9):
            raise CentroidError("centroid must be a unit vector")
        if isinstance(self.sample_count, bool) or not isinstance(self.sample_count, int) or self.sample_count < 1:
            raise CentroidError("sample_count must be a positive integer")
        _threshold(self.threshold)
        object.__setattr__(self, "character_id", self.character_id.strip())
        object.__setattr__(self, "model", self.model.strip())
        object.__setattr__(self, "centroid", tuple(vector))

    @classmethod
    def build(cls, character_id: str, texts: Iterable[str], embedder: Any, *,
              min_samples: int = DEFAULT_MIN_APPROVED,
              threshold: float = DEFAULT_DISTANCE_THRESHOLD) -> "ApprovedReplyCentroid":
        minimum, limit = _minimum(min_samples), _threshold(threshold)
        if not isinstance(character_id, str) or not character_id.strip():
            raise CentroidError("character_id must be a non-empty string")
        try:
            batch = list(texts)
        except TypeError:
            raise CentroidError("texts must be iterable") from None
        for index, text in enumerate(batch):
            if not isinstance(text, str) or not text.strip():
                raise CentroidError(f"approved text [{index}] must be non-empty")
        if len(batch) < minimum:
            raise CentroidError(f"need at least {minimum} approved replies, got {len(batch)}")
        model = _model_name(embedder)
        vectors = _embed(embedder, batch)
        if len({len(vector) for vector in vectors}) != 1:
            raise CentroidError("embedding dimensions are inconsistent")
        unit = [_normalise(vector) for vector in vectors]
        centroid = [sum(vector[i] for vector in unit) / len(unit) for i in range(len(unit[0]))]
        return cls(character_id=character_id, model=model, dimension=len(centroid),
                   centroid=tuple(_normalise(centroid)), sample_count=len(unit), threshold=limit)

    @classmethod
    def from_exemplars(cls, character_id: str, rows: Iterable[Mapping[str, Any]], embedder: Any, *,
                       min_samples: int = DEFAULT_MIN_APPROVED,
                       threshold: float = DEFAULT_DISTANCE_THRESHOLD) -> "ApprovedReplyCentroid":
        """Build from approved, consented exemplar rows, deduped by id in id order."""
        if not isinstance(character_id, str) or not character_id.strip():
            raise CentroidError("character_id must be a non-empty string")
        _minimum(min_samples)
        try:
            items = list(rows)
        except TypeError:
            raise CentroidError("rows must be iterable") from None
        eligible: Dict[str, str] = {}
        for index, row in enumerate(items):
            if not isinstance(row, Mapping):
                raise CentroidError(f"exemplar [{index}] must be an object")
            owner = row.get("character_id")
            if owner is not None and owner != character_id:
                raise CentroidError("exemplar belongs to another character")
            if row.get("source") != "approved" or row.get("consent") not in (True, 1):
                continue
            ident, text = row.get("id"), row.get("text")
            if not isinstance(ident, str) or not ident.strip():
                raise CentroidError(f"approved exemplar [{index}] needs an id")
            if not isinstance(text, str) or not text.strip():
                raise CentroidError(f"approved exemplar [{index}] needs text")
            eligible.setdefault(ident.strip(), text)
        return cls.build(character_id, [eligible[key] for key in sorted(eligible)], embedder,
                         min_samples=min_samples, threshold=threshold)

    @classmethod
    def from_repository(cls, repository: Any, character_id: str, embedder: Any, *,
                        min_samples: int = DEFAULT_MIN_APPROVED,
                        threshold: float = DEFAULT_DISTANCE_THRESHOLD) -> "ApprovedReplyCentroid":
        if not hasattr(repository, "list_exemplars"):
            raise CentroidError("repository must expose list_exemplars")
        return cls.from_exemplars(character_id, repository.list_exemplars(character_id),
                                  embedder, min_samples=min_samples, threshold=threshold)

    def distance_vector(self, vector: Any, *, dimension: int) -> float:
        if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 1:
            raise CentroidError("dimension must be a positive integer")
        values = _vector(vector, path="reply embedding")
        if len(values) != dimension:
            raise CentroidError(
                f"reply embedding has length {len(values)} but dimension {dimension}"
            )
        if dimension != self.dimension:
            raise CentroidError(
                f"embedding dimension {dimension} does not match centroid dimension {self.dimension}"
            )
        unit = _normalise(values)
        return round(max(0.0, min(2.0, 1.0 - cosine(self.centroid, unit))), 6)

    def distance(self, reply: str, embedder: Any) -> float:
        if not isinstance(reply, str) or not reply.strip():
            raise CentroidError("reply must be a non-empty string")
        if _model_name(embedder) != self.model:
            raise CentroidError("embedding model changed; rebuild the centroid")
        vector = _embed(embedder, [reply])[0]
        return self.distance_vector(vector, dimension=len(vector))

    def score(self, reply: str, embedder: Any) -> Dict[str, Any]:
        value = self.distance(reply, embedder)
        return {"version": CENTROID_VERSION, "character_id": self.character_id,
                "model": self.model, "dimension": self.dimension, "samples": self.sample_count,
                "distance": value, "threshold": self.threshold, "drift": value >= self.threshold}

    def to_dict(self) -> Dict[str, Any]:
        return {"version": CENTROID_VERSION, "character_id": self.character_id,
                "model": self.model, "dimension": self.dimension,
                "centroid": list(self.centroid), "sample_count": self.sample_count,
                "threshold": self.threshold}

    @classmethod
    def from_dict(cls, payload: Any) -> "ApprovedReplyCentroid":
        if not isinstance(payload, Mapping):
            raise CentroidError("centroid payload must be an object")
        if payload.get("version") != CENTROID_VERSION:
            raise CentroidError("unsupported centroid payload version")
        dimension = payload.get("dimension")
        if isinstance(dimension, bool) or not isinstance(dimension, int):
            raise CentroidError("dimension must be an integer")
        centroid = _vector(payload.get("centroid"), path="centroid")
        if len(centroid) != dimension:
            raise CentroidError("centroid length does not match dimension")
        return cls(character_id=payload.get("character_id"), model=payload.get("model"),
                   dimension=dimension, centroid=tuple(centroid),
                   sample_count=payload.get("sample_count"),
                   threshold=payload.get("threshold", DEFAULT_DISTANCE_THRESHOLD))
