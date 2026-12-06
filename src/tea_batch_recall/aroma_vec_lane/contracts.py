"""Data contracts for aroma descriptor dense vector similarity recall."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AromaTeaLot:
    """Tea lot paired with its 12-dimensional aroma sensory descriptor vector."""

    lot_id: str
    cultivar: str
    origin_zone: str
    aroma_vector: tuple[float, ...]

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "AromaTeaLot":
        """Build an AromaTeaLot from catalog JSON payload."""
        vec = tuple(float(x) for x in raw.get("aroma_vector", ()))
        return cls(
            lot_id=str(raw["lot_id"]),
            cultivar=str(raw.get("cultivar", "")),
            origin_zone=str(raw.get("origin_zone", "")),
            aroma_vector=vec,
        )


@dataclass(frozen=True)
class AromaRecallRequest:
    """Dense vector recall request using explicit vector or aroma text cues."""

    query_text: str = ""
    query_vector: tuple[float, ...] | None = None
    top_k: int = 20
    min_cosine: float = -1.0


@dataclass(frozen=True)
class AromaCandidate:
    """Single lot ranked by cosine similarity on aroma descriptors."""

    lot_id: str
    cosine_similarity: float
    dominant_notes: tuple[str, ...]
    rank: int


@dataclass(frozen=True)
class AromaRecallResponse:
    """Dense aroma retrieval response with vector norm diagnostics."""

    query_vector: tuple[float, ...]
    candidates: tuple[AromaCandidate, ...]
    status: str
    diagnostic_code: str = "NONE"
