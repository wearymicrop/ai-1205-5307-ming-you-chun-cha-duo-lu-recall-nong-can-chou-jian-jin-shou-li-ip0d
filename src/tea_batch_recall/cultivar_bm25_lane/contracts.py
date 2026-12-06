"""Data contracts for cultivar BM25 sparse retrieval."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TeaLotDocument:
    """Normalized spring tea lot record indexed for sparse lexical recall."""

    lot_id: str
    cultivar: str
    origin_zone: str
    warehouse_id: str
    harvest_grade: str
    tasting_notes: str
    stock_kg: float
    harvest_ts: int = 0
    unit_price_cny: float = 0.0
    moisture_pct: float = 5.0
    pesticide_ppm: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "TeaLotDocument":
        """Build a TeaLotDocument from catalog dictionary payload."""
        return cls(
            lot_id=str(raw["lot_id"]),
            cultivar=str(raw.get("cultivar", "")),
            origin_zone=str(raw.get("origin_zone", "")),
            warehouse_id=str(raw.get("warehouse_id", "")),
            harvest_grade=str(raw.get("harvest_grade", "")),
            tasting_notes=str(raw.get("tasting_notes", "")),
            stock_kg=float(raw.get("stock_kg", 0.0)),
            harvest_ts=int(raw.get("harvest_ts", 0)),
            unit_price_cny=float(raw.get("unit_price_cny", 0.0)),
            moisture_pct=float(raw.get("moisture_pct", 5.0)),
            pesticide_ppm={str(k): float(v) for k, v in dict(raw.get("pesticide_ppm", {})).items()},
        )


@dataclass(frozen=True)
class BM25RecallRequest:
    """Input query and hyper-parameters for cultivar BM25 retrieval."""

    query_text: str
    top_k: int = 20
    origin_filter: str | None = None
    k1: float = 1.5
    b: float = 0.75


@dataclass(frozen=True)
class BM25Candidate:
    """Single lot scored by field-weighted BM25."""

    lot_id: str
    bm25_score: float
    matched_terms: tuple[str, ...]
    cultivar: str
    origin_zone: str
    rank: int


@dataclass(frozen=True)
class BM25RecallResponse:
    """Response envelope for cultivar BM25 recall."""

    query_tokens: tuple[str, ...]
    corpus_size: int
    candidates: tuple[BM25Candidate, ...]
    status: str = "OK"
