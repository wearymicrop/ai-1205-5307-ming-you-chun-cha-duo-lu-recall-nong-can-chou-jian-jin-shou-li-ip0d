"""Data contracts for pesticide hold gate fulfillment filtering."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..tea_rank_fuser.contracts import FusedCandidate


@dataclass(frozen=True)
class LotSpecSnapshot:
    """Lot fulfillment metadata required for safety and compliance gate checks."""

    lot_id: str
    origin_zone: str
    warehouse_id: str
    stock_kg: float
    moisture_pct: float
    pesticide_ppm: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "LotSpecSnapshot":
        """Construct LotSpecSnapshot from catalog lot payload."""
        return cls(
            lot_id=str(raw["lot_id"]),
            origin_zone=str(raw.get("origin_zone", "")),
            warehouse_id=str(raw.get("warehouse_id", "")),
            stock_kg=float(raw.get("stock_kg", 0.0)),
            moisture_pct=float(raw.get("moisture_pct", 5.0)),
            pesticide_ppm={str(k): float(v) for k, v in dict(raw.get("pesticide_ppm", {})).items()},
        )


@dataclass(frozen=True)
class HoldGateRequest:
    """Gate filtering request at a specific timestamp and compliance standard."""

    candidates: tuple[FusedCandidate, ...]
    lot_specs: dict[str, LotSpecSnapshot]
    as_of_ts: int
    buyer_standard: str = "domestic_standard"
    min_stock_kg: float = 1.0


@dataclass(frozen=True)
class BlockedLotRecord:
    """Intercepted tea lot with explicit priority-arbitrated reason code."""

    lot_id: str
    winning_reason_code: str
    winning_priority: int
    all_reasons: tuple[str, ...]
    ban_version: int
    fused_score: float


@dataclass(frozen=True)
class HoldGateResponse:
    """Split fulfillment result separating eligible lots from blocked lots."""

    ban_version: int
    as_of_ts: int
    buyer_standard: str
    eligible_candidates: tuple[FusedCandidate, ...]
    blocked_lots: tuple[BlockedLotRecord, ...]
    status: str
