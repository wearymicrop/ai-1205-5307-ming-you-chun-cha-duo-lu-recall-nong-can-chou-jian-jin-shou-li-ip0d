"""Data contracts for IPS exposure-position debiasing of tea lot clicks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..tea_rank_fuser.contracts import FusedCandidate


@dataclass(frozen=True)
class DebiasClickLog:
    """Historical impression/click/order observation at a display position."""

    lot_id: str
    position: int
    impressions: int
    clicks: int
    orders: int

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "DebiasClickLog":
        """Build a DebiasClickLog from JSON payload."""
        return cls(
            lot_id=str(raw["lot_id"]),
            position=max(1, int(raw.get("position", 1))),
            impressions=max(0, int(raw.get("impressions", 0))),
            clicks=max(0, int(raw.get("clicks", 0))),
            orders=max(0, int(raw.get("orders", 0))),
        )


@dataclass(frozen=True)
class DebiasRequest:
    """Input eligible candidates and historical click logs for IPS adjustment."""

    eligible_candidates: tuple[FusedCandidate, ...]
    click_logs: tuple[DebiasClickLog, ...]
    ban_version: int
    position_eta: float = 0.75
    propensity_floor: float = 0.08
    clip_max_weight: float = 12.0
    ips_blend_alpha: float = 0.25


@dataclass(frozen=True)
class DebiasedLotScore:
    """Lot score enriched with clipped IPS propensity weight and debiased conversion signal."""

    lot_id: str
    raw_ctr: float
    examination_propensity: float
    clipped_ips_weight: float
    debiased_utility: float
    combined_score: float
    final_rank: int


@dataclass(frozen=True)
class DebiasResponse:
    """Debiasing output envelope with SNIPS summary metrics."""

    ban_version: int
    snapshot_id: str
    snips_ctr: float
    scored_lots: tuple[DebiasedLotScore, ...]
    status: str
