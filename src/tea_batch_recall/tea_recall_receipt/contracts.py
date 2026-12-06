"""Data contracts for recall receipt reconciliation and cache key lineage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..lot_click_debiaser.contracts import DebiasedLotScore
from ..pesticide_hold_gate.contracts import BlockedLotRecord
from ..tea_rank_fuser.contracts import FusedCandidate


@dataclass(frozen=True)
class ReceiptBuildRequest:
    """Inputs from upstream fusion, hold gate, and debiasing stages for receipt reconciliation."""

    query_text: str
    buyer_standard: str
    as_of_ts: int
    ban_version: int
    policy_digest: str
    fused_candidates: tuple[FusedCandidate, ...]
    eligible_candidates: tuple[FusedCandidate, ...]
    blocked_lots: tuple[BlockedLotRecord, ...]
    debiased_lots: tuple[DebiasedLotScore, ...]
    code_version: str = "0.1.0"
    roster_audit: dict[str, Any] | None = None
    """Optional spring-roster lineage audit (original pool, truncation scope,
    backfill decisions, and interception destinations) embedded in the receipt."""


@dataclass(frozen=True)
class RecallAuditReceipt:
    """Persisted reconciliation receipt binding recall results to upstream ban_version & policy."""

    receipt_id: str
    cache_key: str
    query_text: str
    buyer_standard: str
    ban_version: int
    eligible_count: int
    blocked_count: int
    conservation_ok: bool
    receipt_digest: str
    eligible_lot_ids: tuple[str, ...]
    blocked_lot_ids: tuple[str, ...]
    status: str


@dataclass(frozen=True)
class ReceiptReconcileOutcome:
    """Result of verifying a persisted receipt or checking pipeline DAG/cache state."""

    cache_hit: bool
    cache_key: str
    dag_valid: bool
    receipt: RecallAuditReceipt | None
    status: str
