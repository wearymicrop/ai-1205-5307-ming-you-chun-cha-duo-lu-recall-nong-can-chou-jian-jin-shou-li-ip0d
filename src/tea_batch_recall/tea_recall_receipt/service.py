"""Service facade for recall receipt generation, cache invalidation, and audit replay."""

from __future__ import annotations

from typing import Mapping, Sequence

from ..core.tea_sqlite import TeaStateStore, compute_payload_digest
from .contracts import ReceiptBuildRequest, ReceiptReconcileOutcome, RecallAuditReceipt
from .receipt_reconciler import (
    build_pipeline_cache_key,
    detect_stage_cycle,
    verify_recall_conservation,
)

DEFAULT_RECALL_STAGE_DAG: dict[str, tuple[str, ...]] = {
    "cultivar_bm25_lane": ("tea_rank_fuser",),
    "aroma_vec_lane": ("tea_rank_fuser",),
    "warehouse_ban_sync": ("tea_rank_fuser", "pesticide_hold_gate"),
    "tea_rank_fuser": ("pesticide_hold_gate", "tea_recall_receipt", "spring_roster"),
    "pesticide_hold_gate": ("lot_click_debiaser", "tea_recall_receipt", "spring_roster"),
    "lot_click_debiaser": ("tea_recall_receipt",),
    "spring_roster": ("tea_recall_receipt",),
    "tea_recall_receipt": (),
}


class TeaRecallReceiptService:
    """Validates pipeline DAG, manages version-bound cache keys, and persists reconciliation receipts."""

    def __init__(self, store: TeaStateStore) -> None:
        self._store = store

    def check_cache_or_dag(
        self,
        code_version: str,
        policy_digest: str,
        ban_version: int,
        query_text: str,
        buyer_standard: str,
        as_of_ts: int,
        stage_edges: Mapping[str, Sequence[str]] | None = None,
    ) -> ReceiptReconcileOutcome:
        """Validate pipeline stage DAG and query SQLite WAL for valid cached receipt."""
        cycle = detect_stage_cycle(stage_edges or DEFAULT_RECALL_STAGE_DAG)
        cache_key = build_pipeline_cache_key(
            code_version=code_version,
            policy_digest=policy_digest,
            ban_version=ban_version,
            query_text=query_text,
            buyer_standard=buyer_standard,
            as_of_ts=as_of_ts,
        )
        if cycle:
            return ReceiptReconcileOutcome(
                cache_hit=False,
                cache_key=cache_key,
                dag_valid=False,
                receipt=None,
                status=f"STAGE_CYCLE_DETECTED:{'->'.join(cycle)}",
            )

        cached = self._store.get_receipt_by_cache_key(cache_key)
        if cached is None:
            return ReceiptReconcileOutcome(
                cache_hit=False,
                cache_key=cache_key,
                dag_valid=True,
                receipt=None,
                status="CACHE_MISS",
            )
        payload = cached["payload"]
        receipt = RecallAuditReceipt(
            receipt_id=str(cached["receipt_id"]),
            cache_key=cache_key,
            query_text=str(cached["query_text"]),
            buyer_standard=str(payload.get("buyer_standard", buyer_standard)),
            ban_version=int(cached["ban_version"]),
            eligible_count=int(cached["eligible_count"]),
            blocked_count=int(cached["blocked_count"]),
            conservation_ok=bool(payload.get("conservation_ok", False)),
            receipt_digest=str(cached["receipt_digest"]),
            eligible_lot_ids=tuple(payload.get("eligible_lot_ids", ())),
            blocked_lot_ids=tuple(payload.get("blocked_lot_ids", ())),
            status="CACHE_HIT",
        )
        return ReceiptReconcileOutcome(
            cache_hit=True,
            cache_key=cache_key,
            dag_valid=True,
            receipt=receipt,
            status="CACHE_HIT",
        )

    def build_and_persist(self, request: ReceiptBuildRequest) -> RecallAuditReceipt:
        """Reconcile recall outputs, compute cryptographic digest, and store receipt in WAL."""
        conserved, reason = verify_recall_conservation(request)
        cache_key = build_pipeline_cache_key(
            code_version=request.code_version,
            policy_digest=request.policy_digest,
            ban_version=request.ban_version,
            query_text=request.query_text,
            buyer_standard=request.buyer_standard,
            as_of_ts=request.as_of_ts,
        )
        eligible_ids = tuple(d.lot_id for d in request.debiased_lots)
        blocked_ids = tuple(b.lot_id for b in request.blocked_lots)
        body = {
            "cache_key": cache_key,
            "query_text": request.query_text,
            "buyer_standard": request.buyer_standard,
            "as_of_ts": request.as_of_ts,
            "ban_version": request.ban_version,
            "conservation_ok": conserved,
            "conservation_reason": reason,
            "eligible_lot_ids": list(eligible_ids),
            "blocked_lot_ids": list(blocked_ids),
            "blocked_details": [
                {
                    "lot_id": b.lot_id,
                    "reason": b.winning_reason_code,
                    "priority": b.winning_priority,
                }
                for b in request.blocked_lots
            ],
        }
        if request.roster_audit is not None:
            # Full spring-roster lineage: original candidates, fixed-capacity
            # truncation range, capped backfill, fit-floor exclusions, and
            # interception destinations under high-ban conditions.
            body["roster_audit"] = request.roster_audit
        receipt_digest = compute_payload_digest(body)
        receipt_id = "RCP-" + receipt_digest[:12]
        self._store.save_receipt(
            receipt_id=receipt_id,
            cache_key=cache_key,
            query_text=request.query_text,
            ban_version=request.ban_version,
            eligible_count=len(eligible_ids),
            blocked_count=len(blocked_ids),
            receipt_digest=receipt_digest,
            payload=body,
        )
        return RecallAuditReceipt(
            receipt_id=receipt_id,
            cache_key=cache_key,
            query_text=request.query_text,
            buyer_standard=request.buyer_standard,
            ban_version=request.ban_version,
            eligible_count=len(eligible_ids),
            blocked_count=len(blocked_ids),
            conservation_ok=conserved,
            receipt_digest=receipt_digest,
            eligible_lot_ids=eligible_ids,
            blocked_lot_ids=blocked_ids,
            status="RECONCILED" if conserved else f"RECONCILE_FAILED:{reason}",
        )

    def recent_receipts(self, limit: int = 20) -> list[dict[str, object]]:
        """List recent persisted receipts from SQLite WAL."""
        return self._store.list_receipts(limit=limit)
