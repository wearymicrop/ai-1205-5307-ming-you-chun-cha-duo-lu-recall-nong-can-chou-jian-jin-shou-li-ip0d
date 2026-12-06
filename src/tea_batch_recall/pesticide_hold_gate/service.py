"""Service facade enforcing warehouse pesticide quarantine holds on recall candidates."""

from __future__ import annotations

from typing import Mapping

from ..tea_rank_fuser.contracts import FusedCandidate
from ..warehouse_ban_sync.service import WarehouseBanSyncService
from .contracts import BlockedLotRecord, HoldGateRequest, HoldGateResponse
from .hold_gate import evaluate_lot_hold_reasons


class PesticideHoldGateService:
    """Reads persisted WAL ban versions from WarehouseBanSyncService and filters recall candidates."""

    def __init__(
        self,
        ban_sync_service: WarehouseBanSyncService,
        pesticide_limits_by_standard: Mapping[str, Mapping[str, float]],
    ) -> None:
        self._ban_sync = ban_sync_service
        self._limits = {
            str(std): {str(k): float(v) for k, v in table.items()}
            for std, table in pesticide_limits_by_standard.items()
        }

    def filter_candidates(self, request: HoldGateRequest) -> HoldGateResponse:
        """Partition fused candidates into compliant eligible lots and intercepted lots."""
        ban_version, active_bans = self._ban_sync.list_active_bans()
        mrl_limits = self._limits.get(
            request.buyer_standard,
            self._limits.get("domestic_standard", {}),
        )

        eligible: list[FusedCandidate] = []
        blocked: list[BlockedLotRecord] = []
        for cand in request.candidates:
            spec = request.lot_specs.get(cand.lot_id)
            block_rec = evaluate_lot_hold_reasons(
                lot_id=cand.lot_id,
                spec=spec,
                active_bans=active_bans,
                mrl_limits=mrl_limits,
                as_of_ts=request.as_of_ts,
                min_stock_kg=request.min_stock_kg,
                fused_score=cand.fused_score,
                ban_version=ban_version,
            )
            if block_rec is not None:
                blocked.append(block_rec)
            else:
                eligible.append(cand)

        re_ranked = tuple(
            FusedCandidate(
                lot_id=c.lot_id,
                fused_score=c.fused_score,
                rrf_score=c.rrf_score,
                calibrated_prob=c.calibrated_prob,
                bm25_raw=c.bm25_raw,
                bm25_z=c.bm25_z,
                bm25_rank=c.bm25_rank,
                aroma_raw=c.aroma_raw,
                aroma_z=c.aroma_z,
                aroma_rank=c.aroma_rank,
                ban_version=ban_version,
                final_rank=idx + 1,
            )
            for idx, c in enumerate(eligible)
        )
        return HoldGateResponse(
            ban_version=ban_version,
            as_of_ts=request.as_of_ts,
            buyer_standard=request.buyer_standard,
            eligible_candidates=re_ranked,
            blocked_lots=tuple(blocked),
            status="ALL_BLOCKED" if (request.candidates and not re_ranked) else "OK",
        )
