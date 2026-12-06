"""Service facade orchestrating the compliance gate and the roster backfill planner."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from ..pesticide_hold_gate.contracts import (
    BlockedLotRecord,
    HoldGateRequest,
    LotSpecSnapshot,
)
from ..pesticide_hold_gate.service import PesticideHoldGateService
from ..tea_rank_fuser.contracts import FusedCandidate
from .audit import build_roster_audit
from .contracts import RosterPlan, RosterPolicy
from .roster_planner import SpringRosterPlanner, plan_spring_roster


class SpringRosterService:
    """Run the fixed-capacity cut, hard gate, fit-constrained capped backfill."""

    def __init__(
        self,
        hold_gate: PesticideHoldGateService | None = None,
        policy: RosterPolicy | None = None,
    ) -> None:
        self._hold_gate = hold_gate
        self._planner = SpringRosterPlanner(policy)

    def plan_from_blocked(
        self,
        original_candidates: Sequence[FusedCandidate],
        blocked_lots: Sequence[BlockedLotRecord] | Mapping[str, BlockedLotRecord],
        policy: RosterPolicy | None = None,
    ) -> RosterPlan:
        """Plan using an already-computed gate partition (pure/test friendly)."""

        return self._planner.plan(original_candidates, blocked_lots, policy)

    def run(
        self,
        original_candidates: Sequence[FusedCandidate],
        lot_specs: Mapping[str, LotSpecSnapshot],
        as_of_ts: int,
        buyer_standard: str,
        policy: RosterPolicy | None = None,
    ) -> RosterPlan:
        """Evaluate the real pesticide hold gate over the full pool then plan."""

        if self._hold_gate is None:
            raise RuntimeError("SpringRosterService requires a PesticideHoldGateService")
        gate_response = self._hold_gate.filter_candidates(
            HoldGateRequest(
                candidates=tuple(original_candidates),
                lot_specs=dict(lot_specs),
                as_of_ts=int(as_of_ts),
                buyer_standard=buyer_standard,
            )
        )
        return self._planner.plan(
            original_candidates,
            gate_response.blocked_lots,
            policy,
        )

    def build_audit(
        self,
        plan: RosterPlan,
        *,
        query_text: str,
        buyer_standard: str,
        as_of_ts: int,
        ban_version: int,
        policy_digest: str,
        original_candidates: Sequence[FusedCandidate] | None = None,
        query_vector: Sequence[float] | None = None,
        extra_context: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build the JSON-safe audit receipt body for a plan."""

        return build_roster_audit(
            plan,
            query_text=query_text,
            buyer_standard=buyer_standard,
            as_of_ts=as_of_ts,
            ban_version=ban_version,
            policy_digest=policy_digest,
            original_candidates=original_candidates,
            query_vector=query_vector,
            extra_context=extra_context,
        )


__all__ = [
    "SpringRosterService",
    "SpringRosterPlanner",
    "plan_spring_roster",
    "plan_roster",
    "plan_backfill_roster",
    "build_roster_audit",
    "RosterPolicy",
    "RosterPlan",
]
