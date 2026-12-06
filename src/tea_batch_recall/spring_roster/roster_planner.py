"""Pure capacity-truncation + gated-backfill planner and strict probability math.

The planner has no SQLite / HTTP dependencies: it consumes the fully fused
original ordering and the gate's blocked records (the compliance oracle) and
returns a fully lineage-tagged :class:`RosterPlan`. This keeps the core business
invariant independently unit-testable.
"""

from __future__ import annotations

import math
from typing import Callable, Mapping, Sequence

from ..pesticide_hold_gate.contracts import BlockedLotRecord
from ..tea_rank_fuser.contracts import FusedCandidate
from .contracts import (
    DESTINATION_FRONT_WINDOW,
    DESTINATION_TRUNCATED_TAIL,
    DISPOSITION_BLOCKED_FRONT,
    DISPOSITION_BLOCKED_TAIL,
    DISPOSITION_FIT_BELOW_FLOOR,
    DISPOSITION_PUBLISHED_BACKFILL,
    DISPOSITION_PUBLISHED_FRONT,
    DISPOSITION_TAIL_COMPLIANT_UNUSED,
    SCOPE_FRONT,
    SCOPE_TAIL,
    STATUS_ROSTER_EMPTY,
    STATUS_ROSTER_PUBLISHED,
    BlockedDestination,
    CandidateDisposition,
    RosterEntry,
    RosterPlan,
    RosterPolicy,
    TruncationScope,
)

#: Diagnostic codes emitted on the plan.
DIAG_BACKFILL_CAP_BOUND = "BACKFILL_CAP_BOUND"
DIAG_FIT_FLOOR_CAUSED_VACANCY = "FIT_FLOOR_CAUSED_VACANCY"
DIAG_SUPPLY_LIMITED = "BACKFILL_SUPPLY_LIMITED"
DIAG_EMPTY_ROSTER = "EMPTY_ROSTER_NO_QUALIFIED_LOT"
DIAG_PARTITION_OK = "ROSTER_PARTITION_OK"


def stable_softmax_scores(scores: Sequence[float], temperature: float = 1.0) -> list[float]:
    """Numerically stable softmax with max-shift (same convention as the fuser)."""
    if not scores:
        return []
    temp = max(1e-9, float(temperature))
    scaled = [float(score) / temp for score in scores]
    max_val = max(scaled)
    exps = [math.exp(max(-700.0, value - max_val)) for value in scaled]
    denom = sum(exps)
    if denom <= 0.0 or not math.isfinite(denom):
        # Defensive uniform fallback for the raw softmax only; the roster layer
        # below never emits probabilities for an empty roster.
        return [1.0 / len(scores) for _ in scores]
    return [value / denom for value in exps]


def normalize_roster_probabilities(
    scores: Sequence[float],
    temperature: float = 1.0,
    *,
    strict_sum: bool = True,
) -> tuple[tuple[float, ...], float]:
    """Turn published roster scores into ranking probabilities.

    For a non-empty roster the returned tuple sums to exactly ``1.0`` under the
    built-in left-fold ``sum``: the softmax is computed normally and the final
    probability is replaced by the residual ``1 - sum(rest)``. For an empty
    roster returns ``((), 0.0)`` — the "无合格批次时归零" invariant.
    """

    if not scores:
        return (), 0.0

    probs = stable_softmax_scores(scores, temperature)
    if not strict_sum or len(probs) == 1:
        if len(probs) == 1 and strict_sum:
            return (1.0,), 1.0
        total = sum(probs)
        return tuple(probs), total

    prefix_sum = sum(probs[:-1])
    corrected = list(probs)
    corrected[-1] = 1.0 - prefix_sum
    total = sum(corrected)
    return tuple(corrected), total


def aroma_fit_score(candidate: FusedCandidate) -> float:
    """Extract the aroma-affinity fit signal carried by a fused candidate.

    ``FusedCandidate.aroma_raw`` is the 12-D cosine similarity against the buyer
    aroma vector (``0.0`` when the lot only entered via the BM25 lane).
    """

    value = float(getattr(candidate, "aroma_raw", 0.0) or 0.0)
    if not math.isfinite(value):
        return 0.0
    return max(-1.0, min(1.0, value))


def default_fit_predicate(
    candidate: FusedCandidate,
    policy: RosterPolicy,
) -> tuple[bool, float]:
    """Return ``(fit_passes, fit_score)`` for the configured 契合底线."""

    if policy.fit_signal == "fused_score":
        fit_score = float(candidate.fused_score)
        passes = fit_score >= float(policy.min_fit_score if policy.min_fit_score is not None else 0.0)
        if policy.enable_fit_floor and policy.min_fit_score is not None:
            passes = fit_score >= float(policy.min_fit_score)
        # Aroma cosine floor still applies as an additional guard when configured.
        if policy.enable_fit_floor and policy.min_fit_cosine > 0.0:
            passes = passes and aroma_fit_score(candidate) >= float(policy.min_fit_cosine)
        return passes, fit_score

    fit_score = aroma_fit_score(candidate)
    if not policy.enable_fit_floor:
        return True, fit_score
    passes = fit_score >= float(policy.min_fit_cosine)
    if policy.min_fit_score is not None:
        passes = passes and float(candidate.fused_score) >= float(policy.min_fit_score)
    return passes, fit_score


def verify_roster_partition(plan: RosterPlan) -> tuple[bool, str]:
    """Verify exhaustive disposition accounting and the no-blocked-reentry rule."""

    original_ids = [item.lot_id for item in plan.dispositions]
    if len(original_ids) != len(set(original_ids)):
        return False, "DUPLICATE_ORIGINAL_CANDIDATES"

    disposition_ids = {item.lot_id for item in plan.dispositions}
    entry_ids = {entry.lot_id for entry in plan.entries}
    blocked_ids = set(plan.blocked_lot_ids)

    if entry_ids & blocked_ids:
        return False, f"BLOCKED_LOT_REENTERED_POOL:{sorted(entry_ids & blocked_ids)}"

    counts = plan.counts
    accounted = (
        counts.get("published_front", 0)
        + counts.get("published_backfill", 0)
        + counts.get("blocked_front", 0)
        + counts.get("blocked_tail", 0)
        + counts.get("fit_below_floor", 0)
        + counts.get("tail_compliant_unused", 0)
    )
    if accounted != counts.get("original", 0):
        return False, f"DISPOSITION_PARTITION_MISMATCH:{accounted}!={counts.get('original', 0)}"

    if len(disposition_ids) != counts.get("original", 0):
        return False, "DISPOSITION_ID_SET_MISMATCH"

    if plan.entries:
        if abs(plan.probability_sum - 1.0) > 1e-12 and plan.probability_sum != 1.0:
            return False, f"PROBABILITY_SUM_NOT_ONE:{plan.probability_sum!r}"
        if sum(entry.probability for entry in plan.entries) != 1.0:
            return False, "ENTRY_PROBABILITY_SUM_NOT_EXACT_ONE"
    elif plan.probabilities or plan.probability_sum != 0.0:
        return False, "EMPTY_ROSTER_PROBABILITY_SHOULD_BE_ZERO"

    return True, "ROSTER_PARTITION_OK"


def plan_spring_roster(
    original_candidates: Sequence[FusedCandidate],
    blocked_lots: Sequence[BlockedLotRecord] | Mapping[str, BlockedLotRecord],
    policy: RosterPolicy | None = None,
    fit_predicate: Callable[[FusedCandidate, RosterPolicy], tuple[bool, float]] | None = None,
) -> RosterPlan:
    """Plan the capacity cut, gate-aware split, capped fit-constrained backfill.

    Parameters
    ----------
    original_candidates:
        Fully fused candidates in descending rank order (the pre-truncation
        original pool).
    blocked_lots:
        Gate interception records for the SAME pool, either a sequence or a
        ``lot_id -> record`` mapping. Already-blocked lots are never selected
        for backfill.
    policy:
        Capacity / target / backfill cap / fit floor settings (defaults used when
        ``None``).
    fit_predicate:
        Optional ``(candidate, policy) -> (passes, fit_score)`` override.
    """

    pol = policy or RosterPolicy()
    originals = tuple(original_candidates)

    if isinstance(blocked_lots, Mapping):
        blocked_map: dict[str, BlockedLotRecord] = dict(blocked_lots)
    else:
        blocked_map = {record.lot_id: record for record in blocked_lots}

    fit_fn = fit_predicate or default_fit_predicate
    total = len(originals)
    capacity = max(0, int(pol.capacity))
    cut_index = min(capacity, total)

    front_candidates = originals[:cut_index]
    tail_candidates = originals[cut_index:]

    truncation = TruncationScope(
        capacity=capacity,
        total_candidates=total,
        cut_index=cut_index,
        front_scope=(0, cut_index),
        tail_scope=(cut_index, total),
        front_lot_ids=tuple(c.lot_id for c in front_candidates),
        truncated_lot_ids=tuple(c.lot_id for c in tail_candidates),
        truncated=cut_index < total,
    )

    dispositions: list[CandidateDisposition] = []
    destinations: list[BlockedDestination] = []
    published_front: list[FusedCandidate] = []
    selected_backfill: list[FusedCandidate] = []
    backfill_order: dict[str, int] = {}
    fit_rejected: list[FusedCandidate] = []
    compliant_unused: list[FusedCandidate] = []
    blocked_front_count = 0
    blocked_tail_count = 0
    fit_rejected_open_demand = 0

    def _record_blocked(cand: FusedCandidate, rank: int, scope: str) -> None:
        nonlocal blocked_front_count, blocked_tail_count
        record = blocked_map[cand.lot_id]
        if scope == SCOPE_FRONT:
            blocked_front_count += 1
            destination = DESTINATION_FRONT_WINDOW
            disposition_code = DISPOSITION_BLOCKED_FRONT
        else:
            blocked_tail_count += 1
            destination = DESTINATION_TRUNCATED_TAIL
            disposition_code = DISPOSITION_BLOCKED_TAIL
        destinations.append(
            BlockedDestination(
                lot_id=cand.lot_id,
                destination=destination,
                scope=scope,
                original_rank=rank,
                winning_reason_code=record.winning_reason_code,
                winning_priority=int(record.winning_priority),
                all_reasons=tuple(record.all_reasons),
                ban_version=int(record.ban_version),
                fused_score=float(record.fused_score),
            )
        )
        dispositions.append(
            CandidateDisposition(
                lot_id=cand.lot_id,
                original_rank=rank,
                scope=scope,
                disposition=disposition_code,
                fit_score=aroma_fit_score(cand),
                fused_score=float(cand.fused_score),
                reason_code=record.winning_reason_code,
                winning_priority=int(record.winning_priority),
                all_reasons=tuple(record.all_reasons),
            )
        )

    # Stage 1: the fixed-capacity front window goes through the compliance gate.
    for offset, cand in enumerate(front_candidates):
        rank = offset + 1
        if cand.lot_id in blocked_map:
            _record_blocked(cand, rank, SCOPE_FRONT)
            continue
        published_front.append(cand)
        fit_value = aroma_fit_score(cand)
        dispositions.append(
            CandidateDisposition(
                lot_id=cand.lot_id,
                original_rank=rank,
                scope=SCOPE_FRONT,
                disposition=DISPOSITION_PUBLISHED_FRONT,
                fit_score=fit_value,
                fused_score=float(cand.fused_score),
            )
        )

    # Stage 2: deficit driven by front interceptions; backfill is capped.
    target = int(pol.target)
    deficit = max(0, target - len(published_front))
    backfill_budget = min(max(0, int(pol.backfill_max)), deficit)

    for offset, cand in enumerate(tail_candidates):
        rank = cut_index + offset + 1
        if cand.lot_id in blocked_map:
            # Already intercepted batches can never re-enter the roster pool.
            _record_blocked(cand, rank, SCOPE_TAIL)
            continue

        fit_passes, fit_value = fit_fn(cand, pol)
        if not fit_passes:
            fit_rejected.append(cand)
            # The backfill quota was still open here, so the fit bottom line
            # directly prevented this batch from filling a slot.
            if len(selected_backfill) < backfill_budget:
                fit_rejected_open_demand += 1
            dispositions.append(
                CandidateDisposition(
                    lot_id=cand.lot_id,
                    original_rank=rank,
                    scope=SCOPE_TAIL,
                    disposition=DISPOSITION_FIT_BELOW_FLOOR,
                    fit_score=float(fit_value),
                    fused_score=float(cand.fused_score),
                    reason_code="AROMA_FIT_BELOW_BOTTOM_LINE",
                )
            )
            continue

        if len(selected_backfill) < backfill_budget:
            backfill_order[cand.lot_id] = len(selected_backfill) + 1
            selected_backfill.append(cand)
            dispositions.append(
                CandidateDisposition(
                    lot_id=cand.lot_id,
                    original_rank=rank,
                    scope=SCOPE_TAIL,
                    disposition=DISPOSITION_PUBLISHED_BACKFILL,
                    fit_score=float(fit_value),
                    fused_score=float(cand.fused_score),
                )
            )
        else:
            compliant_unused.append(cand)
            dispositions.append(
                CandidateDisposition(
                    lot_id=cand.lot_id,
                    original_rank=rank,
                    scope=SCOPE_TAIL,
                    disposition=DISPOSITION_TAIL_COMPLIANT_UNUSED,
                    fit_score=float(fit_value),
                    fused_score=float(cand.fused_score),
                    reason_code="BACKFILL_CAP_OR_DEFICIT_FILLED",
                )
            )

    published_candidates = published_front + selected_backfill
    probabilities, probability_sum = normalize_roster_probabilities(
        [float(cand.fused_score) for cand in published_candidates],
        temperature=float(pol.probability_temperature),
        strict_sum=bool(pol.strict_probability_sum),
    )

    entries: list[RosterEntry] = []
    for index, cand in enumerate(published_candidates):
        is_backfill = cand.lot_id in backfill_order
        entries.append(
            RosterEntry(
                rank=index + 1,
                lot_id=cand.lot_id,
                source="backfill" if is_backfill else SCOPE_FRONT,
                original_rank=(
                    next(d.original_rank for d in dispositions if d.lot_id == cand.lot_id)
                ),
                fused_score=round(float(cand.fused_score), 8),
                fit_score=round(aroma_fit_score(cand), 8),
                probability=probabilities[index],
                backfill_order=backfill_order.get(cand.lot_id),
            )
        )

    published_total = len(entries)
    vacancy = max(0, target - published_total)
    cap_binds = (
        len(selected_backfill) >= max(0, int(pol.backfill_max))
        and deficit > max(0, int(pol.backfill_max))
        and len(selected_backfill) > 0
    )
    supply_limited = (
        vacancy > 0
        and len(selected_backfill) < backfill_budget
        and bool(tail_candidates)
    )

    counts = {
        "original": total,
        "capacity": capacity,
        "target_size": target,
        "front_window": len(front_candidates),
        "truncated_tail": len(tail_candidates),
        "published_front": len(published_front),
        "published_backfill": len(selected_backfill),
        "published_total": published_total,
        "blocked_front": blocked_front_count,
        "blocked_tail": blocked_tail_count,
        "blocked_total": len(destinations),
        "fit_below_floor": len(fit_rejected),
        "fit_rejected_while_demand_open": fit_rejected_open_demand,
        "tail_compliant_unused": len(compliant_unused),
        "backfill_cap": max(0, int(pol.backfill_max)),
        "backfill_budget": backfill_budget,
        "vacancy": vacancy,
        "probability_sum": probability_sum,
    }

    diagnostics: list[str] = []
    if published_total == 0:
        diagnostics.append(DIAG_EMPTY_ROSTER)
    if cap_binds:
        diagnostics.append(DIAG_BACKFILL_CAP_BOUND)
    if fit_rejected_open_demand > 0 and vacancy > 0:
        diagnostics.append(DIAG_FIT_FLOOR_CAUSED_VACANCY)
    if supply_limited:
        diagnostics.append(DIAG_SUPPLY_LIMITED)

    status = STATUS_ROSTER_EMPTY if published_total == 0 else STATUS_ROSTER_PUBLISHED

    def _build_plan(
        partition_ok: bool,
        partition_reason: str,
        diagnostics: tuple[str, ...],
    ) -> RosterPlan:
        return RosterPlan(
            status=status,
            policy=pol,
            entries=tuple(entries),
            probabilities=probabilities,
            probability_sum=probability_sum,
            truncation=truncation,
            dispositions=tuple(dispositions),
            blocked_destinations=tuple(destinations),
            counts=counts,
            vacancy=vacancy,
            backfill_cap_binds=cap_binds,
            supply_limited=supply_limited,
            partition_ok=partition_ok,
            partition_reason=partition_reason,
            diagnostics=diagnostics,
        )

    provisional = _build_plan(False, "PENDING", tuple(diagnostics))
    partition_ok, reason = verify_roster_partition(provisional)
    final_diagnostics = tuple(diagnostics)
    if partition_ok and DIAG_PARTITION_OK not in final_diagnostics:
        final_diagnostics = final_diagnostics + (DIAG_PARTITION_OK,)
    return _build_plan(partition_ok, reason, final_diagnostics)


class SpringRosterPlanner:
    """Stateful-ish facade exposing :meth:`plan` with policy defaulting."""

    def __init__(self, policy: RosterPolicy | None = None) -> None:
        self._default_policy = policy or RosterPolicy()

    def plan(
        self,
        original_candidates: Sequence[FusedCandidate],
        blocked_lots: Sequence[BlockedLotRecord] | Mapping[str, BlockedLotRecord],
        policy: RosterPolicy | None = None,
        fit_predicate: Callable[[FusedCandidate, RosterPolicy], tuple[bool, float]] | None = None,
    ) -> RosterPlan:
        return plan_spring_roster(
            original_candidates,
            blocked_lots,
            policy or self._default_policy,
            fit_predicate,
        )

    # Convenience alias matching the feature vocabulary ("backfill roster").
    backfill = plan

    def plan_backfill(
        self,
        original_candidates: Sequence[FusedCandidate],
        blocked_lots: Sequence[BlockedLotRecord] | Mapping[str, BlockedLotRecord],
        policy: RosterPolicy | None = None,
    ) -> RosterPlan:
        """Explicitly named backfill entry point."""
        return self.plan(original_candidates, blocked_lots, policy)


# Backwards-friendly functional / class aliases for the roster-backfill vocabulary.
plan_roster = plan_spring_roster
plan_backfill_roster = plan_spring_roster
plan_roster_backfill = plan_spring_roster
plan_capacity_backfill = plan_spring_roster
build_roster_probabilities = normalize_roster_probabilities
roster_probabilities = normalize_roster_probabilities
strict_roster_probabilities = normalize_roster_probabilities

BackfillPlanner = SpringRosterPlanner
RosterBackfillPlanner = SpringRosterPlanner
RosterBackfillPolicy = RosterPolicy
BackfillPolicy = RosterPolicy
