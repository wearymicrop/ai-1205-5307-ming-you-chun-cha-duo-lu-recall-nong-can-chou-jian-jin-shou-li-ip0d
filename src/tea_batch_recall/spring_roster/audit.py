"""JSON-safe audit receipt assembly for the spring-tea roster/backfill stage.

The audit document is the single artifact an auditor uses to cross-check:

* ``original_candidates`` — the full pre-truncation fused ordering with scores;
* ``truncation`` — the fixed-capacity cut range and the exact front/tail ids;
* ``blocked_destinations`` — every intercepted batch, its destination stage and
  the arbitrated reason chain;
* ``dispositions`` / ``loss_view`` — the exhaustive fate of every original lot,
  making the real loss visible under high EU-standard / warehouse-seal
  interception rates (blocks vs aroma-fit drift vs unused compliant margin).
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Mapping, Sequence

from ..tea_rank_fuser.contracts import FusedCandidate
from .contracts import RosterPlan, RosterPolicy

AUDIT_KIND = "SPRING_TEA_ROSTER_AUDIT_V1"
ROSTER_CODE_VERSION = "spring-roster-0.1.0"


def _candidate_line(cand: FusedCandidate, original_rank: int) -> dict[str, Any]:
    return {
        "lot_id": cand.lot_id,
        "original_rank": original_rank,
        "fused_score": cand.fused_score,
        "rrf_score": cand.rrf_score,
        "calibrated_prob": cand.calibrated_prob,
        "bm25_raw": cand.bm25_raw,
        "bm25_rank": cand.bm25_rank,
        "aroma_cosine": cand.aroma_raw,
        "aroma_rank": cand.aroma_rank,
        "fit_score": cand.aroma_raw,
    }


def build_roster_audit(
    plan: RosterPlan,
    *,
    query_text: str,
    buyer_standard: str,
    as_of_ts: int,
    ban_version: int,
    policy_digest: str,
    original_candidates: Sequence[FusedCandidate] | None = None,
    query_vector: Sequence[float] | None = None,
    code_version: str = ROSTER_CODE_VERSION,
    extra_context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the deterministic, JSON-serializable roster audit receipt body."""

    original_lines = [
        _candidate_line(cand, idx + 1)
        for idx, cand in enumerate(original_candidates or ())
    ]
    # If the caller did not retain candidates, reconstruct minimal lines from
    # dispositions so the audit still lists every original candidate.
    if not original_lines:
        original_lines = [
            {
                "lot_id": item.lot_id,
                "original_rank": item.original_rank,
                "fused_score": item.fused_score,
                "rrf_score": None,
                "calibrated_prob": None,
                "bm25_raw": None,
                "bm25_rank": None,
                "aroma_cosine": item.fit_score,
                "aroma_rank": None,
                "fit_score": item.fit_score,
            }
            for item in sorted(plan.dispositions, key=lambda d: d.original_rank)
        ]

    blocked_ids = [item.lot_id for item in plan.blocked_destinations]
    fit_drift_ids = [
        item.lot_id for item in plan.dispositions if item.disposition == "FIT_BELOW_FLOOR"
    ]
    unused_margin_ids = [
        item.lot_id for item in plan.dispositions if item.disposition == "TAIL_COMPLIANT_UNUSED"
    ]
    published_ids = list(plan.roster_lot_ids)

    blocked_by_destination: dict[str, list[str]] = {}
    for dest in plan.blocked_destinations:
        blocked_by_destination.setdefault(dest.destination, []).append(dest.lot_id)

    audit: dict[str, Any] = {
        "audit_kind": AUDIT_KIND,
        "code_version": code_version,
        "query_text": query_text,
        "buyer_standard": buyer_standard,
        "as_of_ts": int(as_of_ts),
        "ban_version": int(ban_version),
        "policy_digest": policy_digest,
        "query_vector": [float(x) for x in query_vector] if query_vector is not None else None,
        "policy": asdict(plan.policy),
        # 1) Original candidate pool before any capacity cut.
        "original_candidates": original_lines,
        "original_lot_ids": [line["lot_id"] for line in original_lines],
        # 2) Fixed-capacity truncation scope (half-open ranges).
        "truncation": asdict(plan.truncation),
        "truncation_scope_description": (
            f"front=[0,{plan.truncation.cut_index}) capacity window; "
            f"tail=[{plan.truncation.cut_index},{plan.truncation.total_candidates}) "
            f"truncated upstream pool"
        ),
        # 3) Published roster with the strict-sum probability vector.
        "published": [asdict(entry) for entry in plan.entries],
        "roster_lot_ids": published_ids,
        "probabilities": [float(p) for p in plan.probabilities],
        "probability_sum": float(plan.probability_sum),
        "probability_invariant": "SUM_PROBABILITIES_STRICTLY_ONE" if published_ids else "EMPTY_SUM_ZERO",
        # 4) Exhaustive per-candidate fate and interception destinations.
        "dispositions": [asdict(item) for item in plan.dispositions],
        "blocked_destinations": [asdict(item) for item in plan.blocked_destinations],
        "blocked_lot_ids": blocked_ids,
        "blocked_by_destination": blocked_by_destination,
        # 5) Loss accounting for the high-ban scenario.
        "loss_view": {
            "original_count": plan.counts["original"],
            "published_count": plan.counts["published_total"],
            "intercepted_count": plan.counts["blocked_total"],
            "intercepted_lot_ids": blocked_ids,
            "intercepted_in_front_window": plan.counts["blocked_front"],
            "intercepted_in_truncated_tail": plan.counts["blocked_tail"],
            "aroma_fit_drift_excluded_count": plan.counts["fit_below_floor"],
            "aroma_fit_drift_lot_ids": fit_drift_ids,
            "fit_floor_blocked_fill_count": plan.counts.get(
                "fit_rejected_while_demand_open", 0
            ),
            "compliant_margin_unused_count": plan.counts["tail_compliant_unused"],
            "compliant_margin_unused_lot_ids": unused_margin_ids,
            "unfilled_slots": plan.vacancy,
            "backfill_selected": plan.counts["published_backfill"],
            "backfill_cap": plan.counts["backfill_cap"],
            "backfill_cap_binds": plan.backfill_cap_binds,
            "supply_limited": plan.supply_limited,
        },
        "counts": dict(plan.counts),
        "vacancy": plan.vacancy,
        "backfill_cap_binds": plan.backfill_cap_binds,
        "status": plan.status,
        "diagnostics": list(plan.diagnostics),
        "reconciliation": {
            "partition_ok": plan.partition_ok,
            "partition_reason": plan.partition_reason,
            "identity": (
                "original == published_front + published_backfill + blocked_front "
                "+ blocked_tail + fit_below_floor + tail_compliant_unused"
            ),
            "no_blocked_reentry": not (set(published_ids) & set(blocked_ids)),
            "probability_sum_exact": sum(plan.probabilities) if plan.probabilities else 0.0,
        },
    }
    if extra_context:
        audit["extra_context"] = dict(extra_context)
    return audit


def roster_policy_from_mapping(data: Mapping[str, Any] | None) -> RosterPolicy:
    """Convenience wrapper used by the pipeline/CLI layers."""

    return RosterPolicy.from_dict(data or {})
