"""Data contracts for capacity-truncated spring-tea roster publication and gated backfill.

The stage models the operational failure described by the recall policy:

1. Multi-lane fusion produces the *original* ordered candidate pool.
2. A fixed pre-gate capacity cuts the pool into a front window and a truncated tail.
3. The compliance gate partitions the front window into published slots and
   interceptions (with explicit destinations).
4. When front slots are depleted, qualified tail lots may backfill the roster,
   but only up to ``backfill_max`` and only when they clear the aroma-fit floor
   (the "契合底线" that keeps aroma long-tail offset batches out).
5. The published roster carries a strict probability distribution (sum == 1.0);
   with zero qualified lots the probability vector is empty and its sum is 0.0.

Every original candidate receives exactly one disposition so the audit receipt can
reconcile original candidates, the truncation range, and every interception
destination under high EU-standard / warehouse-seal interception rates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from ..pesticide_hold_gate.contracts import BlockedLotRecord
from ..tea_rank_fuser.contracts import FusedCandidate

# --- Roster lifecycle statuses -------------------------------------------------

STATUS_ROSTER_PUBLISHED = "ROSTER_PUBLISHED"
STATUS_ROSTER_EMPTY = "ROSTER_EMPTY_NO_QUALIFIED_LOT"

# --- Candidate dispositions (exhaustive, mutually exclusive) -------------------

DISPOSITION_PUBLISHED_FRONT = "PUBLISHED_FRONT_WINDOW"
DISPOSITION_PUBLISHED_BACKFILL = "PUBLISHED_BACKFILL"
DISPOSITION_BLOCKED_FRONT = "BLOCKED_IN_FRONT_WINDOW"
DISPOSITION_BLOCKED_TAIL = "BLOCKED_IN_TRUNCATED_TAIL"
DISPOSITION_FIT_BELOW_FLOOR = "FIT_BELOW_FLOOR"
DISPOSITION_TAIL_COMPLIANT_UNUSED = "TAIL_COMPLIANT_UNUSED"

# --- Interception destinations (where blocked tea batches went) ----------------

DESTINATION_FRONT_WINDOW = "FRONT_CAPACITY_WINDOW"
DESTINATION_TRUNCATED_TAIL = "TRUNCATED_UPSTREAM_POOL"

SCOPE_FRONT = "front_window"
SCOPE_TAIL = "truncated_tail"


@dataclass(frozen=True)
class RosterPolicy:
    """Tunable capacity / backfill / fit-floor policy for roster publication."""

    capacity: int = 8
    """Fixed pre-gate truncation capacity K: only the first K fused candidates
    enter the front gate window."""

    target_size: int = 0
    """Desired published roster size T. ``0`` means ``capacity`` (fill the quota)."""

    backfill_max: int = 3
    """Hard cap B on the number of tail lots allowed to backfill in one run
    (回补上限). Backfill never exceeds the remaining deficit either."""

    min_fit_cosine: float = 0.40
    """Aroma-fit floor (契合底线) on the 12-D query/lot cosine for backfill
    candidates. Tail lots below this line are classified as aroma long-tail
    drift and excluded even when compliance-clean."""

    fit_signal: str = "aroma_cosine"
    """Fit signal used by the floor: ``aroma_cosine`` (default, the sensory
    affinity carried by ``FusedCandidate.aroma_raw``) or ``fused_score``."""

    min_fit_score: float | None = None
    """Optional absolute floor on the fused score when ``fit_signal='fused_score'``
    or as an additional composite guard."""

    probability_temperature: float = 1.0
    """Softmax temperature used to turn published roster scores into probabilities."""

    pool_top_k: int = 100
    """Per-lane recall depth for the full upstream pool fed to the roster stage."""

    enable_fit_floor: bool = True
    """Kill switch for the fit bottom line (mainly used by tests/experiments)."""

    strict_probability_sum: bool = True
    """Residual-correct the final probability so ``sum(probabilities) == 1.0``
    exactly for a non-empty roster."""

    @property
    def target(self) -> int:
        """Effective roster target size T."""
        return int(self.target_size) if int(self.target_size) > 0 else int(self.capacity)

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any] | None = None,
        overrides: Mapping[str, Any] | None = None,
    ) -> "RosterPolicy":
        """Build a policy from a JSON ``spring_roster`` section with key aliases.

        ``overrides`` (per-request / CLI values) win over the policy document.
        ``None`` values in overrides are ignored so callers can pass partial kwargs.
        """

        merged: dict[str, Any] = dict(data or {})
        for key, value in dict(overrides or {}).items():
            if value is not None:
                merged[key] = value

        def pick(*keys: str, default: Any) -> Any:
            for key in keys:
                if key in merged and merged[key] is not None:
                    return merged[key]
            return default

        fit_signal = str(pick("fit_signal", "fit_mode", default="aroma_cosine"))
        min_fit_score = pick("min_fit_score", "fit_score_floor", default=None)
        return cls(
            capacity=max(0, int(pick("capacity", "roster_capacity", "gate_capacity",
                                    "fixed_capacity", "pre_gate_capacity", default=8))),
            target_size=max(0, int(pick("target_size", "roster_size", "roster_slots",
                                        "quota", "target_slots", default=0))),
            backfill_max=max(0, int(pick("backfill_max", "backfill_cap", "backfill_limit",
                                         "max_backfill", "backfill_slots",
                                         "max_backfill_slots", default=3))),
            min_fit_cosine=float(pick("min_fit_cosine", "min_aroma_cosine",
                                      "fit_floor_cosine", "min_aroma_fit",
                                      default=0.40)),
            fit_signal=fit_signal,
            min_fit_score=None if min_fit_score is None else float(min_fit_score),
            probability_temperature=float(
                pick("probability_temperature", "softmax_temperature", "temperature",
                     default=1.0)
            ),
            pool_top_k=max(1, int(pick("pool_top_k", "recall_pool_size", "pool_size",
                                       "lane_top_k", default=100))),
            enable_fit_floor=bool(pick("enable_fit_floor", "fit_floor_enabled",
                                       "enforce_fit_bottom_line", default=True)),
            strict_probability_sum=bool(
                pick("strict_probability_sum", "strict_sum", default=True)
            ),
        )


@dataclass(frozen=True)
class RosterEntry:
    """One published spring-tea ranking slot with its strict-sum probability."""

    rank: int
    lot_id: str
    source: str
    """``front_window`` or ``backfill``."""

    original_rank: int
    """1-based position in the original fused candidate ordering."""

    fused_score: float
    fit_score: float
    probability: float
    backfill_order: int | None = None


@dataclass(frozen=True)
class TruncationScope:
    """Auditable description of the fixed-capacity cut before the gate."""

    capacity: int
    total_candidates: int
    cut_index: int
    """Half-open boundary index K (front = ``[0, cut_index)``)."""

    front_scope: tuple[int, int]
    tail_scope: tuple[int, int]
    front_lot_ids: tuple[str, ...]
    truncated_lot_ids: tuple[str, ...]
    truncated: bool


@dataclass(frozen=True)
class BlockedDestination:
    """Where an intercepted tea batch went and why (audit interception lineage)."""

    lot_id: str
    destination: str
    scope: str
    original_rank: int
    winning_reason_code: str
    winning_priority: int
    all_reasons: tuple[str, ...]
    ban_version: int
    fused_score: float


@dataclass(frozen=True)
class CandidateDisposition:
    """Per-candidate final disposition across the full original candidate pool."""

    lot_id: str
    original_rank: int
    scope: str
    disposition: str
    fit_score: float
    fused_score: float
    reason_code: str | None = None
    winning_priority: int | None = None
    all_reasons: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class RosterPlan:
    """Complete deterministic result of capacity cut, gate split, and backfill."""

    status: str
    policy: RosterPolicy
    entries: tuple[RosterEntry, ...]
    probabilities: tuple[float, ...]
    probability_sum: float
    truncation: TruncationScope
    dispositions: tuple[CandidateDisposition, ...]
    blocked_destinations: tuple[BlockedDestination, ...]
    counts: dict[str, int]
    vacancy: int
    backfill_cap_binds: bool
    supply_limited: bool
    partition_ok: bool
    partition_reason: str
    diagnostics: tuple[str, ...] = field(default_factory=tuple)

    @property
    def roster_lot_ids(self) -> tuple[str, ...]:
        return tuple(entry.lot_id for entry in self.entries)

    @property
    def blocked_lot_ids(self) -> tuple[str, ...]:
        return tuple(item.lot_id for item in self.blocked_destinations)

    def disposition_map(self) -> dict[str, CandidateDisposition]:
        return {item.lot_id: item for item in self.dispositions}


# Type aliases for readability at service boundaries.
OriginalCandidate = FusedCandidate
BlockedRecord = BlockedLotRecord
FitPredicate = Any  # Callable[[FusedCandidate, RosterPolicy], bool]
