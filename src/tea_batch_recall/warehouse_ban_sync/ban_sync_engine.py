"""Priority-ordered MRL inspection rule engine and overlapping ban interval detector."""

from __future__ import annotations

from typing import Mapping, Sequence

from .contracts import BanConflictMarker, PesticideRuleOutcome, WarehouseBanRecord

SEVERITY_PRIORITY: dict[str, int] = {
    "CRITICAL_EXCEED": 100,
    "REGIONAL_LOCKDOWN": 80,
    "SAMPLE_PENDING_HOLD": 60,
    "MOISTURE_WARNING": 40,
    "CLEAR": 0,
}


def detect_overlapping_bans(bans: Sequence[WarehouseBanRecord]) -> list[BanConflictMarker]:
    """Detect half-open interval [effective_from, effective_until) overlaps on the same target."""
    by_target: dict[tuple[str, str], list[WarehouseBanRecord]] = {}
    for ban in bans:
        if ban.effective_until <= ban.effective_from:
            continue
        by_target.setdefault((ban.target_type, ban.target_id), []).append(ban)

    markers: list[BanConflictMarker] = []
    for (target_type, target_id), group in sorted(by_target.items()):
        ordered = sorted(group, key=lambda b: (b.effective_from, b.effective_until, b.ban_id))
        for i in range(len(ordered)):
            for j in range(i + 1, len(ordered)):
                a, b = ordered[i], ordered[j]
                if b.effective_from < a.effective_until:
                    overlap_start = max(a.effective_from, b.effective_from)
                    overlap_end = min(a.effective_until, b.effective_until)
                    winner = max(
                        (a, b),
                        key=lambda rec: (
                            SEVERITY_PRIORITY.get(rec.severity, rec.priority),
                            rec.priority,
                            rec.ban_id,
                        ),
                    )
                    markers.append(
                        BanConflictMarker(
                            target_type=target_type,
                            target_id=target_id,
                            ban_id_a=a.ban_id,
                            ban_id_b=b.ban_id,
                            overlap_start=overlap_start,
                            overlap_end=overlap_end,
                            winning_ban_id=winner.ban_id,
                        )
                    )
    return markers


def evaluate_pesticide_rules_deterministic(
    lot_id: str,
    pesticide_ppm: Mapping[str, float],
    moisture_pct: float,
    rules_in_arbitrary_order: Sequence[tuple[str, str, float, str, int]],
) -> PesticideRuleOutcome:
    """Evaluate MRL and moisture rules with order-independent priority arbitration.

    Each rule tuple is: (rule_id, metric_key, max_allowed, severity, priority).
    """
    hits: list[tuple[int, str, str, str]] = []
    for rule_id, metric_key, max_allowed, severity, priority in rules_in_arbitrary_order:
        if metric_key == "moisture_pct":
            observed = float(moisture_pct)
        else:
            observed = float(pesticide_ppm.get(metric_key, 0.0))
        if observed > float(max_allowed):
            eff_prio = max(int(priority), SEVERITY_PRIORITY.get(severity, 0))
            hits.append((eff_prio, rule_id, severity, f"{metric_key}:{observed:.4f}>{max_allowed:.4f}"))

    if not hits:
        return PesticideRuleOutcome(
            lot_id=lot_id,
            winning_severity="CLEAR",
            winning_priority=0,
            triggered_rules=tuple(),
            conflict_notes=tuple(),
            passed=True,
        )

    # Sort deterministically by descending priority, then ascending rule_id so rule permutation cannot alter winner
    hits.sort(key=lambda item: (-item[0], item[1]))
    winner_prio, _, winner_severity, _ = hits[0]
    triggered = tuple(item[1] for item in hits)
    notes = tuple(f"{item[1]}({item[2]}):{item[3]}" for item in hits)
    return PesticideRuleOutcome(
        lot_id=lot_id,
        winning_severity=winner_severity,
        winning_priority=winner_prio,
        triggered_rules=triggered,
        conflict_notes=notes,
        passed=False,
    )
