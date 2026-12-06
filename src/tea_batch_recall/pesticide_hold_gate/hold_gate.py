"""Deterministic priority-arbitrated compliance and warehouse ban gate logic."""

from __future__ import annotations

from typing import Mapping, Sequence

from ..warehouse_ban_sync.contracts import WarehouseBanRecord
from .contracts import BlockedLotRecord, LotSpecSnapshot

GATE_RULE_PRIORITIES: dict[str, int] = {
    "CRITICAL_EXCEED": 100,
    "REGIONAL_LOCKDOWN": 80,
    "MRL_STANDARD_EXCEED": 75,
    "SAMPLE_PENDING_HOLD": 60,
    "ZERO_STOCK_DEPLETED": 45,
    "MOISTURE_OUT_OF_SPEC": 30,
    "MISSING_LOT_SPEC": 95,
}


def evaluate_lot_hold_reasons(
    lot_id: str,
    spec: LotSpecSnapshot | None,
    active_bans: Sequence[WarehouseBanRecord],
    mrl_limits: Mapping[str, float],
    as_of_ts: int,
    min_stock_kg: float,
    fused_score: float,
    ban_version: int,
    max_moisture_pct: float = 6.5,
) -> BlockedLotRecord | None:
    """Evaluate all safety, quarantine, and inventory rules with order-independent priority."""
    triggered: list[tuple[int, str]] = []

    if spec is None:
        triggered.append((GATE_RULE_PRIORITIES["MISSING_LOT_SPEC"], "MISSING_LOT_SPEC"))
    else:
        for ban in active_bans:
            if not ban.is_effective_at(as_of_ts):
                continue
            matches_target = (
                (ban.target_type == "LOT" and ban.target_id == spec.lot_id)
                or (ban.target_type == "WAREHOUSE" and ban.target_id == spec.warehouse_id)
                or (ban.target_type == "ZONE" and ban.target_id == spec.origin_zone)
            )
            if matches_target:
                prio = max(int(ban.priority), GATE_RULE_PRIORITIES.get(ban.severity, 50))
                triggered.append((prio, f"{ban.ban_id}:{ban.reason_code}"))

        for chem, limit in sorted(mrl_limits.items()):
            observed = float(spec.pesticide_ppm.get(chem, 0.0))
            if observed > float(limit):
                triggered.append(
                    (
                        GATE_RULE_PRIORITIES["MRL_STANDARD_EXCEED"],
                        f"MRL_{chem.upper()}_EXCEED:{observed:.4f}>{limit:.4f}",
                    )
                )

        if spec.stock_kg < min_stock_kg:
            triggered.append((GATE_RULE_PRIORITIES["ZERO_STOCK_DEPLETED"], "INSUFFICIENT_STOCK"))

        if spec.moisture_pct > max_moisture_pct:
            triggered.append((GATE_RULE_PRIORITIES["MOISTURE_OUT_OF_SPEC"], "MOISTURE_TOO_HIGH"))

    if not triggered:
        return None

    triggered.sort(key=lambda item: (-item[0], item[1]))
    win_prio, win_code = triggered[0]
    return BlockedLotRecord(
        lot_id=lot_id,
        winning_reason_code=win_code,
        winning_priority=win_prio,
        all_reasons=tuple(code for _, code in triggered),
        ban_version=ban_version,
        fused_score=fused_score,
    )
