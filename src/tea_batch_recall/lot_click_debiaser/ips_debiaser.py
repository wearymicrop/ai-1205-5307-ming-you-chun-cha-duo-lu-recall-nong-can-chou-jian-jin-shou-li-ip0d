"""Inverse propensity scoring (IPS) and self-normalized SNIPS estimator for position bias."""

from __future__ import annotations

import math
from typing import Sequence

from .contracts import DebiasClickLog


def position_examination_propensity(
    position: int,
    eta: float = 0.75,
    propensity_floor: float = 0.08,
) -> float:
    """Compute bounded position examination propensity p(pos) = max(floor, pos^(-eta))."""
    pos = max(1, int(position))
    floor_val = min(1.0, max(1e-4, float(propensity_floor)))
    raw_p = float(pos) ** (-max(0.0, float(eta)))
    return max(floor_val, min(1.0, raw_p))


def clipped_ips_weight(
    propensity: float,
    clip_max_weight: float = 12.0,
) -> float:
    """Compute clipped inverse propensity weight 1 / p(pos) capped at clip_max_weight."""
    safe_p = max(1e-6, float(propensity))
    return min(float(clip_max_weight), 1.0 / safe_p)


def compute_debiased_lot_metrics(
    logs: Sequence[DebiasClickLog],
    eta: float = 0.75,
    propensity_floor: float = 0.08,
    clip_max_weight: float = 12.0,
) -> tuple[dict[str, dict[str, float]], float, str]:
    """Compute per-lot IPS debiased utility and portfolio SNIPS CTR with zero-impression guards."""
    if not logs:
        return {}, 0.0, "NO_CLICK_LOGS"

    by_lot: dict[str, list[DebiasClickLog]] = {}
    for entry in logs:
        by_lot.setdefault(entry.lot_id, []).append(entry)

    per_lot: dict[str, dict[str, float]] = {}
    snips_num = 0.0
    snips_den = 0.0

    for lot_id, entries in sorted(by_lot.items()):
        tot_imp = sum(e.impressions for e in entries)
        tot_clk = sum(e.clicks for e in entries)
        tot_ord = sum(e.orders for e in entries)
        if tot_imp <= 0:
            per_lot[lot_id] = {
                "raw_ctr": 0.0,
                "propensity": 1.0,
                "ips_weight": 1.0,
                "debiased_utility": 0.0,
            }
            continue

        weighted_clk_sum = 0.0
        weighted_ord_sum = 0.0
        weight_imp_sum = 0.0
        avg_prop = 0.0
        for e in entries:
            if e.impressions <= 0:
                continue
            prop = position_examination_propensity(e.position, eta=eta, propensity_floor=propensity_floor)
            w = clipped_ips_weight(prop, clip_max_weight=clip_max_weight)
            weighted_clk_sum += e.clicks * w
            weighted_ord_sum += e.orders * w
            weight_imp_sum += e.impressions * w
            avg_prop += prop * e.impressions
            snips_num += e.clicks * w
            snips_den += e.impressions * w

        mean_prop = avg_prop / tot_imp
        eff_weight = clipped_ips_weight(mean_prop, clip_max_weight=clip_max_weight)
        raw_ctr = min(1.0, tot_clk / tot_imp)
        # Debiased utility blends SNIPS click rate and order conversion rate via log1p stabilization
        debiased_ctr = (weighted_clk_sum / weight_imp_sum) if weight_imp_sum > 0 else raw_ctr
        debiased_cvr = (weighted_ord_sum / max(1.0, weighted_clk_sum)) if tot_clk > 0 else 0.0
        debiased_utility = math.log1p(10.0 * (0.4 * debiased_ctr + 0.6 * debiased_cvr))
        per_lot[lot_id] = {
            "raw_ctr": raw_ctr,
            "propensity": mean_prop,
            "ips_weight": eff_weight,
            "debiased_utility": debiased_utility,
        }

    if snips_den <= 0.0:
        return per_lot, 0.0, "NO_ELIGIBLE_IMPRESSIONS"
    return per_lot, snips_num / snips_den, "OK"
