"""Welford online Z-score calibration, stable softmax, RRF fusion, and guarded IR metrics."""

from __future__ import annotations

import math
from typing import Sequence

from .contracts import LaneIrMetrics


def welford_mean_variance(values: Sequence[float]) -> tuple[float, float]:
    """Single-pass Welford online mean and population variance avoiding catastrophic cancellation."""
    n = 0
    mean = 0.0
    m2 = 0.0
    for val in values:
        x = float(val)
        if not math.isfinite(x):
            continue
        n += 1
        delta = x - mean
        mean += delta / n
        delta2 = x - mean
        m2 += delta * delta2
    if n == 0:
        return 0.0, 0.0
    return mean, max(0.0, m2 / n)


def welford_z_scores(values: Sequence[float], eps: float = 1e-8) -> list[float]:
    """Normalize a score sequence using Welford online variance with eps inside sqrt."""
    if not values:
        return []
    mean, var = welford_mean_variance(values)
    denom = math.sqrt(var + max(1e-18, float(eps)))
    if var <= 1e-15:
        return [0.0 for _ in values]
    return [(float(v) - mean) / denom for v in values]


def stable_softmax(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    """Numerically stable softmax via max-shift preventing exp() overflow/underflow."""
    if not logits:
        return []
    temp = max(1e-6, float(temperature))
    scaled = [float(x) / temp for x in logits]
    max_val = max(scaled)
    exps = [math.exp(max(-700.0, x - max_val)) for x in scaled]
    denom = sum(exps)
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / len(logits)
        return [uniform for _ in logits]
    return [e / denom for e in exps]


def stable_logsumexp(logits: Sequence[float]) -> float:
    """Compute log(sum(exp(x))) safely for extreme positive/negative logits."""
    if not logits:
        return float("-inf")
    max_val = max(float(x) for x in logits)
    if not math.isfinite(max_val):
        return max_val
    acc = sum(math.exp(max(-700.0, float(x) - max_val)) for x in logits)
    return max_val + math.log(max(1e-300, acc))


def evaluate_ir_metrics_guarded(
    ranked_lot_ids: Sequence[str],
    relevant_lot_ids: Sequence[str],
    k: int = 10,
) -> LaneIrMetrics:
    """Compute NDCG@k and MRR with explicit zero-relevant and empty-result guards."""
    rel_set = {str(x) for x in relevant_lot_ids if str(x)}
    if not rel_set:
        return LaneIrMetrics(
            ndcg_at_k=0.0,
            mrr=0.0,
            relevant_count=0,
            hit_count=0,
            empty_query_count=1,
            status="EMPTY_RELEVANT_SET",
        )
    if not ranked_lot_ids or k <= 0:
        return LaneIrMetrics(
            ndcg_at_k=0.0,
            mrr=0.0,
            relevant_count=len(rel_set),
            hit_count=0,
            empty_query_count=0,
            status="EMPTY_CANDIDATES",
        )

    cutoff = list(ranked_lot_ids[:k])
    dcg = 0.0
    mrr = 0.0
    hits = 0
    for idx, lot_id in enumerate(cutoff, start=1):
        if lot_id in rel_set:
            hits += 1
            dcg += 1.0 / math.log2(idx + 1.0)
            if mrr == 0.0:
                mrr = 1.0 / idx

    ideal_hits = min(len(rel_set), len(cutoff))
    idcg = sum(1.0 / math.log2(idx + 1.0) for idx in range(1, ideal_hits + 1))
    ndcg = (dcg / idcg) if idcg > 0.0 else 0.0
    return LaneIrMetrics(
        ndcg_at_k=round(ndcg, 8),
        mrr=round(mrr, 8),
        relevant_count=len(rel_set),
        hit_count=hits,
        empty_query_count=0,
        status="OK" if hits > 0 else "ZERO_HITS",
    )
