"""Service facade applying IPS position debiasing and persisting snapshots to SQLite WAL."""

from __future__ import annotations

from ..core.tea_sqlite import TeaStateStore, compute_payload_digest
from .contracts import DebiasRequest, DebiasResponse, DebiasedLotScore
from .ips_debiaser import compute_debiased_lot_metrics


class LotClickDebiaserService:
    """Applies clipped IPS exposure debiasing over compliant tea lots and records WAL snapshots."""

    def __init__(self, store: TeaStateStore) -> None:
        self._store = store

    def debias_and_rerank(self, request: DebiasRequest) -> DebiasResponse:
        """Adjust eligible lot scores using position-debiased IPS utility."""
        if not request.eligible_candidates:
            return DebiasResponse(
                ban_version=request.ban_version,
                snapshot_id="",
                snips_ctr=0.0,
                scored_lots=tuple(),
                status="NO_ELIGIBLE_CANDIDATES",
            )

        eligible_ids = {c.lot_id for c in request.eligible_candidates}
        filtered_logs = [log for log in request.click_logs if log.lot_id in eligible_ids]
        lot_metrics, snips_ctr, log_status = compute_debiased_lot_metrics(
            filtered_logs,
            eta=request.position_eta,
            propensity_floor=request.propensity_floor,
            clip_max_weight=request.clip_max_weight,
        )

        alpha = max(0.0, float(request.ips_blend_alpha))
        ranked_rows: list[dict[str, object]] = []
        for cand in request.eligible_candidates:
            stat = lot_metrics.get(
                cand.lot_id,
                {"raw_ctr": 0.0, "propensity": 1.0, "ips_weight": 1.0, "debiased_utility": 0.0},
            )
            combined = cand.fused_score + alpha * float(stat["debiased_utility"])
            ranked_rows.append(
                {
                    "lot_id": cand.lot_id,
                    "raw_ctr": float(stat["raw_ctr"]),
                    "propensity": float(stat["propensity"]),
                    "ips_weight": float(stat["ips_weight"]),
                    "debiased_utility": float(stat["debiased_utility"]),
                    "combined_score": combined,
                }
            )

        ranked_rows.sort(key=lambda r: (-float(r["combined_score"]), str(r["lot_id"])))
        scored_lots = tuple(
            DebiasedLotScore(
                lot_id=str(r["lot_id"]),
                raw_ctr=round(float(r["raw_ctr"]), 8),
                examination_propensity=round(float(r["propensity"]), 8),
                clipped_ips_weight=round(float(r["ips_weight"]), 8),
                debiased_utility=round(float(r["debiased_utility"]), 8),
                combined_score=round(float(r["combined_score"]), 8),
                final_rank=idx + 1,
            )
            for idx, r in enumerate(ranked_rows)
        )

        snapshot_payload = {
            "ban_version": request.ban_version,
            "snips_ctr": round(snips_ctr, 8),
            "lot_count": len(scored_lots),
            "lots": [s.lot_id for s in scored_lots],
        }
        snapshot_id = "DEBIAS-" + compute_payload_digest(snapshot_payload)[:12]
        self._store.save_debias_snapshot(
            snapshot_id=snapshot_id,
            ban_version=request.ban_version,
            propensity_eta=request.position_eta,
            propensity_floor=request.propensity_floor,
            metrics=snapshot_payload,
        )
        return DebiasResponse(
            ban_version=request.ban_version,
            snapshot_id=snapshot_id,
            snips_ctr=round(snips_ctr, 8),
            scored_lots=scored_lots,
            status="OK" if log_status == "OK" else f"OK_FALLBACK:{log_status}",
        )
