"""Service facade fusing cultivar BM25 and aroma vector lanes."""

from __future__ import annotations

from typing import Sequence

from .calibration_fusion import (
    evaluate_ir_metrics_guarded,
    stable_softmax,
    welford_z_scores,
)
from .contracts import FusedCandidate, FusionRequest, FusionResponse, LaneIrMetrics


class TeaRankFuserService:
    """Combines sparse BM25 and dense aroma scores without scale domination."""

    def fuse(self, request: FusionRequest) -> FusionResponse:
        """Fuse ranked candidate lists via RRF or Welford-calibrated hybrid scoring."""
        bm25_map = {c.lot_id: c for c in request.bm25_candidates}
        aroma_map = {c.lot_id: c for c in request.aroma_candidates}
        all_lot_ids = sorted(set(bm25_map) | set(aroma_map))
        if not all_lot_ids:
            return FusionResponse(
                mode=request.mode,
                ban_version=request.ban_version,
                candidates=tuple(),
                status="EMPTY_LANES",
            )

        bm25_raw_vec = [bm25_map[lid].bm25_score if lid in bm25_map else 0.0 for lid in all_lot_ids]
        aroma_raw_vec = [aroma_map[lid].cosine_similarity if lid in aroma_map else 0.0 for lid in all_lot_ids]
        bm25_z_vec = welford_z_scores(bm25_raw_vec, eps=request.welford_eps)
        aroma_z_vec = welford_z_scores(aroma_raw_vec, eps=request.welford_eps)

        w_bm25 = float(request.bm25_weight)
        w_aroma = float(request.aroma_weight)
        rrf_k = max(1, int(request.rrf_k))

        rows: list[dict[str, object]] = []
        for idx, lot_id in enumerate(all_lot_ids):
            b_cand = bm25_map.get(lot_id)
            a_cand = aroma_map.get(lot_id)
            b_rank = b_cand.rank if b_cand is not None else None
            a_rank = a_cand.rank if a_cand is not None else None

            rrf = 0.0
            if b_rank is not None:
                rrf += w_bm25 / (rrf_k + b_rank)
            if a_rank is not None:
                rrf += w_aroma / (rrf_k + a_rank)

            z_mix = w_bm25 * bm25_z_vec[idx] + w_aroma * aroma_z_vec[idx]
            if request.mode == "rrf_only":
                fused = rrf
            elif request.mode == "welford_z_only":
                fused = z_mix
            else:
                # Default hybrid: RRF dominates rank-scale invariance while Welford Z breaks ties smoothly
                fused = rrf * 100.0 + 0.05 * z_mix

            rows.append(
                {
                    "lot_id": lot_id,
                    "fused_score": fused,
                    "rrf_score": rrf,
                    "bm25_raw": bm25_raw_vec[idx],
                    "bm25_z": bm25_z_vec[idx],
                    "bm25_rank": b_rank,
                    "aroma_raw": aroma_raw_vec[idx],
                    "aroma_z": aroma_z_vec[idx],
                    "aroma_rank": a_rank,
                }
            )

        rows.sort(key=lambda r: (-float(r["fused_score"]), str(r["lot_id"])))
        # ``top_k <= 0`` means no capacity truncation: the roster/backfill stage
        # needs the complete original ordering before its own fixed cut.
        selected = rows if int(request.top_k) <= 0 else rows[: max(0, int(request.top_k))]
        probs = stable_softmax(
            [float(r["fused_score"]) for r in selected],
            temperature=request.softmax_temperature,
        )
        fused_candidates = tuple(
            FusedCandidate(
                lot_id=str(r["lot_id"]),
                fused_score=round(float(r["fused_score"]), 8),
                rrf_score=round(float(r["rrf_score"]), 8),
                calibrated_prob=round(probs[idx], 8),
                bm25_raw=round(float(r["bm25_raw"]), 8),
                bm25_z=round(float(r["bm25_z"]), 8),
                bm25_rank=r["bm25_rank"],  # type: ignore[arg-type]
                aroma_raw=round(float(r["aroma_raw"]), 8),
                aroma_z=round(float(r["aroma_z"]), 8),
                aroma_rank=r["aroma_rank"],  # type: ignore[arg-type]
                ban_version=request.ban_version,
                final_rank=idx + 1,
            )
            for idx, r in enumerate(selected)
        )
        return FusionResponse(
            mode=request.mode,
            ban_version=request.ban_version,
            candidates=fused_candidates,
            status="OK",
        )

    def evaluate_ranking(
        self,
        ranked_lot_ids: Sequence[str],
        relevant_lot_ids: Sequence[str],
        k: int = 10,
    ) -> LaneIrMetrics:
        """Evaluate fused ranking quality with empty-relevant protection."""
        return evaluate_ir_metrics_guarded(ranked_lot_ids, relevant_lot_ids, k=k)
