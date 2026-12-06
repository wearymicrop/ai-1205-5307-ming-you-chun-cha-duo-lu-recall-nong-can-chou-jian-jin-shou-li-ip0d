"""Unit tests for tea_rank_fuser calibration, RRF invariance, and guarded IR metrics."""

from __future__ import annotations

import math
import unittest

from tea_batch_recall.aroma_vec_lane.contracts import AromaCandidate
from tea_batch_recall.cultivar_bm25_lane.contracts import BM25Candidate
from tea_batch_recall.tea_rank_fuser import FusionRequest, TeaRankFuserService
from tea_batch_recall.tea_rank_fuser.calibration_fusion import (
    evaluate_ir_metrics_guarded,
    stable_logsumexp,
    stable_softmax,
    welford_mean_variance,
    welford_z_scores,
)


class TestTeaRankFuser(unittest.TestCase):
    """Contract and trap-verification tests for cross-lane rank fusion."""

    def test_welford_avoids_catastrophic_cancellation_and_zero_var_div_zero(self) -> None:
        """large constant offset + constant array produce finite zero-NaN Z-scores."""
        shifted = [1e6 + 0.001, 1e6 + 0.002, 1e6 + 0.004, 1e6 + 0.003]
        mean, var = welford_mean_variance(shifted)
        self.assertAlmostEqual(mean, 1e6 + 0.0025, places=6)
        self.assertGreater(var, 0.0)
        z_shifted = welford_z_scores(shifted)
        self.assertTrue(all(math.isfinite(z) for z in z_shifted))
        self.assertLess(z_shifted[0], z_shifted[2])

        const_z = welford_z_scores([42.5, 42.5, 42.5, 42.5])
        self.assertEqual(const_z, [0.0, 0.0, 0.0, 0.0])

    def test_extreme_logits_softmax_and_logsumexp_no_overflow(self) -> None:
        """logits at +/-500 do not produce inf or nan."""
        probs = stable_softmax([500.0, 498.0, -500.0], temperature=1.0)
        self.assertTrue(all(math.isfinite(p) for p in probs))
        self.assertAlmostEqual(sum(probs), 1.0, places=9)
        self.assertGreater(probs[0], probs[1])
        self.assertAlmostEqual(probs[2], 0.0, places=9)

        lse = stable_logsumexp([500.0, 500.0])
        self.assertTrue(math.isfinite(lse))
        self.assertAlmostEqual(lse, 500.0 + math.log(2.0), places=6)

    def test_rrf_scale_invariance_prevents_lane_domination(self) -> None:
        """multiplying one lane's raw scores by 1000x leaves fused ranking identical."""
        bm25_base = (
            BM25Candidate("LOT-A", 12.0, ("龙井",), "龙井", "XIHU", 1),
            BM25Candidate("LOT-B", 6.0, ("明前",), "碧螺春", "DONGSHAN", 2),
            BM25Candidate("LOT-C", 3.0, ("明前",), "毛峰", "HUANGSHAN", 3),
        )
        aroma_base = (
            AromaCandidate("LOT-B", 0.92, ("orchid_floral",), 1),
            AromaCandidate("LOT-C", 0.85, ("fresh_bud",), 2),
            AromaCandidate("LOT-A", 0.40, ("chestnut_roast",), 3),
        )
        svc = TeaRankFuserService()
        res_base = svc.fuse(FusionRequest(bm25_base, aroma_base, ban_version=3, mode="hybrid_calibrated_rrf"))

        # Naive sum would let 1000x scaled BM25 completely crush aroma; calibrated RRF preserves order
        bm25_scaled = tuple(
            BM25Candidate(c.lot_id, c.bm25_score * 1000.0, c.matched_terms, c.cultivar, c.origin_zone, c.rank)
            for c in bm25_base
        )
        res_scaled = svc.fuse(FusionRequest(bm25_scaled, aroma_base, ban_version=3, mode="hybrid_calibrated_rrf"))
        self.assertEqual(
            [c.lot_id for c in res_base.candidates],
            [c.lot_id for c in res_scaled.candidates],
        )

    def test_empty_relevant_and_empty_candidates_ir_guards(self) -> None:
        """empty relevant set or zero hits never raise ZeroDivisionError."""
        m_empty_rel = evaluate_ir_metrics_guarded(["LOT-A", "LOT-B"], [], k=5)
        self.assertEqual(m_empty_rel.status, "EMPTY_RELEVANT_SET")
        self.assertEqual(m_empty_rel.ndcg_at_k, 0.0)
        self.assertEqual(m_empty_rel.mrr, 0.0)
        self.assertEqual(m_empty_rel.empty_query_count, 1)

        m_empty_cand = evaluate_ir_metrics_guarded([], ["LOT-A"], k=5)
        self.assertEqual(m_empty_cand.status, "EMPTY_CANDIDATES")
        self.assertEqual(m_empty_cand.ndcg_at_k, 0.0)

        m_ok = evaluate_ir_metrics_guarded(["LOT-X", "LOT-A"], ["LOT-A"], k=5)
        self.assertEqual(m_ok.status, "OK")
        self.assertAlmostEqual(m_ok.mrr, 0.5, places=6)

    def test_empty_lanes_returns_clean_empty_status(self) -> None:
        svc = TeaRankFuserService()
        resp = svc.fuse(FusionRequest(bm25_candidates=(), aroma_candidates=(), ban_version=1))
        self.assertEqual(resp.status, "EMPTY_LANES")
        self.assertEqual(resp.candidates, ())

    def test_ban_version_propagates_to_every_fused_candidate(self) -> None:
        svc = TeaRankFuserService()
        resp = svc.fuse(
            FusionRequest(
                bm25_candidates=(BM25Candidate("LOT-1", 4.0, ("龙井",), "龙井", "XIHU", 1),),
                aroma_candidates=(AromaCandidate("LOT-1", 0.8, ("chestnut_roast",), 1),),
                ban_version=17,
            )
        )
        self.assertEqual(resp.ban_version, 17)
        self.assertEqual(resp.candidates[0].ban_version, 17)


if __name__ == "__main__":
    unittest.main()
