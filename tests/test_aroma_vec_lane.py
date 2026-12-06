"""Unit tests for aroma_vec_lane dense cosine similarity retrieval."""

from __future__ import annotations

import math
import unittest

from tea_batch_recall.aroma_vec_lane import (
    AromaRecallRequest,
    AromaTeaLot,
    AromaVecService,
)
from tea_batch_recall.aroma_vec_lane.vector_index import (
    AROMA_DIMENSIONS,
    project_query_to_aroma_vector,
    safe_cosine_similarity,
)


def _sample_aroma_lots() -> list[AromaTeaLot]:
    return [
        AromaTeaLot(
            lot_id="LOT-ROAST-01",
            cultivar="龙井43号",
            origin_zone="ZHEJIANG-XIHU",
            aroma_vector=(0.1, 0.95, 0.8, 0.8, 0.2, 0.1, 0.4, 0.3, 0.8, 0.0, 0.1, 0.6),
        ),
        AromaTeaLot(
            lot_id="LOT-ORCHID-02",
            cultivar="太平猴魁",
            origin_zone="ANHUI-HOUKENG",
            aroma_vector=(0.95, 0.1, 0.6, 0.7, 0.5, 0.2, 0.9, 0.3, 0.1, 0.0, 0.1, 0.7),
        ),
        AromaTeaLot(
            lot_id="LOT-BAMBOO-03",
            cultivar="安吉白茶",
            origin_zone="ZHEJIANG-ANJI",
            aroma_vector=(0.3, 0.1, 0.9, 0.95, 0.92, 0.1, 0.6, 0.5, 0.0, 0.1, 0.0, 0.5),
        ),
    ]


class TestAromaVecLane(unittest.TestCase):
    """Independent contract tests for aroma descriptor cosine similarity."""

    def test_explicit_vector_cosine_ranking(self) -> None:
        svc = AromaVecService(_sample_aroma_lots())
        vec = (0.95, 0.05, 0.5, 0.6, 0.4, 0.1, 0.85, 0.2, 0.05, 0.0, 0.0, 0.6)
        resp = svc.search(AromaRecallRequest(query_vector=vec, top_k=3))
        self.assertEqual(resp.status, "OK")
        self.assertEqual(resp.candidates[0].lot_id, "LOT-ORCHID-02")
        self.assertGreater(resp.candidates[0].cosine_similarity, 0.95)

    def test_text_projection_matches_dominant_sensory_lot(self) -> None:
        svc = AromaVecService(_sample_aroma_lots())
        resp = svc.search(AromaRecallRequest(query_text="高氨基酸 鲜爽 竹叶清香", top_k=3))
        self.assertEqual(resp.status, "OK")
        self.assertEqual(resp.candidates[0].lot_id, "LOT-BAMBOO-03")
        self.assertIn("sweet_umami", resp.candidates[0].dominant_notes)

    def test_zero_norm_vector_degrades_without_zero_division(self) -> None:
        svc = AromaVecService(_sample_aroma_lots())
        zero_vec = tuple(0.0 for _ in range(len(AROMA_DIMENSIONS)))
        resp = svc.search(AromaRecallRequest(query_vector=zero_vec))
        self.assertEqual(resp.status, "DEGRADED")
        self.assertEqual(resp.diagnostic_code, "ZERO_NORM_VECTOR")
        self.assertEqual(resp.candidates, ())

    def test_dimension_mismatch_returns_explicit_diagnostic(self) -> None:
        svc = AromaVecService(_sample_aroma_lots())
        resp = svc.search(AromaRecallRequest(query_vector=(1.0, 0.0, 0.0)))
        self.assertEqual(resp.status, "DEGRADED")
        self.assertTrue(resp.diagnostic_code.startswith("DIM_MISMATCH"))

    def test_min_cosine_threshold_filters_weak_candidates(self) -> None:
        svc = AromaVecService(_sample_aroma_lots())
        resp = svc.search(
            AromaRecallRequest(query_text="栗香 豆香", min_cosine=0.65, top_k=5)
        )
        self.assertEqual(resp.status, "OK")
        self.assertEqual([c.lot_id for c in resp.candidates], ["LOT-ROAST-01"])
        for cand in resp.candidates:
            self.assertGreaterEqual(cand.cosine_similarity, 0.65)

    def test_cosine_scale_invariance_and_nan_safety(self) -> None:
        q = project_query_to_aroma_vector("兰花 山泉")
        scaled_q = tuple(x * 50.0 for x in q)
        lot_vec = _sample_aroma_lots()[1].aroma_vector
        c1, code1 = safe_cosine_similarity(q, lot_vec)
        c2, code2 = safe_cosine_similarity(scaled_q, lot_vec)
        self.assertEqual(code1, "OK")
        self.assertEqual(code2, "OK")
        self.assertAlmostEqual(c1, c2, places=9)

        c_nan, code_nan = safe_cosine_similarity((math.nan,) + q[1:], lot_vec)
        self.assertEqual(c_nan, 0.0)
        self.assertEqual(code_nan, "ZERO_NORM_VECTOR")


if __name__ == "__main__":
    unittest.main()
