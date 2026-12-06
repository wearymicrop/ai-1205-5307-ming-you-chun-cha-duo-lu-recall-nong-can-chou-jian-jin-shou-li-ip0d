"""Unit tests for lot_click_debiaser IPS position bias correction."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tea_batch_recall.core.tea_sqlite import TeaStateStore
from tea_batch_recall.lot_click_debiaser import (
    DebiasClickLog,
    DebiasRequest,
    LotClickDebiaserService,
)
from tea_batch_recall.lot_click_debiaser.ips_debiaser import (
    clipped_ips_weight,
    compute_debiased_lot_metrics,
    position_examination_propensity,
)
from tea_batch_recall.tea_rank_fuser.contracts import FusedCandidate


def _elig_cand(lot_id: str, fused_score: float, rank: int) -> FusedCandidate:
    return FusedCandidate(
        lot_id=lot_id,
        fused_score=fused_score,
        rrf_score=0.01,
        calibrated_prob=0.5,
        bm25_raw=4.0,
        bm25_z=0.0,
        bm25_rank=rank,
        aroma_raw=0.5,
        aroma_z=0.0,
        aroma_rank=rank,
        ban_version=2,
        final_rank=rank,
    )


class TestLotClickDebiaser(unittest.TestCase):
    """Independent tests for IPS position debiasing and WAL snapshot recording."""

    def test_ips_promotes_high_quality_tail_lot_over_top1_clickbait(self) -> None:
        """high-converting tail lot at pos=10 receives higher IPS weight and overtakes top-1 clickbait."""
        with tempfile.TemporaryDirectory() as tmp:
            svc = LotClickDebiaserService(TeaStateStore(Path(tmp) / "wal.db"))
            cands = (
                _elig_cand("LOT-TOP1-CLICKBAIT", 1.80, 1),
                _elig_cand("LOT-TAIL-GEM", 1.75, 2),
            )
            logs = (
                DebiasClickLog("LOT-TOP1-CLICKBAIT", position=1, impressions=500, clicks=100, orders=5),
                DebiasClickLog("LOT-TAIL-GEM", position=10, impressions=100, clicks=22, orders=16),
            )
            resp = svc.debias_and_rerank(DebiasRequest(cands, logs, ban_version=2, ips_blend_alpha=0.8))
            self.assertEqual(resp.status, "OK")
            self.assertEqual(resp.scored_lots[0].lot_id, "LOT-TAIL-GEM")
            self.assertGreater(resp.scored_lots[0].clipped_ips_weight, resp.scored_lots[1].clipped_ips_weight)

    def test_propensity_floor_and_weight_clipping_prevent_explosion(self) -> None:
        p = position_examination_propensity(position=1000, eta=1.5, propensity_floor=0.08)
        self.assertAlmostEqual(p, 0.08, places=6)
        w = clipped_ips_weight(propensity=0.01, clip_max_weight=12.0)
        self.assertAlmostEqual(w, 12.0, places=6)

    def test_zero_impressions_and_empty_logs_guarded(self) -> None:
        """zero impressions or empty click logs never divide by zero."""
        per_lot, snips, status = compute_debiased_lot_metrics(
            [DebiasClickLog("LOT-1", position=1, impressions=0, clicks=0, orders=0)]
        )
        self.assertEqual(snips, 0.0)
        self.assertEqual(status, "NO_ELIGIBLE_IMPRESSIONS")
        self.assertEqual(per_lot["LOT-1"]["debiased_utility"], 0.0)

        _, snips2, status2 = compute_debiased_lot_metrics([])
        self.assertEqual(snips2, 0.0)
        self.assertEqual(status2, "NO_CLICK_LOGS")

    def test_empty_eligible_candidates_returns_clean_status(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            svc = LotClickDebiaserService(TeaStateStore(Path(tmp) / "wal.db"))
            resp = svc.debias_and_rerank(DebiasRequest((), (), ban_version=2))
            self.assertEqual(resp.status, "NO_ELIGIBLE_CANDIDATES")
            self.assertEqual(resp.scored_lots, ())

    def test_blocked_lot_logs_are_excluded_from_snips(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            svc = LotClickDebiaserService(TeaStateStore(Path(tmp) / "wal.db"))
            cands = (_elig_cand("LOT-OK", 2.0, 1),)
            logs = (
                DebiasClickLog("LOT-OK", position=2, impressions=100, clicks=20, orders=10),
                DebiasClickLog("LOT-BANNED", position=1, impressions=1000, clicks=900, orders=0),
            )
            resp = svc.debias_and_rerank(DebiasRequest(cands, logs, ban_version=4))
            self.assertAlmostEqual(resp.snips_ctr, 0.20, places=6)

    def test_debias_snapshot_persists_to_sqlite_wal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TeaStateStore(Path(tmp) / "wal.db")
            svc = LotClickDebiaserService(store)
            svc.debias_and_rerank(
                DebiasRequest(
                    (_elig_cand("LOT-1", 2.0, 1),),
                    (DebiasClickLog("LOT-1", 1, 100, 25, 10),),
                    ban_version=5,
                )
            )
            snap = store.get_latest_debias_snapshot()
            self.assertIsNotNone(snap)
            assert snap is not None
            self.assertEqual(snap["ban_version"], 5)
            self.assertEqual(snap["metrics"]["lots"], ["LOT-1"])


if __name__ == "__main__":
    unittest.main()
