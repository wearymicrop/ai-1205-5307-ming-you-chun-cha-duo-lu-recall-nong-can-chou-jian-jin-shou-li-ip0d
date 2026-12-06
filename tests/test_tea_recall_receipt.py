"""Unit tests for tea_recall_receipt DAG cycle detection, cache invalidation, and conservation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tea_batch_recall.core.tea_sqlite import TeaStateStore
from tea_batch_recall.lot_click_debiaser.contracts import DebiasedLotScore
from tea_batch_recall.pesticide_hold_gate.contracts import BlockedLotRecord
from tea_batch_recall.tea_rank_fuser.contracts import FusedCandidate
from tea_batch_recall.tea_recall_receipt import (
    ReceiptBuildRequest,
    TeaRecallReceiptService,
)
from tea_batch_recall.tea_recall_receipt.receipt_reconciler import (
    build_pipeline_cache_key,
    detect_stage_cycle,
    verify_recall_conservation,
)


def _fused(lot_id: str, rank: int) -> FusedCandidate:
    return FusedCandidate(lot_id, 2.0, 0.02, 0.5, 4.0, 0.0, rank, 0.8, 0.0, rank, 1, rank)


def _debiased(lot_id: str, rank: int) -> DebiasedLotScore:
    return DebiasedLotScore(lot_id, 0.2, 0.8, 1.25, 0.4, 2.1, rank)


class TestTeaRecallReceipt(unittest.TestCase):
    """Independent tests for receipt reconciliation, DAG cycle detection, and cache key invalidation."""

    def test_upstream_ban_version_or_policy_change_invalidates_cache_key(self) -> None:
        """bumping ban_version or changing policy_digest yields cache miss and new key."""
        with tempfile.TemporaryDirectory() as tmp:
            svc = TeaRecallReceiptService(TeaStateStore(Path(tmp) / "wal.db"))
            req = ReceiptBuildRequest(
                query_text="西湖龙井",
                buyer_standard="domestic_standard",
                as_of_ts=1775356800,
                ban_version=1,
                policy_digest="pol-hash-v1",
                fused_candidates=(_fused("LOT-1", 1), _fused("LOT-2", 2)),
                eligible_candidates=(_fused("LOT-1", 1),),
                blocked_lots=(BlockedLotRecord("LOT-2", "MRL_CHLOR", 100, ("MRL_CHLOR",), 1, 2.0),),
                debiased_lots=(_debiased("LOT-1", 1),),
            )
            receipt = svc.build_and_persist(req)
            self.assertTrue(receipt.conservation_ok)

            hit = svc.check_cache_or_dag("0.1.0", "pol-hash-v1", 1, "西湖龙井", "domestic_standard", 1775356800)
            self.assertTrue(hit.cache_hit)
            self.assertIsNotNone(hit.receipt)

            miss_ban = svc.check_cache_or_dag("0.1.0", "pol-hash-v1", 2, "西湖龙井", "domestic_standard", 1775356800)
            self.assertFalse(miss_ban.cache_hit)
            self.assertEqual(miss_ban.status, "CACHE_MISS")

            miss_pol = svc.check_cache_or_dag("0.1.0", "pol-hash-v2", 1, "西湖龙井", "domestic_standard", 1775356800)
            self.assertFalse(miss_pol.cache_hit)
            self.assertNotEqual(hit.cache_key, miss_ban.cache_key)
            self.assertNotEqual(hit.cache_key, miss_pol.cache_key)

    def test_stage_dag_cycle_detection_rejects_cyclic_graph(self) -> None:
        """cyclic stage wiring is caught before cache lookup."""
        cyclic_graph = {
            "tea_rank_fuser": ("pesticide_hold_gate",),
            "pesticide_hold_gate": ("lot_click_debiaser",),
            "lot_click_debiaser": ("tea_rank_fuser",),
        }
        cyc = detect_stage_cycle(cyclic_graph)
        self.assertTrue(len(cyc) >= 3)
        self.assertEqual(cyc[0], cyc[-1])

        with tempfile.TemporaryDirectory() as tmp:
            svc = TeaRecallReceiptService(TeaStateStore(Path(tmp) / "wal.db"))
            out = svc.check_cache_or_dag(
                "0.1.0", "p", 1, "龙井", "domestic_standard", 100, stage_edges=cyclic_graph
            )
            self.assertFalse(out.dag_valid)
            self.assertTrue(out.status.startswith("STAGE_CYCLE_DETECTED"))

    def test_conservation_verifier_catches_overlap_and_dropped_lots(self) -> None:
        overlap_req = ReceiptBuildRequest(
            query_text="龙井",
            buyer_standard="domestic_standard",
            as_of_ts=100,
            ban_version=1,
            policy_digest="p",
            fused_candidates=(_fused("LOT-1", 1),),
            eligible_candidates=(_fused("LOT-1", 1),),
            blocked_lots=(BlockedLotRecord("LOT-1", "MRL", 100, ("MRL",), 1, 2.0),),
            debiased_lots=(_debiased("LOT-1", 1),),
        )
        ok, msg = verify_recall_conservation(overlap_req)
        self.assertFalse(ok)
        self.assertTrue(msg.startswith("OVERLAP_ELIGIBLE_BLOCKED"))

        drop_req = ReceiptBuildRequest(
            query_text="龙井",
            buyer_standard="domestic_standard",
            as_of_ts=100,
            ban_version=1,
            policy_digest="p",
            fused_candidates=(_fused("LOT-1", 1), _fused("LOT-2", 2)),
            eligible_candidates=(_fused("LOT-1", 1),),
            blocked_lots=(),
            debiased_lots=(_debiased("LOT-1", 1),),
        )
        ok2, msg2 = verify_recall_conservation(drop_req)
        self.assertFalse(ok2)
        self.assertEqual(msg2, "PARTITION_MISMATCH_WITH_FUSED")

    def test_cache_key_normalizes_query_whitespace_and_case(self) -> None:
        k1 = build_pipeline_cache_key("0.1.0", "pd", 3, " West Lake ", "eu_export", 500)
        k2 = build_pipeline_cache_key("0.1.0", "pd", 3, "west lake", "eu_export", 500)
        self.assertEqual(k1, k2)

    def test_recent_receipts_lists_persisted_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            svc = TeaRecallReceiptService(TeaStateStore(Path(tmp) / "wal.db"))
            req = ReceiptBuildRequest(
                query_text="白茶",
                buyer_standard="domestic_standard",
                as_of_ts=100,
                ban_version=1,
                policy_digest="p",
                fused_candidates=(_fused("LOT-1", 1),),
                eligible_candidates=(_fused("LOT-1", 1),),
                blocked_lots=(),
                debiased_lots=(_debiased("LOT-1", 1),),
            )
            svc.build_and_persist(req)
            rows = svc.recent_receipts(limit=5)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["query_text"], "白茶")

    def test_duplicate_fused_lot_fails_conservation(self) -> None:
        dup_req = ReceiptBuildRequest(
            query_text="龙井",
            buyer_standard="domestic_standard",
            as_of_ts=100,
            ban_version=1,
            policy_digest="p",
            fused_candidates=(_fused("LOT-1", 1), _fused("LOT-1", 2)),
            eligible_candidates=(_fused("LOT-1", 1),),
            blocked_lots=(),
            debiased_lots=(_debiased("LOT-1", 1),),
        )
        ok, msg = verify_recall_conservation(dup_req)
        self.assertFalse(ok)
        self.assertEqual(msg, "DUPLICATE_FUSED_LOTS")


if __name__ == "__main__":
    unittest.main()
