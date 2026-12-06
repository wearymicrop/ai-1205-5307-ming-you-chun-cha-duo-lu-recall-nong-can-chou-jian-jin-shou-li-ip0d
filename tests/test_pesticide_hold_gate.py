"""Unit tests for pesticide_hold_gate compliance and warehouse ban filtering."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tea_batch_recall.core.tea_sqlite import TeaStateStore
from tea_batch_recall.pesticide_hold_gate import (
    HoldGateRequest,
    LotSpecSnapshot,
    PesticideHoldGateService,
)
from tea_batch_recall.tea_rank_fuser.contracts import FusedCandidate
from tea_batch_recall.warehouse_ban_sync import (
    BanSyncRequest,
    WarehouseBanRecord,
    WarehouseBanSyncService,
)

_LIMITS = {
    "domestic_standard": {"chlorpyrifos": 0.10, "imidacloprid": 0.50},
    "eu_export": {"chlorpyrifos": 0.01, "imidacloprid": 0.05},
}


def _cand(lot_id: str, score: float, rank: int) -> FusedCandidate:
    return FusedCandidate(
        lot_id=lot_id,
        fused_score=score,
        rrf_score=score / 100.0,
        calibrated_prob=0.5,
        bm25_raw=5.0,
        bm25_z=0.5,
        bm25_rank=rank,
        aroma_raw=0.8,
        aroma_z=0.5,
        aroma_rank=rank,
        ban_version=1,
        final_rank=rank,
    )


class TestPesticideHoldGate(unittest.TestCase):
    """Independent tests for pesticide hold gate rules and WAL ban propagation."""

    def test_lot_and_warehouse_bans_block_matching_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sync = WarehouseBanSyncService(TeaStateStore(Path(tmp) / "wal.db"))
            bans = (
                WarehouseBanRecord(
                    "BAN-LOT", "LOT", "LOT-BAD", "XIHU", "WH-1",
                    "CRITICAL_EXCEED", 100, "MRL_CHLOR", 1000, 2000, "LAB-1",
                ),
                WarehouseBanRecord(
                    "BAN-WH", "WAREHOUSE", "WH-2", "ANJI", "WH-2",
                    "SAMPLE_PENDING_HOLD", 60, "WH_SEAL", 1000, 2000, "LAB-2",
                ),
            )
            sync.publish_bans(BanSyncRequest(expected_version=0, bans=bans))
            gate = PesticideHoldGateService(sync, _LIMITS)

            specs = {
                "LOT-OK": LotSpecSnapshot("LOT-OK", "XIHU", "WH-1", 50.0, 4.8, {"chlorpyrifos": 0.005}),
                "LOT-BAD": LotSpecSnapshot("LOT-BAD", "XIHU", "WH-1", 50.0, 4.8, {"chlorpyrifos": 0.005}),
                "LOT-WH": LotSpecSnapshot("LOT-WH", "ANJI", "WH-2", 50.0, 4.8, {"chlorpyrifos": 0.005}),
            }
            resp = gate.filter_candidates(
                HoldGateRequest(
                    candidates=(_cand("LOT-OK", 3.0, 1), _cand("LOT-BAD", 2.9, 2), _cand("LOT-WH", 2.8, 3)),
                    lot_specs=specs,
                    as_of_ts=1500,
                )
            )
            self.assertEqual([c.lot_id for c in resp.eligible_candidates], ["LOT-OK"])
            self.assertEqual({b.lot_id for b in resp.blocked_lots}, {"LOT-BAD", "LOT-WH"})

    def test_half_open_end_boundary_releases_expired_ban(self) -> None:
        """ban effective [1000, 2000) no longer blocks at ts=2000."""
        with tempfile.TemporaryDirectory() as tmp:
            sync = WarehouseBanSyncService(TeaStateStore(Path(tmp) / "wal.db"))
            ban = WarehouseBanRecord(
                "BAN-1", "LOT", "LOT-1", "XIHU", "WH-1",
                "SAMPLE_PENDING_HOLD", 60, "HOLD", 1000, 2000, "LAB-1",
            )
            sync.publish_bans(BanSyncRequest(expected_version=0, bans=(ban,)))
            gate = PesticideHoldGateService(sync, _LIMITS)
            specs = {"LOT-1": LotSpecSnapshot("LOT-1", "XIHU", "WH-1", 50.0, 4.8, {})}

            during = gate.filter_candidates(HoldGateRequest((_cand("LOT-1", 2.0, 1),), specs, as_of_ts=1999))
            after = gate.filter_candidates(HoldGateRequest((_cand("LOT-1", 2.0, 1),), specs, as_of_ts=2000))
            self.assertEqual(len(during.blocked_lots), 1)
            self.assertEqual(len(after.eligible_candidates), 1)

    def test_eu_export_stricter_mrl_blocks_domestic_passing_lot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sync = WarehouseBanSyncService(TeaStateStore(Path(tmp) / "wal.db"))
            gate = PesticideHoldGateService(sync, _LIMITS)
            specs = {"LOT-1": LotSpecSnapshot("LOT-1", "XIHU", "WH-1", 50.0, 4.8, {"chlorpyrifos": 0.05})}

            dom = gate.filter_candidates(HoldGateRequest((_cand("LOT-1", 2.0, 1),), specs, as_of_ts=1500, buyer_standard="domestic_standard"))
            eu = gate.filter_candidates(HoldGateRequest((_cand("LOT-1", 2.0, 1),), specs, as_of_ts=1500, buyer_standard="eu_export"))
            self.assertEqual(len(dom.eligible_candidates), 1)
            self.assertEqual(len(eu.blocked_lots), 1)
            self.assertEqual(eu.status, "ALL_BLOCKED")

    def test_priority_arbitration_order_independent(self) -> None:
        """changing stored ban list order does not change winning_reason_code."""
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            b_low = WarehouseBanRecord("B-LOW", "LOT", "LOT-1", "XIHU", "WH-1", "SAMPLE_PENDING_HOLD", 60, "LOW_HOLD", 1000, 2000, "L1")
            b_high = WarehouseBanRecord("B-HIGH", "LOT", "LOT-1", "XIHU", "WH-1", "CRITICAL_EXCEED", 100, "HIGH_SEAL", 1000, 2000, "L2")

            s1 = WarehouseBanSyncService(TeaStateStore(Path(tmp1) / "w1.db"))
            s2 = WarehouseBanSyncService(TeaStateStore(Path(tmp2) / "w2.db"))
            s1.publish_bans(BanSyncRequest(0, (b_low, b_high)))
            s2.publish_bans(BanSyncRequest(0, (b_high, b_low)))

            specs = {"LOT-1": LotSpecSnapshot("LOT-1", "XIHU", "WH-1", 0.2, 8.0, {"chlorpyrifos": 0.2})}
            r1 = PesticideHoldGateService(s1, _LIMITS).filter_candidates(HoldGateRequest((_cand("LOT-1", 1.0, 1),), specs, 1500))
            r2 = PesticideHoldGateService(s2, _LIMITS).filter_candidates(HoldGateRequest((_cand("LOT-1", 1.0, 1),), specs, 1500))
            self.assertEqual(r1.blocked_lots[0].winning_reason_code, r2.blocked_lots[0].winning_reason_code)
            self.assertEqual(r1.blocked_lots[0].winning_priority, 100)

    def test_missing_lot_spec_and_low_stock_are_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sync = WarehouseBanSyncService(TeaStateStore(Path(tmp) / "wal.db"))
            gate = PesticideHoldGateService(sync, _LIMITS)
            specs = {"LOT-EMPTY": LotSpecSnapshot("LOT-EMPTY", "XIHU", "WH-1", 0.1, 4.8, {})}
            resp = gate.filter_candidates(
                HoldGateRequest((_cand("LOT-MISSING", 2.0, 1), _cand("LOT-EMPTY", 1.0, 2)), specs, as_of_ts=1500, min_stock_kg=1.0)
            )
            reasons = {b.lot_id: b.winning_reason_code for b in resp.blocked_lots}
            self.assertEqual(reasons["LOT-MISSING"], "MISSING_LOT_SPEC")
            self.assertEqual(reasons["LOT-EMPTY"], "INSUFFICIENT_STOCK")

    def test_eligible_candidates_receive_sequential_final_ranks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sync = WarehouseBanSyncService(TeaStateStore(Path(tmp) / "wal.db"))
            gate = PesticideHoldGateService(sync, _LIMITS)
            specs = {
                "LOT-1": LotSpecSnapshot("LOT-1", "X", "W", 50.0, 4.5, {}),
                "LOT-2": LotSpecSnapshot("LOT-2", "X", "W", 0.0, 4.5, {}),
                "LOT-3": LotSpecSnapshot("LOT-3", "X", "W", 50.0, 4.5, {}),
            }
            resp = gate.filter_candidates(
                HoldGateRequest((_cand("LOT-1", 3.0, 1), _cand("LOT-2", 2.5, 2), _cand("LOT-3", 2.0, 3)), specs, 1500)
            )
            self.assertEqual([c.final_rank for c in resp.eligible_candidates], [1, 2])


if __name__ == "__main__":
    unittest.main()
