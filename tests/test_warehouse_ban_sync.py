"""Unit tests for warehouse_ban_sync optimistic locking, interval overlaps, and rule priority."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tea_batch_recall.core.tea_sqlite import TeaStateStore
from tea_batch_recall.warehouse_ban_sync import (
    BanSyncRequest,
    WarehouseBanRecord,
    WarehouseBanSyncService,
)


def _make_ban(
    ban_id: str,
    target_id: str,
    start: int,
    end: int,
    severity: str = "CRITICAL_EXCEED",
    priority: int = 100,
) -> WarehouseBanRecord:
    return WarehouseBanRecord(
        ban_id=ban_id,
        target_type="LOT",
        target_id=target_id,
        origin_zone="ZHEJIANG-XIHU",
        warehouse_id="WH-HZ-01",
        severity=severity,
        priority=priority,
        reason_code=f"CODE_{ban_id}",
        effective_from=start,
        effective_until=end,
        lab_report_id=f"LAB-{ban_id}",
    )


class TestWarehouseBanSync(unittest.TestCase):
    """Independent tests for pesticide ban WAL persistence and rule arbitration."""

    def test_optimistic_lock_rejects_stale_ban_submission(self) -> None:
        """stale expected_version is rejected without overwriting newer WAL ban state."""
        with tempfile.TemporaryDirectory() as tmp:
            store = TeaStateStore(Path(tmp) / "wal.db")
            svc = WarehouseBanSyncService(store)

            ban_v1 = _make_ban("BAN-1", "LOT-01", 1000, 2000)
            r1 = svc.publish_bans(BanSyncRequest(expected_version=0, bans=(ban_v1,)))
            self.assertTrue(r1.accepted)
            self.assertEqual(r1.active_version, 1)

            # Stale submission still claiming expected_version=0 must fail
            ban_stale = _make_ban("BAN-STALE", "LOT-99", 1000, 2000)
            r_stale = svc.publish_bans(BanSyncRequest(expected_version=0, bans=(ban_stale,)))
            self.assertFalse(r_stale.accepted)
            self.assertEqual(r_stale.active_version, 1)
            self.assertTrue(r_stale.status.startswith("STALE_BAN_VERSION"))

            ver, stored = svc.list_active_bans()
            self.assertEqual(ver, 1)
            self.assertEqual([b.ban_id for b in stored], ["BAN-1"])

    def test_half_open_adjacent_vs_overlapping_ban_windows(self) -> None:
        """[1000, 2000) and [2000, 3000) do not overlap; [1000, 2000) and [1500, 2500) do."""
        with tempfile.TemporaryDirectory() as tmp:
            store = TeaStateStore(Path(tmp) / "wal.db")
            svc = WarehouseBanSyncService(store)

            adj_a = _make_ban("BAN-ADJ-A", "LOT-01", 1000, 2000)
            adj_b = _make_ban("BAN-ADJ-B", "LOT-01", 2000, 3000)
            self.assertTrue(adj_a.is_effective_at(1000))
            self.assertFalse(adj_a.is_effective_at(2000))
            self.assertTrue(adj_b.is_effective_at(2000))

            r_adj = svc.publish_bans(BanSyncRequest(expected_version=0, bans=(adj_a, adj_b)))
            self.assertTrue(r_adj.accepted)
            self.assertEqual(r_adj.overlaps, ())
            self.assertEqual(r_adj.status, "COMMITTED")

            ov_a = _make_ban("BAN-OV-A", "LOT-02", 1000, 2000, "SAMPLE_PENDING_HOLD", 60)
            ov_b = _make_ban("BAN-OV-B", "LOT-02", 1500, 2500, "REGIONAL_LOCKDOWN", 80)
            r_ov = svc.publish_bans(BanSyncRequest(expected_version=1, bans=(ov_a, ov_b)))
            self.assertTrue(r_ov.accepted)
            self.assertEqual(len(r_ov.overlaps), 1)
            self.assertEqual(r_ov.overlaps[0].winning_ban_id, "BAN-OV-B")
            self.assertEqual(r_ov.status, "COMMITTED_WITH_OVERLAP_WARNINGS")

    def test_rule_permutation_invariance_in_mrl_evaluation(self) -> None:
        """shuffling rule input order yields identical winning severity and priority."""
        with tempfile.TemporaryDirectory() as tmp:
            svc = WarehouseBanSyncService(TeaStateStore(Path(tmp) / "wal.db"))
            ppm = {"chlorpyrifos": 0.15, "imidacloprid": 0.80}
            rules_a = [
                ("R_MOIST", "moisture_pct", 6.0, "MOISTURE_WARNING", 40),
                ("R_IMID", "imidacloprid", 0.50, "SAMPLE_PENDING_HOLD", 60),
                ("R_CHLOR", "chlorpyrifos", 0.10, "CRITICAL_EXCEED", 100),
            ]
            rules_b = list(reversed(rules_a))
            out_a = svc.evaluate_mrl_rules("LOT-X", ppm, 7.2, rules_a)
            out_b = svc.evaluate_mrl_rules("LOT-X", ppm, 7.2, rules_b)
            self.assertFalse(out_a.passed)
            self.assertEqual(out_a, out_b)
            self.assertEqual(out_a.winning_severity, "CRITICAL_EXCEED")
            self.assertEqual(out_a.triggered_rules[0], "R_CHLOR")

    def test_invalid_inverted_interval_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            svc = WarehouseBanSyncService(TeaStateStore(Path(tmp) / "wal.db"))
            bad_ban = _make_ban("BAN-BAD", "LOT-01", 3000, 2000)
            resp = svc.publish_bans(BanSyncRequest(expected_version=0, bans=(bad_ban,)))
            self.assertFalse(resp.accepted)
            self.assertTrue(resp.status.startswith("INVALID_BAN_INTERVAL"))

    def test_compliant_lot_passes_all_mrl_rules(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            svc = WarehouseBanSyncService(TeaStateStore(Path(tmp) / "wal.db"))
            out = svc.evaluate_mrl_rules(
                "LOT-CLEAN",
                {"chlorpyrifos": 0.004},
                4.9,
                [("R_CHLOR", "chlorpyrifos", 0.10, "CRITICAL_EXCEED", 100)],
            )
            self.assertTrue(out.passed)
            self.assertEqual(out.winning_severity, "CLEAR")

    def test_version_persists_across_store_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "persist.db"
            svc1 = WarehouseBanSyncService(TeaStateStore(db_path))
            svc1.publish_bans(BanSyncRequest(expected_version=0, bans=(_make_ban("B1", "L1", 10, 20),)))
            svc2 = WarehouseBanSyncService(TeaStateStore(db_path))
            ver, bans = svc2.list_active_bans()
            self.assertEqual(ver, 1)
            self.assertEqual(len(bans), 1)


if __name__ == "__main__":
    unittest.main()
