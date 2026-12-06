"""Service facade for warehouse pesticide ban synchronization and WAL versioning."""

from __future__ import annotations

from typing import Mapping, Sequence

from ..core.tea_sqlite import TeaStateStore
from .ban_sync_engine import detect_overlapping_bans, evaluate_pesticide_rules_deterministic
from .contracts import BanSyncRequest, BanSyncResponse, PesticideRuleOutcome, WarehouseBanRecord


class WarehouseBanSyncService:
    """Manages versioned warehouse pesticide quarantine seals in SQLite WAL."""

    def __init__(self, store: TeaStateStore) -> None:
        self._store = store

    def current_version(self) -> dict[str, object]:
        """Return active ban version metadata from SQLite WAL."""
        return self._store.get_ban_version_info()

    def list_active_bans(self) -> tuple[int, list[WarehouseBanRecord]]:
        """Load active ban version and records."""
        version, rows = self._store.load_active_bans()
        return version, [WarehouseBanRecord.from_dict(r) for r in rows]

    def publish_bans(self, request: BanSyncRequest) -> BanSyncResponse:
        """Publish ban snapshot with optimistic locking and overlap diagnostics."""
        for ban in request.bans:
            if ban.effective_until <= ban.effective_from:
                return BanSyncResponse(
                    accepted=False,
                    active_version=self._store.get_ban_version_info()["active_version"],
                    snapshot_digest="",
                    overlaps=tuple(),
                    status=f"INVALID_BAN_INTERVAL:{ban.ban_id}",
                )

        overlaps = tuple(detect_overlapping_bans(request.bans))
        serialized = [
            ban.to_dict()
            for ban in sorted(request.bans, key=lambda b: (-b.priority, b.ban_id))
        ]
        ok, active_ver, detail = self._store.commit_ban_snapshot(
            expected_version=request.expected_version,
            bans=serialized,
            updated_at=request.updated_at,
        )
        if not ok:
            return BanSyncResponse(
                accepted=False,
                active_version=active_ver,
                snapshot_digest="",
                overlaps=overlaps,
                status=detail,
            )
        return BanSyncResponse(
            accepted=True,
            active_version=active_ver,
            snapshot_digest=detail,
            overlaps=overlaps,
            status="COMMITTED_WITH_OVERLAP_WARNINGS" if overlaps else "COMMITTED",
        )

    def evaluate_mrl_rules(
        self,
        lot_id: str,
        pesticide_ppm: Mapping[str, float],
        moisture_pct: float,
        rules: Sequence[tuple[str, str, float, str, int]],
    ) -> PesticideRuleOutcome:
        """Evaluate MRL rules independent of input rule ordering."""
        return evaluate_pesticide_rules_deterministic(
            lot_id=lot_id,
            pesticide_ppm=pesticide_ppm,
            moisture_pct=moisture_pct,
            rules_in_arbitrary_order=rules,
        )
