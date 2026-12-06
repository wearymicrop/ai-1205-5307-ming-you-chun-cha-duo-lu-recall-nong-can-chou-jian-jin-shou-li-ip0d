"""Data contracts for pesticide residue inspection rules and warehouse ban versioning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class WarehouseBanRecord:
    """Single pesticide quarantine seal over a tea lot, warehouse, or origin zone."""

    ban_id: str
    target_type: str
    target_id: str
    origin_zone: str
    warehouse_id: str
    severity: str
    priority: int
    reason_code: str
    effective_from: int
    effective_until: int
    lab_report_id: str

    def is_effective_at(self, ts: int) -> bool:
        """Half-open interval [effective_from, effective_until) membership check."""
        return self.effective_from <= ts < self.effective_until

    def to_dict(self) -> dict[str, Any]:
        """Serialize record for SQLite persistence and JSON responses."""
        return {
            "ban_id": self.ban_id,
            "target_type": self.target_type,
            "target_id": self.target_id,
            "origin_zone": self.origin_zone,
            "warehouse_id": self.warehouse_id,
            "severity": self.severity,
            "priority": self.priority,
            "reason_code": self.reason_code,
            "effective_from": self.effective_from,
            "effective_until": self.effective_until,
            "lab_report_id": self.lab_report_id,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "WarehouseBanRecord":
        """Deserialize ban record from JSON or SQLite row."""
        return cls(
            ban_id=str(raw["ban_id"]),
            target_type=str(raw["target_type"]),
            target_id=str(raw["target_id"]),
            origin_zone=str(raw["origin_zone"]),
            warehouse_id=str(raw["warehouse_id"]),
            severity=str(raw["severity"]),
            priority=int(raw["priority"]),
            reason_code=str(raw["reason_code"]),
            effective_from=int(raw["effective_from"]),
            effective_until=int(raw["effective_until"]),
            lab_report_id=str(raw["lab_report_id"]),
        )


@dataclass(frozen=True)
class BanConflictMarker:
    """Diagnostic marker emitted when two ban intervals overlap on the same target."""

    target_type: str
    target_id: str
    ban_id_a: str
    ban_id_b: str
    overlap_start: int
    overlap_end: int
    winning_ban_id: str


@dataclass(frozen=True)
class PesticideRuleOutcome:
    """Deterministic multi-rule MRL compliance evaluation outcome."""

    lot_id: str
    winning_severity: str
    winning_priority: int
    triggered_rules: tuple[str, ...]
    conflict_notes: tuple[str, ...]
    passed: bool


@dataclass(frozen=True)
class BanSyncRequest:
    """Optimistic-locked ban snapshot publish request."""

    expected_version: int
    bans: tuple[WarehouseBanRecord, ...]
    updated_at: int | None = None


@dataclass(frozen=True)
class BanSyncResponse:
    """Result of publishing warehouse quarantine bans to SQLite WAL."""

    accepted: bool
    active_version: int
    snapshot_digest: str
    overlaps: tuple[BanConflictMarker, ...]
    status: str
