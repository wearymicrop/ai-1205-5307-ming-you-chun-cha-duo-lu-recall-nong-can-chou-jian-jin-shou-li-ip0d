"""SQLite WAL state persistence for pesticide ban versions, debiasing stats, and recall receipts."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


class PolicyLoadError(RuntimeError):
    """Raised when recall policy configuration cannot be loaded or validated."""


def compute_payload_digest(payload: Any) -> str:
    """Compute a deterministic SHA-256 hex digest of a JSON-serializable object."""
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_recall_policy(policy_path: str | Path) -> dict[str, Any]:
    """Load and minimally validate the recall policy JSON document."""
    path = Path(policy_path)
    if not path.is_file():
        raise PolicyLoadError(f"Policy file missing: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PolicyLoadError(f"Invalid policy JSON at {path}: {exc}") from exc
    if not isinstance(data, dict) or "fusion" not in data or "pesticide_limits_mg_kg" not in data:
        raise PolicyLoadError(f"Policy missing required sections: {path}")
    return data


class TeaStateStore:
    """Thread-safe SQLite WAL store managing ban versions, debiasing snapshots, and receipts."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA foreign_keys=ON")
            yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS ban_version_head (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    active_version INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL,
                    snapshot_digest TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS warehouse_bans (
                    ban_id TEXT PRIMARY KEY,
                    target_type TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    origin_zone TEXT NOT NULL,
                    warehouse_id TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    priority INTEGER NOT NULL,
                    reason_code TEXT NOT NULL,
                    effective_from INTEGER NOT NULL,
                    effective_until INTEGER NOT NULL,
                    lab_report_id TEXT NOT NULL,
                    ban_version INTEGER NOT NULL,
                    active INTEGER NOT NULL DEFAULT 1
                );

                CREATE TABLE IF NOT EXISTS debias_snapshots (
                    snapshot_id TEXT PRIMARY KEY,
                    ban_version INTEGER NOT NULL,
                    created_at INTEGER NOT NULL,
                    propensity_eta REAL NOT NULL,
                    propensity_floor REAL NOT NULL,
                    metrics_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS recall_receipts (
                    receipt_id TEXT PRIMARY KEY,
                    cache_key TEXT NOT NULL,
                    query_text TEXT NOT NULL,
                    ban_version INTEGER NOT NULL,
                    eligible_count INTEGER NOT NULL,
                    blocked_count INTEGER NOT NULL,
                    receipt_digest TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at INTEGER NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_receipts_cache_key
                    ON recall_receipts (cache_key);
                """
            )
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    "INSERT OR IGNORE INTO ban_version_head (id, active_version, updated_at, snapshot_digest) "
                    "VALUES (1, 0, ?, ?)",
                    (int(time.time()), compute_payload_digest([])),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def get_ban_version_info(self) -> dict[str, Any]:
        """Return current active ban version metadata."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT active_version, updated_at, snapshot_digest FROM ban_version_head WHERE id = 1"
            ).fetchone()
            if row is None:
                return {"active_version": 0, "updated_at": 0, "snapshot_digest": ""}
            return {
                "active_version": int(row["active_version"]),
                "updated_at": int(row["updated_at"]),
                "snapshot_digest": str(row["snapshot_digest"]),
            }

    def commit_ban_snapshot(
        self,
        expected_version: int,
        bans: list[dict[str, Any]],
        updated_at: int | None = None,
    ) -> tuple[bool, int, str]:
        """Atomically replace active ban set using optimistic version check."""
        ts = int(time.time()) if updated_at is None else int(updated_at)
        digest = compute_payload_digest(bans)
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                head = conn.execute(
                    "SELECT active_version FROM ban_version_head WHERE id = 1"
                ).fetchone()
                current_version = int(head["active_version"]) if head else 0
                if expected_version != current_version:
                    conn.execute("ROLLBACK")
                    return False, current_version, f"STALE_BAN_VERSION:expected={expected_version},actual={current_version}"
                new_version = current_version + 1
                conn.execute("DELETE FROM warehouse_bans")
                for ban in bans:
                    conn.execute(
                        """
                        INSERT INTO warehouse_bans (
                            ban_id, target_type, target_id, origin_zone, warehouse_id,
                            severity, priority, reason_code, effective_from, effective_until,
                            lab_report_id, ban_version, active
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                        """,
                        (
                            str(ban["ban_id"]),
                            str(ban["target_type"]),
                            str(ban["target_id"]),
                            str(ban["origin_zone"]),
                            str(ban["warehouse_id"]),
                            str(ban["severity"]),
                            int(ban["priority"]),
                            str(ban["reason_code"]),
                            int(ban["effective_from"]),
                            int(ban["effective_until"]),
                            str(ban["lab_report_id"]),
                            new_version,
                        ),
                    )
                conn.execute(
                    "UPDATE ban_version_head SET active_version = ?, updated_at = ?, snapshot_digest = ? WHERE id = 1",
                    (new_version, ts, digest),
                )
                conn.execute("COMMIT")
                return True, new_version, digest
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def load_active_bans(self) -> tuple[int, list[dict[str, Any]]]:
        """Read current active ban version and all stored ban entries."""
        with self._connect() as conn:
            head = conn.execute(
                "SELECT active_version FROM ban_version_head WHERE id = 1"
            ).fetchone()
            version = int(head["active_version"]) if head else 0
            rows = conn.execute(
                "SELECT * FROM warehouse_bans WHERE active = 1 ORDER BY priority DESC, ban_id ASC"
            ).fetchall()
            return version, [dict(r) for r in rows]

    def save_debias_snapshot(
        self,
        snapshot_id: str,
        ban_version: int,
        propensity_eta: float,
        propensity_floor: float,
        metrics: dict[str, Any],
    ) -> None:
        """Persist click debiasing calibration record linked to ban_version."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO debias_snapshots (
                        snapshot_id, ban_version, created_at, propensity_eta, propensity_floor, metrics_json
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        snapshot_id,
                        int(ban_version),
                        int(time.time()),
                        float(propensity_eta),
                        float(propensity_floor),
                        json.dumps(metrics, ensure_ascii=False, sort_keys=True),
                    ),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def get_latest_debias_snapshot(self) -> dict[str, Any] | None:
        """Return latest debiasing snapshot if present."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM debias_snapshots ORDER BY created_at DESC, rowid DESC LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            out = dict(row)
            out["metrics"] = json.loads(out.pop("metrics_json"))
            return out

    def save_receipt(
        self,
        receipt_id: str,
        cache_key: str,
        query_text: str,
        ban_version: int,
        eligible_count: int,
        blocked_count: int,
        receipt_digest: str,
        payload: dict[str, Any],
    ) -> None:
        """Persist an end-to-end recall reconciliation receipt."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO recall_receipts (
                        receipt_id, cache_key, query_text, ban_version,
                        eligible_count, blocked_count, receipt_digest, payload_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        receipt_id,
                        cache_key,
                        query_text,
                        int(ban_version),
                        int(eligible_count),
                        int(blocked_count),
                        receipt_digest,
                        json.dumps(payload, ensure_ascii=False, sort_keys=True),
                        int(time.time()),
                    ),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def get_receipt_by_cache_key(self, cache_key: str) -> dict[str, Any] | None:
        """Lookup a cached recall receipt by composite cache invalidation key."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM recall_receipts WHERE cache_key = ? ORDER BY created_at DESC LIMIT 1",
                (cache_key,),
            ).fetchone()
            if row is None:
                return None
            out = dict(row)
            out["payload"] = json.loads(out.pop("payload_json"))
            return out

    def list_receipts(self, limit: int = 20) -> list[dict[str, Any]]:
        """List recent recall reconciliation receipts."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT receipt_id, cache_key, query_text, ban_version, eligible_count, blocked_count, receipt_digest, created_at "
                "FROM recall_receipts ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
            return [dict(r) for r in rows]
