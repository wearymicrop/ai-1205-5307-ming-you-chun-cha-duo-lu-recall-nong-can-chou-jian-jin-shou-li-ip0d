"""Structured CLI entrypoint for spring tea recall, pesticide ban sync, and degraded diagnostics."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .aroma_vec_lane import AromaRecallRequest, AromaTeaLot, AromaVecService
from .core.tea_sqlite import TeaStateStore, compute_payload_digest, load_recall_policy
from .cultivar_bm25_lane import BM25RecallRequest, CultivarBM25Service, TeaLotDocument
from .lot_click_debiaser import DebiasClickLog, DebiasRequest, LotClickDebiaserService
from .pesticide_hold_gate import HoldGateRequest, LotSpecSnapshot, PesticideHoldGateService
from .spring_roster import ROSTER_CODE_VERSION, RosterPolicy, SpringRosterService
from .tea_rank_fuser import FusionRequest, TeaRankFuserService
from .tea_recall_receipt import (
    ReceiptBuildRequest,
    TeaRecallReceiptService,
    build_pipeline_cache_key,
)
from .warehouse_ban_sync import BanSyncRequest, WarehouseBanRecord, WarehouseBanSyncService


def _default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_json_file(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _normalize_roster_scenarios(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalize roster scenario documents.

    Accepts the dedicated ``{"scenarios": [...]}`` roster format as well as the
    flat sample format (``ban_records`` + ``queries`` / ``query``) used by the
    other sample data files.
    """

    if isinstance(doc.get("scenarios"), list) and doc["scenarios"]:
        return list(doc["scenarios"])
    bans = doc.get("ban_records", [])
    raw_queries = doc.get("queries")
    if isinstance(raw_queries, list) and raw_queries:
        queries = raw_queries
    elif isinstance(doc.get("query"), dict):
        queries = [doc["query"]]
    else:
        queries = [{"query_id": "Q-ROSTER", "query_text": doc.get("query_text", ""),
                    "aroma_vector": doc.get("aroma_vector")}]
    normalized = []
    for query in queries:
        normalized.append(
            {
                "scenario_id": query.get("query_id", "ROSTER_SCENARIO"),
                "description": doc.get("description", ""),
                "as_of_ts": int(doc.get("as_of_ts", 1775356800)),
                "buyer_standard": str(doc.get("buyer_standard", "eu_export")),
                "roster_policy": doc.get("roster_policy", {}) or {},
                "ban_records": bans,
                "query": query,
            }
        )
    return normalized


class TeaRecallPipeline:
    """Orchestrates the 7-module DAG for spring tea recall and pesticide hold fulfillment."""

    def __init__(
        self,
        db_path: str | Path,
        policy_path: str | Path,
        catalog_path: str | Path,
    ) -> None:
        self.store = TeaStateStore(db_path)
        self.policy = load_recall_policy(policy_path)
        self.policy_digest = compute_payload_digest(self.policy)
        catalog_raw = _load_json_file(catalog_path)
        raw_lots = list(catalog_raw.get("lots", []))

        self.lot_docs = [TeaLotDocument.from_dict(item) for item in raw_lots]
        self.aroma_lots = [AromaTeaLot.from_dict(item) for item in raw_lots]
        self.lot_specs = {item["lot_id"]: LotSpecSnapshot.from_dict(item) for item in raw_lots}

        bm25_cfg = self.policy.get("bm25", {})
        self.bm25_service = CultivarBM25Service(
            self.lot_docs,
            field_weights=bm25_cfg.get("field_weights"),
            k1=float(bm25_cfg.get("k1", 1.5)),
            b=float(bm25_cfg.get("b", 0.75)),
        )
        self.aroma_service = AromaVecService(self.aroma_lots)
        self.ban_sync = WarehouseBanSyncService(self.store)
        self.fuser = TeaRankFuserService()
        self.hold_gate = PesticideHoldGateService(
            self.ban_sync,
            self.policy.get("pesticide_limits_mg_kg", {}),
        )
        self.debiaser = LotClickDebiaserService(self.store)
        self.receipt_service = TeaRecallReceiptService(self.store)
        self.roster_service = SpringRosterService(self.hold_gate)

    def sync_bans(
        self,
        bans: list[dict[str, Any]],
        expected_version: int,
    ) -> dict[str, Any]:
        """Publish a versioned pesticide quarantine ban snapshot."""
        records = tuple(WarehouseBanRecord.from_dict(b) for b in bans)
        resp = self.ban_sync.publish_bans(
            BanSyncRequest(expected_version=expected_version, bans=records)
        )
        return asdict(resp)

    def run_recall(
        self,
        query_text: str,
        as_of_ts: int,
        buyer_standard: str = "domestic_standard",
        query_vector: list[float] | None = None,
        click_logs: list[dict[str, Any]] | None = None,
        relevant_lot_ids: list[str] | None = None,
        roster: dict[str, Any] | bool | None = None,
    ) -> dict[str, Any]:
        """Execute end-to-end multi-lane recall, pesticide hold gate, debiasing, and receipt sync.

        ``roster`` controls the spring-tea capacity-truncation / capped-backfill
        stage: ``None`` follows the ``spring_roster`` policy section (skipped when
        absent or disabled), ``True`` forces it with policy/defaults, ``False``
        skips it, and a mapping supplies per-request policy overrides.
        """
        ver_info = self.ban_sync.current_version()
        ban_version = int(ver_info["active_version"])

        cache_check = self.receipt_service.check_cache_or_dag(
            code_version="0.1.0",
            policy_digest=self.policy_digest,
            ban_version=ban_version,
            query_text=query_text,
            buyer_standard=buyer_standard,
            as_of_ts=as_of_ts,
        )

        bm25_resp = self.bm25_service.search(
            BM25RecallRequest(query_text=query_text, top_k=20)
        )
        aroma_resp = self.aroma_service.search(
            AromaRecallRequest(
                query_text=query_text,
                query_vector=tuple(query_vector) if query_vector is not None else None,
                top_k=20,
                min_cosine=float(self.policy.get("aroma", {}).get("min_cosine", -1.0)),
            )
        )

        fusion_cfg = self.policy.get("fusion", {})
        fusion_resp = self.fuser.fuse(
            FusionRequest(
                bm25_candidates=bm25_resp.candidates,
                aroma_candidates=aroma_resp.candidates,
                ban_version=ban_version,
                mode=str(fusion_cfg.get("mode", "hybrid_calibrated_rrf")),
                rrf_k=int(fusion_cfg.get("rrf_k", 60)),
                bm25_weight=float(fusion_cfg.get("bm25_weight", 0.55)),
                aroma_weight=float(fusion_cfg.get("aroma_weight", 0.45)),
                welford_eps=float(fusion_cfg.get("welford_eps", 1e-8)),
                softmax_temperature=float(fusion_cfg.get("softmax_temperature", 1.0)),
                top_k=int(fusion_cfg.get("top_k", 10)),
            )
        )

        gate_resp = self.hold_gate.filter_candidates(
            HoldGateRequest(
                candidates=fusion_resp.candidates,
                lot_specs=self.lot_specs,
                as_of_ts=as_of_ts,
                buyer_standard=buyer_standard,
            )
        )

        deb_cfg = self.policy.get("debiasing", {})
        logs_tuple = tuple(DebiasClickLog.from_dict(x) for x in (click_logs or []))
        debias_resp = self.debiaser.debias_and_rerank(
            DebiasRequest(
                eligible_candidates=gate_resp.eligible_candidates,
                click_logs=logs_tuple,
                ban_version=ban_version,
                position_eta=float(deb_cfg.get("position_eta", 0.75)),
                propensity_floor=float(deb_cfg.get("propensity_floor", 0.08)),
                clip_max_weight=float(deb_cfg.get("clip_max_weight", 12.0)),
            )
        )

        roster_report = self._maybe_run_roster(
            roster=roster,
            query_text=query_text,
            as_of_ts=as_of_ts,
            buyer_standard=buyer_standard,
            query_vector=query_vector,
        )
        roster_audit = roster_report["roster"] if roster_report is not None else None

        receipt = self.receipt_service.build_and_persist(
            ReceiptBuildRequest(
                query_text=query_text,
                buyer_standard=buyer_standard,
                as_of_ts=as_of_ts,
                ban_version=ban_version,
                policy_digest=self.policy_digest,
                fused_candidates=fusion_resp.candidates,
                eligible_candidates=gate_resp.eligible_candidates,
                blocked_lots=gate_resp.blocked_lots,
                debiased_lots=debias_resp.scored_lots,
                roster_audit=roster_audit,
            )
        )

        ir_metrics = None
        if relevant_lot_ids is not None:
            ir_metrics = asdict(
                self.fuser.evaluate_ranking(
                    [c.lot_id for c in gate_resp.eligible_candidates],
                    relevant_lot_ids,
                    k=10,
                )
            )

        return {
            "ban_version": ban_version,
            "cache_key": cache_check.cache_key,
            "prior_cache_hit": cache_check.cache_hit,
            "bm25_status": bm25_resp.status,
            "aroma_status": aroma_resp.status,
            "aroma_diagnostic": aroma_resp.diagnostic_code,
            "fusion": asdict(fusion_resp),
            "hold_gate": asdict(gate_resp),
            "debiasing": asdict(debias_resp),
            "receipt": asdict(receipt),
            "spring_roster": roster_report,
            "ir_metrics": ir_metrics,
        }

    def _maybe_run_roster(
        self,
        roster: dict[str, Any] | bool | None,
        query_text: str,
        as_of_ts: int,
        buyer_standard: str,
        query_vector: list[float] | None,
    ) -> dict[str, Any] | None:
        """Resolve the ``roster`` call option against the policy section and run it."""

        section = dict(self.policy.get("spring_roster", {}) or {})
        if roster is False:
            return None
        if isinstance(roster, dict):
            overrides = roster
            enabled = True
            merged_policy = {**section, **overrides}
        elif roster is True:
            enabled = True
            merged_policy = dict(section)
        else:
            # Default path: follow the policy section when present (its
            # ``enabled`` flag can opt out); without a section the stage still
            # runs with the built-in RosterPolicy defaults so the capability is
            # available to any catalog/policy combination.
            if section:
                enabled = bool(section.get("enabled", True))
                merged_policy = dict(section)
            else:
                enabled = True
                merged_policy = {}
        if not enabled:
            return None
        return self.run_spring_roster(
            query_text=query_text,
            as_of_ts=as_of_ts,
            buyer_standard=buyer_standard,
            query_vector=query_vector,
            roster_policy=merged_policy,
        )

    def run_spring_roster(
        self,
        query_text: str,
        as_of_ts: int,
        buyer_standard: str = "eu_export",
        query_vector: list[float] | tuple[float, ...] | None = None,
        roster_policy: dict[str, Any] | RosterPolicy | None = None,
        persist_audit: bool = True,
    ) -> dict[str, Any]:
        """Run the capacity-cut -> gate -> capped fit-constrained backfill roster.

        The stage fuses a FULL upstream pool (no fusion top-k truncation), cuts the
        fixed pre-gate capacity window, audits every candidate disposition, and
        persists a dedicated ``SPRING_TEA_ROSTER_AUDIT_V1`` receipt row.
        """

        ban_version = int(self.ban_sync.current_version()["active_version"])

        if isinstance(roster_policy, RosterPolicy):
            policy = roster_policy
        else:
            policy = RosterPolicy.from_dict(self.policy.get("spring_roster", {}), roster_policy or {})

        bm25_resp = self.bm25_service.search(
            BM25RecallRequest(query_text=query_text, top_k=int(policy.pool_top_k))
        )
        aroma_min_cosine = float(self.policy.get("aroma", {}).get("min_cosine", -1.0))
        aroma_resp = self.aroma_service.search(
            AromaRecallRequest(
                query_text=query_text,
                query_vector=tuple(float(x) for x in query_vector) if query_vector is not None else None,
                top_k=int(policy.pool_top_k),
                min_cosine=aroma_min_cosine,
            )
        )

        fusion_cfg = self.policy.get("fusion", {})
        fusion_resp = self.fuser.fuse(
            FusionRequest(
                bm25_candidates=bm25_resp.candidates,
                aroma_candidates=aroma_resp.candidates,
                ban_version=ban_version,
                mode=str(fusion_cfg.get("mode", "hybrid_calibrated_rrf")),
                rrf_k=int(fusion_cfg.get("rrf_k", 60)),
                bm25_weight=float(fusion_cfg.get("bm25_weight", 0.55)),
                aroma_weight=float(fusion_cfg.get("aroma_weight", 0.45)),
                welford_eps=float(fusion_cfg.get("welford_eps", 1e-8)),
                softmax_temperature=float(fusion_cfg.get("softmax_temperature", 1.0)),
                top_k=0,
                # top_k<=0 => return the complete fused ordering for the roster cut
            )
        )

        plan = self.roster_service.run(
            original_candidates=fusion_resp.candidates,
            lot_specs=self.lot_specs,
            as_of_ts=as_of_ts,
            buyer_standard=buyer_standard,
            policy=policy,
        )

        cache_key = build_pipeline_cache_key(
            code_version=ROSTER_CODE_VERSION,
            policy_digest=self.policy_digest,
            ban_version=ban_version,
            query_text=query_text,
            buyer_standard=buyer_standard,
            as_of_ts=as_of_ts,
        )
        prior = self.store.get_receipt_by_cache_key(cache_key) if persist_audit else None

        audit = self.roster_service.build_audit(
            plan,
            query_text=query_text,
            buyer_standard=buyer_standard,
            as_of_ts=as_of_ts,
            ban_version=ban_version,
            policy_digest=self.policy_digest,
            original_candidates=fusion_resp.candidates,
            query_vector=tuple(float(x) for x in query_vector) if query_vector is not None else None,
            extra_context={
                "lane_status": {
                    "bm25": bm25_resp.status,
                    "aroma": aroma_resp.status,
                    "aroma_diagnostic": aroma_resp.diagnostic_code,
                    "fusion": fusion_resp.status,
                }
            },
        )

        receipt_envelope: dict[str, Any] | None = None
        if persist_audit:
            receipt_digest = compute_payload_digest(audit)
            receipt_id = "RCP-ROSTER-" + receipt_digest[:12]
            self.store.save_receipt(
                receipt_id=receipt_id,
                cache_key=cache_key,
                query_text=query_text,
                ban_version=ban_version,
                eligible_count=len(plan.entries),
                blocked_count=len(plan.blocked_destinations),
                receipt_digest=receipt_digest,
                payload=audit,
            )
            receipt_envelope = {
                "receipt_id": receipt_id,
                "cache_key": cache_key,
                "receipt_digest": receipt_digest,
                "persisted": True,
                "eligible_count": len(plan.entries),
                "blocked_count": len(plan.blocked_destinations),
                "partition_ok": plan.partition_ok,
                "partition_reason": plan.partition_reason,
            }

        return {
            "code_version": ROSTER_CODE_VERSION,
            "status": plan.status,
            "ban_version": ban_version,
            "cache_key": cache_key,
            "prior_cache_hit": prior is not None,
            "query_text": query_text,
            "buyer_standard": buyer_standard,
            "as_of_ts": as_of_ts,
            "lane_status": {
                "bm25": bm25_resp.status,
                "aroma": aroma_resp.status,
                "aroma_diagnostic": aroma_resp.diagnostic_code,
                "fusion": fusion_resp.status,
            },
            "roster": audit,
            "spring_roster": audit,
            "roster_lot_ids": list(plan.roster_lot_ids),
            "probabilities": [float(p) for p in plan.probabilities],
            "probability_sum": float(plan.probability_sum),
            "receipt": receipt_envelope,
        }

    # Backwards-friendly method aliases for the roster/backfill vocabulary.
    run_roster = run_spring_roster
    run_backfill_roster = run_spring_roster


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser with demo, degraded, recall, and ban-sync subcommands."""
    root = _default_project_root()
    parser = argparse.ArgumentParser(description="Spring tea cultivar multi-lane recall & ban sync CLI")
    parser.add_argument(
        "--db",
        default=os.environ.get("TEA_RECALL_DB", str(root / "tea_recall_state.db")),
        help="Path to SQLite WAL database",
    )
    parser.add_argument(
        "--policy",
        default=os.environ.get("TEA_RECALL_POLICY", str(root / "configs/recall_policy.json")),
        help="Path to recall_policy.json",
    )
    parser.add_argument(
        "--catalog",
        default=None,
        help="Path to spring tea lot catalog JSON (defaults to sample_data/spring_tea_catalog.json)",
    )

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="Run normal spring tea recall + pesticide ban sync scenario")
    sub.add_parser("degraded", help="Run degraded inputs (zero-norm aroma, empty relevant, overlap bans)")

    roster_p = sub.add_parser(
        "roster",
        aliases=["spring-roster", "backfill-roster"],
        help="Run capacity truncation + capped fit-constrained backfill audit scenarios",
    )
    roster_p.add_argument(
        "--scenario",
        default=str(root / "sample_data/spring_roster_scenario.json"),
        help="Spring roster scenario JSON (bans, query, roster policy)",
    )
    roster_p.add_argument(
        "--roster-catalog",
        default=None,
        help="Catalog for roster scenarios (defaults to --catalog or spring_roster_catalog.json)",
    )
    roster_p.add_argument("--query", default=None, help="Override scenario query text")
    roster_p.add_argument("--standard", default=None, choices=["domestic_standard", "eu_export"])
    roster_p.add_argument("--as-of-ts", type=int, default=None, help="Override scenario timestamp")
    roster_p.add_argument("--capacity", type=int, default=None, help="Override fixed pre-gate capacity K")
    roster_p.add_argument("--backfill-max", type=int, default=None, help="Override backfill cap B")
    roster_p.add_argument("--min-fit-cosine", type=float, default=None, help="Override aroma fit floor")

    recall_p = sub.add_parser("recall", help="Execute recall query against current WAL ban version")
    recall_p.add_argument("--query", required=True, help="Tea cultivar/aroma buyer query")
    recall_p.add_argument("--as-of-ts", type=int, default=1775356800, help="Effective timestamp")
    recall_p.add_argument("--standard", default="domestic_standard", choices=["domestic_standard", "eu_export"])

    ban_p = sub.add_parser("ban-sync", help="Publish ban JSON file with optimistic version check")
    ban_p.add_argument("--bans-file", required=True, help="JSON file containing ban_records list")
    ban_p.add_argument("--expected-version", type=int, required=True, help="Expected WAL ban version")

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI execution entrypoint printing structured JSON."""
    parser = build_parser()
    args = parser.parse_args(argv)
    root = _default_project_root()
    catalog_path = args.catalog or str(root / "sample_data/spring_tea_catalog.json")
    pipeline = TeaRecallPipeline(args.db, args.policy, catalog_path)

    if args.command == "demo":
        ban_data = _load_json_file(root / "sample_data/pesticide_ban_and_clicks.json")
        current_ver = int(pipeline.ban_sync.current_version()["active_version"])
        sync_res = pipeline.sync_bans(ban_data["ban_records"], expected_version=current_ver)
        recall_res = pipeline.run_recall(
            query_text="西湖明前龙井 栗香鲜爽",
            as_of_ts=1775356800,
            buyer_standard="domestic_standard",
            click_logs=ban_data["click_logs"],
            relevant_lot_ids=["TEA-LJ43-20260322-01", "TEA-BLC-20260324-03"],
        )
        print(json.dumps({"ban_sync": sync_res, "recall": recall_res}, ensure_ascii=False, indent=2))
        return 0

    if args.command == "degraded":
        deg_data = _load_json_file(root / "sample_data/degraded_recall_cases.json")
        current_ver = int(pipeline.ban_sync.current_version()["active_version"])
        sync_res = pipeline.sync_bans(deg_data["overlapping_bans"], expected_version=current_ver)
        stale_res = pipeline.sync_bans(deg_data["overlapping_bans"], expected_version=max(0, current_ver))
        query_reports = []
        for q in deg_data["queries"]:
            res = pipeline.run_recall(
                query_text=q["query_text"],
                as_of_ts=int(deg_data["as_of_ts"]),
                buyer_standard=str(deg_data["buyer_standard"]),
                query_vector=q["aroma_vector"],
                relevant_lot_ids=q["relevant_lot_ids"],
            )
            query_reports.append({"query_id": q["query_id"], "result": res})
        print(
            json.dumps(
                {
                    "overlap_sync": sync_res,
                    "stale_version_rejection": stale_res,
                    "degraded_queries": query_reports,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.command in ("roster", "spring-roster", "backfill-roster"):
        scenario_doc = _load_json_file(args.scenario)
        roster_catalog = (
            args.roster_catalog
            or args.catalog
            or str(root / "sample_data/spring_roster_catalog.json")
        )
        roster_pipeline = TeaRecallPipeline(args.db, args.policy, roster_catalog)
        cli_overrides = {
            key: value
            for key, value in (
                ("capacity", args.capacity),
                ("backfill_max", args.backfill_max),
                ("min_fit_cosine", args.min_fit_cosine),
            )
            if value is not None
        }
        query_override = args.query
        standard_override = args.standard
        as_of_override = args.as_of_ts
        scenario_reports = []
        for scenario in _normalize_roster_scenarios(scenario_doc):
            bans = scenario.get("ban_records", [])
            current_ver = int(roster_pipeline.ban_sync.current_version()["active_version"])
            sync_res = (
                roster_pipeline.sync_bans(bans, expected_version=current_ver)
                if bans
                else {"accepted": True, "active_version": current_ver}
            )
            query = scenario.get("query", {})
            roster_overrides = dict(scenario.get("roster_policy", {}) or {})
            roster_overrides.update(cli_overrides)
            report = roster_pipeline.run_spring_roster(
                query_text=query_override or str(query.get("query_text", "")),
                as_of_ts=int(as_of_override or scenario.get("as_of_ts", 1775356800)),
                buyer_standard=str(
                    standard_override or scenario.get("buyer_standard", "eu_export")
                ),
                query_vector=query.get("aroma_vector"),
                roster_policy=roster_overrides,
            )
            scenario_reports.append(
                {
                    "scenario_id": scenario.get("scenario_id"),
                    "description": scenario.get("description"),
                    "ban_sync": sync_res,
                    "roster": report,
                }
            )
        print(
            json.dumps(
                {"scenario_set": scenario_doc.get("scenario_set"), "roster_scenarios": scenario_reports},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.command == "recall":
        res = pipeline.run_recall(
            query_text=args.query,
            as_of_ts=args.as_of_ts,
            buyer_standard=args.standard,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.command == "ban-sync":
        payload = _load_json_file(args.bans_file)
        bans = payload.get("ban_records", payload if isinstance(payload, list) else [])
        res = pipeline.sync_bans(bans, expected_version=args.expected_version)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res.get("accepted") else 1

    return 1


if __name__ == "__main__":
    sys.exit(main())
