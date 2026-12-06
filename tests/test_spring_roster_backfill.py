"""Tests for spring-tea capacity truncation, gated capped backfill, strict-sum
roster probabilities, and the cross-checkable roster audit receipt."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from tea_batch_recall.cli import TeaRecallPipeline, main as cli_main
from tea_batch_recall.pesticide_hold_gate.contracts import BlockedLotRecord
from tea_batch_recall.server import TeaRecallRouter
from tea_batch_recall.spring_roster import (
    AUDIT_KIND,
    RosterPolicy,
    SpringRosterService,
    build_roster_audit,
    normalize_roster_probabilities,
    plan_spring_roster,
)
from tea_batch_recall.spring_roster.roster_planner import verify_roster_partition
from tea_batch_recall.tea_rank_fuser.contracts import FusedCandidate

PROJECT_ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = PROJECT_ROOT / "configs" / "recall_policy.json"
ROSTER_CATALOG_PATH = PROJECT_ROOT / "sample_data" / "spring_roster_catalog.json"
ROSTER_SCENARIO_PATH = PROJECT_ROOT / "sample_data" / "spring_roster_scenario.json"
MAIN_CATALOG_PATH = PROJECT_ROOT / "sample_data" / "spring_tea_catalog.json"
BAN_SAMPLE_PATH = PROJECT_ROOT / "sample_data" / "pesticide_ban_and_clicks.json"

MAIN_QUERY_VECTOR = [0.12, 0.95, 0.90, 0.72, 0.18, 0.10, 0.28, 0.12, 0.82, 0.05, 0.06, 0.55]
MAIN_QUERY_TEXT = "明前 西湖 龙井 栗香 豆香 鲜爽"
AS_OF_TS = 1775356800


def _cand(lot_id: str, score: float, rank: int, aroma: float = 0.8) -> FusedCandidate:
    return FusedCandidate(
        lot_id=lot_id,
        fused_score=score,
        rrf_score=score / 100.0,
        calibrated_prob=0.5,
        bm25_raw=5.0,
        bm25_z=0.5,
        bm25_rank=rank,
        aroma_raw=aroma,
        aroma_z=0.5,
        aroma_rank=rank,
        ban_version=1,
        final_rank=rank,
    )


def _blocked(lot_id: str, code: str = "MRL_X_EXCEED", priority: int = 75) -> BlockedLotRecord:
    return BlockedLotRecord(lot_id, code, priority, (code,), 1, 2.0)


class TestRosterProbabilityInvariant(unittest.TestCase):
    """Published roster probabilities must be a strict distribution; empty -> zero."""

    def test_empty_scores_yield_empty_vector_and_zero_sum(self) -> None:
        probs, total = normalize_roster_probabilities([])
        self.assertEqual(probs, ())
        self.assertEqual(total, 0.0)

    def test_single_lot_probability_is_exactly_one(self) -> None:
        probs, total = normalize_roster_probabilities([3.25])
        self.assertEqual(probs, (1.0,))
        self.assertEqual(sum(probs), 1.0)
        self.assertEqual(total, 1.0)

    def test_probabilities_sum_exactly_one_even_for_extreme_scores(self) -> None:
        for scores in (
            [100000.0001, 100000.0002, 100000.0004, 100000.0003],
            [500.0, -500.0, 0.0, 1e6, -1e6],
            [0.0, 0.0, 0.0, 0.0],
        ):
            probs, total = normalize_roster_probabilities(scores, temperature=1.0)
            self.assertEqual(len(probs), len(scores))
            self.assertEqual(sum(probs), 1.0, msg=f"exact sum failed for {scores}")
            self.assertEqual(total, 1.0)
            self.assertTrue(all(p >= 0.0 for p in probs))

    def test_planner_empty_roster_reports_zero_sum(self) -> None:
        candidates = [_cand("L1", 3.0, 1), _cand("L2", 2.9, 2)]
        plan = plan_spring_roster(
            candidates,
            [_blocked("L1"), _blocked("L2")],
            RosterPolicy(capacity=2, target_size=2),
        )
        self.assertEqual(plan.status, "ROSTER_EMPTY_NO_QUALIFIED_LOT")
        self.assertEqual(plan.entries, ())
        self.assertEqual(plan.probabilities, ())
        self.assertEqual(plan.probability_sum, 0.0)
        self.assertTrue(plan.partition_ok, plan.partition_reason)


class TestCapacityCutAndBackfill(unittest.TestCase):
    """Fixed pre-gate truncation depletes front slots; capped backfill restores them."""

    def test_front_blocks_deplete_quota_and_backfill_fills_deficit(self) -> None:
        candidates = [_cand(f"L{i}", 10.0 - i * 0.1, i, aroma=0.9) for i in range(1, 11)]
        blocked = [_blocked("L1"), _blocked("L2")]  # top of the K=4 front window
        policy = RosterPolicy(capacity=4, target_size=4, backfill_max=5, min_fit_cosine=0.4)
        plan = plan_spring_roster(candidates, blocked, policy)

        self.assertEqual(plan.truncation.front_lot_ids, ("L1", "L2", "L3", "L4"))
        self.assertEqual(plan.truncation.truncated_lot_ids, tuple(f"L{i}" for i in range(5, 11)))
        self.assertEqual(plan.truncation.cut_index, 4)
        self.assertEqual(plan.counts["blocked_front"], 2)
        self.assertEqual(plan.counts["published_front"], 2)
        # deficit = 4 - 2 = 2 -> backfill L5, L6 in original rank order.
        self.assertEqual(plan.roster_lot_ids, ("L3", "L4", "L5", "L6"))
        self.assertEqual([e.source for e in plan.entries],
                         ["front_window", "front_window", "backfill", "backfill"])
        self.assertEqual([e.backfill_order for e in plan.entries], [None, None, 1, 2])
        self.assertEqual(sum(e.probability for e in plan.entries), 1.0)
        self.assertEqual(sum(plan.probabilities), 1.0)
        self.assertEqual(plan.vacancy, 0)
        self.assertTrue(plan.partition_ok, plan.partition_reason)
        ok, reason = verify_roster_partition(plan)
        self.assertTrue(ok, reason)

    def test_backfill_cap_limits_selection_and_records_unused_margin(self) -> None:
        # K=4 window is entirely blocked -> deficit 4; cap B=2 only admits two.
        candidates = [_cand(f"L{i}", 10.0 - i * 0.1, i, aroma=0.9) for i in range(1, 10)]
        blocked = [_blocked(f"L{i}") for i in range(1, 5)]
        policy = RosterPolicy(capacity=4, target_size=4, backfill_max=2, min_fit_cosine=0.4)
        plan = plan_spring_roster(candidates, blocked, policy)

        self.assertEqual(plan.roster_lot_ids, ("L5", "L6"))
        self.assertEqual(plan.counts["published_backfill"], 2)
        self.assertEqual(plan.counts["tail_compliant_unused"], 3)  # L7,L8,L9
        self.assertEqual(plan.vacancy, 2)
        self.assertTrue(plan.backfill_cap_binds)
        self.assertIn("BACKFILL_CAP_BOUND", plan.diagnostics)
        # Full pool accounting still reconciles.
        self.assertEqual(
            plan.counts["original"],
            plan.counts["published_total"]
            + plan.counts["blocked_total"]
            + plan.counts["fit_below_floor"]
            + plan.counts["tail_compliant_unused"],
        )
        self.assertTrue(plan.partition_ok, plan.partition_reason)

    def test_fit_floor_excludes_aroma_long_tail_offset_batches(self) -> None:
        candidates = [
            _cand("F1", 9.0, 1, aroma=0.95),
            _cand("F2", 8.9, 2, aroma=0.90),
            _cand("TAIL-DRIFT", 8.0, 3, aroma=0.12),  # lexical rank brings it in, aroma offset
            _cand("TAIL-FIT", 7.9, 4, aroma=0.88),
        ]
        blocked = [_blocked("F2")]
        policy = RosterPolicy(capacity=2, target_size=2, backfill_max=3, min_fit_cosine=0.42)
        plan = plan_spring_roster(candidates, blocked, policy)

        # F1 stays front; F2 intercepted; the drift tail is rejected by the floor;
        # only the fit-passing tail backfills.
        self.assertEqual(plan.roster_lot_ids, ("F1", "TAIL-FIT"))
        drift = {d.lot_id: d for d in plan.dispositions}["TAIL-DRIFT"]
        self.assertEqual(drift.disposition, "FIT_BELOW_FLOOR")
        self.assertEqual(drift.reason_code, "AROMA_FIT_BELOW_BOTTOM_LINE")
        self.assertNotIn("TAIL-DRIFT", plan.roster_lot_ids)
        self.assertTrue(plan.partition_ok, plan.partition_reason)

    def test_strict_fit_line_can_leave_vacancy_with_drift_only_tail(self) -> None:
        candidates = [_cand("F1", 9.0, 1, aroma=0.95), _cand("F2", 8.9, 2, aroma=0.9)]
        candidates += [_cand(f"DRIFT{i}", 8.0 - i * 0.1, 2 + i, aroma=0.2) for i in range(1, 4)]
        blocked = [_blocked("F1"), _blocked("F2")]  # whole window intercepted
        policy = RosterPolicy(capacity=2, target_size=2, backfill_max=5, min_fit_cosine=0.5)
        plan = plan_spring_roster(candidates, blocked, policy)

        self.assertEqual(plan.roster_lot_ids, ())
        self.assertEqual(plan.probability_sum, 0.0)
        self.assertEqual(plan.counts["fit_below_floor"], 3)
        self.assertGreater(plan.counts["fit_rejected_while_demand_open"], 0)
        self.assertIn("FIT_FLOOR_CAUSED_VACANCY", plan.diagnostics)
        self.assertTrue(plan.supply_limited)

    def test_blocked_tail_lot_never_reenters_pool(self) -> None:
        candidates = [
            _cand("F1", 9.0, 1, aroma=0.9),
            _cand("F2", 8.9, 2, aroma=0.9),
            _cand("TAIL-BLOCKED", 8.8, 3, aroma=0.95),  # top tail but intercepted
            _cand("TAIL-OK", 8.7, 4, aroma=0.9),
        ]
        blocked = [_blocked("F2"), _blocked("TAIL-BLOCKED", "MRL_GLYPHOSATE_EXCEED", 75)]
        policy = RosterPolicy(capacity=2, target_size=2, backfill_max=3, min_fit_cosine=0.4)
        plan = plan_spring_roster(candidates, blocked, policy)

        self.assertNotIn("TAIL-BLOCKED", plan.roster_lot_ids)
        self.assertEqual(plan.roster_lot_ids, ("F1", "TAIL-OK"))
        dest = {d.lot_id: d for d in plan.blocked_destinations}["TAIL-BLOCKED"]
        self.assertEqual(dest.destination, "TRUNCATED_UPSTREAM_POOL")
        self.assertEqual(dest.scope, "truncated_tail")
        front_dest = {d.lot_id: d for d in plan.blocked_destinations}["F2"]
        self.assertEqual(front_dest.destination, "FRONT_CAPACITY_WINDOW")
        # The planner's own partition guard explicitly forbids blocked re-entry.
        self.assertTrue(plan.partition_ok, plan.partition_reason)

    def test_policy_from_dict_accepts_aliases_and_overrides(self) -> None:
        policy = RosterPolicy.from_dict(
            {"roster_capacity": 7, "backfill_cap": 2, "min_aroma_cosine": 0.5},
            {"capacity": 9, "min_fit_cosine": 0.6},
        )
        self.assertEqual(policy.capacity, 9)  # override wins over alias key
        self.assertEqual(policy.backfill_max, 2)
        self.assertEqual(policy.min_fit_cosine, 0.6)
        self.assertEqual(policy.target, 9)  # target defaults to capacity


class TestRosterAuditLineage(unittest.TestCase):
    """The audit document must line up original candidates, cut range, destinations."""

    def test_audit_dict_contains_all_lineage_sections(self) -> None:
        candidates = [_cand("L1", 9.0, 1, aroma=0.9), _cand("L2", 8.0, 2, aroma=0.2),
                       _cand("L3", 7.0, 3, aroma=0.8)]
        plan = plan_spring_roster(
            candidates, [_blocked("L1")],
            RosterPolicy(capacity=1, target_size=2, backfill_max=2, min_fit_cosine=0.4),
        )
        audit = build_roster_audit(
            plan, query_text="龙井", buyer_standard="eu_export", as_of_ts=1,
            ban_version=3, policy_digest="pd", original_candidates=candidates,
        )
        self.assertEqual(audit["audit_kind"], AUDIT_KIND)
        self.assertEqual(audit["original_lot_ids"], ["L1", "L2", "L3"])
        self.assertEqual(audit["truncation"]["front_lot_ids"], ("L1",))
        self.assertEqual(audit["truncation"]["truncated_lot_ids"], ("L2", "L3"))
        self.assertEqual(audit["probability_invariant"], "SUM_PROBABILITIES_STRICTLY_ONE")
        self.assertEqual(sum(audit["probabilities"]), 1.0)
        self.assertEqual(audit["reconciliation"]["no_blocked_reentry"], True)
        self.assertTrue(audit["reconciliation"]["partition_ok"])
        # L1 blocked destination is cross-referenceable to the original rank.
        dest = audit["blocked_destinations"][0]
        self.assertEqual(dest["lot_id"], "L1")
        self.assertEqual(dest["original_rank"], 1)


class TestRosterScenarioPipeline(unittest.TestCase):
    """End-to-end behavior against the shipped high-interception scenario data."""

    def _build_pipeline(self, tmp: str) -> TeaRecallPipeline:
        return TeaRecallPipeline(
            Path(tmp) / "roster.db", POLICY_PATH, ROSTER_CATALOG_PATH
        )

    def _load_scenarios(self) -> list[dict]:
        return json.loads(ROSTER_SCENARIO_PATH.read_text(encoding="utf-8"))["scenarios"]

    def test_main_scenario_narrative_and_strict_probabilities(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = self._build_pipeline(tmp)
            scenario = self._load_scenarios()[0]
            sync = pipeline.sync_bans(scenario["ban_records"], expected_version=0)
            self.assertTrue(sync["accepted"])
            self.assertEqual(sync["active_version"], 1)

            report = pipeline.run_spring_roster(
                query_text=scenario["query"]["query_text"],
                as_of_ts=int(scenario["as_of_ts"]),
                buyer_standard=str(scenario["buyer_standard"]),
                query_vector=scenario["query"]["aroma_vector"],
                roster_policy=scenario["roster_policy"],
            )

            self.assertEqual(report["status"], "ROSTER_PUBLISHED")
            self.assertEqual(report["roster_lot_ids"], [
                "TEA-SPR-F5", "TEA-SPR-T2", "TEA-SPR-T1", "TEA-SPR-T4", "TEA-SPR-F6"
            ])
            self.assertEqual(report["probability_sum"], 1.0)
            self.assertEqual(sum(report["probabilities"]), 1.0)
            self.assertEqual(len(report["probabilities"]), 5)

            audit = report["roster"]
            counts = audit["counts"]
            self.assertEqual(counts["original"], 16)
            self.assertEqual(counts["capacity"], 6)
            self.assertEqual(counts["blocked_front"], 4)
            self.assertEqual(counts["blocked_tail"], 3)
            self.assertEqual(counts["blocked_total"], 7)
            self.assertEqual(counts["fit_below_floor"], 2)
            self.assertEqual(counts["published_backfill"], 3)
            self.assertEqual(counts["tail_compliant_unused"], 2)
            self.assertEqual(counts["vacancy"], 1)
            self.assertTrue(audit["backfill_cap_binds"])
            self.assertEqual(audit["loss_view"]["aroma_fit_drift_lot_ids"],
                             ["TEA-SPR-T6", "TEA-SPR-T5"])

            # The four front interceptions carry arbitrated reason chains.
            front_blocked = {
                d["lot_id"]: d for d in audit["blocked_destinations"]
                if d["destination"] == "FRONT_CAPACITY_WINDOW"
            }
            self.assertEqual(set(front_blocked), {
                "TEA-SPR-F1", "TEA-SPR-F2", "TEA-SPR-F3", "TEA-SPR-F4"
            })
            f1 = front_blocked["TEA-SPR-F1"]
            self.assertTrue(f1["winning_reason_code"].startswith("BAN-SPR-F1:"))
            self.assertIn("MRL_CHLORPYRIFOS_EXCEED:0.0200>0.0100", f1["all_reasons"])

            # Cross-check the cut range and the no-reentry invariant.
            self.assertEqual(tuple(audit["truncation"]["front_scope"]), (0, 6))
            self.assertEqual(tuple(audit["truncation"]["tail_scope"]), (6, 16))
            blocked_ids = set(audit["blocked_lot_ids"])
            self.assertFalse(set(report["roster_lot_ids"]) & blocked_ids)
            self.assertTrue(audit["reconciliation"]["partition_ok"])

            # The audit receipt is persisted in WAL and replayable by cache key.
            self.assertIsNotNone(report["receipt"])
            self.assertTrue(report["receipt"]["partition_ok"])
            persisted = pipeline.store.get_receipt_by_cache_key(report["cache_key"])
            self.assertIsNotNone(persisted)
            self.assertEqual(persisted["payload"]["audit_kind"], AUDIT_KIND)

    def test_all_blocked_scenario_zeroes_probability_sum(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = self._build_pipeline(tmp)
            scenarios = self._load_scenarios()
            first = scenarios[0]
            pipeline.sync_bans(first["ban_records"], expected_version=0)
            empty = scenarios[1]
            current = int(pipeline.ban_sync.current_version()["active_version"])
            sync2 = pipeline.sync_bans(empty["ban_records"], expected_version=current)
            self.assertTrue(sync2["accepted"])

            report = pipeline.run_spring_roster(
                query_text=empty["query"]["query_text"],
                as_of_ts=int(empty["as_of_ts"]),
                buyer_standard=str(empty["buyer_standard"]),
                query_vector=empty["query"]["aroma_vector"],
                roster_policy=empty["roster_policy"],
            )
            self.assertEqual(report["status"], "ROSTER_EMPTY_NO_QUALIFIED_LOT")
            self.assertEqual(report["roster_lot_ids"], [])
            self.assertEqual(report["probabilities"], [])
            self.assertEqual(report["probability_sum"], 0.0)
            self.assertEqual(report["roster"]["counts"]["blocked_total"], 16)
            self.assertTrue(
                report["roster"]["reconciliation"]["no_blocked_reentry"]
            )

    def test_run_recall_attaches_roster_audit_and_keeps_legacy_conservation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = TeaRecallPipeline(Path(tmp) / "e2e.db", POLICY_PATH, MAIN_CATALOG_PATH)
            ban_data = json.loads(BAN_SAMPLE_PATH.read_text(encoding="utf-8"))
            pipeline.sync_bans(ban_data["ban_records"], expected_version=0)

            res = pipeline.run_recall(
                query_text="西湖明前龙井 栗香鲜爽",
                as_of_ts=AS_OF_TS,
                buyer_standard="domestic_standard",
                click_logs=ban_data["click_logs"],
            )
            # Legacy seven-module receipt invariants remain intact.
            self.assertTrue(res["receipt"]["conservation_ok"])
            roster_report = res["spring_roster"]
            self.assertIsNotNone(roster_report)
            if roster_report["roster_lot_ids"]:
                self.assertEqual(sum(roster_report["probabilities"]), 1.0)
            else:
                self.assertEqual(roster_report["probability_sum"], 0.0)

            # The standard receipt payload now embeds the roster lineage audit.
            persisted = pipeline.store.get_receipt_by_cache_key(res["cache_key"])
            self.assertIsNotNone(persisted)
            roster_audit = persisted["payload"].get("roster_audit")
            self.assertIsNotNone(roster_audit)
            self.assertIn("original_candidates", roster_audit)
            self.assertIn("truncation", roster_audit)
            self.assertIn("blocked_destinations", roster_audit)

            # roster=False disables the additive stage; a mapping overrides policy.
            skipped = pipeline.run_recall(
                query_text="西湖明前龙井", as_of_ts=AS_OF_TS, roster=False
            )
            self.assertIsNone(skipped["spring_roster"])

            overridden = pipeline.run_recall(
                query_text="西湖明前龙井", as_of_ts=AS_OF_TS,
                roster={"capacity": 2, "backfill_max": 1, "min_fit_cosine": 0.0},
            )
            self.assertEqual(overridden["spring_roster"]["roster"]["policy"]["capacity"], 2)

    def test_roster_enabled_by_default_even_without_policy_section(self) -> None:
        """A minimal policy without ``spring_roster`` still gets the roster stage
        with built-in defaults when run_recall is called with roster=None."""
        import json as _json

        with tempfile.TemporaryDirectory() as tmp:
            minimal_policy = Path(tmp) / "minimal_policy.json"
            minimal_policy.write_text(
                _json.dumps({
                    "policy_version": "test-min",
                    "bm25": {"k1": 1.5, "b": 0.75,
                             "field_weights": {"cultivar": 2.4, "origin_zone": 1.8,
                                               "harvest_grade": 1.4, "tasting_notes": 1.0}},
                    "aroma": {"dimensions": [], "min_cosine": 0.15},
                    "fusion": {"mode": "hybrid_calibrated_rrf", "rrf_k": 60,
                               "bm25_weight": 0.55, "aroma_weight": 0.45,
                               "welford_eps": 1e-8, "softmax_temperature": 1.0, "top_k": 10},
                    "pesticide_limits_mg_kg": {
                        "domestic_standard": {"chlorpyrifos": 0.10, "acetamiprid": 10.0,
                                              "imidacloprid": 0.50, "glyphosate": 1.0,
                                              "bifenthrin": 5.0},
                        "eu_export": {"chlorpyrifos": 0.01, "acetamiprid": 0.05,
                                     "imidacloprid": 0.05, "glyphosate": 0.10,
                                     "bifenthrin": 0.05},
                    },
                    "debiasing": {"position_eta": 0.75, "propensity_floor": 0.08,
                                  "clip_max_weight": 12.0},
                }),
                encoding="utf-8",
            )
            pipeline = TeaRecallPipeline(
                Path(tmp) / "min.db", minimal_policy, MAIN_CATALOG_PATH
            )
            ban_data = json.loads(BAN_SAMPLE_PATH.read_text(encoding="utf-8"))
            pipeline.sync_bans(ban_data["ban_records"], expected_version=0)
            res = pipeline.run_recall(
                query_text="西湖明前龙井 栗香鲜爽",
                as_of_ts=AS_OF_TS,
                buyer_standard="domestic_standard",
            )
            roster_report = res["spring_roster"]
            self.assertIsNotNone(roster_report)
            # Built-in default capacity=8 covers the 8-lot catalog in one window.
            self.assertEqual(roster_report["roster"]["policy"]["capacity"], 8)
            self.assertTrue(res["receipt"]["conservation_ok"])
            if roster_report["roster_lot_ids"]:
                self.assertEqual(sum(roster_report["probabilities"]), 1.0)

    def test_cli_roster_subcommand_runs_both_scenarios(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main([
                    "--db", str(Path(tmp) / "cli_roster.db"),
                    "--policy", str(POLICY_PATH),
                    "roster",
                    "--scenario", str(ROSTER_SCENARIO_PATH),
                    "--roster-catalog", str(ROSTER_CATALOG_PATH),
                ])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(len(payload["roster_scenarios"]), 2)
            for item in payload["roster_scenarios"]:
                roster = item["roster"]
                if roster["roster_lot_ids"]:
                    self.assertEqual(sum(roster["probabilities"]), 1.0)
                else:
                    self.assertEqual(roster["probability_sum"], 0.0)
                self.assertTrue(roster["receipt"]["partition_ok"])

    def test_http_roster_route_dispatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = TeaRecallPipeline(Path(tmp) / "http_roster.db", POLICY_PATH, ROSTER_CATALOG_PATH)
            scenario = self._load_scenarios()[0]
            pipeline.sync_bans(scenario["ban_records"], expected_version=0)
            router = TeaRecallRouter(pipeline)
            code, body = router.dispatch(
                "POST",
                "/api/recall/roster",
                {
                    "query_text": scenario["query"]["query_text"],
                    "query_vector": scenario["query"]["aroma_vector"],
                    "as_of_ts": scenario["as_of_ts"],
                    "buyer_standard": "eu_export",
                    "roster_policy": scenario["roster_policy"],
                },
            )
            self.assertEqual(code, 200)
            self.assertEqual(body["status"], "ROSTER_PUBLISHED")
            self.assertEqual(sum(body["probabilities"]), 1.0)
            self.assertIn("truncation", body["roster"])

            code_alias, body_alias = router.dispatch(
                "POST", "/api/recall/spring-roster", {"query_text": "龙井", "roster_policy": {"capacity": 3}}
            )
            self.assertEqual(code_alias, 200)
            self.assertIn("roster", body_alias)


class TestCompatibilityAliasPackages(unittest.TestCase):
    """Alternative feature package names expose the same canonical implementation."""

    def test_alias_packages_reexport_canonical_api(self) -> None:
        import tea_batch_recall.roster_backfill as rb
        import tea_batch_recall.spring_tea_backfill as stb
        import tea_batch_recall.spring_tea_roster as str_

        self.assertIs(rb.plan_spring_roster, plan_spring_roster)
        self.assertIs(str_.RosterPolicy, RosterPolicy)
        self.assertIs(stb.SpringRosterService, SpringRosterService)

        # Dotted submodule imports through the alias must resolve to canonical modules.
        from tea_batch_recall.spring_tea_roster.contracts import RosterPolicy as AliasPolicy
        from tea_batch_recall.roster_backfill.roster_planner import plan_roster as alias_plan

        self.assertIs(AliasPolicy, RosterPolicy)
        self.assertIs(alias_plan, plan_spring_roster)


if __name__ == "__main__":
    unittest.main()
