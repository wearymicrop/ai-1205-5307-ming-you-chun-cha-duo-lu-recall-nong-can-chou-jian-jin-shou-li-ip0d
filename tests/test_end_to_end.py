"""End-to-end tests covering sample_data, CLI subcommands, WAL propagation, and ThreadingHTTPServer."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from tea_batch_recall.cli import TeaRecallPipeline, main as cli_main
from tea_batch_recall.server import TeaRecallRouter, create_http_server

PROJECT_ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = PROJECT_ROOT / "configs/recall_policy.json"
CATALOG_PATH = PROJECT_ROOT / "sample_data/spring_tea_catalog.json"
BAN_PATH = PROJECT_ROOT / "sample_data/pesticide_ban_and_clicks.json"
DEGRADED_PATH = PROJECT_ROOT / "sample_data/degraded_recall_cases.json"


class TestEndToEndTeaBatchRecall(unittest.TestCase):
    """End-to-end integration tests across all 7 modules, CLI, and HTTP server."""

    def test_full_pipeline_propagates_ban_version_and_blocks_exceed_lots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "e2e.db"
            pipeline = TeaRecallPipeline(db, POLICY_PATH, CATALOG_PATH)
            ban_payload = json.loads(BAN_PATH.read_text(encoding="utf-8"))
            sync_res = pipeline.sync_bans(ban_payload["ban_records"], expected_version=0)
            self.assertTrue(sync_res["accepted"])
            self.assertEqual(sync_res["active_version"], 1)

            res = pipeline.run_recall(
                query_text="西湖明前 栗香 鲜爽",
                as_of_ts=1775356800,
                buyer_standard="domestic_standard",
                click_logs=ban_payload["click_logs"],
                relevant_lot_ids=["TEA-LJ43-20260322-01", "TEA-MDGL-20260320-08"],
            )
            self.assertEqual(res["ban_version"], 1)
            self.assertTrue(res["receipt"]["conservation_ok"])
            blocked_ids = set(res["receipt"]["blocked_lot_ids"])
            self.assertIn("TEA-QT-20260325-02", blocked_ids)
            self.assertIn("TEA-HSMF-20260403-06", blocked_ids)
            self.assertNotIn("TEA-QT-20260325-02", res["receipt"]["eligible_lot_ids"])

    def test_degraded_sample_data_runs_without_crash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "deg.db"
            pipeline = TeaRecallPipeline(db, POLICY_PATH, CATALOG_PATH)
            deg_data = json.loads(DEGRADED_PATH.read_text(encoding="utf-8"))
            sync_res = pipeline.sync_bans(deg_data["overlapping_bans"], expected_version=0)
            self.assertTrue(sync_res["accepted"])
            self.assertEqual(len(sync_res["overlaps"]), 1)

            q0 = deg_data["queries"][0]
            r0 = pipeline.run_recall(
                query_text=q0["query_text"],
                as_of_ts=int(deg_data["as_of_ts"]),
                buyer_standard=str(deg_data["buyer_standard"]),
                query_vector=q0["aroma_vector"],
                relevant_lot_ids=q0["relevant_lot_ids"],
            )
            self.assertEqual(r0["aroma_diagnostic"], "ZERO_NORM_VECTOR")
            self.assertIn("TEA-LJ43-20260322-01", r0["receipt"]["blocked_lot_ids"])

            q1 = deg_data["queries"][1]
            r1 = pipeline.run_recall(
                query_text=q1["query_text"],
                as_of_ts=int(deg_data["as_of_ts"]),
                buyer_standard=str(deg_data["buyer_standard"]),
                query_vector=q1["aroma_vector"],
                relevant_lot_ids=q1["relevant_lot_ids"],
            )
            self.assertEqual(r1["ir_metrics"]["status"], "EMPTY_RELEVANT_SET")

    def test_cli_demo_and_degraded_subcommands_exit_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_demo = Path(tmp) / "cli_demo.db"
            db_deg = Path(tmp) / "cli_deg.db"
            buf_demo = io.StringIO()
            with contextlib.redirect_stdout(buf_demo):
                rc_demo = cli_main(["--db", str(db_demo), "--policy", str(POLICY_PATH), "--catalog", str(CATALOG_PATH), "demo"])
            self.assertEqual(rc_demo, 0)
            demo_json = json.loads(buf_demo.getvalue())
            self.assertTrue(demo_json["ban_sync"]["accepted"])

            buf_deg = io.StringIO()
            with contextlib.redirect_stdout(buf_deg):
                rc_deg = cli_main(["--db", str(db_deg), "--policy", str(POLICY_PATH), "--catalog", str(CATALOG_PATH), "degraded"])
            self.assertEqual(rc_deg, 0)
            deg_json = json.loads(buf_deg.getvalue())
            self.assertFalse(deg_json["stale_version_rejection"]["accepted"])

    def test_cli_recall_and_ban_sync_subcommands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "cli_cmd.db"
            with contextlib.redirect_stdout(io.StringIO()):
                rc_sync = cli_main([
                    "--db", str(db), "--policy", str(POLICY_PATH), "--catalog", str(CATALOG_PATH),
                    "ban-sync", "--bans-file", str(BAN_PATH), "--expected-version", "0",
                ])
                self.assertEqual(rc_sync, 0)
                rc_stale = cli_main([
                    "--db", str(db), "--policy", str(POLICY_PATH), "--catalog", str(CATALOG_PATH),
                    "ban-sync", "--bans-file", str(BAN_PATH), "--expected-version", "0",
                ])
                self.assertEqual(rc_stale, 1)
                buf_rec = io.StringIO()
                with contextlib.redirect_stdout(buf_rec):
                    rc_recall = cli_main([
                        "--db", str(db), "--policy", str(POLICY_PATH), "--catalog", str(CATALOG_PATH),
                        "recall", "--query", "太平猴魁 兰花", "--standard", "eu_export",
                    ])
                self.assertEqual(rc_recall, 0)
                rec_json = json.loads(buf_rec.getvalue())
                self.assertTrue(rec_json["receipt"]["conservation_ok"])

    def test_router_dispatch_handles_all_module_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = TeaRecallPipeline(Path(tmp) / "router.db", POLICY_PATH, CATALOG_PATH)
            router = TeaRecallRouter(pipeline)

            code_h, health = router.dispatch("GET", "/healthz")
            self.assertEqual(code_h, 200)
            self.assertEqual(health["status"], "ok")

            code_r, routes = router.dispatch("GET", "/routes")
            self.assertEqual(code_r, 200)
            self.assertGreaterEqual(len(routes["routes"]), 6)

            code_e, exec_res = router.dispatch(
                "POST",
                "/api/recall/execute",
                {"query_text": "安吉白茶 鲜爽", "as_of_ts": 1775356800},
            )
            self.assertEqual(code_e, 200)
            self.assertTrue(exec_res["receipt"]["conservation_ok"])

            code_404, _ = router.dispatch("GET", "/nonexistent")
            self.assertEqual(code_404, 404)

    def test_live_threading_http_server_ephemeral_port(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            server = create_http_server(
                host="127.0.0.1",
                port=0,
                db_path=Path(tmp) / "http.db",
                policy_path=POLICY_PATH,
                catalog_path=CATALOG_PATH,
            )
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    data = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(data["ban_version"], 1)

                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/recall/execute",
                    data=json.dumps({"query_text": "明前 龙井 栗香"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp2:
                    self.assertEqual(resp2.status, 200)
                    body = json.loads(resp2.read().decode("utf-8"))
                    self.assertTrue(body["receipt"]["conservation_ok"])
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=3)


if __name__ == "__main__":
    unittest.main()
