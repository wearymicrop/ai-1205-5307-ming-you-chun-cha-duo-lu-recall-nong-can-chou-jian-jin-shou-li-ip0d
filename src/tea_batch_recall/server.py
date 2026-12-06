"""Pure stdlib ThreadingHTTPServer JSON API for spring tea recall and ban sync."""

from __future__ import annotations

import argparse
import json
import os
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .cli import TeaRecallPipeline, _default_project_root, _load_json_file

ROUTE_MANIFEST: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "module": "core", "summary": "Liveness and WAL ban version check"},
    {"method": "GET", "path": "/routes", "module": "core", "summary": "List registered JSON API routes"},
    {"method": "GET", "path": "/api/bans/version", "module": "warehouse_ban_sync", "summary": "Get active WAL ban version"},
    {"method": "POST", "path": "/api/bans/sync", "module": "warehouse_ban_sync", "summary": "Publish pesticide bans with optimistic lock"},
    {"method": "POST", "path": "/api/recall/bm25", "module": "cultivar_bm25_lane", "summary": "Run sparse cultivar BM25 recall"},
    {"method": "POST", "path": "/api/recall/aroma", "module": "aroma_vec_lane", "summary": "Run dense aroma cosine similarity recall"},
    {"method": "POST", "path": "/api/recall/execute", "module": "tea_recall_receipt", "summary": "Run full 7-module recall, gate, debias, and receipt"},
    {"method": "POST", "path": "/api/recall/roster", "module": "spring_roster", "summary": "Capacity truncation, capped fit-constrained backfill, strict-sum probabilities, roster audit"},
    {"method": "GET", "path": "/api/receipts", "module": "tea_recall_receipt", "summary": "List recent persisted recall reconciliation receipts"},
)


class TeaRecallRouter:
    """Testable pure-Python HTTP route dispatcher decoupled from socket binding."""

    def __init__(self, pipeline: TeaRecallPipeline) -> None:
        self.pipeline = pipeline

    def dispatch(self, method: str, raw_path: str, payload: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        """Dispatch an HTTP method + path + JSON body to the corresponding module service."""
        path = urlparse(raw_path).path
        body = payload or {}

        if method == "GET" and path == "/healthz":
            ver = self.pipeline.ban_sync.current_version()
            return HTTPStatus.OK, {
                "status": "ok",
                "service": "tea_batch_recall",
                "ban_version": ver["active_version"],
            }

        if method == "GET" and path == "/routes":
            return HTTPStatus.OK, {"routes": list(ROUTE_MANIFEST)}

        if method == "GET" and path == "/api/bans/version":
            ver, bans = self.pipeline.ban_sync.list_active_bans()
            return HTTPStatus.OK, {
                "active_version": ver,
                "ban_count": len(bans),
                "bans": [b.to_dict() for b in bans],
            }

        if method == "POST" and path == "/api/bans/sync":
            if "bans" not in body or "expected_version" not in body:
                return HTTPStatus.BAD_REQUEST, {"error": "MISSING_BANS_OR_EXPECTED_VERSION"}
            res = self.pipeline.sync_bans(
                bans=list(body["bans"]),
                expected_version=int(body["expected_version"]),
            )
            status = HTTPStatus.OK if res["accepted"] else HTTPStatus.CONFLICT
            return status, res

        if method == "POST" and path == "/api/recall/bm25":
            from dataclasses import asdict
            from .cultivar_bm25_lane import BM25RecallRequest

            q = str(body.get("query_text", ""))
            top_k = int(body.get("top_k", 10))
            res = self.pipeline.bm25_service.search(BM25RecallRequest(query_text=q, top_k=top_k))
            return HTTPStatus.OK, asdict(res)

        if method == "POST" and path == "/api/recall/aroma":
            from dataclasses import asdict
            from .aroma_vec_lane import AromaRecallRequest

            q_vec = body.get("query_vector")
            res = self.pipeline.aroma_service.search(
                AromaRecallRequest(
                    query_text=str(body.get("query_text", "")),
                    query_vector=tuple(q_vec) if q_vec is not None else None,
                    top_k=int(body.get("top_k", 10)),
                )
            )
            return HTTPStatus.OK, asdict(res)

        if method == "POST" and path == "/api/recall/execute":
            query_text = str(body.get("query_text", ""))
            as_of_ts = int(body.get("as_of_ts", 1775356800))
            buyer_standard = str(body.get("buyer_standard", "domestic_standard"))
            q_vec = body.get("query_vector")
            click_logs = body.get("click_logs")
            rel_ids = body.get("relevant_lot_ids")
            roster_option = body.get("roster")
            res = self.pipeline.run_recall(
                query_text=query_text,
                as_of_ts=as_of_ts,
                buyer_standard=buyer_standard,
                query_vector=q_vec,
                click_logs=click_logs,
                relevant_lot_ids=rel_ids,
                roster=roster_option,
            )
            return HTTPStatus.OK, res

        if method == "POST" and path in (
            "/api/recall/roster",
            "/api/recall/spring-roster",
            "/api/roster/backfill",
        ):
            roster_option = body.get("roster_policy", body.get("roster", {}))
            if roster_option is None:
                roster_option = {}
            if not isinstance(roster_option, dict):
                return HTTPStatus.BAD_REQUEST, {"error": "ROSTER_POLICY_MUST_BE_OBJECT"}
            res = self.pipeline.run_spring_roster(
                query_text=str(body.get("query_text", "")),
                as_of_ts=int(body.get("as_of_ts", 1775356800)),
                buyer_standard=str(body.get("buyer_standard", "eu_export")),
                query_vector=body.get("query_vector"),
                roster_policy=roster_option,
            )
            return HTTPStatus.OK, res

        if method == "GET" and path == "/api/receipts":
            receipts = self.pipeline.receipt_service.recent_receipts(limit=20)
            return HTTPStatus.OK, {"receipts": receipts}

        return HTTPStatus.NOT_FOUND, {"error": f"ROUTE_NOT_FOUND:{method} {path}"}


def create_http_server(
    host: str,
    port: int,
    db_path: str | Path,
    policy_path: str | Path,
    catalog_path: str | Path,
    seed_sample_bans: bool = True,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer bound to (host, port)."""
    pipeline = TeaRecallPipeline(db_path=db_path, policy_path=policy_path, catalog_path=catalog_path)
    if seed_sample_bans and int(pipeline.ban_sync.current_version()["active_version"]) == 0:
        sample_ban_file = Path(catalog_path).parent / "pesticide_ban_and_clicks.json"
        if sample_ban_file.is_file():
            data = _load_json_file(sample_ban_file)
            pipeline.sync_bans(data.get("ban_records", []), expected_version=0)

    router = TeaRecallRouter(pipeline)

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: HTTPStatus | int, data: dict[str, Any]) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(int(code))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            code, data = router.dispatch("GET", self.path)
            self._send_json(code, data)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw_body.decode("utf-8"))
                if not isinstance(payload, dict):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "JSON_OBJECT_REQUIRED"})
                    return
            except json.JSONDecodeError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"INVALID_JSON:{exc}"})
                return
            code, data = router.dispatch("POST", self.path, payload)
            self._send_json(code, data)

        def log_message(self, format: str, *args: object) -> None:
            return

    return ThreadingHTTPServer((host, port), Handler)


def main(argv: list[str] | None = None) -> int:
    """Run the ThreadingHTTPServer until interrupted."""
    root = _default_project_root()
    parser = argparse.ArgumentParser(description="Tea Batch Recall HTTP API server")
    parser.add_argument("--host", default=os.environ.get("TEA_RECALL_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("TEA_RECALL_PORT", "8000")))
    parser.add_argument("--db", default=os.environ.get("TEA_RECALL_DB", str(root / "tea_recall_state.db")))
    parser.add_argument("--policy", default=os.environ.get("TEA_RECALL_POLICY", str(root / "configs/recall_policy.json")))
    parser.add_argument("--catalog", default=str(root / "sample_data/spring_tea_catalog.json"))
    args = parser.parse_args(argv)

    server = create_http_server(
        host=args.host,
        port=args.port,
        db_path=args.db,
        policy_path=args.policy,
        catalog_path=args.catalog,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
