"""DAG dependency cycle verifier, composite cache key builder, and reconciliation checks."""

from __future__ import annotations

from typing import Mapping, Sequence

from ..core.tea_sqlite import compute_payload_digest
from .contracts import ReceiptBuildRequest


def detect_stage_cycle(stage_edges: Mapping[str, Sequence[str]]) -> list[str]:
    """Detect any cyclic dependency in the recall pipeline stage graph."""
    state: dict[str, int] = {}
    stack: list[str] = []

    def dfs(node: str) -> list[str]:
        state[node] = 1
        stack.append(node)
        for nxt in sorted(stage_edges.get(node, ())):
            st = state.get(nxt, 0)
            if st == 1:
                idx = stack.index(nxt)
                return stack[idx:] + [nxt]
            if st == 0:
                cyc = dfs(nxt)
                if cyc:
                    return cyc
        stack.pop()
        state[node] = 2
        return []

    for node in sorted(stage_edges):
        if state.get(node, 0) == 0:
            found = dfs(node)
            if found:
                return found
    return []


def build_pipeline_cache_key(
    code_version: str,
    policy_digest: str,
    ban_version: int,
    query_text: str,
    buyer_standard: str,
    as_of_ts: int,
) -> str:
    """Construct cache invalidation key covering code, policy hash, and upstream ban version."""
    material = {
        "code_version": code_version,
        "policy_digest": policy_digest,
        "ban_version": int(ban_version),
        "query_text": query_text.strip().lower(),
        "buyer_standard": buyer_standard,
        "as_of_ts": int(as_of_ts),
    }
    return "KEY-" + compute_payload_digest(material)[:24]


def verify_recall_conservation(request: ReceiptBuildRequest) -> tuple[bool, str]:
    """Verify fused = eligible + blocked with zero overlap and zero dropped lots."""
    fused_ids = [c.lot_id for c in request.fused_candidates]
    elig_ids = [c.lot_id for c in request.eligible_candidates]
    blk_ids = [b.lot_id for b in request.blocked_lots]
    deb_ids = [d.lot_id for d in request.debiased_lots]

    fused_set = set(fused_ids)
    elig_set = set(elig_ids)
    blk_set = set(blk_ids)
    deb_set = set(deb_ids)

    if len(fused_ids) != len(fused_set):
        return False, "DUPLICATE_FUSED_LOTS"
    if elig_set & blk_set:
        return False, f"OVERLAP_ELIGIBLE_BLOCKED:{sorted(elig_set & blk_set)}"
    if (elig_set | blk_set) != fused_set:
        return False, "PARTITION_MISMATCH_WITH_FUSED"
    if deb_set != elig_set:
        return False, "DEBIASED_SET_MISMATCH_ELIGIBLE"
    return True, "CONSERVATION_OK"
