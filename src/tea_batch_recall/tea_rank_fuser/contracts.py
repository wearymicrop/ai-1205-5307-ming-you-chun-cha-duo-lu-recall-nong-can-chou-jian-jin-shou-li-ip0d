"""Data contracts for calibrated multi-lane tea recall fusion and IR evaluation."""

from __future__ import annotations

from dataclasses import dataclass

from ..aroma_vec_lane.contracts import AromaCandidate
from ..cultivar_bm25_lane.contracts import BM25Candidate


@dataclass(frozen=True)
class FusionRequest:
    """Input candidates and calibration settings for multi-lane rank fusion."""

    bm25_candidates: tuple[BM25Candidate, ...]
    aroma_candidates: tuple[AromaCandidate, ...]
    ban_version: int = 0
    mode: str = "hybrid_calibrated_rrf"
    rrf_k: int = 60
    bm25_weight: float = 0.55
    aroma_weight: float = 0.45
    welford_eps: float = 1e-8
    softmax_temperature: float = 1.0
    top_k: int = 10


@dataclass(frozen=True)
class FusedCandidate:
    """Fused candidate lot carrying calibrated lane contributions and rank metadata."""

    lot_id: str
    fused_score: float
    rrf_score: float
    calibrated_prob: float
    bm25_raw: float
    bm25_z: float
    bm25_rank: int | None
    aroma_raw: float
    aroma_z: float
    aroma_rank: int | None
    ban_version: int
    final_rank: int


@dataclass(frozen=True)
class LaneIrMetrics:
    """Guarded offline IR evaluation metrics (NDCG@k, MRR) with empty-relevant protection."""

    ndcg_at_k: float
    mrr: float
    relevant_count: int
    hit_count: int
    empty_query_count: int
    status: str


@dataclass(frozen=True)
class FusionResponse:
    """Multi-lane rank fusion output envelope."""

    mode: str
    ban_version: int
    candidates: tuple[FusedCandidate, ...]
    status: str
