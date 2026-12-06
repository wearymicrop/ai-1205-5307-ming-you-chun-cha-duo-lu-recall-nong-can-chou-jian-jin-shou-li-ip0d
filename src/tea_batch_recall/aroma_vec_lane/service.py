"""Service facade for dense aroma descriptor similarity recall."""

from __future__ import annotations

from .contracts import AromaCandidate, AromaRecallRequest, AromaRecallResponse, AromaTeaLot
from .vector_index import AROMA_DIMENSIONS, AromaVectorIndex, project_query_to_aroma_vector


class AromaVecService:
    """Service orchestrating text-to-aroma projection and dense cosine retrieval."""

    def __init__(self, lots: list[AromaTeaLot]) -> None:
        self._index = AromaVectorIndex(lots, dim=len(AROMA_DIMENSIONS))

    def search(self, request: AromaRecallRequest) -> AromaRecallResponse:
        """Run dense aroma similarity recall with zero-norm fallback diagnostics."""
        if request.query_vector is not None:
            q_vec = tuple(float(x) for x in request.query_vector)
        else:
            q_vec = project_query_to_aroma_vector(request.query_text, dim=len(AROMA_DIMENSIONS))

        ranked, diag = self._index.query(
            q_vec,
            top_k=request.top_k,
            min_cosine=request.min_cosine,
        )
        if diag != "OK":
            return AromaRecallResponse(
                query_vector=q_vec,
                candidates=tuple(),
                status="DEGRADED",
                diagnostic_code=diag,
            )

        candidates = tuple(
            AromaCandidate(
                lot_id=lot_id,
                cosine_similarity=round(cos, 8),
                dominant_notes=notes,
                rank=idx + 1,
            )
            for idx, (lot_id, cos, notes) in enumerate(ranked)
        )
        return AromaRecallResponse(
            query_vector=q_vec,
            candidates=candidates,
            status="OK" if candidates else "NO_DENSE_MATCH",
            diagnostic_code="NONE",
        )
