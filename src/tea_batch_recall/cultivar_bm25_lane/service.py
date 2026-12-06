"""Service facade for cultivar sparse BM25 recall."""

from __future__ import annotations

from typing import Mapping

from .bm25_scorer import CultivarBM25Index, tokenize_tea_text
from .contracts import BM25Candidate, BM25RecallRequest, BM25RecallResponse, TeaLotDocument


class CultivarBM25Service:
    """Stateless/indexed service executing spring tea cultivar sparse retrieval."""

    def __init__(
        self,
        lots: list[TeaLotDocument],
        field_weights: Mapping[str, float] | None = None,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self._index = CultivarBM25Index(lots, field_weights=field_weights, k1=k1, b=b)

    def search(self, request: BM25RecallRequest) -> BM25RecallResponse:
        """Execute BM25 search with deterministic tie-breaking on lot_id."""
        if not self._index.documents:
            return BM25RecallResponse(
                query_tokens=tuple(),
                corpus_size=0,
                candidates=tuple(),
                status="EMPTY_CORPUS",
            )
        q_tokens = tokenize_tea_text(request.query_text)
        if not q_tokens:
            return BM25RecallResponse(
                query_tokens=tuple(),
                corpus_size=len(self._index.documents),
                candidates=tuple(),
                status="EMPTY_QUERY",
            )

        scored: list[tuple[float, str, list[str], TeaLotDocument]] = []
        for lot_id, doc in self._index.documents.items():
            if request.origin_filter and request.origin_filter not in doc.origin_zone:
                continue
            score, matched = self._index.score_document(
                lot_id,
                q_tokens,
                k1_override=request.k1,
                b_override=request.b,
            )
            if score > 0.0:
                scored.append((score, lot_id, matched, doc))

        scored.sort(key=lambda item: (-item[0], item[1]))
        top_n = max(0, int(request.top_k))
        selected = scored[:top_n]
        candidates = tuple(
            BM25Candidate(
                lot_id=lot_id,
                bm25_score=round(score, 8),
                matched_terms=tuple(matched),
                cultivar=doc.cultivar,
                origin_zone=doc.origin_zone,
                rank=idx + 1,
            )
            for idx, (score, lot_id, matched, doc) in enumerate(selected)
        )
        return BM25RecallResponse(
            query_tokens=tuple(dict.fromkeys(q_tokens)),
            corpus_size=len(self._index.documents),
            candidates=candidates,
            status="OK" if candidates else "NO_LEXICAL_MATCH",
        )
