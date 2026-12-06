"""Field-weighted Okapi BM25 scorer with smoothed positive IDF and CJK bigram tokenization."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Mapping

from .contracts import TeaLotDocument

_TERM_ALIASES: dict[str, tuple[str, ...]] = {
    "清明前": ("明前",),
    "谷雨前": ("雨前",),
    "狮峰龙井": ("龙井", "狮峰"),
    "西湖龙井": ("龙井", "西湖"),
    "白茶": ("白叶", "安吉"),
}

_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]+")


def tokenize_tea_text(text: str) -> list[str]:
    """Tokenize mixed Chinese/alphanumeric tea terms into unigrams, bigrams, and canonical aliases."""
    normalized = text.strip().lower()
    if not normalized:
        return []
    tokens: list[str] = []
    for segment in _TOKEN_RE.findall(normalized):
        if segment.isascii():
            tokens.append(segment)
        else:
            chars = list(segment)
            if len(chars) == 1:
                tokens.append(chars[0])
            else:
                for idx in range(len(chars) - 1):
                    tokens.append(chars[idx] + chars[idx + 1])
                if len(chars) <= 6:
                    tokens.append(segment)
            for alias_key, expansions in _TERM_ALIASES.items():
                if alias_key in segment:
                    tokens.extend(expansions)
    return tokens


class CultivarBM25Index:
    """In-memory inverted index implementing smoothed IDF and multi-field BM25 scoring."""

    def __init__(
        self,
        documents: list[TeaLotDocument],
        field_weights: Mapping[str, float] | None = None,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.k1 = max(0.01, float(k1))
        self.b = min(1.0, max(0.0, float(b)))
        self.field_weights = dict(
            field_weights
            or {
                "cultivar": 2.4,
                "origin_zone": 1.8,
                "harvest_grade": 1.4,
                "tasting_notes": 1.0,
            }
        )
        self._docs: dict[str, TeaLotDocument] = {}
        self._doc_tf: dict[str, dict[str, float]] = {}
        self._doc_len: dict[str, float] = {}
        self._df: Counter[str] = Counter()
        self._avg_dl = 0.0
        self._build_index(documents)

    def _build_index(self, documents: list[TeaLotDocument]) -> None:
        seen: dict[str, TeaLotDocument] = {}
        for doc in documents:
            seen[doc.lot_id] = doc
        self._docs = seen
        if not self._docs:
            self._avg_dl = 0.0
            return

        total_len = 0.0
        for lot_id, doc in self._docs.items():
            weighted_tf: dict[str, float] = {}
            doc_weight_len = 0.0
            fields = (
                ("cultivar", doc.cultivar),
                ("origin_zone", doc.origin_zone.replace("-", " ")),
                ("harvest_grade", doc.harvest_grade),
                ("tasting_notes", doc.tasting_notes),
            )
            for fname, ftext in fields:
                weight = float(self.field_weights.get(fname, 1.0))
                toks = tokenize_tea_text(ftext)
                doc_weight_len += len(toks) * weight
                for tok in toks:
                    weighted_tf[tok] = weighted_tf.get(tok, 0.0) + weight
            self._doc_tf[lot_id] = weighted_tf
            self._doc_len[lot_id] = max(1.0, doc_weight_len)
            total_len += self._doc_len[lot_id]
            for term in weighted_tf:
                self._df[term] += 1
        self._avg_dl = total_len / len(self._docs)

    def smoothed_idf(self, term: str) -> float:
        """Compute Robertson-Sparck Jones IDF with +1 smoothing floor so IDF stays strictly positive."""
        n_docs = len(self._docs)
        if n_docs == 0:
            return 0.0
        df = self._df.get(term, 0)
        if df == 0:
            return 0.0
        return math.log(((n_docs - df + 0.5) / (df + 0.5)) + 1.0)

    def score_document(
        self,
        lot_id: str,
        query_tokens: list[str],
        k1_override: float | None = None,
        b_override: float | None = None,
    ) -> tuple[float, list[str]]:
        """Score a single indexed tea lot against tokenized query terms."""
        tf_map = self._doc_tf.get(lot_id)
        if not tf_map or not query_tokens or self._avg_dl <= 0.0:
            return 0.0, []
        k1 = self.k1 if k1_override is None else max(0.01, float(k1_override))
        b = self.b if b_override is None else min(1.0, max(0.0, float(b_override)))
        dl = self._doc_len[lot_id]
        norm = 1.0 - b + b * (dl / self._avg_dl)
        query_counts = Counter(query_tokens)
        score = 0.0
        matched: list[str] = []
        for term, q_mult in query_counts.items():
            tf = tf_map.get(term, 0.0)
            if tf <= 0.0:
                continue
            idf = self.smoothed_idf(term)
            tf_sat = (tf * (k1 + 1.0)) / (tf + k1 * norm)
            q_weight = 1.0 + math.log1p(q_mult - 1.0)
            score += idf * tf_sat * q_weight
            matched.append(term)
        matched.sort()
        return score, matched

    @property
    def documents(self) -> dict[str, TeaLotDocument]:
        """Expose indexed lot mapping."""
        return self._docs
