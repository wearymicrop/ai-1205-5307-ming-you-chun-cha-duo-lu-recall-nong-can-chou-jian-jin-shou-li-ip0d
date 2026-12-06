"""Aroma descriptor projection and safe L2 cosine similarity kernel."""

from __future__ import annotations

import math
from typing import Sequence

from .contracts import AromaTeaLot

AROMA_DIMENSIONS: tuple[str, ...] = (
    "orchid_floral",
    "chestnut_roast",
    "fresh_bud",
    "sweet_umami",
    "bamboo_crisp",
    "honey_nectar",
    "mineral_spring",
    "grassy_green",
    "toast_nut",
    "citrus_zest",
    "astringency",
    "broth_thickness",
)

_LEXICON_WEIGHTS: dict[str, dict[int, float]] = {
    "兰花": {0: 0.95, 6: 0.35},
    "幽兰": {0: 0.90, 2: 0.30},
    "花香": {0: 0.85, 5: 0.35},
    "栗香": {1: 0.95, 8: 0.65},
    "豆香": {1: 0.88, 8: 0.72, 3: 0.45},
    "嫩芽": {2: 0.90, 3: 0.55},
    "明前": {2: 0.85, 3: 0.70},
    "鲜爽": {3: 0.92, 2: 0.60},
    "甘露": {5: 0.80, 3: 0.85, 11: 0.65},
    "竹": {4: 0.92, 7: 0.40},
    "蜜": {5: 0.95, 3: 0.50},
    "山泉": {6: 0.90, 2: 0.35},
    "岩": {6: 0.75, 8: 0.70},
    "青": {7: 0.80, 2: 0.35},
    "焙火": {8: 0.95, 11: 0.60},
    "柑橘": {9: 0.90, 0: 0.40},
    "醇厚": {11: 0.88, 1: 0.40},
    "清甜": {3: 0.82, 5: 0.60},
}


def project_query_to_aroma_vector(query_text: str, dim: int = len(AROMA_DIMENSIONS)) -> tuple[float, ...]:
    """Project natural-language tea buyer preferences onto the 12-D aroma basis."""
    vec = [0.0] * dim
    text = query_text.strip().lower()
    if not text:
        return tuple(vec)
    for keyword, weights in _LEXICON_WEIGHTS.items():
        if keyword in text:
            for idx, val in weights.items():
                if 0 <= idx < dim:
                    vec[idx] += val
    return tuple(vec)


def safe_l2_norm(vec: Sequence[float]) -> float:
    """Compute Euclidean norm without NaN on empty vectors."""
    if not vec:
        return 0.0
    total = 0.0
    for x in vec:
        if not math.isfinite(x):
            return 0.0
        total += float(x) * float(x)
    return math.sqrt(total)


def safe_cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> tuple[float, str]:
    """Compute exact cosine similarity with zero-norm and dimension mismatch guards."""
    if len(vec_a) != len(vec_b):
        return 0.0, f"DIM_MISMATCH:{len(vec_a)}!={len(vec_b)}"
    norm_a = safe_l2_norm(vec_a)
    norm_b = safe_l2_norm(vec_b)
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0, "ZERO_NORM_VECTOR"
    dot = sum(float(a) * float(b) for a, b in zip(vec_a, vec_b))
    cosine = max(-1.0, min(1.0, dot / (norm_a * norm_b)))
    return cosine, "OK"


class AromaVectorIndex:
    """Dense vector index for sensory aroma descriptors."""

    def __init__(self, lots: list[AromaTeaLot], dim: int = len(AROMA_DIMENSIONS)) -> None:
        self.dim = dim
        self._lots: dict[str, AromaTeaLot] = {}
        self._norms: dict[str, float] = {}
        for lot in lots:
            if len(lot.aroma_vector) != self.dim:
                raise ValueError(
                    f"Lot {lot.lot_id} aroma vector dimension {len(lot.aroma_vector)} != {self.dim}"
                )
            self._lots[lot.lot_id] = lot
            self._norms[lot.lot_id] = safe_l2_norm(lot.aroma_vector)

    def query(
        self,
        query_vec: Sequence[float],
        top_k: int = 20,
        min_cosine: float = -1.0,
    ) -> tuple[list[tuple[str, float, tuple[str, ...]]], str]:
        """Rank indexed tea lots by cosine similarity with deterministic tie-breaking."""
        if not self._lots:
            return [], "EMPTY_INDEX"
        if len(query_vec) != self.dim:
            return [], f"DIM_MISMATCH:{len(query_vec)}!={self.dim}"
        q_norm = safe_l2_norm(query_vec)
        if q_norm <= 1e-12:
            return [], "ZERO_NORM_VECTOR"

        results: list[tuple[float, str, tuple[str, ...]]] = []
        for lot_id, lot in self._lots.items():
            cos, code = safe_cosine_similarity(query_vec, lot.aroma_vector)
            if code != "OK" or cos < min_cosine:
                continue
            top_dims = sorted(
                range(self.dim),
                key=lambda d: (-lot.aroma_vector[d], d),
            )[:2]
            notes = tuple(AROMA_DIMENSIONS[d] for d in top_dims if lot.aroma_vector[d] > 0.0)
            results.append((cos, lot_id, notes))

        results.sort(key=lambda item: (-item[0], item[1]))
        limited = [(lot_id, cos, notes) for cos, lot_id, notes in results[: max(0, int(top_k))]]
        return limited, "OK"
