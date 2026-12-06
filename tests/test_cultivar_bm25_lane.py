"""Unit tests for cultivar_bm25_lane sparse retrieval."""

from __future__ import annotations

import unittest

from tea_batch_recall.cultivar_bm25_lane import (
    BM25RecallRequest,
    CultivarBM25Service,
    TeaLotDocument,
)
from tea_batch_recall.cultivar_bm25_lane.bm25_scorer import CultivarBM25Index, tokenize_tea_text


def _sample_docs() -> list[TeaLotDocument]:
    return [
        TeaLotDocument(
            lot_id="LOT-LJ-01",
            cultivar="龙井43号 西湖狮峰明前",
            origin_zone="ZHEJIANG-XIHU-SHIFENG",
            warehouse_id="WH-HZ-01",
            harvest_grade="明前特级",
            tasting_notes="豆香栗香鲜爽回甘",
            stock_kg=100.0,
        ),
        TeaLotDocument(
            lot_id="LOT-BLC-02",
            cultivar="洞庭山碧螺春",
            origin_zone="JIANGSU-DONGSHAN",
            warehouse_id="WH-SZ-01",
            harvest_grade="明前特级",
            tasting_notes="花果香浓郁 蜜甜鲜爽",
            stock_kg=80.0,
        ),
        TeaLotDocument(
            lot_id="LOT-HK-03",
            cultivar="太平猴魁 柿大茶",
            origin_zone="ANHUI-HUANGSHAN-HOUKENG",
            warehouse_id="WH-HF-01",
            harvest_grade="雨前特级",
            tasting_notes="兰花幽香 高山石韵",
            stock_kg=120.0,
        ),
    ]


class TestCultivarBM25Lane(unittest.TestCase):
    """Independent contract tests for cultivar BM25 retrieval."""

    def test_exact_cultivar_ranks_first(self) -> None:
        svc = CultivarBM25Service(_sample_docs())
        resp = svc.search(BM25RecallRequest(query_text="西湖狮峰 龙井43号", top_k=5))
        self.assertEqual(resp.status, "OK")
        self.assertEqual(resp.candidates[0].lot_id, "LOT-LJ-01")
        self.assertGreater(resp.candidates[0].bm25_score, 0.0)

    def test_alias_expansion_matches_shifeng_longjing(self) -> None:
        tokens = tokenize_tea_text("清明前 狮峰龙井")
        self.assertIn("明前", tokens)
        self.assertIn("龙井", tokens)
        svc = CultivarBM25Service(_sample_docs())
        resp = svc.search(BM25RecallRequest(query_text="清明前 狮峰龙井"))
        self.assertEqual(resp.candidates[0].lot_id, "LOT-LJ-01")

    def test_smoothed_idf_never_negative_in_small_corpus(self) -> None:
        idx = CultivarBM25Index(_sample_docs())
        # Term appearing in majority of documents still gets strictly positive IDF
        idf_common = idx.smoothed_idf("明前")
        self.assertGreater(idf_common, 0.0)
        self.assertEqual(idx.smoothed_idf("不存在词"), 0.0)

    def test_origin_filter_restricts_candidates(self) -> None:
        svc = CultivarBM25Service(_sample_docs())
        resp = svc.search(
            BM25RecallRequest(query_text="明前 特级 鲜爽", origin_filter="JIANGSU")
        )
        self.assertEqual([c.lot_id for c in resp.candidates], ["LOT-BLC-02"])

    def test_empty_corpus_and_empty_query_degrade_safely(self) -> None:
        empty_svc = CultivarBM25Service([])
        r1 = empty_svc.search(BM25RecallRequest(query_text="龙井"))
        self.assertEqual(r1.status, "EMPTY_CORPUS")
        self.assertEqual(r1.candidates, ())

        svc = CultivarBM25Service(_sample_docs())
        r2 = svc.search(BM25RecallRequest(query_text="   "))
        self.assertEqual(r2.status, "EMPTY_QUERY")
        self.assertEqual(r2.candidates, ())

    def test_field_weight_boost_favors_cultivar_over_tasting_notes(self) -> None:
        docs = [
            TeaLotDocument("LOT-A", "白叶一号", "ZHEJIANG", "WH-1", "明前", "兰花香", 50.0),
            TeaLotDocument("LOT-B", "兰花毛峰", "ANHUI", "WH-2", "明前", "清甜", 50.0),
        ]
        svc = CultivarBM25Service(docs)
        resp = svc.search(BM25RecallRequest(query_text="兰花"))
        self.assertEqual(resp.candidates[0].lot_id, "LOT-B")


if __name__ == "__main__":
    unittest.main()
