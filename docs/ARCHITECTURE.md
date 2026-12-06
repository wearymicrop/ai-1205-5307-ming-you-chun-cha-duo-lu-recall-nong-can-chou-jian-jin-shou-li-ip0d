# 架构与核心设计 · tea_batch_recall · 名优春茶产地多路召回与农残抽检禁售履约联动

- **运行栈**：Python 3.11 标准库（CLI + HTTP JSON API + SQLite WAL）
- **核心机制**：面向名优春茶产区采买，构建「品种 BM25 多字段召回 + 12 维茶香余弦召回 + Welford 在线校准与 RRF 秩融合 + SQLite WAL 农残封仓版本传播 + 履约硬拦截闸门 + IPS 点击纠偏 + 对账凭证」7 子包纯标准库工程。
- **业务场景**：茶叶产区采购专员检索特定香型与等级春茶批次，质量风控同步最新农残超标封仓批次并确保不合格茶批零漏放。

## 子系统与模块边界

| 子系统 | 核心职责 | 核心源码 | 单元测试 |
| --- | --- | --- | --- |
| `品种 BM25 召回路` | 检索春茶品种、产区、等级与拼配别名 | `src/tea_batch_recall/cultivar_bm25_lane/bm25_scorer.py` `src/tea_batch_recall/cultivar_bm25_lane/contracts.py` `src/tea_batch_recall/cultivar_bm25_lane/service.py` | `tests/test_cultivar_bm25_lane.py` |
| `茶香向量召回路` | 按 12 维茶香感官向量执行余弦相似度召回 | `src/tea_batch_recall/aroma_vec_lane/vector_index.py` `src/tea_batch_recall/aroma_vec_lane/contracts.py` `src/tea_batch_recall/aroma_vec_lane/service.py` | `tests/test_aroma_vec_lane.py` |
| `多路校准融合器` | Welford Z-Score 标准化与 RRF 秩融合及 NDCG 评测；`tea_batch_recall.tea_rank_fuser` | `src/tea_batch_recall/tea_rank_fuser/calibration_fusion.py` `src/tea_batch_recall/tea_rank_fuser/contracts.py` `src/tea_batch_recall/tea_rank_fuser/service.py` | `tests/test_tea_rank_fuser.py` |
| `农残封仓同步器` | 乐观锁提交农残封仓版本并检测重叠窗口 | `src/tea_batch_recall/warehouse_ban_sync/ban_sync_engine.py` `src/tea_batch_recall/warehouse_ban_sync/contracts.py` `src/tea_batch_recall/warehouse_ban_sync/service.py` | `tests/test_warehouse_ban_sync.py` |
| `农残禁售拦截门` | 按激活封仓版本与国内外 MRL 限值硬拦截；`tea_batch_recall.pesticide_hold_gate` | `src/tea_batch_recall/pesticide_hold_gate/hold_gate.py` `src/tea_batch_recall/pesticide_hold_gate/contracts.py` `src/tea_batch_recall/pesticide_hold_gate/service.py` | `tests/test_pesticide_hold_gate.py` |
| `批次点击纠偏器` | 计算位置检验倾向与截断 IPS/SNIPS 纠偏得分；`tea_batch_recall.lot_click_debiaser` | `src/tea_batch_recall/lot_click_debiaser/ips_debiaser.py` `src/tea_batch_recall/lot_click_debiaser/contracts.py` `src/tea_batch_recall/lot_click_debiaser/service.py` | `tests/test_lot_click_debiaser.py` |
| `召回对账凭证台` | 校验阶段 DAG 无环、缓存键失效及数量守恒 | `src/tea_batch_recall/tea_recall_receipt/receipt_reconciler.py` `src/tea_batch_recall/tea_recall_receipt/contracts.py` `src/tea_batch_recall/tea_recall_receipt/service.py` | `tests/test_tea_recall_receipt.py` |

## 关键工程约束与不变量

| 约束编号 | 边界场景与工程实现 | 实现位置 | 回归测试 |
| --- | --- | --- | --- |
| INV-01 | 多条农残限值与封仓规则同时命中同一茶批：按显式严重度与优先级降序仲裁，并保留全量触发列表 | `src/tea_batch_recall/warehouse_ban_sync/ban_sync_engine.py:57` | `tests/test_warehouse_ban_sync.py::TestWarehouseBanSync::test_rule_permutation_invariance_in_mrl_evaluation` |
| INV-02 | 同一茶批/仓库多张封仓单生效时间重叠或紧邻：统一左闭右开 `[effective_from, effective_until)` 并输出冲突标记 | `src/tea_batch_recall/warehouse_ban_sync/ban_sync_engine.py:18` | `tests/test_warehouse_ban_sync.py::TestWarehouseBanSync::test_half_open_adjacent_vs_overlapping_ban_windows` |
| INV-03 | 质检员并发提交过期封仓版本号：SQLite WAL 事务内校验 `expected_version == active_version` | `src/tea_batch_recall/core/tea_sqlite.py:136` | `tests/test_warehouse_ban_sync.py::TestWarehouseBanSync::test_optimistic_lock_rejects_stale_ban_submission` |
| INV-04 | 融合或校准 Logits 达到 `±500`：先减去局部极大值 `max(x/T)` 再求指数与对数和 | `src/tea_batch_recall/tea_rank_fuser/calibration_fusion.py:41` | `tests/test_tea_rank_fuser.py::TestTeaRankFuser::test_extreme_logits_softmax_and_logsumexp_no_overflow` |
| INV-05 | 召回分含 `1e6` 大常数偏移或全常数退化列：单趟 Welford 在线归约并将 `eps` 置于开方内 | `src/tea_batch_recall/tea_rank_fuser/calibration_fusion.py:30` | `tests/test_tea_rank_fuser.py::TestTeaRankFuser::test_welford_avoids_catastrophic_cancellation_and_zero_var_div_zero` |
| INV-06 | 查询无相关茶批或曝光日志全为零：显式返回 `EMPTY_RELEVANT_SET` / `NO_ELIGIBLE_IMPRESSIONS` 状态码 | `src/tea_batch_recall/tea_rank_fuser/calibration_fusion.py:67` | `tests/test_tea_rank_fuser.py::TestTeaRankFuser::test_empty_relevant_and_empty_candidates_ir_guards` |
| INV-07 | BM25 与余弦量纲悬殊且首屏位置点击偏高：RRF 秩融合保障尺度不变性，结合截断 IPS 纠偏提升尾部召回 | `src/tea_batch_recall/lot_click_debiaser/ips_debiaser.py:11` | `tests/test_tea_rank_fuser.py::TestTeaRankFuser::test_rrf_scale_invariance_prevents_lane_domination` |
| INV-08 | 上游封仓版本或 MRL 策略变更后沿用旧缓存，或阶段成环：先做阶段图环检测，再用 `code+policy+ban_version` 生成失效键 | `src/tea_batch_recall/tea_recall_receipt/receipt_reconciler.py:11` | `tests/test_tea_recall_receipt.py::TestTeaRecallReceipt::test_upstream_ban_version_or_policy_change_invalidates_cache_key` |
