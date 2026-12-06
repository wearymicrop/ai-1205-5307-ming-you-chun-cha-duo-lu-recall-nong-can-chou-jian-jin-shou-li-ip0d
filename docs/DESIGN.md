# 系统设计文档 · 名优春茶多路召回与农残抽检禁售联动（`tea_batch_recall`）

## 1. 系统定位与架构概览

- 领域：AI/ML - 搜索与推荐
- 核心机制：面向名优春茶产区采买，构建「品种 BM25 多字段召回 + 12 维茶香余弦召回 + Welford 在线校准与 RRF 秩融合 + SQLite WAL 农残封仓版本传播 + 履约硬拦截闸门 + IPS 点击纠偏 + 对账凭证」7 子包纯标准库工程。
- 使用者与场景：茶叶产区采购专员检索特定香型与等级春茶批次，质量风控同步最新农残超标封仓批次并确保不合格茶批零漏放。
- **业务对象与输出**：对象：茶商采买春茶意图与产区农残超标封仓清单；结果：多路秩融合可选茶批候选池与农残不合格禁售拦截单
- **运行与存储基线**：零第三方运行时依赖；持久化采用本地 SQLite WAL 事务与原子 JSON 快照写入，支持只读目录挂载下自动回退临时运行目录。

## 2. 子系统职责与模块边界

各功能子系统采用物理子包隔离，仅通过公开契约（`contracts.py` / `service.py` / `__init__.py`）交互，模块依赖保持严格有向无环图（DAG）。

| 子系统 | 核心职责 | 调用入口 | 关键源码 | 对应测试 |
| --- | --- | --- | --- | --- |
| 品种 BM25 召回路 | 检索春茶品种、产区、等级与拼配别名 | `POST /api/recall/bm25` | `src/tea_batch_recall/cultivar_bm25_lane/bm25_scorer.py` `src/tea_batch_recall/cultivar_bm25_lane/contracts.py` `src/tea_batch_recall/cultivar_bm25_lane/service.py` | `tests/test_cultivar_bm25_lane.py` |
| 茶香向量召回路 | 按 12 维茶香感官向量执行余弦相似度召回 | `POST /api/recall/aroma` | `src/tea_batch_recall/aroma_vec_lane/vector_index.py` `src/tea_batch_recall/aroma_vec_lane/contracts.py` `src/tea_batch_recall/aroma_vec_lane/service.py` | `tests/test_aroma_vec_lane.py` |
| 多路校准融合器 | Welford Z-Score 标准化与 RRF 秩融合及 NDCG 评测 | `tea_batch_recall.tea_rank_fuser` | `src/tea_batch_recall/tea_rank_fuser/calibration_fusion.py` `src/tea_batch_recall/tea_rank_fuser/contracts.py` `src/tea_batch_recall/tea_rank_fuser/service.py` | `tests/test_tea_rank_fuser.py` |
| 农残封仓同步器 | 乐观锁提交农残封仓版本并检测重叠窗口 | `POST /api/bans/sync` | `src/tea_batch_recall/warehouse_ban_sync/ban_sync_engine.py` `src/tea_batch_recall/warehouse_ban_sync/contracts.py` `src/tea_batch_recall/warehouse_ban_sync/service.py` | `tests/test_warehouse_ban_sync.py` |
| 农残禁售拦截门 | 按激活封仓版本与国内外 MRL 限值硬拦截 | `tea_batch_recall.pesticide_hold_gate` | `src/tea_batch_recall/pesticide_hold_gate/hold_gate.py` `src/tea_batch_recall/pesticide_hold_gate/contracts.py` `src/tea_batch_recall/pesticide_hold_gate/service.py` | `tests/test_pesticide_hold_gate.py` |
| 批次点击纠偏器 | 计算位置检验倾向与截断 IPS/SNIPS 纠偏得分 | `tea_batch_recall.lot_click_debiaser` | `src/tea_batch_recall/lot_click_debiaser/ips_debiaser.py` `src/tea_batch_recall/lot_click_debiaser/contracts.py` `src/tea_batch_recall/lot_click_debiaser/service.py` | `tests/test_lot_click_debiaser.py` |
| 召回对账凭证台 | 校验阶段 DAG 无环、缓存键失效及数量守恒 | `POST /api/recall/execute` | `src/tea_batch_recall/tea_recall_receipt/receipt_reconciler.py` `src/tea_batch_recall/tea_recall_receipt/contracts.py` `src/tea_batch_recall/tea_recall_receipt/service.py` | `tests/test_tea_recall_receipt.py` |
| 春茶出榜回补台 | 门控前固定容量截断导致前列名额在高拦截率下枯竭；补满易混入香型长尾偏移批，严守契合底线又会缺额 | `POST /api/recall/roster`、CLI `roster` | `src/tea_batch_recall/spring_roster/roster_planner.py` `src/tea_batch_recall/spring_roster/contracts.py` `src/tea_batch_recall/spring_roster/service.py` `src/tea_batch_recall/spring_roster/audit.py` | `tests/test_spring_roster_backfill.py` |

## 3. 边界条件与可靠性设计

下表汇总系统在数值计算、时间窗口、并发版本、数据隔离及状态同步等关键边界上的工程保护策略：

| 边界场景 | 异常风险与背景 | 工程实现方案 | 代码位置 | 验证测试 |
| --- | --- | --- | --- | --- |
| 规则优先级冲突仲裁 | 多条农残限值与封仓规则同时命中同一茶批；直觉处理易导致：按规则录入顺序互相覆盖，打乱顺序结果漂移 | 按显式严重度与优先级降序仲裁，并保留全量触发列表 | `src/tea_batch_recall/warehouse_ban_sync/ban_sync_engine.py:57` | `tests/test_warehouse_ban_sync.py::TestWarehouseBanSync::test_rule_permutation_invariance_in_mrl_evaluation` |
| 版本生效时间窗重叠控制 | 同一茶批/仓库多张封仓单生效时间重叠或紧邻；直觉处理易导致：闭区间双端命中或漏算重叠冲突 | 统一左闭右开 `[effective_from, effective_until)` 并输出冲突标记 | `src/tea_batch_recall/warehouse_ban_sync/ban_sync_engine.py:18` | `tests/test_warehouse_ban_sync.py::TestWarehouseBanSync::test_half_open_adjacent_vs_overlapping_ban_windows` |
| 并发更新乐观锁冲突拦截 | 质检员并发提交过期封仓版本号；直觉处理易导致：后到陈旧提交无条件覆盖新封仓清单 | SQLite WAL 事务内校验 `expected_version == active_version` | `src/tea_batch_recall/core/tea_sqlite.py:136` | `tests/test_warehouse_ban_sync.py::TestWarehouseBanSync::test_optimistic_lock_rejects_stale_ban_submission` |
| 极端得分数值溢出稳定性 | 融合或校准 Logits 达到 `±500`；直觉处理易导致：直接 `exp(x)` 溢出为 `inf` / `NaN` | 先减去局部极大值 `max(x/T)` 再求指数与对数和 | `src/tea_batch_recall/tea_rank_fuser/calibration_fusion.py:41` | `tests/test_tea_rank_fuser.py::TestTeaRankFuser::test_extreme_logits_softmax_and_logsumexp_no_overflow` |
| 单趟方差归约与零方差保护 | 召回分含 `1e6` 大常数偏移或全常数退化列；直觉处理易导致：`E[x^2]-E[x]^2` 灾难性抵消或方差为零除零 | 单趟 Welford 在线归约并将 `eps` 置于开方内 | `src/tea_batch_recall/tea_rank_fuser/calibration_fusion.py:30` | `tests/test_tea_rank_fuser.py::TestTeaRankFuser::test_welford_avoids_catastrophic_cancellation_and_zero_var_div_zero` |
| 空集与零正样本安全评测 | 查询无相关茶批或曝光日志全为零；直觉处理易导致：计算 NDCG/MRR/SNIPS 时 `0/0` 除零崩溃 | 显式返回 `EMPTY_RELEVANT_SET` / `NO_ELIGIBLE_IMPRESSIONS` 状态码 | `src/tea_batch_recall/tea_rank_fuser/calibration_fusion.py:67` | `tests/test_tea_rank_fuser.py::TestTeaRankFuser::test_empty_relevant_and_empty_candidates_ir_guards` |
| 多路异构分数融合与位置纠偏 | BM25 与余弦量纲悬殊且首屏位置点击偏高；直觉处理易导致：直接相加导致单路垄断，尾部高转化批被埋没 | RRF 秩融合保障尺度不变性，结合截断 IPS 纠偏提升尾部召回 | `src/tea_batch_recall/lot_click_debiaser/ips_debiaser.py:11` | `tests/test_tea_rank_fuser.py::TestTeaRankFuser::test_rrf_scale_invariance_prevents_lane_domination` |
| 版本与参数变更缓存自动失效 | 上游封仓版本或 MRL 策略变更后沿用旧缓存，或阶段成环；直觉处理易导致：静默返回过期可选茶批清单或图执行死循环 | 先做阶段图环检测，再用 `code+policy+ban_version` 生成失效键 | `src/tea_batch_recall/tea_recall_receipt/receipt_reconciler.py:11` | `tests/test_tea_recall_receipt.py::TestTeaRecallReceipt::test_upstream_ban_version_or_policy_change_invalidates_cache_key` |
| 高拦截下容量截断后的受限回补与概率守恒 | 欧标抽检/茶仓封控拉高拦截率，固定容量窗口过门控后名额枯竭；无约束补位会带进香型长尾偏移批，放宽底线又违背契合承诺；无合格批时概率求和未归零或 Softmax 浮点和不为 1 | 全量融合序先做 `[0,K)` 固定截断；前窗过门控，缺额从尾部按序回补，受 `backfill_max` 与缺额双重上限，且必须过 `min_fit_cosine` 契合底线、拦截批硬排除；出榜 Softmax 后做末位残差修正保证 `sum(p)==1.0`，空榜返回空向量与 `0.0`；审计回执对照原始候选/截断范围/拦截去向/六类处置守恒 | `src/tea_batch_recall/spring_roster/roster_planner.py`、`src/tea_batch_recall/spring_roster/audit.py`、`src/tea_batch_recall/cli.py` | `tests/test_spring_roster_backfill.py::TestCapacityCutAndBackfill`、`TestRosterProbabilityInvariant`、`TestRosterScenarioPipeline` |

## 4. 核心不变式与一致性约束

- 召回分流守恒：`eligible_lot_ids` 与 `blocked_lot_ids` 互不相交且并集精确等于融合候选集，杜绝漏批或重复计数。
- 出榜谱系守恒：春茶回补场景下每个原始候选恰有一种处置（前窗出榜/回补出榜/前窗拦截/尾部拦截/契合底线剔除/合规余量未用），六类计数之和等于原始候选数；已拦截批与出榜集交集必须为空。
- 出榜概率守恒：非空出榜的概率向量在浮点意义下严格求和为 `1.0`（末位残差修正），无合格批次时概率为空且总和为 `0.0`。
- 尺度不变性：将任一召回通道原始分整体乘以正倍数后，RRF 融合排序保持逐位一致。
- 封仓版本单调性与可重放：SQLite WAL 每次封仓变更严格递增版本号，历史凭证与 `ban_version` 一一绑定。

## 5. 运行边界与非目标范围

- 当前版本基于纯 CPU 标准库运行，不包含分布式多机向量分片索引与外部质检实验室消息队列订阅器。
