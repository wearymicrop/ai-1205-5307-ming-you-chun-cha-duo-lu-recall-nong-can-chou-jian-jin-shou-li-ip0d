# SPEC · 名优春茶产地多路召回与农残禁售联动规格契约

## 1. 模块依赖与 DAG 规范

跨子包仅允许导入 `contracts.py`、`service.py` 或 `__init__.py` 公开门面，依赖拓扑严格单向：

1. 基础设施层：`core/tea_sqlite.py`（SQLite WAL 模式与版本表）
2. 底层召回与封仓层：`cultivar_bm25_lane`、`aroma_vec_lane`、`warehouse_ban_sync`
3. 融合与拦截层：`tea_rank_fuser` -> `pesticide_hold_gate`
4. 纠偏与对账层：`lot_click_debiaser` -> `tea_recall_receipt`
5. 出榜回补层：`tea_rank_fuser`（全量序）-> `spring_roster`（固定容量截断 + 门控 + 契合底线回补）-> `tea_recall_receipt`（谱系审计）；`spring_roster` 只依赖各子包公开门面，不反向导入编排层。

## 2. 核心数学与数值规范

- **BM25 平滑正 IDF**：$\text{IDF}(t) = \ln\left(\frac{N - \text{df}(t) + 0.5}{\text{df}(t) + 0.5} + 1.0\right)$，保证小语料与高频词下 IDF 严格非负。
- **12 维茶香余弦相似度**：向量长度为 12；当 $\|q\|_2 \le 10^{-12}$ 或 $\|d\|_2 \le 10^{-12}$ 时返回 `0.0` 并附带诊断码 `ZERO_NORM_VECTOR`。
- **Welford 在线 Z-Score**：单趟更新均值 $\mu_k$ 与二阶矩 $M_{2,k}$，分母使用 $\sqrt{\sigma^2 + \varepsilon}$；当 $\sigma^2 \le 10^{-15}$ 时输出全 `0.0`。
- **RRF 秩融合**：$\text{RRF}(d) = \sum_{l \in \{\text{bm25}, \text{aroma}\}} \frac{w_l}{k + \text{rank}_l(d)}$，对任意正尺度缩放原始分保持排序不变。
- **稳定 Softmax / LogSumExp**：先减去 `max(logits / T)` 再计算指数，消除 `±500` 极端输入溢出。
- **IPS 位置纠偏**：位置检验概率 $p(\text{pos}) = \max(\text{floor}, \text{pos}^{-\eta})$，逆倾向权重截断至 `clip_max_weight`。
- **农残封仓时间区间**：统一采用左闭右开 `[effective_from, effective_until)`，相邻封仓窗口不重不漏。

## 3. 状态迁移与缓存失效键

- 农残封仓版本变更需携带 `expected_version == active_version`，否则返回 `STALE_BAN_VERSION` 并回滚事务。
- 召回凭证缓存键：`SHA256(code_version, policy_digest, ban_version, query_text, buyer_standard, as_of_ts)[:24]`；任何封仓版本号推进或 MRL 策略变更立即触发下游缓存失效与重算。
- 守恒断言：`set(eligible_lot_ids) ∩ set(blocked_lot_ids) == ∅` 且 `set(eligible_lot_ids) ∪ set(blocked_lot_ids) == set(fused_lot_ids)`。

## 4. 退化与异常原因码

| 原因码 | 触发条件 | 处置行为 |
|---|---|---|
| `ZERO_NORM_VECTOR` | 查询或候选茶香向量 L2 范数趋零 | 向量路安全降级，返回空列表与诊断码 |
| `EMPTY_RELEVANT_SET` | 离线评测相关批次列表为空 | NDCG/MRR 返回 `0.0` 并计数 `empty_query_count=1` |
| `STALE_BAN_VERSION` | 封仓提交携带过期 `expected_version` | 事务回滚并保留当前激活版本 |
| `OVERLAPPING_BAN_WINDOW` | 同一茶批/仓库存在重叠封仓窗口 | 标记冲突并按优先级裁决主封仓单 |
| `NO_ELIGIBLE_IMPRESSIONS` | 候选池无有效曝光日志 | IPS 纠偏降级返回原生融合排序 |
| `ROSTER_EMPTY_NO_QUALIFIED_LOT` | 固定窗口与回补扫描后无任何合格出榜批次 | 出榜概率向量为空 `()`，概率总和严格为 `0.0`，审计仍保留全量候选与拦截去向 |
| `FIT_BELOW_FLOOR` | 截断尾部批次的茶香契合分（12 维余弦）低于 `min_fit_cosine` 契合底线 | 判定为香型长尾偏移，禁止回补，计入 `aroma_fit_drift_excluded` |
| `BACKFILL_CAP_BOUND` | 剩余缺额大于 `backfill_max` 且回补名额已用满 | 仅按上限补位，未选合规余量计入 `tail_compliant_unused`，保留缺额 |
| `BLOCKED_LOT_REENTERED_POOL` | 已被拦截茶批出现在出榜集合（防御性守恒校验） | 分区校验失败 `ROSTER_PARTITION` 不通过，拒绝该出榜计划 |

## 5. 春茶出榜：固定容量截断、门控回补与概率守恒

针对欧标抽检或茶仓封控拉高拦截率后，「门控前按固定容量截断 → 前列名额枯竭」的链路，`spring_roster` 子包（`src/tea_batch_recall/spring_roster/`）定义如下契约：

- **全量原始候选**：融合器以 `top_k <= 0` 返回完整排序 `O = [o_1..o_N]`（不再在融合阶段截断），审计记录 `original_candidates` 与 `original_lot_ids`，含融合分、RRF、两路 rank 与茶香余弦。
- **固定容量截断范围**：门控前按容量 `K = policy.capacity` 做左闭右开切割：前窗 `F = O[0:K]`（`front_scope=[0,K)`），截断尾部 `T = O[K:N]`（`tail_scope=[K,N)`）；审计输出 `truncation.front_lot_ids` / `truncated_lot_ids`。
- **门控分流与拦截去向**：对全量 `O` 执行同一 `pesticide_hold_gate`（激活封仓版本 + 买家标准 MRL + 库存/水分），每条拦截记录绑定去向 `FRONT_CAPACITY_WINDOW`（前窗拦截）或 `TRUNCATED_UPSTREAM_POOL`（截断尾部拦截），保留仲裁主因与全量触发链。
- **缺额驱动的受限回补**：目标名额 `T_size = target_size or capacity`；前窗合格数为 `E_f`，缺额 `D = max(0, T_size - E_f)`；回补预算 `B_eff = min(backfill_max, D)`。按原始排序扫描 `T`，候选必须同时满足：① 不在拦截集合（**已拦截茶批不得再入池**）；② 通过契合底线 `fit(o) >= min_fit_cosine`（默认取 `FusedCandidate.aroma_raw` 即茶香余弦，可切 `fused_score` 信号）；③ 已选回补数 `< B_eff`。
- **穷尽处置守恒**：每个原始候选恰好获得一种处置：`PUBLISHED_FRONT_WINDOW` / `PUBLISHED_BACKFILL` / `BLOCKED_IN_FRONT_WINDOW` / `BLOCKED_IN_TRUNCATED_TAIL` / `FIT_BELOW_FLOOR` / `TAIL_COMPLIANT_UNUSED`，且
  `N == published_front + published_backfill + blocked_front + blocked_tail + fit_below_floor + tail_compliant_unused`。
- **出榜概率严格归一**：对最终出榜序列的融合分做稳定 Softmax（先减 `max(x/T)`），并将末位概率残差修正为 `p_last = 1 - sum(p_1..p_{n-1})`，保证非空出榜 `sum(p) == 1.0`（内置左折叠 `sum` 精确相等）；无合格批次时概率为 `()`、总和 `0.0`，不做均匀兜底。
- **审计回执对照**：`SPRING_TEA_ROSTER_AUDIT_V1` 载荷同时包含原始候选、截断范围、逐批处置、拦截去向、概率向量与 `loss_view`（拦截数/漂移剔除数/未用合规余量/缺额），经 SHA-256 摘要以 `RCP-ROSTER-<digest12>` 持久化到 `recall_receipts`，缓存键沿用 `code+policy_digest+ban_version+query+standard+as_of` 规范（`code_version=spring-roster-0.1.0`）；标准对账回执的 `roster_audit` 字段内嵌同一谱系，保证既有 `eligible ∪ blocked == fused` 守恒断言不被破坏。
- **策略键**：`configs/recall_policy.json -> spring_roster`：`capacity`、`target_size`、`backfill_max`、`min_fit_cosine`、`fit_signal`、`probability_temperature`、`pool_top_k`、`enable_fit_floor`、`strict_probability_sum`；CLI `roster` 子命令与 `POST /api/recall/roster` 支持按请求覆盖。
