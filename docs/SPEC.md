# SPEC · 名优春茶产地多路召回与农残禁售联动规格契约

## 1. 模块依赖与 DAG 规范

跨子包仅允许导入 `contracts.py`、`service.py` 或 `__init__.py` 公开门面，依赖拓扑严格单向：

1. 基础设施层：`core/tea_sqlite.py`（SQLite WAL 模式与版本表）
2. 底层召回与封仓层：`cultivar_bm25_lane`、`aroma_vec_lane`、`warehouse_ban_sync`
3. 融合与拦截层：`tea_rank_fuser` -> `pesticide_hold_gate`
4. 纠偏与对账层：`lot_click_debiaser` -> `tea_recall_receipt`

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
