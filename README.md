> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# tea_batch_recall · 名优春茶产地多路召回与农残抽检禁售履约联动

基于 **Python 3.11 纯标准库** 构建的纯后端搜索与履约联动引擎，面向名优春茶产区采买场景，将多路召回（BM25 稀疏检索 + 12 维茶香余弦向量检索）、Welford 在线标准化与 RRF 秩融合、农残抽检封仓乐观锁版本同步、履约硬拦截闸门、IPS 点击位置纠偏以及召回对账凭证串联为严格无环的 7 子包工程。

## 目录结构

- `src/tea_batch_recall/core/tea_sqlite.py`：SQLite WAL 持久化层，管理农残封仓版本表、IPS 纠偏快照与召回对账凭证。
- `src/tea_batch_recall/cultivar_bm25_lane/`：品种、产区、采摘等级多字段加权 BM25 检索（含平滑正 IDF）。
- `src/tea_batch_recall/aroma_vec_lane/`：12 维感官茶香余弦相似度检索与零范数向量保护。
- `src/tea_batch_recall/tea_rank_fuser/`：Welford 单趟方差 Z-Score 归一化、RRF 秩融合、稳定 Softmax 与空正样本保护的 NDCG/MRR 评测。
- `src/tea_batch_recall/warehouse_ban_sync/`：农残封仓版本乐观锁发布、半开区间重叠告警与优先级确定性规则仲裁。
- `src/tea_batch_recall/pesticide_hold_gate/`：按激活封仓版本与买家农残标准执行硬拦截，输出可选池与拦截单。
- `src/tea_batch_recall/lot_click_debiaser/`：位置检验倾向估计与截断 IPS/SNIPS 点击纠偏重排。
- `src/tea_batch_recall/tea_recall_receipt/`：阶段图环检测、上游摘要缓存失效键与数量守恒核验。
- `src/tea_batch_recall/cli.py`：命令行工具（`demo` / `degraded` / `recall` / `ban-sync`）。
- `src/tea_batch_recall/server.py`：标准库 `ThreadingHTTPServer` JSON API 服务。

## 快速运行

```bash
# 运行全部单元测试（Python 3.11 标准库 unittest）
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 运行正常采买与农残拦截演示
PYTHONPATH=src python3 -m tea_batch_recall.cli --db /tmp/tea_demo.db demo

# 运行退化与边界场景演示（零范数向量、空相关集、重叠封仓、陈旧版本拒绝）
PYTHONPATH=src python3 -m tea_batch_recall.cli --db /tmp/tea_deg.db degraded

# 运行欧标高拦截下的容量截断 + 契合底线受限回补 + 严格概率 + 谱系审计场景
PYTHONPATH=src python3 -m tea_batch_recall.cli --db /tmp/tea_roster.db roster
# 可选覆盖：--capacity 6 --backfill-max 3 --min-fit-cosine 0.42 --standard eu_export

# 春茶出榜回补 HTTP 接口（场景封仓需先 POST /api/bans/sync 或使用 roster CLI）
curl -s -X POST http://127.0.0.1:8000/api/recall/roster -H 'Content-Type: application/json' \
  -d '{"query_text":"明前 西湖 龙井 栗香","buyer_standard":"eu_export","as_of_ts":1775356800,"roster_policy":{"capacity":6,"backfill_max":3,"min_fit_cosine":0.42}}'

# 启动容器化 HTTP 服务（映射宿主机 18407 端口）
docker compose up --build -d
curl -s http://127.0.0.1:18407/healthz
curl -s http://127.0.0.1:18407/routes
```
