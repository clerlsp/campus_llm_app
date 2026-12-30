# 第 4 阶段：工程性能优化与可解释性（必做 4 / 5）

- 日期：2026-12-30
- 涉及文件：`app/main.py`、`app/static/index.html`、`ml/recommend.py`、`ml/bench_api.py`、`tests/test_api.py`、`reports/perf/`
- 一键复现：
  - `python tests/test_api.py`（8 组接口层测试）
  - `python tests/test_recommend.py`（8 组推荐测试）
  - `python ml/bench_api.py`（性能基准 → `reports/perf/`）

## 1. 修正的缺陷（与注释不一致的实现）

| # | 原实现 | 问题 | 修正 | 验证 |
|---|---|---|---|---|
| 1 | `app/main.py::recommend`：`cand = [j for j in np.argsort(S[i])[::-1] if R[i, j] > 0][:k]` | 注释写“过滤掉已交互内容、只保留未读候选”，条件却写成 `> 0`，把已读内容当推荐返回（冒烟时给 `u0001` 返回了 10 条已读内容） | 改为 `R[i, j] == 0`；把计算抽为 `_compute_recommendations` | `test_recommend_excludes_read_items`（修复前失败，修复后通过；已读全部 60 条的重度用户返回空列表） |
| 2 | 每次请求都执行 `S = ENGINE["rec"].score(R)` | 评分矩阵只依赖静态交互矩阵，请求内重复做相似度传播是纯浪费 | `startup` 时预计算 `ENGINE["S"] = rec.score(R)` 并复用；未走 startup 时兜底现算 | `test_score_matrix_precomputed`（把 `score` 打桩为抛异常，请求仍成功） |
| 3 | 缓存键 `f"{user_id}:{k}"` | 不含模型版本/参数，换算法或过滤口径后会返回旧结果 | 缓存键改为 `f"{model_version}:{user_id}:{k}"`，`MODEL_VERSION = itemknn-topk30-v2`；提供 `invalidate_cache()`；响应头 `X-Cache`/`X-Model-Version`/`X-Elapsed-Ms` | `test_cache_hit_miss_and_version_key` |
| 4 | 无批量接口 | 多用户场景只能逐个请求，重复承担 HTTP 与序列化开销 | 新增 `POST /api/recommend_batch`：复用单用户缓存；重复用户去重；无效用户进 `errors` 而非整体失败；批量上限 200 | `test_batch_recommend` |
| 5 | 每个候选调用一次 `ENGINE["llm"].explain(...)` 改写理由，且理由为固定模板句（“与你关注方向相近的《X》内容”） | 无可核验依据；接真实大模型时一个请求触发 k 次 LLM 调用，延迟不可控 | 新增 `recommend.explain_recommendation`：只引用训练交互统计（已读总数、同类已读数、证据物品、全站已读人数），本地生成；接口返回 `reason` + `reason_basis` | `test_explain_recommendation_verifiable`、`test_recommend_excludes_read_items` |
| 6 | 无输入校验、缓存/审核记录无并发保护 | 非法 k/limit/text 类型未拦截；uvicorn 线程池并发下可能重复计算或计数丢失 | 校验 k∈[1,50]、批量≤200、text 为字符串且 4~2000 字、limit∈[1,200]；统一 400/404 `{"detail": ...}` 与 500 兜底；`threading.RLock` 保护缓存/审核/统计 | `test_validation_and_errors`、`test_concurrent_requests`（8 线程 40 请求，命中+未命中=40，缓存条目=4） |

## 2. 缓存与批处理设计

- **评分矩阵预计算**：`ItemKNN(topk=30).fit(R)` 与 `score(R)` 只在启动时做一次，结果 `ENGINE["S"]`（320×60）常驻内存；初始化耗时可在 `/api/stats` 的 `warm_sec` 查看。
- **结果缓存**：`cache[(model_version, user_id, k)] -> list[dict]`；同一用户同一 k 第二次请求直接命中；缓存键含版本，算法/参数/口径改动只需改 `MODEL_VERSION`。缓存无 LRU 淘汰，但取值上界为 320 用户 × 50 个 k，规模可控（课程场景）。
- **线程安全**：`_recommend_cached` 全程持锁（`RLock`），保证并发下同一键不重复计算；审核记录追加、统计读取同样加锁。
- **批量接口**：`POST /api/recommend_batch`，请求 `{"user_ids": [...], "k": 10}`，响应包含 `model_version / k / count / cache_hits / latency_ms / results / errors`；内部逐个调用 `_recommend_cached`，共享单用户缓存，所以“先单条后批量”与“先批量后单条”都会互相命中。

## 3. 可核验推荐理由（必做 5）

`recommend.explain_recommendation(user_idx, item_idx, R_train, categories, titles, top_evidence=2)` 返回 `{reason, basis}`，`basis` 字段固定：

| 字段 | 含义 |
|---|---|
| `type` | `category_history`（已读同类）/ `category_popularity`（有已读但无同类，回退热度）/ `popularity_cold`（冷启动无已读） |
| `category` | 被推荐内容类别 |
| `read_total` | 用户已读总数（`R_train[i] > 0` 计数） |
| `same_category_read` | 已读中与候选同类的条数 |
| `category_ratio` | `same_category_read / read_total`（保留 4 位） |
| `evidence_item_ids` / `evidence_titles` | 同类已读证据物品（最多 2 条），必属于该用户已读集合 |
| `support` | 同类已读数（`category_history`）或全站已读人数（回退分支） |

真实样例（`u0012` 的 Top-1 推荐 `i0007`，类别《社团活动》）：`"你已读 46 条内容，其中 8 条属于《社团活动》（如《内容2》、《内容12》），与该内容同类"`，`basis.type=category_history`、`read_total=46`、`same_category_read=8`、`category_ratio=0.1739`、`evidence_item_ids=["i0002","i0012"]`、`support=8`（数据集中的物品标题即“内容N”占位符）。测试中抽检 30+ 个（用户, 候选）组合，逐条核对 `read_total`、`same_category_read` 与证据物品均在已读集合内。

前端（`app/static/index.html`）：
- 推荐卡片在理由下方展示 `basisText`：同类依据显示“已读 N 条中 M 条属于《类别》（占比 x%）· 证据：《标题》…”，回退分支显示“回退全站热度（K 人已读）”；
- 审核记录表与发布反馈把证据片段用 `<mark>` 高亮（`hl()` 先按证据位置切分再转义，避免 XSS）；
- 顶栏显示模型版本与缓存命中数。

## 4. 性能基准结果（必做 4）

脚本 `ml/bench_api.py`，协议：32 个至少有 10 条未读内容的用户（`u0012` 等），k=10；handler 级重复 200 次，HTTP 命中 120 次、未命中 60 次，单条序列/批量各 30 次；模型版本 `itemknn-topk30-v2`。数据来自 `reports/perf/summary.md` / `latency.csv`：

| 阶段 | 路径 | n | P50(ms) | P95(ms) | 均值(ms) | 说明 |
|---|---|---|---|---|---|---|
| A_legacy_handler | handler | 200 | 0.2865 | 0.3929 | 0.3007 | 每请求重算 `score(R)` + 过滤写反 + 每候选 LLM 改写 |
| B_precomputed_handler | handler | 200 | 0.0804 | 0.0974 | 0.0811 | 预计算 S + 过滤修正 + 本地可核验理由，未命中缓存 |
| C_cache_hit_handler | handler | 400 | 0.0005 | 0.0006 | 0.0005 | 命中结果缓存（加锁读取），不含 HTTP |
| D_http_single_hit | http | 120 | 11.8423 | 14.2484 | 8.9675 | HTTP 单条缓存命中（端到端） |
| E_http_single_miss | http | 60 | 12.2773 | 15.2666 | 8.7216 | HTTP 单条未命中（每次先清缓存） |
| F1_http_32_singles | http | 30 | 9.4061 | 11.0235 | 8.6573 | 32 用户逐个请求（摊薄到每用户） |
| F2_http_batch_32_users | http | 30 | 0.5234 | 0.6317 | 0.5071 | 一次批量返回 32 用户（缓存命中，摊薄到每用户） |
| F3_http_batch_32_cold | http | 10 | 0.6367 | 0.6638 | 0.6073 | 一次批量返回 32 用户（全部未命中，摊薄到每用户） |

**P95 加速比**：
- 原始实现 → 预计算评分矩阵 + 本地可核验理由（handler）：**4.03×**（0.3929 → 0.0974 ms）
- 未命中 → 命中结果缓存（handler）：**162.33×**（0.0974 → 0.0006 ms）
- HTTP 未命中 → HTTP 命中（端到端）：**1.07×**（15.27 → 14.25 ms，HTTP/连接开销占主导）
- 32 用户逐个请求 → 一次批量（每用户摊薄 P95）：**17.45×**（11.02 → 0.63 ms）

**P95 耗时分解结论**：
1. 算法层：原实现每请求重算 `score(R)`（约 0.28 ms/次）且每条候选调用一次 LLM 改写，handler P95 0.39 ms；预计算 + 本地可核验理由后 0.097 ms，缓存命中后 0.0006 ms（微秒级）。
2. 框架层：单条 HTTP 端到端约 9~15 ms，其中 handler 仅 0.001~0.08 ms，说明主要开销在新建连接、uvicorn 请求解析与 JSON 序列化。因此“缓存命中”对单条端到端收益有限（1.07×），真正有效的是**减少请求次数**：批量接口把 32 用户 32 次请求合并为 1 次，每用户摊薄 P95 降到 0.63 ms，提升 17.45×。
3. 批量全未命中（F3，0.66 ms/用户）与命中（F2，0.63 ms/用户）差距很小：批量场景下首次计算成本已被摊薄，说明预计算评分矩阵把单用户计算压到足够低。
4. 注：以上为本机回环、离线 mock 后端、单进程 uvicorn 的测量结果，不代表真实并发与网络环境；数字随机器负载有波动，复跑 `ml/bench_api.py` 会覆盖 `reports/perf/`。

## 5. 局限与后续可做

- 缓存无 TTL/LRU 淘汰：若引入新内容/新交互，需要调用 `invalidate_cache()` 并递增 `MODEL_VERSION` 后重建；当前数据静态，未触发失效路径。
- 批量接口串行循环计算，未做向量化/多线程并行；在 200 上限内响应仍为亚毫秒级（摊薄）。
- 推荐理由只覆盖“同类已读”与“热度回退”两类可核验依据；对“相似物品协同过滤”来源（ItemKNN 的共现邻居）尚未在理由中列出具体相似物品，可作为后续增强（需把 `itemknn` 相似度矩阵暴露给解释模块）。
- 性能基准未含真实大模型后端：mock 下 `explain` 不访问网络；接真实模型时已通过“移除每候选 LLM 调用”避免 k 次网络往返。
- 自动化测试仅用标准库 + 真实 uvicorn 子线程，无 pytest/httpx 依赖；8 组接口测试 + 8 组推荐测试 + 9 组审核测试均直接 `python tests/xxx.py` 运行。
