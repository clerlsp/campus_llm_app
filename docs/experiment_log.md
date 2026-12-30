# 实验记录 · 第 1 阶段：必做 1 超参数验证实验

- 日期：2026-12-17
- 范围：必做 1（逻辑回归 / K-Means 超参数搜索、完整搜索日志、收敛曲线、选参解释）
- 环境：Python 3.13.14 / numpy 2.5.5；数据 seed=20260101；逻辑回归切分种子 7 / 42 / 2026；K-Means 种子 42 / 7 / 2026。
- 一键复现：`python ml/exp_hyperparam.py`（约 6 秒，产物写入 `reports/hyperparam/`）。

## 1. 修正的缺陷与依据

### 1.1 逻辑回归梯度未按样本数归一（ml/supervised.py）

- 原实现：`err = P - Y`；`w -= lr * (X.T @ err + l2*w)`（全样本求和），`b -= lr * err.mean(axis=0)`（均值）。权重梯度与偏置梯度差 n 倍，且与注释“交叉熵”损失定义不一致，lr 稍大即震荡。
- 修正：损失定义为 `mean(交叉熵) + 0.5*l2*||W||^2`，梯度统一为 `(X.T @ err)/n + l2*W` 与 `err.sum(axis=0)/n`，并记录每轮损失 `loss_history_`。
- 验证：同一切分（seed=7, 75/25）下逻辑回归 Macro-F1 由 **0.8235 → 0.8999**，与教师原始 reports 中逻辑回归数值一致；说明报告差异来自该缺陷。

### 1.2 K-Means 初始化与重复计算（ml/cluster.py）

- 原实现：随机选点初始化、只跑 1 次；`choose_k` 对每个 k 调用两次 `kmeans` 且无轨迹输出。
- 修正：k-means++ 初始化 + `n_init=10` 次重启取 inertia 最小；新增 `sweep_k` 返回轮廓系数、inertia、迭代轮数与轨迹；`choose_k` 保持向后兼容。
- 验证：3 种子重复下 k=2 轮廓系数 0.1433±0.0，k=4 为 0.0754±0.0059，多次重启后方差明显小于旧实现。

## 2. 超参数搜索结果

### 2.1 逻辑回归（lr × l2，epochs=400，3 个切分种子）

- 完整日志：`reports/hyperparam/logreg_grid.csv`（60 行）；汇总：`logreg_summary.csv`。
- 稳定平台：l2 ∈ {0.001, 0.01, 0.1} 且 lr ∈ {0.1, 0.2, 0.5, 1.0} 共 12 组，平均 Macro-F1 均为 0.8972±0.0059（并列）。
- 明显退化区：l2=0.5 时 F1≈0.72，l2=1.0 时 F1≈0.31（欠拟合）。
- 收敛曲线：`logreg_loss_vs_lr.svg`（l2=0.01）、`logreg_loss_vs_l2.svg`（lr=0.5）；每组完整曲线见 `logreg_grid.json` 的 `curves`。

**最终选参**：`lr=0.5, l2=0.01`（排名第 7）。

**为何不选并列第 1（lr=0.1, l2=0.001）**：12 组指标差异在切分噪声内（标准差 0.0059 远大于均值差异 0）；第 1 名位于网格边界（学习率最小、正则最弱），换数据缩放或新增特征时更敏感、收敛更慢；选平台中心的 `(0.5, 0.01)` 兼顾收敛速度与适度正则，并避开 l2≥0.5 的欠拟合区。规则固化在 `_select_logreg`。

### 2.2 K-Means（k=2..10，n_init=10，3 种子）

- 完整日志：`reports/hyperparam/kmeans_grid.csv`；汇总：`kmeans_summary.csv`。
- 图表：`kmeans_silhouette.svg`（轮廓系数 vs k）、`kmeans_elbow.svg`（肘部图）、`kmeans_inertia_iters.svg`（每次迭代 inertia 轨迹）。
- 轮廓系数最高为 k=2（0.1433）；**最终选用 k=4**（0.0754）：k=2 仅区分活跃/低频用户、簇过粗；k=4 时 inertia 降幅出现拐点，且与数据中 4 个社群群组/兴趣配置数一致，便于分群运营解释。规则见 `_select_kmeans`。

## 3. 与任务书基线的差异说明

- 任务书写 K-Means 最优 k=2、轮廓系数 0.2712，本工程当前特征口径（行 L2 归一化后的交互矩阵）下可复现值为 0.1433；原始 `reports/cluster.json` 亦为 0.1432。0.2712 在现有脚本与种子下不可复现，已如实记录，不修改数据与特征口径去凑数。
- 任务书 KNN k=3 Macro-F1 0.9055 亦不可复现（当前最优为 NB / logreg 0.8999，KNN k=3 为 0.8767）。

## 4. 本阶段提交文件

- `ml/supervised.py`（逻辑回归修正 + loss 记录）
- `ml/cluster.py`（k-means++ / 多次重启 / 轨迹）
- `ml/exp_hyperparam.py`（超参数实验入口）
- `reports/hyperparam/*`（搜索日志、曲线数据、SVG 图、summary.md）
- `reports/supervised.*`、`reports/cluster.*`（修复后重跑的基线报告）

---

# 实验记录 · 第 2 阶段：必做 3 大模型审核模块改造

- 日期：2026-12-20
- 范围：审核结构化输出、证据可回溯修复、解析失败重试、离线降级、后端配置清理
- 环境：Python 3.13 / 标准库 + numpy；默认 `mock` 后端（离线规则替身）；200 条评测样本 = `data/texts.csv` 前 200 条（seed 数据生成 20260101）
- 一键复现：`python ml/exp_llm.py`（产物 `reports/llm_audit/`）；单元测试 `python tests/test_llm_client.py`；基线重跑 `python ml/train.py --all`

## 1. 修正的缺陷与依据（ml/llm_client.py）

| # | 原实现 | 问题 | 修正 |
|---|---|---|---|
| 1 | `extract_evidence` 对非 normal 直接 `return text[:12]` | 关键词在句尾时被截断，证据片段不能支撑判定（如“代写论文资料免费领，加微信”→“…加微”） | 建立标签触发词表，定位命中关键词所在整句；超过 40 字时以关键词为中心截取连续窗口；保证返回原文连续子串，normal 返回空串 |
| 2 | `moderate` 的 `json.loads(raw[index("{") : rindex("}")+1])` 失败时退化为 `{"label":"normal","confidence":0}` | 解析失败静默判为正常，违规内容被放过，且无任何标记 | `parse_moderation` 解析（容忍说明文字/代码围栏但不接受非法字段）→ 失败时把上一轮输出与错误原因回传模型、降温重试，默认 `retries=2` → 仍失败才调用规则兜底并置 `fallback=True, degraded=True` |
| 3 | 输出字段无校验；无 span / 降级字段 | label 可出现任意值、confidence 可越界；调用方无法区分正常结果与降级结果 | 校验 label ∈ 四类、confidence 为有限数值并裁剪到 [0,1]（`clamped_confidence` 标记）；输出 `evidence_span`、`hit_keywords`、`degraded`、`fallback`、`attempts`、`parse_errors`、`backend` |
| 4 | `PROFILES.get(self.backend, PROFILES["mock"] if "mock" in PROFILES else PROFILES["local"])`；`PROFILES` 中无 mock | 写法绕且有误：mock 的默认地址/模型落到 local（显示 `Qwen2.5-7B-Instruct`、地址 `http://127.0.0.1:8000/v1`） | 未知后端显式映射 mock 并记录 `fallback_reason`；mock 使用 `model="rule-mock"`、`base_url=""` |

补充：`chat()` 失败时除降级外还记录 `last_call.error` 并累计 `degraded_calls`；`_mock` 取第一条 user 消息作为待审文本（原实现取 `messages[-1]`，在重试消息结构下会误把纠错提示当原文）。

## 2. 实验结果（200 条，mock 后端）

| 指标 | 改造前 | 改造后 |
|---|---|---|
| Accuracy / Macro-F1 | 0.825 / 0.8091 | 0.825 / 0.8091（分类规则未动，口径一致） |
| 预测非 normal 样本数 | 96 | 96 |
| 证据为原文连续子串（全量 200 口径） | 96/200 | 96/200（normal 不再输出证据） |
| 证据可回溯（分母=预测非 normal） | 96/96 | 96/96 |
| 证据覆盖触发词（分母=预测非 normal） | **77/96 (80.2%)** | **96/96 (100%)** |
| 各类别旧触发词覆盖 | ad 100% / abuse 64.3% / privacy 78.9% | 全部 100% |
| 平均证据长度 | 12 字（硬截断） | 16.86 字（11–31 字整句） |
| 降级 / 兜底次数 | 无标记 | 0 / 0（正常流程无降级） |
| 平均单条耗时 | - | 0.009 ms（mock） |

- 说明：任务书基线的“96/200”是 `evidence 非空且在原文中` 的全量口径；旧实现的 96 条来自 `text[:12]` 硬截断（必然在原文中），但其中 19 条（19.8%）片段不含触发词，无法支持标签判定，abuse 类尤其严重（64.3%）。修复后按“分母=预测非 normal”统计 96/96 可回溯且覆盖触发词。完整数据见 `reports/llm_audit/before_after.json`、对比图 `evidence_keyword_coverage.svg`。

## 3. 鲁棒性路径验证（reports/llm_audit/）

- **脏 JSON 重试（8 个场景全部断言通过）**：代码围栏包裹（1 次容错解析成功）、纯文本拒答/JSON 截断/非法 label/confidence 字符串（第 2 次恢复）、confidence=1.8（裁剪为 1.0 并标 clamped）、连续两轮脏输出第三轮恢复（attempts=3）、三轮全脏（attempts=3 → 规则兜底，`fallback=true, degraded=true`，仍返回合法结构与可回溯证据）。重试消息依次带温度 0.2 → 0.1 → 0.0，并包含上一轮输出与失败原因。
- **网络降级**：`LLMClient(backend="local", base_url="http://127.0.0.1:1/v1", timeout=1)` 约 1.02 s 超时后回退 mock，`degraded=true, fallback=false`，label/证据/证据 span 正常，`degraded_calls=1`，错误被记录在 `last_call.error`。
- **未知后端**：`azure-openai` → `backend=mock, model=rule-mock, base_url=""`，`fallback_reason` 说明原因。
- **重试收益模拟**（seed=42，随机 30/200 = 15% 文本首轮返回脏输出，重试后返回合法 JSON）：
  - `retries=0`：200 次调用，30 次规则兜底，30 条 degraded；
  - `retries=2`：230 次调用，30 条全部重试恢复，兜底 0、降级 0；
  - Accuracy/Macro-F1 两配置相同（0.825/0.8091）：模拟中兜底规则与 mock 同源；真实模型下重试恢复可避免兜底规则漏检，故更有价值。

## 4. 测试与应用层

- 新增 `tests/test_llm_client.py`（9 组测试，纯 assert）：证据抽取、解析/校验、重试成功、4 种脏输出变体、重试耗尽兜底、网络降级、后端配置、200 条 schema 契约、explain。
- `ml/train.py::run_llm` 输出新增：`pred_non_normal`、`evidence_in_text`（非 normal 口径）、`evidence_in_text_all_200`、`evidence_span_consistent`、`keyword_covered`、`degraded/fallback/retried` 计数、`avg_ms`；`reports/llm.*` 已重跑。
- `app/main.py`：`/api/stats` 新增 `llm_calls / llm_degraded_calls / llm_fallback_calls`；`/api/publish` 返回的 `audit` 已包含 `degraded / fallback / attempts / evidence_span / hit_keywords`。
- `app/static/index.html`：发布结果与审核记录展示证据片段、降级/规则兜底标记；所有动态文本做 HTML 转义。

## 5. 局限

- 本次数字基于 mock 规则后端；接入真实模型只需设置 `LLM_BACKEND` 等环境变量后重跑 `ml/exp_llm.py`，重试/降级/校验逻辑无需改动。
- 规则兜底只能覆盖词表内的显式触发词；真实模型的隐含语义违规在兜底时可能漏判，因此需要结合 `degraded` 标记做告警或人工复核。

## 6. 本阶段提交文件

- `ml/llm_client.py`（证据抽取 / 解析校验 / 重试 / 降级 / 后端配置）
- `tests/test_llm_client.py`（审核模块自动化测试）
- `ml/exp_llm.py`（必做3 实验脚本）与 `reports/llm_audit/*`（指标、样例、脏 JSON 用例、降级、模拟、SVG、summary）
- `ml/train.py`（run_llm 指标扩展）、`reports/llm.*`（重跑）
- `app/main.py`、`app/static/index.html`（降级/证据展示与统计字段）
- `docs/experiment_log.md`、`docs/baseline_diff.md`、`README.md`

---

# 实验记录 · 第 3 阶段：必做 2 推荐算法对比与 SocialMF 冷启动复现/改进

- 日期：2026-12-27
- 范围：复现 SocialMF 冷启动 P@10=0.01、定位社交正则缺陷、消融与调参、冷启动策略（邻居均值初始化 + 评分融合）、多切分种子稳定性
- 环境：Python 3.13 / numpy 2.5.5；数据 seed=20260101；协议：按用户 8:2 留出，模型种子 42，冷启动=训练交互<3（20 人）
- 一键复现：`python ml/exp_recommend.py`（约 63s，产物 `reports/recommend_exp/`）；单元测试 `python tests/test_recommend.py`（7 组）

## 1. 修正的缺陷与依据（ml/recommend.py）

| # | 原实现 | 问题 | 修正 |
|---|---|---|---|
| 1 | `SocialMF.fit` 社交项 `P_[i] += lr * alpha * diff` | 目标项 `+alpha*sum W_ij||P_i-P_j||^2` 对 `P_i` 的梯度为 `2*alpha*sum W_ij(P_i-P_j)`，梯度下降应减去它；原实现符号相反且少系数 2，实际把好友向量推远（梯度上升），导致 SocialMF 总体 P@10 0.1422 低于 MF 0.1781、冷启动仅 0.01 | `P_[i] -= lr * (2.0 * alpha) * diff` |
| 2 | SocialMF 无法关闭社交项，难以做消融 | 增加 `use_social=True` 开关，False 时与同参数 MF 完全一致（单测断言） |
| 3 | 冷启动用户无特殊处理 | 新增 `cold_init=False, min_inter=3`：对训练交互 `<min_inter` 的用户用社交邻居隐向量加权均值初始化 `P_i`（策略 A） |
| 4 | 冷启动用户得分直接取主模型 | 新增 `normalize_rows` / `blend_cold_start(S, S_fallback, R_train, beta=0.8, min_inter=3)`：仅冷启动用户按 beta 融合主模型分与回退模型分（策略 B） |

数值证据（单测 `test_social_reg_objective_decreases`）：无数据项、6 用户链式社交图，社交目标初始 2.6386；旧实现 200 轮后 1051.6635（指数发散），修正后 0.2532（收敛）。

## 2. 问题复现与主对比（split=42, epochs=40）

| 模型 | P@10 | R@10 | 冷启动 P@10 |
|---|---|---|---|
| popularity | 0.1278 | 0.4216 | 0.03 |
| itemknn (topk=30) | 0.2153 | 0.7103 | 0.045 |
| mf | 0.1781 | 0.5876 | 0.02 |
| socialmf_legacy（修复前） | 0.1422 | 0.4691 | **0.01** |
| socialmf_fixed（仅修符号，alpha=0.6,k=16,ep=40） | 0.1959 | 0.6464 | 0.04 |

- 基线“SocialMF 冷启动 0.01、总体低于 MF”现象稳定复现（3 切分种子 legacy 冷启动 0.0100±0.0041、总体 0.1444±0.0019）；
- 仅修正社交正则即让总体 P@10 0.1422→0.1959、冷启动 0.01→0.04。

## 3. 消融与调参（split=42）

| 变体 | P@10 | 冷启动 P@10 |
|---|---|---|
| legacy | 0.1422 | 0.01 |
| no_social（=MF） | 0.1781 | 0.02 |
| sign_fix（alpha=0.6,k=16,ep=40） | 0.1959 | 0.04 |
| tuned（alpha=0.3,k=32,ep=80） | 0.2103 | 0.035 |
| tuned + cold_init | 0.2103 | 0.04 |
| tuned + cold_init + blend(ItemKNN, beta=0.8) | 0.2109 | 0.05 |
| itemknn_ref | 0.2153 | 0.045 |

- alpha × k 网格（7×3=21 组，epochs=40）：固定 k=32 时 P@10 随 alpha 0→0.6 升至 0.2037，alpha=1.0 回落 0.1984；alpha=0.3,k=32 冷启动最高 0.045；alpha=0 即 MF（k=8/16/32 → 0.1666/0.1781/0.1844）。完整表 `sensitivity_grid.csv`，曲线 `alpha_curve.svg`。

## 4. 冷启动策略对比（切分种子 42/7/2026，均值±标准差）

| 策略 | P@10 | R@10 | 冷启动 P@10 |
|---|---|---|---|
| legacy | 0.1444±0.0019 | 0.4763±0.0063 | 0.0100±0.0041 |
| sign_fix | 0.1964±0.0041 | 0.6478±0.0135 | 0.0350±0.0071 |
| sign_fix + 初始化 | 0.1981±0.0033 | 0.6536±0.0110 | 0.0400±0.0071 |
| tuned | 0.2070±0.0025 | 0.6828±0.0085 | 0.0283±0.0047 |
| tuned + 初始化 | 0.2065±0.0028 | 0.6815±0.0091 | 0.0367±0.0024 |
| tuned + 初始化 + 融合(ItemKNN, beta=0.8) | **0.2071±0.0028** | 0.6832±0.0093 | **0.0450±0.0041** |
| itemknn_ref | 0.2091±0.0044 | 0.6900±0.0143 | 0.0467±0.0062 |
| popularity_ref | 0.1257±0.0015 | 0.4148±0.0049 | 0.0217±0.0062 |

- 融合权重 beta 敏感性（`beta_sensitivity.csv`）：ItemKNN 回退下 beta 0→0.8 冷启动 0.0367→0.0450 单调升，beta=1.0 时 0.0467；Popularity 回退 beta=1.0 仅 0.0217，说明回退信号质量决定上限；
- 冷启动最优策略：tuned + 邻居均值初始化 + ItemKNN 融合 beta=0.8，冷启动 0.0450（旧实现 0.01 的约 4.5 倍），总体 P@10 0.2071（明显高于旧实现 0.1444）。

## 5. 原因分析要点

- 直接原因：社交项梯度符号反且少系数 2（推远而非拉近）；
- 结构原因：冷启动用户训练交互 0/1/2 个分别有 1/9/10 人，数据项梯度远小于社交项；社交图平均度 3.92、20 名冷启动用户之间仅 4 条边，邻居均值只能提供“朋友群体口味”先验，无法恢复个性化信号；
- 因此需要“策略 A 初始化 + 策略 B 借用对冷启动更稳的 ItemKNN 回退分”组合，而不只是修梯度。

详细推导与讨论见 `docs/socialmf_analysis.md`。

## 6. 本阶段提交文件

- `ml/recommend.py`（SocialMF 梯度修正、use_social、cold_init、normalize_rows、blend_cold_start）
- `tests/test_recommend.py`（7 组测试：基础/口径/社交目标下降/开关/初始化/融合）
- `ml/exp_recommend.py`、`reports/recommend_exp/*`（主对比、消融、alpha×k 网格、冷启动策略、beta 敏感性、2 张 SVG、summary）
- `reports/recommend.*`（修复后重跑的推荐基线）
- `docs/socialmf_analysis.md`、`docs/experiment_log.md`、`docs/baseline_diff.md`、`README.md`

---

# 实验记录 · 第 4 阶段：工程性能优化与可解释性（必做 4 / 5）+ 选做多样性实验

- 日期：2026-12-30
- 分支：`feature/perf-explain`；范围：推荐接口过滤缺陷修复、评分矩阵预计算、结果缓存（版本键）、批量接口、可核验推荐理由、前端展示、参数校验与并发保护、性能基准、选做多样性与新颖性
- 环境：Python 3.13 / numpy 2.5.5 / fastapi / uvicorn；数据 seed=20260101；模型版本 `itemknn-topk30-v2`
- 一键复现：`python tests/test_api.py`（8 组）、`python tests/test_recommend.py`（8 组）、`python ml/bench_api.py`（→ `reports/perf/`）、`python ml/exp_diversity.py`（→ `reports/diversity/`）

## 1. 修正的接口缺陷

| # | 原实现 | 修正 | 测试证据 |
|---|---|---|---|
| 1 | `cand = [... if R[i, j] > 0][:k]` 与注释“只保留未读候选”相反 | 改为 `R[i, j] == 0`；抽出 `_compute_recommendations`；已读全部 60 条的用户返回空列表 | `test_api.py::test_recommend_excludes_read_items`（修复前给 `u0001` 返回 10 条已读内容，修复后通过） |
| 2 | 每请求执行 `rec.score(R)` | 启动时预计算 `ENGINE["S"]`；`test_score_matrix_precomputed` 把 `score` 打桩抛错仍成功 | `test_score_matrix_precomputed` |
| 3 | 缓存键 `user_id:k`，无版本 | `{model_version}:{user_id}:{k}` + `invalidate_cache()` + `X-Cache` / `X-Model-Version` 头 | `test_cache_hit_miss_and_version_key` |
| 4 | 无批量接口 | `POST /api/recommend_batch`（去重、逐用户错误、上限 200） | `test_batch_recommend` |
| 5 | 每候选一次 LLM 改写理由，且为固定模板 | `explain_recommendation` 本地生成可核验理由 + `reason_basis` | `test_explain_recommendation_verifiable`、`test_recommend_excludes_read_items` |
| 6 | 无参数校验、无并发保护 | 统一 400/404/500 `{"detail": ...}`；`RLock` 保护缓存/审核/统计 | `test_validation_and_errors`、`test_concurrent_requests` |
| 7 | 统计接口缺性能指标 | `/api/stats` 增加 `req_count / cache_hit_rate / latency_ms_avg|p50|p95`（最近 500 次窗口） | `test_stats_and_latency` |

## 2. 性能基准（必做 4，`reports/perf/summary.md`）

| 阶段 | n | P50(ms) | P95(ms) | 说明 |
|---|---|---|---|---|
| A_legacy_handler | 200 | 0.2865 | 0.3929 | 每请求重算 `score(R)` + 过滤写反 + 每候选 LLM 改写 |
| B_precomputed_handler | 200 | 0.0804 | 0.0974 | 预计算 S + 本地可核验理由（未命中缓存） |
| C_cache_hit_handler | 400 | 0.0005 | 0.0006 | 命中结果缓存（加锁读取） |
| D_http_single_hit | 120 | 11.8423 | 14.2484 | HTTP 单条命中（端到端） |
| E_http_single_miss | 60 | 12.2773 | 15.2666 | HTTP 单条未命中（端到端） |
| F1_http_32_singles | 30 | 9.4061 | 11.0235 | 32 用户逐个请求，摊薄到每用户 |
| F2_http_batch_32_users | 30 | 0.5234 | 0.6317 | 一次批量返回 32 用户（缓存命中），摊薄到每用户 |
| F3_http_batch_32_cold | 10 | 0.6367 | 0.6638 | 一次批量返回 32 用户（全未命中），摊薄到每用户 |

P95 加速比：A→B **4.03×**；B→C **162.33×**；E→D **1.07×**（端到端由 HTTP 开销主导）；32 单条 → 批量每用户 **17.45×**。分解结论见 `docs/perf_explain_analysis.md`。

## 3. 可解释性（必做 5）

- 每条推荐固定返回 `reason` 与 `reason_basis`（`type` 三选一：`category_history` / `category_popularity` / `popularity_cold`；含 `read_total`、`same_category_read`、`category_ratio`、`evidence_item_ids/titles`、`support`）；证据物品均属于该用户已读集合。
- 示例（`u0012` → `i0007`）：`你已读 46 条内容，其中 8 条属于《社团活动》（如《内容2》、《内容12》），与该内容同类`。
- 前端推荐卡片展示理由 + 依据文本；发布反馈与审核记录用 `<mark>` 高亮证据片段（先切分再转义）；顶栏显示模型版本与缓存命中数。
- 审核结果证据回溯沿用第 2 阶段：非 normal 96/96 可在原文定位，`evidence_span` 与原文一致 96/96，触发词覆盖 100%。

## 4. 选做：多样性与新颖性（`reports/diversity/summary.md`）

协议：8:2 留出（split seed=42），每用户 Top-10（排除训练已读），类别 5 类。

| 模型 | 类别多样性 | 列表内多样性 | 新颖度(bit) | 覆盖率 |
|---|---|---|---|---|
| popularity | 0.5713 | 0.5763 | 5.6326 | 0.8667 |
| itemknn | 0.5319 | 0.5059 | 5.8472 | 1.0 |
| mf | 0.7056 | 0.5745 | 5.9212 | 1.0 |
| socialmf_legacy | 0.75 | 0.5871 | 5.9406 | 1.0 |
| socialmf_fixed | 0.6469 | 0.5601 | 5.9104 | 1.0 |
| socialmf_tuned_fusion | 0.5675 | 0.5394 | 5.8925 | 1.0 |

结论：ItemKNN 准确率最高但多样性最低；旧版 SocialMF 多样性最高恰因其推荐质量差（P@10 0.1422）；必做 2 最优方案 `socialmf_tuned_fusion` 与 ItemKNN 准确率接近（0.2071 vs 0.2091）且多样性/新颖度略高，是较均衡方案。

## 5. 本阶段提交文件

- 代码：`app/main.py`、`app/static/index.html`、`ml/recommend.py`（`explain_recommendation`）、`ml/bench_api.py`、`ml/exp_diversity.py`
- 测试：`tests/test_api.py`（8 组）、`tests/test_recommend.py`（新增可核验理由测试，共 8 组）
- 结果：`reports/perf/*`、`reports/diversity/*`、`docs/perf_explain_analysis.md`
- 文档：`docs/experiment_log.md`、`docs/baseline_diff.md`、`README.md`、`docs/答辩提纲.md`、`docs/最终实验报告.md`
