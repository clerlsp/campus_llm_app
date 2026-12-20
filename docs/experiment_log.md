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
