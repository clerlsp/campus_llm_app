# 修复前基线复跑与差异记录

复跑命令（工作目录为仓库根目录）：

```bash
python scripts/gen_data.py
python ml/train.py --all
```

- 环境：Python 3.13.14 / numpy 2.5.5，数据生成种子 20260101，训练切分种子 42（有监督为 seed=7）。
- 本次复跑产物保存在 `reports/baseline_rerun/`，未覆盖教师原始 `reports/`（原始 results 见本文件对照表）。

## 1. 与教师原始 reports / 任务书基线的差异

| 模块 | 本次复跑 | 原始 reports/ | 任务书 2.2 基线 |
|---|---|---|---|
| 有监督最优 | NB Macro-F1 0.8999；logreg 最高仅 0.8235 | logreg 0.8999（3 行） | KNN k=3，Macro-F1 0.9055 |
| 逻辑回归 L2 趋势 | l2=0.001→0.01 略升，0.1 下降 | 同述，但具体数值不一致 | “随 L2 增大先升后降” |
| K-Means | 最优 k=2，silhouette 0.1432 | 同左 | k=2，silhouette 0.2712 |
| MF | P@10 0.1781 | 0.1659 | 0.1709 |
| SocialMF | P@10 0.1422，冷启动 0.01 | 0.1569，冷启动 0.01 | 0.1528，冷启动 0.01 |
| ItemKNN | P@10 0.2153，冷启动 0.045 | 0.2153 / 0.045 | 0.2153 / 0.045 |
| 大模型审核 | Acc 0.825 / Macro-F1 0.8091 / 证据 96/200 | 同左 | 同左 |

结论：
1. `reports/supervised.json` 中逻辑回归三行结果与当前代码不可复现（同种子下 logreg 最高仅 0.8235），说明原始报告来自存在缺陷前的版本，或参数/实现已改动。
2. K-Means 轮廓系数 0.1432 与任务书 0.2712 差距较大，与 `ml/cluster.py` 的随机选点初始化 / 重复计算有关，属待改进缺陷。
3. MF / SocialMF 数值与原始 reports 存在小幅差异，但“SocialMF 冷启动 P@10 仅 0.01、低于 ItemKNN 0.045”的现象可稳定复现。
4. LLM 审核 Acc 0.825、Macro-F1 0.8091、证据 96/200 完全一致。

## 2. 本阶段已定位的缺陷（后续提交逐一修正）

| 文件 | 缺陷 | 位置 |
|---|---|---|
| ml/supervised.py | 逻辑回归权重梯度 `X.T @ err` 按全样本求和、偏置用 `err.mean`，两者不一致，lr 稍大即震荡，导致 Macro-F1 仅 0.83 | `LogisticRegression.fit` |
| ml/cluster.py | 随机选点初始化，无重启；`choose_k` 对每个 k 调用两次 `kmeans`，浪费计算且无法产出收敛轨迹 | `kmeans` / `choose_k` |
| ml/recommend.py | SocialMF 社交正则更新方向写成 `P_i += lr*alpha*diff`，与目标函数 `+alpha*sum W_ij ||P_i-P_j||^2` 的梯度方向相反，好友向量被推离而非拉近 | `SocialMF.fit` |
| ml/llm_client.py | `extract_evidence` 直接返回 `text[:12]`，覆盖了关键词命中结果，证据片段无法覆盖触发词 | `extract_evidence` |
| ml/llm_client.py | JSON 解析失败直接退化为 `normal, confidence=0`，无重试、无降级标记 | `LLMClient.moderate` |
| app/main.py | 推荐候选过滤条件 `R[i, j] > 0` 保留了已读内容，与注释“只保留未读候选”相反 | `recommend` |

（本文件仅记录事实，修复提交信息中会关联对应文件与验证方式。）

## 3. 修复进度（逐阶段更新）

| 缺陷 | 状态 | 阶段 / 证据 |
|---|---|---|
| 逻辑回归梯度未按样本数归一 | 已修复 | 第 1 阶段；Macro-F1 0.8235 → 0.8999（`reports/supervised.*`） |
| K-Means 随机初始化、重复计算 | 已修复 | 第 1 阶段；k-means++ + n_init=10 + 收敛轨迹（`reports/hyperparam/`） |
| `extract_evidence` 硬截断 `text[:12]` | 已修复 | 第 2 阶段；触发词覆盖 77/96 → 96/96（`reports/llm_audit/`） |
| `moderate` 解析失败静默判 normal、无重试/降级 | 已修复 | 第 2 阶段；重试 + 规则兜底 + `degraded/fallback`（`docs/experiment_log.md` 第 2 阶段） |
| 后端配置兜底落到 local、mock 模型名错误 | 已修复 | 第 2 阶段；mock 显示 `rule-mock`，未知后端显式映射 mock |
| SocialMF 社交正则梯度符号相反 | 已修复 | 第 3 阶段；`-= lr*2*alpha*diff`，冷启动 P@10 0.01→0.045（调参+初始化+融合，3 种子均值），见 `docs/socialmf_analysis.md` / `reports/recommend_exp/` |
| 推荐接口 `R[i, j] > 0` 保留已交互内容 | 已修复 | 第 4 阶段；改为 `R[i, j] == 0`，`tests/test_api.py::test_recommend_excludes_read_items`（修复前失败→通过） |
| 每次请求重算评分矩阵、缓存键缺模型版本、无批量接口 | 已优化 | 第 4 阶段；启动时预计算 `S`；缓存键 `{model_version}:{user_id}:{k}`；新增 `/api/recommend_batch`；`reports/perf/summary.md` |
| 推荐理由为固定模板、无依据，且每候选调用一次 LLM 改写 | 已修复 | 第 4 阶段；`recommend.explain_recommendation` 返回可核验 `reason_basis`，理由本地生成（`docs/perf_explain_analysis.md`） |
| 接口无参数校验、缓存/审核记录无并发保护 | 已修复 | 第 4 阶段；统一 400/404/500 错误结构 + `RLock`；`test_validation_and_errors` / `test_concurrent_requests` |
