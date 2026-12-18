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
