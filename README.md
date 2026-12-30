# 校园社群大模型推荐与内容审核平台（课程综合项目基线代码）

本代码包是《人工智能》课程综合项目的**起点工程**：可以离线跑通，但故意留了若干与注释不一致的实现，
需要两人一组在两周内完成功能完善、算法超参数实验与大模型模块改造，并据此撰写实验报告。

## 1. 环境

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt      # 仅 numpy / fastapi / uvicorn
```

大模型后端默认 `mock`（纯离线规则实现），无 GPU、无网络也能跑通全部流程。
接入国内开源大模型时改环境变量即可，代码无需改动：

```bash
# 本地 vLLM 部署 Qwen2.5-7B-Instruct
export LLM_BACKEND=local LLM_BASE_URL=http://127.0.0.1:8000/v1 LLM_MODEL=Qwen2.5-7B-Instruct

# 本地 Ollama
export LLM_BACKEND=ollama LLM_MODEL=qwen2.5:7b

# 阿里云百炼（Qwen 系列，OpenAI 兼容模式）
export LLM_BACKEND=dashscope LLM_API_KEY=sk-xxx

# DeepSeek（开源权重 + 官方 API）
export LLM_BACKEND=deepseek LLM_API_KEY=sk-xxx

# 智谱 GLM 系列
export LLM_BACKEND=zhipu LLM_API_KEY=sk-xxx
```

## 2. 一键复现

```bash
python scripts/gen_data.py                 # 生成 D1/D2/D3 数据集到 data/
python ml/train.py --all                   # 跑全部基线, 结果写入 reports/
python ml/exp_hyperparam.py                # 必做1 超参数实验 -> reports/hyperparam/
python ml/exp_llm.py                       # 必做3 审核模块改造实验 -> reports/llm_audit/
python ml/exp_recommend.py                 # 必做2 SocialMF 冷启动复现与改进实验 -> reports/recommend_exp/
python ml/bench_api.py                     # 必做4 性能基准（缓存/批处理 P50/P95 分解） -> reports/perf/
python ml/exp_diversity.py                 # 选做 多样性与新颖性对比 -> reports/diversity/
python tests/test_llm_client.py            # 审核模块单元测试（证据/解析/重试/降级）
python tests/test_recommend.py             # 推荐算法单元测试（含社交正则梯度/冷启动/融合/可核验理由）
python tests/test_api.py                   # 接口层端到端测试（过滤/缓存/批量/校验/并发/主流程）
python app/main.py                         # 打开 http://127.0.0.1:8000
# 或一次性复现全部实验与测试（macOS/Linux/Git Bash）:
bash scripts/run_all.sh
```

## 3. 目录

```
ml/data.py          数据加载、矩阵构建、切分
ml/supervised.py    逻辑回归 / KNN / 高斯朴素贝叶斯 / CART 决策树
ml/cluster.py       K-Means 与轮廓系数
ml/recommend.py     Popularity / ItemKNN / MF / SocialMF 与 P@K、R@K、冷启动指标
ml/llm_client.py    国内开源大模型统一调用层（mock / local / ollama / dashscope / deepseek / zhipu）
ml/train.py         基线实验入口
ml/exp_hyperparam.py 必做1 超参数验证实验（逻辑回归网格搜索 / K-Means 多 k 对比 + 收敛曲线）
ml/exp_llm.py       必做3 审核模块改造实验（改造前后指标 / 脏 JSON 重试 / 降级 / 证据对比）
ml/exp_recommend.py 必做2 推荐实验（旧实现复现 / 消融 / alpha×k 敏感性 / 冷启动策略与 beta 敏感性）
tests/test_llm_client.py 审核模块单元测试（仅标准库，直接 python 运行）
tests/test_recommend.py  推荐算法单元测试（社交目标下降 / 开关退化 / 冷启动初始化与融合 / 可核验理由）
tests/test_api.py   接口层端到端测试（推荐过滤 / 缓存版本键 / 批量接口 / 参数校验 / 并发 / 主流程）
ml/bench_api.py     必做4 性能基准：原始实现/预计算/缓存命中/HTTP/批量 五阶段 P50/P95 分解
ml/exp_diversity.py 选做实验：Top-10 类别多样性、列表内多样性、新颖度与覆盖率对比
app/main.py         FastAPI 后端（登录 / 发布 / 推荐流 / 审核记录 / 批量推荐 / 性能统计）
app/static/         前端页面（推荐理由依据 / 审核证据高亮 / 降级标记 / 缓存与模型版本）
scripts/gen_data.py 数据生成
reports/            基线实验结果（JSON + Markdown）
reports/hyperparam/ 必做1 搜索日志、选参结果与 SVG 曲线（python ml/exp_hyperparam.py 生成）
reports/llm_audit/  必做3 审核改造实验产物、对比图与 summary.md（python ml/exp_llm.py 生成）
reports/recommend_exp/ 必做2 推荐实验产物（主对比/消融/敏感性/冷启动策略/图/summary.md）
reports/perf/       必做4 性能基准（latency.csv / summary.json / summary.md / latency_p95.svg）
reports/diversity/  选做 多样性实验（diversity_metrics.csv / summary.md / 2 张 SVG）
docs/实验任务书.md   任务书源文件
docs/baseline_diff.md / docs/experiment_log.md  基线差异记录与分阶段实验记录
docs/socialmf_analysis.md  SocialMF 冷启动根因分析与改进记录
docs/perf_explain_analysis.md  性能优化与可解释性分析（缺陷修正/缓存设计/P95 分解）
docs/最终实验报告.md / docs/答辩提纲.md  全阶段汇总报告与演示答辩提纲
```

## 4. 注意

- 报告中出现的每个数字，都应能由 `reports/` 下对应脚本与随机种子复现。
- 代码中若干处实现与注释不一致，属于项目任务的一部分，请自行定位并在报告中说明修正依据。
- 本项目数据全部由 `scripts/gen_data.py` 合成，禁止替换为公开数据集冒充自建数据。