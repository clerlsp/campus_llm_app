#!/usr/bin/env bash
# 一键复现全部实验与测试（数据生成 -> 基线 -> 各必做/选做实验 -> 单元测试）
set -e
cd "$(dirname "$0")/.."
python scripts/gen_data.py
python ml/train.py --all
python ml/exp_hyperparam.py
python ml/exp_llm.py
python ml/exp_recommend.py
python ml/bench_api.py
python ml/exp_diversity.py
python tests/test_llm_client.py
python tests/test_recommend.py
python tests/test_api.py
echo "全部实验与测试已完成：reports/ 下为基线、超参数、审核、推荐、性能、多样性结果"
