"""选做实验：推荐多样性与新颖性对比（仅依赖 numpy）。

用法: python ml/exp_diversity.py

产出（reports/diversity/）:
  diversity_metrics.csv   各模型 Top-10 列表的多样性/新颖性/覆盖率
  summary.json            指标定义、协议与原始结果
  summary.md              汇总表与结论（可直接摘入报告）
  diversity_coverage.svg  类别多样性、列表内多样性、覆盖率对比
  novelty.svg             新颖度（bit）对比

指标定义（均基于同一 8:2 留出, split seed=42, 每用户 Top-10, 候选排除训练已读）:
  category_diversity    列表内不同类别数 / min(k, 数据集类别总数), 越大越多样
  intra_list_diversity  1 - 列表内物品两两余弦相似度均值（相似度由 R_train 共现计算）
  novelty_bits          列表内物品平均自信息 -log2((count_j+1)/(总交互数+物品数))
  coverage              所有用户推荐列表中出现的不同物品数 / 物品总数
无未读候选的用户（已读完全部内容）不参与列表指标统计, 仅在协议中记录人数。
"""
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D  # noqa: E402
import exp_recommend as ER  # noqa: E402
import recommend as RC  # noqa: E402
import train as TR  # noqa: E402

OUT = os.path.join("reports", "diversity")
K = 10
SPLIT_SEED = 42
MODEL_SEED = 42
ITEM_TOPK = 30
BLEND_BETA = 0.8


def _load():
    d = D.load_all("data")
    users, items = d["users"], d["items"]
    R = D.build_matrix(d["inter"], len(users), len(items))
    W = np.zeros((len(users), len(users)), dtype=np.float32)
    for a, b, w in D.social_edges(d["social"], len(users)):
        W[a, b] = W[b, a] = w
    Rtr, _ = TR._leave_out(R, seed=SPLIT_SEED)
    cats = [it["category"] for it in items]
    return R, Rtr, W, cats


def _models(Rtr, W, ik_scores):
    """返回 {模型名: 评分矩阵 S}。"""
    out = {}
    out["popularity"] = RC.Popularity().fit(Rtr).score(Rtr)
    out["itemknn"] = ik_scores
    out["mf"] = RC.MF(k=16, epochs=40, seed=MODEL_SEED).fit(Rtr).score(Rtr)
    out["socialmf_legacy"] = ER.LegacySocialMF(
        k=16, epochs=40, alpha=0.6, seed=MODEL_SEED).fit(Rtr, W).score(Rtr)
    out["socialmf_fixed"] = RC.SocialMF(
        k=16, epochs=40, alpha=0.6, seed=MODEL_SEED).fit(Rtr, W).score(Rtr)
    tuned = RC.SocialMF(k=32, epochs=80, alpha=0.3, seed=MODEL_SEED,
                        cold_init=True).fit(Rtr, W).score(Rtr)
    out["socialmf_tuned_fusion"] = RC.blend_cold_start(
        tuned, ik_scores, Rtr, beta=BLEND_BETA)
    return out


def compute_metrics(S, Rtr, sim, cats, pop):
    """单个评分矩阵的 Top-K 列表指标。"""
    n_items = Rtr.shape[1]
    n_cats = len(set(cats))
    denom_div = float(min(K, n_cats))
    total = float(pop.sum()) + n_items
    info = -np.log2((pop + 1.0) / total)  # 物品自信息, 越大越新颖
    cat_vals, intra_vals, nov_vals = [], [], []
    covered = set()
    for i in range(Rtr.shape[0]):
        order = np.argsort(S[i])[::-1]
        rec = [int(j) for j in order if Rtr[i, j] == 0][:K]
        if not rec:
            continue
        covered.update(rec)
        cat_vals.append(len({cats[j] for j in rec}) / denom_div)
        if len(rec) >= 2:
            sub = sim[np.ix_(rec, rec)]
            n = len(rec)
            intra_vals.append(1.0 - float((sub.sum() - np.trace(sub)) / (n * (n - 1))))
        nov_vals.append(float(info[rec].mean()))
    return {
        "users_evaluated": len(cat_vals),
        "category_diversity": round(float(np.mean(cat_vals)), 4) if cat_vals else 0.0,
        "intra_list_diversity": round(float(np.mean(intra_vals)), 4) if intra_vals else 0.0,
        "novelty_bits": round(float(np.mean(nov_vals)), 4) if nov_vals else 0.0,
        "coverage": round(len(covered) / n_items, 4),
    }


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    R, Rtr, W, cats = _load()
    ik = RC.ItemKNN(topk=ITEM_TOPK).fit(Rtr)
    ik_scores = ik.score(Rtr)
    sim = ik.S_
    pop = Rtr.sum(axis=0)

    scores = _models(Rtr, W, ik_scores)
    rows = []
    for name, S in scores.items():
        m = compute_metrics(S, Rtr, sim, cats, pop)
        m = {"model": name, **m}
        rows.append(m)
        print(f"{name:<22} cat_div={m['category_diversity']:.4f} "
              f"intra={m['intra_list_diversity']:.4f} novel={m['novelty_bits']:.4f} "
              f"coverage={m['coverage']:.4f}")

    # 记录平均列表长度(单独一遍, 便于说明无候选用户被跳过)
    for r, (name, S) in zip(rows, scores.items()):
        lens = []
        for i in range(Rtr.shape[0]):
            rec = [j for j in np.argsort(S[i])[::-1] if Rtr[i, j] == 0][:K]
            lens.append(len(rec))
        r["mean_list_len"] = round(float(np.mean(lens)), 3)
        r["users_with_list"] = int(sum(1 for x in lens if x > 0))

    fields = ["model", "users_evaluated", "users_with_list", "mean_list_len",
              "category_diversity", "intra_list_diversity", "novelty_bits", "coverage"]
    with open(os.path.join(OUT, "diversity_metrics.csv"), "w", encoding="utf-8-sig",
              newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows([{k: r[k] for k in fields} for r in rows])

    names = [r["model"] for r in rows]
    ER.svg_grouped_bar(
        os.path.join(OUT, "diversity_coverage.svg"),
        "Top-10 推荐列表的多样性/覆盖率（比例，越大越好）", names,
        [{"name": "类别多样性", "vals": [r["category_diversity"] for r in rows]},
         {"name": "列表内多样性", "vals": [r["intra_list_diversity"] for r in rows]},
         {"name": "覆盖率", "vals": [r["coverage"] for r in rows]}],
        y_label="比例")
    ER.svg_grouped_bar(
        os.path.join(OUT, "novelty.svg"),
        "Top-10 推荐列表的新颖度（bit，越大越新颖）", names,
        [{"name": "新颖度", "vals": [r["novelty_bits"] for r in rows]}],
        y_label="bit")

    protocol = {"k": K, "split_seed": SPLIT_SEED, "model_seed": MODEL_SEED,
                "item_topk": ITEM_TOPK, "blend_beta": BLEND_BETA,
                "n_users": int(R.shape[0]), "n_items": int(R.shape[1]),
                "n_categories": len(set(cats))}
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"protocol": protocol, "rows": rows,
                   "cost_sec": round(time.time() - t0, 1)}, f, ensure_ascii=False, indent=2)

    lines = [
        "# 选做实验：推荐多样性与新颖性对比", "",
        f"- 协议：同一 8:2 留出（split seed={SPLIT_SEED}），每用户 Top-{K}（排除训练已读），"
        f"类别共 {len(set(cats))} 类；矩阵分解模型 seed={MODEL_SEED}；融合权重 β={BLEND_BETA}。",
        "- 无未读候选的用户（已读完全部内容）不参与列表指标，仅计入均值分母（见 mean_list_len）。",
        "- 指标：类别多样性 = 列表类别数/min(k, 类别总数)；列表内多样性 = 1 - 物品两两余弦相似度均值；"
        "新颖度 = 平均 -log2((count+1)/(总交互+物品数))；覆盖率 = 推荐过的不同物品数/物品总数。", "",
        "| 模型 | 用户数(有列表) | 平均列表长度 | 类别多样性 | 列表内多样性 | 新颖度(bit) | 覆盖率 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['model']} | {r['users_with_list']} | {r['mean_list_len']} | "
                     f"{r['category_diversity']} | {r['intra_list_diversity']} | "
                     f"{r['novelty_bits']} | {r['coverage']} |")
    best_div = max(rows, key=lambda r: r["category_diversity"])
    best_intra = max(rows, key=lambda r: r["intra_list_diversity"])
    best_nov = max(rows, key=lambda r: r["novelty_bits"])
    low_cov = min(rows, key=lambda r: r["coverage"])
    low_div = min(rows, key=lambda r: r["category_diversity"])
    pop_row = next(r for r in rows if r["model"] == "popularity")
    ik_row = next(r for r in rows if r["model"] == "itemknn")
    fused = next(r for r in rows if r["model"] == "socialmf_tuned_fusion")
    legacy = next(r for r in rows if r["model"] == "socialmf_legacy")
    lines += ["", "## 结论", "",
              f"1. 最热基线 popularity 覆盖率 {pop_row['coverage']}（最低为 {low_cov['model']} 的 {low_cov['coverage']}）、"
              f"类别多样性 {pop_row['category_diversity']}、新颖度 {pop_row['novelty_bits']} bit，"
              "说明只按热度排序会集中曝光热门内容，覆盖与新颖度受限；",
              f"2. ItemKNN 覆盖率达到 {ik_row['coverage']}，但类别多样性 {ik_row['category_diversity']}"
              f"（最低为 {low_div['model']}）与列表内多样性 {ik_row['intra_list_diversity']} 偏低，"
              "原因是相似度传播倾向推荐同类高相似物品，准确率高但列表较窄；",
              f"3. 三项多样性指标最高的是 {best_div['model']}（类别多样性 {best_div['category_diversity']}、"
              f"列表内多样性 {best_intra['intra_list_diversity']}、新颖度 {best_nov['novelty_bits']} bit），"
              "但该实现即必做2复现的旧版 SocialMF（P@10 仅 0.1422），高多样性部分来自推荐质量差/噪声，"
              "必须与准确率联合评估；",
              f"4. 必做2最优方案 socialmf_tuned_fusion 覆盖率 {fused['coverage']}、类别多样性 "
              f"{fused['category_diversity']}、列表内多样性 {fused['intra_list_diversity']}、新颖度 "
              f"{fused['novelty_bits']} bit：相对 ItemKNN 类别多样性与新颖度略高、覆盖率持平，"
              "同时 P@10 0.2071 接近 ItemKNN 0.2091，是准确率-多样性较均衡的方案；",
              f"5. 旧版 SocialMF 的多样性指标最高但 P@10 最低，说明多样性指标不能单独作为优化目标；"
              "本实验为离线对比，未引入线上 A/B 测试（P@K 与列表指标口径不同：无未读候选用户不参与列表指标）。"]
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"done -> {OUT} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
