"""一键复现全部基线实验, 结果写入 reports/。

用法:
  python ml/train.py --all            # 跑全部
  python ml/train.py --supervised     # 只跑有监督网格搜索
  python ml/train.py --recommend      # 只跑推荐对比
"""
import argparse
import json
import os
import time

import numpy as np

import cluster
import data as D
import llm_client
import recommend as RC
import supervised as SV

REPORT_DIR = "reports"


def _dump(name, obj):
    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(f"{REPORT_DIR}/{name}.json", "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _md(name, lines):
    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(f"{REPORT_DIR}/{name}.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def metrics(y, p):
    acc = float((y == p).mean())
    f1s = []
    for c in set(y):
        tp = int(((y == c) & (p == c)).sum())
        fp = int(((y != c) & (p == c)).sum())
        fn = int(((y == c) & (p != c)).sum())
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return {"accuracy": round(acc, 4), "macro_f1": round(float(np.mean(f1s)), 4)}


def run_supervised(d):
    X, y, vocab, labels = D.build_text_matrix(d["texts"])
    tr, te = D.train_test_split(list(range(len(y))), 0.25, seed=7)
    Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
    rows = []
    for name, kw_grid in [("logreg", {"lr": [0.2, 0.5], "l2": [0.001, 0.01, 0.1]}),
                          ("knn", {"k": [3, 5, 9]}),
                          ("nb", {}),
                          ("tree", {"max_depth": [3, 6, 10]})]:
        keys = list(kw_grid)
        for combo in _grid(kw_grid):
            kw = dict(zip(keys, combo))
            t0 = time.time()
            m = SV.MODELS[name](**kw).fit(Xtr, ytr)
            mt = metrics(yte, m.predict(Xte))
            rows.append({"model": name, **kw, **mt, "sec": round(time.time() - t0, 2)})
    rows.sort(key=lambda r: -r["macro_f1"])
    _dump("supervised", {"labels": labels, "n_train": len(tr), "n_test": len(te),
                         "results": rows})
    _md("supervised", ["# 有监督模型基线", "",
                       f"训练 {len(tr)} 条 / 测试 {len(te)} 条, 标签 {labels}", "",
                       "| 模型 | 参数 | Accuracy | Macro-F1 | 耗时(s) |",
                       "|---|---|---|---|---|"] +
                      [f"| {r['model']} | {({k: v for k, v in r.items() if k not in ('model','accuracy','macro_f1','sec')})} "
                       f"| {r['accuracy']} | {r['macro_f1']} | {r['sec']} |" for r in rows])
    return rows


def _grid(spec):
    if not spec:
        return [()]
    out = [()]
    for v in spec.values():
        out = [c + (x,) for c in out for x in v]
    return out


def run_cluster(d):
    R = D.build_matrix(d["inter"], len(d["users"]), len(d["items"]))
    X = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)
    res = cluster.choose_k(X, ks=(2, 3, 4, 5, 6, 8))
    best = max(res, key=lambda r: r[1])
    _dump("cluster", {"grid": [{"k": k, "silhouette": round(s, 4), "inertia": round(i, 1)}
                               for k, s, i in res],
                      "best_k": best[0], "best_silhouette": round(best[1], 4)})
    _md("cluster", ["# K-Means 用户分群", "", "| k | silhouette | inertia |", "|---|---|---|"] +
                   [f"| {k} | {round(s, 4)} | {round(i, 1)} |" for k, s, i in res] +
                   ["", f"最优 k = {best[0]} (silhouette={round(best[1], 4)})"])


def _leave_out(R, ratio=0.2, seed=42):
    """按用户留出一部分交互作为测试集, 返回 (R_train, R_test)。"""
    rng = np.random.default_rng(seed)
    Rtr, Rte = np.zeros_like(R), np.zeros_like(R)
    for i in range(R.shape[0]):
        idx = np.where(R[i] > 0)[0]
        if len(idx) < 2:
            Rtr[i, idx] = R[i, idx]
            continue
        rng.shuffle(idx)
        cut = max(1, int(len(idx) * ratio))
        Rte[i, idx[:cut]] = 1.0
        Rtr[i, idx[cut:]] = 1.0
    return Rtr, Rte


def run_recommend(d, epochs=40):
    users, items = d["users"], d["items"]
    R = D.build_matrix(d["inter"], len(users), len(items))
    Rtr, Rte = _leave_out(R)
    W = np.zeros((len(users), len(users)), dtype=np.float32)
    for a, b, w in D.social_edges(d["social"], len(users)):
        W[a, b] = W[b, a] = w
    out = {}
    for name, model in [("popularity", RC.Popularity()),
                        ("itemknn", RC.ItemKNN(topk=30)),
                        ("mf", RC.MF(k=16, epochs=epochs, seed=42)),
                        ("socialmf", RC.SocialMF(k=16, epochs=epochs, alpha=0.6, seed=42))]:
        t0 = time.time()
        model.fit(Rtr) if name != "socialmf" else model.fit(Rtr, W)
        S = model.score(Rtr)
        p10 = RC.precision_at_k(Rtr, Rte, S, 10)
        r10 = RC.recall_at_k(Rtr, Rte, S, 10)
        cp, nc = RC.cold_start_users(Rtr, Rte, S, 10)
        out[name] = {"p@10": round(p10, 4), "r@10": round(r10, 4),
                     "cold_p@10": round(cp, 4), "cold_users": nc,
                     "sec": round(time.time() - t0, 1)}
    _dump("recommend", out)
    _md("recommend", ["# 推荐算法对比(按用户 8:2 留出)", "",
                      "| 算法 | P@10 | R@10 | 冷启动 P@10 | 冷启动用户数 | 耗时(s) |",
                      "|---|---|---|---|---|---|"] +
                     [f"| {k} | {v['p@10']} | {v['r@10']} | {v['cold_p@10']} | {v['cold_users']} | {v['sec']} |"
                      for k, v in out.items()])


def run_llm(d):
    """大模型审核评测: 结构化输出 + 证据可回溯(触发词覆盖) + 降级计数。"""
    cli = llm_client.LLMClient()
    texts = d["texts"][:200]
    t0 = time.time()
    preds = [cli.moderate(t["text"]) for t in texts]
    elapsed = time.time() - t0
    y = np.array([t["label"] for t in texts])
    p = np.array([r["label"] for r in preds])
    mt = metrics(y, p)
    nn = [(t, r) for t, r in zip(texts, preds) if r["label"] != "normal"]
    ev_ok = sum(1 for t, r in nn if r["evidence"] and r["evidence"] in t["text"])
    span_ok = sum(1 for t, r in nn if r["evidence_span"]
                  and t["text"][r["evidence_span"][0]:r["evidence_span"][1]] == r["evidence"])
    kw_ok = sum(1 for _, r in nn if r["hit_keywords"])
    all_ok = sum(1 for t, r in zip(texts, preds) if r["evidence"] and r["evidence"] in t["text"])
    out = {"backend": cli.backend, "model": cli.model, **mt,
           "n_texts": len(texts),
           "pred_non_normal": len(nn),
           "evidence_in_text": f"{ev_ok}/{len(nn)}",
           "evidence_in_text_all_200": f"{all_ok}/{len(texts)}",
           "evidence_span_consistent": f"{span_ok}/{len(nn)}",
           "keyword_covered": f"{kw_ok}/{len(nn)}",
           "keyword_coverage_rate": round(kw_ok / max(1, len(nn)), 4),
           "degraded_count": sum(1 for r in preds if r["degraded"]),
           "fallback_count": sum(1 for r in preds if r["fallback"]),
           "retried_count": sum(1 for r in preds if r["attempts"] > 1),
           "avg_ms": round(elapsed * 1000 / len(texts), 3),
           "sec": round(elapsed, 3)}
    _dump("llm", out)
    _md("llm", ["# 大模型审核模块(改造后)", "",
                f"- 后端: {cli.backend} / 模型: {cli.model}",
                f"- Accuracy: {mt['accuracy']}, Macro-F1: {mt['macro_f1']}",
                f"- 证据可回溯(分母=预测非 normal {len(nn)} 条): {ev_ok}/{len(nn)}"
                f"（span 一致 {span_ok}/{len(nn)}）；全量 200 口径: {all_ok}/{len(texts)}",
                f"- 证据覆盖触发词(分母=预测非 normal): {kw_ok}/{len(nn)}"
                f" ({out['keyword_coverage_rate'] * 100:.1f}%)",
                f"- 降级/兜底/重试条数: {out['degraded_count']} / {out['fallback_count']} / {out['retried_count']}",
                f"- 200 条耗时: {out['sec']}s（平均 {out['avg_ms']} ms/条）",
                "", "详细实验见 `reports/llm_audit/summary.md`。"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--supervised", action="store_true")
    ap.add_argument("--cluster", action="store_true")
    ap.add_argument("--recommend", action="store_true")
    ap.add_argument("--llm", action="store_true")
    ap.add_argument("--epochs", type=int, default=40)
    a = ap.parse_args()
    d = D.load_all("data")
    if a.all or a.supervised:
        run_supervised(d)
    if a.all or a.cluster:
        run_cluster(d)
    if a.all or a.recommend:
        run_recommend(d, a.epochs)
    if a.all or a.llm:
        run_llm(d)
    print("done ->", REPORT_DIR)


if __name__ == "__main__":
    main()