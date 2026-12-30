"""必做4 性能优化基准：优化前后 P50/P95 耗时分解（仅依赖 numpy / fastapi / uvicorn）。

用法: python ml/bench_api.py

产出（reports/perf/）:
  latency.csv        各阶段耗时分布（stage/path/n/p50/p95/p99/mean/note）
  summary.json       协议、原始结果、关键加速比
  summary.md         可直接摘入报告的汇总与结论
  latency_p95.svg    P95 耗时对比（对数刻度横向柱状图）

阶段划分（分解思路）:
  A_legacy_handler        原始实现单个请求处理函数: 每次请求重算 score(R)
                          + 过滤条件写反(R>0) + 每条候选一次 LLM 改写理由
  B_precomputed_handler   预计算评分矩阵 S + 过滤修正 + 本地可核验理由, 不命中缓存
  C_cache_hit_handler     命中结果缓存(取缓存 + 加锁), 不含 HTTP 框架开销
  D_http_single_hit       HTTP 单条请求, 缓存命中（端到端, 含 uvicorn/序列化/本地回环）
  E_http_single_miss      HTTP 单条请求, 缓存未命中（每次先清空缓存）
  F1_http_32_singles      32 个用户逐个 HTTP 请求(缓存命中), 摊薄到每用户
  F2_http_batch_32_users  一次 POST /api/recommend_batch 返回 32 个用户, 摊薄到每用户

说明: handler 级测量使用 time.perf_counter 直接调用处理函数(不含 HTTP), 用于拆解
算法/缓存收益; HTTP 级测量使用标准库 urllib 访问本机 uvicorn 服务。
"""
import csv
import json
import os
import socket
import sys
import threading
import time
import urllib.request

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import uvicorn  # noqa: E402

from app import main as APP  # noqa: E402

OUT = os.path.join("reports", "perf")
K = 10
N_USERS = 32
HANDLER_REPEATS = 200
HTTP_HIT_REPEATS = 120
HTTP_MISS_REPEATS = 60
SINGLE_SEQ_REPEATS = 30
BATCH_REPEATS = 30


# ----------------------------------------------------------------------------- 服务与协议
def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class LocalServer:
    def __init__(self):
        self.port = _free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        cfg = uvicorn.Config(APP.app, host="127.0.0.1", port=self.port,
                             log_level="error", access_log=False)
        self.server = uvicorn.Server(cfg)
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self):
        self.thread.start()
        deadline = time.time() + 20
        while time.time() < deadline:
            try:
                with socket.create_connection(("127.0.0.1", self.port), timeout=0.2):
                    return self
            except OSError:
                time.sleep(0.05)
        raise RuntimeError("bench server failed to start")

    def __exit__(self, *exc):
        self.server.should_exit = True
        self.thread.join(timeout=8)


def http_get_json(url, timeout=15):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def http_post_json(url, payload, timeout=15):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def eligible_users(n):
    """选取还有足够未读内容的用户, 保证每次都实际产出 K 条推荐。"""
    unread = (APP.R == 0).sum(axis=1)
    idx = np.where(unread >= K)[0]
    if len(idx) < n:
        raise RuntimeError("not enough users with unread items")
    pick = idx[np.linspace(0, len(idx) - 1, n).astype(int)]
    return [f"u{i + 1:04d}" for i in pick]


# ----------------------------------------------------------------------------- 各阶段
def legacy_recommend(user_id, k=K):
    """原始实现的单请求处理函数（逐行复刻优化前 app/main.py::recommend 的行为）。"""
    i = int(user_id[1:]) - 1
    S = APP.ENGINE["rec"].score(APP.R)  # 每次请求重算评分矩阵
    cand = [j for j in np.argsort(S[i])[::-1] if APP.R[i, j] > 0][:k]
    items = {it["item_id"]: it for it in APP.DATA["items"]}
    out = []
    for j in cand:
        it = items[f"i{j + 1:04d}"]
        reason = f"与你关注方向相近的《{it['category']}》内容"
        out.append({"item_id": it["item_id"], "title": it["title"],
                    "category": it["category"], "score": round(float(S[i, j]), 4),
                    "reason": APP.ENGINE["llm"].explain(user_id, it["title"], reason)})
    return out


class _Idx:
    def __init__(self):
        self.i = 0

    def next(self, seq):
        v = seq[self.i % len(seq)]
        self.i += 1
        return v


series_a, series_b, series_c = _Idx(), _Idx(), _Idx()
def _timed_with(fn_of_idx, idx, seq, repeats):
    start = time.perf_counter()
    fn_of_idx(idx.next(seq))
    _ = time.perf_counter() - start
    out = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn_of_idx(idx.next(seq))
        out.append((time.perf_counter() - t0) * 1000.0)
    return out


def summarize(stage, path, vals, note):
    a = np.asarray(vals, dtype=np.float64)
    return {"stage": stage, "path": path, "n": int(len(a)),
            "p50_ms": round(float(np.percentile(a, 50)), 4),
            "p95_ms": round(float(np.percentile(a, 95)), 4),
            "p99_ms": round(float(np.percentile(a, 99)), 4),
            "mean_ms": round(float(a.mean()), 4), "note": note}


def svg_p95_bars(path, rows, title="推荐链路 P95 耗时分解（毫秒，对数刻度）"):
    """横向柱状图: 条长按 log10(ms) 映射, 便于同时展示 0.0004ms 与 1ms 量级。"""
    width, height = 900, 60 + 42 * len(rows)
    ml, mr, mt, mb = 230, 110, 46, 40
    pw, ph = width - ml - mr, height - mt - mb
    vals = [max(r["p95_ms"], 1e-4) for r in rows]
    lo = 10 ** np.floor(np.log10(min(vals)))
    hi = 10 ** np.ceil(np.log10(max(vals)))
    if hi <= lo:
        hi = lo * 10

    def px(v):
        return ml + (np.log10(max(v, 1e-6)) - np.log10(lo)) / (np.log10(hi) - np.log10(lo)) * pw

    palette = ["#dc2626", "#2563eb", "#16a34a", "#7c3aed", "#d97706", "#0891b2", "#be185d"]
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
             f'viewBox="0 0 {width} {height}" font-family="Microsoft YaHei, sans-serif">',
             f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
             f'<text x="{width / 2:.0f}" y="26" text-anchor="middle" font-size="16" '
             f'font-weight="600" fill="#111827">{title}</text>']
    # 对数刻度网格
    dec = []
    e = int(np.floor(np.log10(lo)))
    while 10 ** e <= hi + 1e-12:
        if 10 ** e >= lo:
            dec.append(10 ** e)
        e += 1
    for d in dec:
        x = px(d)
        parts.append(f'<line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt + ph}" '
                     f'stroke="#e5e7eb" stroke-width="1"/>')
        lab = f"{d:g}"
        parts.append(f'<text x="{x:.1f}" y="{mt + ph + 18}" text-anchor="middle" '
                     f'font-size="11" fill="#6b7280">{lab}</text>')
    bh = 22
    for i, r in enumerate(rows):
        y = mt + i * (ph / max(len(rows), 1)) + 6
        v = max(r["p95_ms"], 1e-4)
        x1 = px(v)
        parts.append(f'<rect x="{ml}" y="{y:.1f}" width="{max(x1 - ml, 2):.1f}" height="{bh}" '
                     f'fill="{palette[i % len(palette)]}" rx="3"/>')
        parts.append(f'<text x="{ml - 10}" y="{y + 15:.1f}" text-anchor="end" font-size="12" '
                     f'fill="#374151">{r["stage"]}</text>')
        parts.append(f'<text x="{x1 + 6:.1f}" y="{y + 15:.1f}" font-size="12" fill="#111827">'
                     f'{r["p95_ms"]:.4f} ms</text>')
    parts.append(f'<text x="{ml + pw / 2:.0f}" y="{height - 10}" text-anchor="middle" '
                 f'font-size="12" fill="#374151">P95 耗时 (ms, log10)</text>')
    parts.append("</svg>")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))


def main():
    os.makedirs(OUT, exist_ok=True)
    uids = eligible_users(N_USERS)
    with LocalServer() as srv:
        APP.invalidate_cache()
        rows = []

        # ---- handler 级
        a_vals = _timed_with(lambda u: legacy_recommend(u, K), series_a, uids, HANDLER_REPEATS)
        b_vals = _timed_with(lambda u: APP._compute_recommendations(u, K), series_b, uids,
                             HANDLER_REPEATS)
        for u in uids:
            APP._recommend_cached(u, K)
        c_vals = _timed_with(lambda u: APP._recommend_cached(u, K), series_c, uids, 400)
        rows.append(summarize("A_legacy_handler", "handler", a_vals,
                              "每次请求重算 score(R)+过滤写反(R>0)+每候选调用 LLM 改写理由"))
        rows.append(summarize("B_precomputed_handler", "handler", b_vals,
                              "启动时预计算 S+过滤修正(R==0)+本地可核验理由，未命中缓存"))
        rows.append(summarize("C_cache_hit_handler", "handler", c_vals,
                              "命中结果缓存（加锁读取），不含 HTTP 框架开销"))

        # ---- HTTP 单条命中
        for u in uids:
            http_get_json(f"{srv.base}/api/recommend?user_id={u}&k={K}")
        hit_vals = []
        for i in range(HTTP_HIT_REPEATS):
            u = uids[i % len(uids)]
            t0 = time.perf_counter()
            http_get_json(f"{srv.base}/api/recommend?user_id={u}&k={K}")
            hit_vals.append((time.perf_counter() - t0) * 1000.0)
        rows.append(summarize("D_http_single_hit", "http", hit_vals,
                              "HTTP 单条缓存命中，端到端含 uvicorn/JSON 序列化/本地回环"))

        # ---- HTTP 单条未命中
        miss_vals = []
        for i in range(HTTP_MISS_REPEATS):
            APP.invalidate_cache()
            u = uids[i % len(uids)]
            t0 = time.perf_counter()
            http_get_json(f"{srv.base}/api/recommend?user_id={u}&k={K}")
            miss_vals.append((time.perf_counter() - t0) * 1000.0)
        rows.append(summarize("E_http_single_miss", "http", miss_vals,
                              "HTTP 单条缓存未命中（每次先清空缓存），端到端"))

        # ---- 32 用户逐个请求 vs 一次批量（每用户摊薄耗时）
        for _ in range(3):
            for u in uids:
                http_get_json(f"{srv.base}/api/recommend?user_id={u}&k={K}")
        singles_per_user = []
        for _ in range(SINGLE_SEQ_REPEATS):
            t0 = time.perf_counter()
            for u in uids:
                http_get_json(f"{srv.base}/api/recommend?user_id={u}&k={K}")
            singles_per_user.append((time.perf_counter() - t0) * 1000.0 / len(uids))
        rows.append(summarize("F1_http_32_singles", "http", singles_per_user,
                              f"{len(uids)} 个用户逐个 HTTP 请求(缓存命中) 除以 {len(uids)}"))
        http_post_json(f"{srv.base}/api/recommend_batch",
                       {"user_ids": uids, "k": K})  # 预热缓存
        batch_per_user = []
        for _ in range(BATCH_REPEATS):
            t0 = time.perf_counter()
            http_post_json(f"{srv.base}/api/recommend_batch", {"user_ids": uids, "k": K})
            batch_per_user.append((time.perf_counter() - t0) * 1000.0 / len(uids))
        rows.append(summarize("F2_http_batch_32_users", "http", batch_per_user,
                              f"一次批量请求返回 {len(uids)} 个用户(缓存命中) 除以 {len(uids)}"))
        # 批量冷启动（全部未命中）
        APP.invalidate_cache()
        cold_batch = []
        for _ in range(10):
            APP.invalidate_cache()
            t0 = time.perf_counter()
            http_post_json(f"{srv.base}/api/recommend_batch", {"user_ids": uids, "k": K})
            cold_batch.append((time.perf_counter() - t0) * 1000.0 / len(uids))
        rows.append(summarize("F3_http_batch_32_cold", "http", cold_batch,
                              f"一次批量请求返回 {len(uids)} 个用户(全部未命中缓存) 除以 {len(uids)}"))

    # ---- 汇总
    by = {r["stage"]: r for r in rows}
    speedups = {
        "A_to_B_precompute_and_local_reason": round(by["A_legacy_handler"]["p95_ms"]
                                                    / by["B_precomputed_handler"]["p95_ms"], 2),
        "B_to_C_result_cache": round(by["B_precomputed_handler"]["p95_ms"]
                                     / by["C_cache_hit_handler"]["p95_ms"], 2),
        "E_to_D_http_cache_hit": round(by["E_http_single_miss"]["p95_ms"]
                                       / by["D_http_single_hit"]["p95_ms"], 2),
        "F1_to_F2_batch_per_user": round(by["F1_http_32_singles"]["p95_ms"]
                                         / by["F2_http_batch_32_users"]["p95_ms"], 2),
    }
    payload = {"protocol": {"k": K, "users": len(uids), "user_ids": uids,
                            "handler_repeats": HANDLER_REPEATS,
                            "http_hit_repeats": HTTP_HIT_REPEATS,
                            "http_miss_repeats": HTTP_MISS_REPEATS,
                            "single_seq_repeats": SINGLE_SEQ_REPEATS,
                            "batch_repeats": BATCH_REPEATS,
                            "model_version": APP.ENGINE["model_version"],
                            "numpy": np.__version__},
               "rows": rows, "speedups": speedups}
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUT, "latency.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["stage", "path", "n", "p50_ms", "p95_ms",
                                          "p99_ms", "mean_ms", "note"])
        w.writeheader()
        w.writerows(rows)
    svg_p95_bars(os.path.join(OUT, "latency_p95.svg"), rows)

    lines = [
        "# 必做4 性能优化基准（P50/P95 耗时分解）", "",
        f"- 协议：{len(uids)} 个至少有 {K} 条未读内容的用户，k={K}；handler 级各重复 "
        f"{HANDLER_REPEATS} 次，HTTP 命中 {HTTP_HIT_REPEATS} 次、未命中 {HTTP_MISS_REPEATS} 次，"
        f"单条序列/批量各 {SINGLE_SEQ_REPEATS}/{BATCH_REPEATS} 次；模型版本 `{APP.ENGINE['model_version']}`。",
        "- 计时：`time.perf_counter()`；handler 级直接调用处理函数（不含 HTTP），HTTP 级用 urllib 访问本机 uvicorn。",
        "- 复现：`python ml/bench_api.py`（结果写入 `reports/perf/`）。", "",
        "| 阶段 | 路径 | n | P50(ms) | P95(ms) | P99(ms) | 均值(ms) | 说明 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['stage']} | {r['path']} | {r['n']} | {r['p50_ms']} | {r['p95_ms']} | "
                     f"{r['p99_ms']} | {r['mean_ms']} | {r['note']} |")
    lines += ["", "## 加速比（按 P95 计）", "",
              f"- 原始实现 → 预计算评分矩阵 + 本地可核验理由（handler）：**{speedups['A_to_B_precompute_and_local_reason']}×**",
              f"- 未命中缓存 → 命中结果缓存（handler）：**{speedups['B_to_C_result_cache']}×**",
              f"- HTTP 未命中 → HTTP 命中（端到端）：**{speedups['E_to_D_http_cache_hit']}×**",
              f"- 32 用户逐个请求 → 一次批量请求（每用户摊薄 P95）：**{speedups['F1_to_F2_batch_per_user']}×**", "",
              "## 结论", "",
              "1. 原实现每个请求都重新做 `rec.score(R)` 且每条候选调用一次大模型改写理由，handler 级 P95 约 "
              f"{by['A_legacy_handler']['p95_ms']} ms；启动时预计算评分矩阵并把理由改为基于已读统计的本地生成后降到约 "
              f"{by['B_precomputed_handler']['p95_ms']} ms。",
              "2. 结果缓存把重复请求（同一用户同一 k）降到微秒级（handler P95 "
              f"{by['C_cache_hit_handler']['p95_ms']} ms），HTTP 端到端从约 {by['E_http_single_miss']['p95_ms']} ms "
              f"降到约 {by['D_http_single_hit']['p95_ms']} ms，说明端到端中 HTTP/序列化成为主要开销。",
              "3. 批量接口一次返回 32 个用户，摊薄到每用户 P95 约 "
              f"{by['F2_http_batch_32_users']['p95_ms']} ms，较逐个请求的 "
              f"{by['F1_http_32_singles']['p95_ms']} ms 明显下降；批量的主要收益来源是减少请求次数与 JSON 序列化/框架开销。",
              "4. 缓存键包含模型版本与参数（`model_version:user_id:k`），算法或过滤口径变化时旧缓存自然失效；"
              "并发访问由可重入锁保护，40 并发请求下命中+未命中计数不丢失（见 `tests/test_api.py`）。"]
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    for r in rows:
        print(f"{r['stage']:<24} p50={r['p50_ms']:.4f} p95={r['p95_ms']:.4f} "
              f"p99={r['p99_ms']:.4f} mean={r['mean_ms']:.4f} ms")
    print("speedups:", json.dumps(speedups, ensure_ascii=False))


if __name__ == "__main__":
    main()
